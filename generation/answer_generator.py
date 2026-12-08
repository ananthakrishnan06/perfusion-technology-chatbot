import json
import logging
import re
from typing import List, Optional, Tuple
from config import settings
from storage.admin_state import read_options
from schemas.chat import ChatMessage, ChatResponse, Citation, MCQItem, MCQOption, MCQResponse, RetrievalMeta
from schemas.retrieval import RetrievedChunk
from generation.groq_client import GroqClientWrapper, GroqError
from generation.gemini_client import GeminiClientWrapper, GeminiError
from generation.prompts import build_chat_messages, build_mcq_messages, requested_sentence_count
from generation.exam_calibrator import detect_exam_marks, get_exam_configuration, ExamConfig

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_PHRASE = "I could not find sufficient supporting information in the indexed Perfusion Technology documents to answer this question reliably."


def clean_generated_answer(text: str) -> str:
    """
    Ensure the generated answer contains purely clinical content:
    - Removes parenthetical and bracketed source citations (e.g. '(Source: ...)', '[Source: ...]', '(wa0023.pdf, p. 4)').
    - Removes word count metadata and target declarations (e.g. '(Word count: ~960...)', 'Word count: 550').
    - Cleans up trailing metadata lines and extra whitespace.
    """
    if not text:
        return ""

    cleaned = text

    # 1. Remove explicit word count blocks and annotations (handles nested parentheses as well)
    cleaned = re.sub(r'(?i)[\(\[\*#_]*\s*(?:total\s+)?word\s*count[\*#_]*\s*:[^\n]*', '', cleaned)
    cleaned = re.sub(r'(?i)\(\s*approx(?:\.|imately)?\s*\d+\s*(?:-\s*\d+)?\s*words?[^\n]*', '', cleaned)
    cleaned = re.sub(r'(?i)\(\s*(?:within\s+the\s+)?\d+[\s–-]+\d+\s*-?\s*word\s+target[^\n]*', '', cleaned)
    cleaned = re.sub(r'(?i)\(\s*target\s*:\s*~?\s*\d+\s*words?[^\n]*', '', cleaned)

    # 2. Remove in-text citations like (Source: ...), [Source: ...]
    cleaned = re.sub(r'(?i)\(\s*source\s*:[^)]*\)', '', cleaned)
    cleaned = re.sub(r'(?i)\[\s*source\s*:[^\]]*\]', '', cleaned)
    cleaned = re.sub(r'(?i)\(\s*ref(?:\.|erence)?\s*:[^)]*\)', '', cleaned)
    cleaned = re.sub(r'(?i)\[\s*ref(?:\.|erence)?\s*:[^\]]*\]', '', cleaned)
    # File citations such as (notes.docx, section 2) or (book.pdf, p. 12)
    cleaned = re.sub(r'\([^\)]*\.(?:pdf|docx)(?:[^\)]*(?:p(?:p)?\.?|section)\s*\d+)?\)', '', cleaned)
    cleaned = re.sub(r'\[[^\]]*\.(?:pdf|docx)(?:[^\]]*(?:p(?:p)?\.?|section)\s*\d+)?\]', '', cleaned)
    # Standalone page citations like (p. 12), (pp. 12-14), (page 6)
    cleaned = re.sub(r'\(\s*p(?:p|age|ages)?\.?\s*\d+(?:\s*[-–]\s*\d+)?\s*\)', '', cleaned)
    cleaned = re.sub(r'\[\s*p(?:p|age|ages)?\.?\s*\d+(?:\s*[-–]\s*\d+)?\s*\]', '', cleaned)
    # Strip model/tool citation markers such as 【5†L9-L10】, 【4:0†source】, 【1】
    cleaned = re.sub(r'\u3010[^\u3011\n]*\u3011', '', cleaned)
    cleaned = re.sub(r'\u3016[^\u3017\n]*\u3017', '', cleaned)
    cleaned = re.sub(r'[\u3010\u3011\u3016\u3017]', '', cleaned)

    # Clean double spaces before punctuation from stripped parens/markers
    cleaned = re.sub(r'[ \t]+\.', '.', cleaned)
    cleaned = re.sub(r'[ \t]+,', ',', cleaned)
    cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)

    # 3. Clean trailing meta lines (do not strip genuine clinical sentences like "Target ACT is >480 s.")
    lines = cleaned.splitlines()
    trailing_meta_pattern = re.compile(
        r'(?i)^\s*(?:'
        r'[\*_#\(\[]*word\s*count[\*_#\(\]]*\s*:?.*'
        r'|[\(\[]\s*(?:references?|sources?|target)\b.*'
        r'|[\*_#]*(?:references?|sources?|target)[\*_#]*\s*(?::.*)?'
        r')$'
    )
    while lines and trailing_meta_pattern.match(lines[-1].strip()):
        lines.pop()
    cleaned = '\n'.join(lines).strip()
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)

    return cleaned


def limit_requested_sentences(answer: str, count: int | None) -> str:
    """Keep an explicit short-answer request short even if the model adds sections."""
    if not count or not answer.strip():
        return answer
    lines = []
    for raw_line in answer.splitlines():
        if re.match(r"^\s*#{1,6}\s+", raw_line):
            continue
        if re.fullmatch(r"\s*\*\*[^*]+\*\*\s*", raw_line):
            continue
        line = re.sub(r"^\s*(?:#{1,6}\s+|[-•*]\s+|\d+[.)]\s+)", "", raw_line).strip()
        line = re.sub(
            r"^\*{0,2}(?:Executive Clinical Summary|Clinical Summary|Summary|Answer):\*{0,2}\s*",
            "", line, flags=re.IGNORECASE,
        ).strip()
        if line and not line.endswith(":"):
            lines.append(line)
    if not lines:
        return answer
    flattened = " ".join(lines)
    parts = re.split(r"(?<=[.!?])\s+(?=(?:\*\*)?[A-Z])", flattened)
    return " ".join(parts[:count]).strip()


class AnswerGenerator:
    """
    Coordinates evidence-grounded answer generation, programmatic citation extraction,
    and multiple-choice study question formulation.
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClientWrapper] = None,
        groq_client: Optional[GroqClientWrapper] = None,
        primary_provider: str = settings.PRIMARY_LLM_PROVIDER
    ):
        self.gemini_client = gemini_client or GeminiClientWrapper()
        self.groq_client = groq_client or GroqClientWrapper()
        self.primary_provider = (primary_provider or "gemini").lower().strip()

    def _generate_completion(
        self,
        messages: List[dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict] = None
    ) -> str:
        """
        Generate chat completion trying the primary provider (Gemini) first,
        falling back seamlessly to the secondary provider (Groq) on error.
        """
        admin_options = read_options()
        cap = admin_options.get("max_response_tokens")
        if cap:
            max_tokens = min(cap, max_tokens or cap)
        is_gemini_primary = admin_options.get("primary_llm", self.primary_provider) == "gemini"
        first_client, first_name = (self.gemini_client, "Gemini") if is_gemini_primary else (self.groq_client, "Groq")
        second_client, second_name = (self.groq_client, "Groq") if is_gemini_primary else (self.gemini_client, "Gemini")

        try:
            res = first_client.generate_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                response_format=response_format
            )
            logger.info(f"Completion generated successfully via primary provider: {first_name}")
            return res
        except Exception as first_err:
            logger.warning(
                f"Primary provider '{first_name}' failed: {first_err}. "
                f"Falling back immediately to secondary provider '{second_name}'."
            )
            try:
                res = second_client.generate_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_format=response_format
                )
                logger.info(f"Completion generated successfully via fallback provider: {second_name}")
                return res
            except Exception as second_err:
                logger.error(
                    f"Both LLM providers failed. Primary ({first_name}): {first_err}. "
                    f"Secondary ({second_name}): {second_err}"
                )
                raise second_err from first_err

    @staticmethod
    def build_citations_from_chunks(chunks: List[RetrievedChunk], max_citations: int = 20) -> List[Citation]:
        """
        Extract unique citations directly from retrieved passage chunks.
        Avoids duplicate (source, page, chunk_id) tuples.
        """
        citations: List[Citation] = []
        seen_keys = set()

        for chunk in chunks[:max_citations]:
            key = (chunk.source, chunk.page, chunk.chunk_id)
            if key not in seen_keys:
                seen_keys.add(key)
                # Build concise excerpt (first 250 characters or first full sentence)
                excerpt = chunk.text.strip().replace("\n", " ")
                if len(excerpt) > 280:
                    period_idx = excerpt[:280].rfind(". ")
                    if period_idx > 80:
                        excerpt = excerpt[:period_idx + 1]
                    else:
                        excerpt = excerpt[:280] + "..."

                citations.append(Citation(
                    source=chunk.source,
                    page=chunk.page,
                    chunk_id=chunk.chunk_id,
                    excerpt=excerpt
                ))

        return citations

    def contextualize_query(
        self,
        question: str,
        conversation_history: Optional[List[ChatMessage]] = None
    ) -> str:
        """
        If conversation history exists and question is referential (e.g. 'make it easier',
        'explain that in simpler terms', 'what about the second point'), rewrite it into
        a standalone search query so that hybrid retrieval finds the appropriate textbook passages.
        """
        clean_q = re.sub(r"\[Instruction:.*?\]", "", question, flags=re.DOTALL).strip()
        clean_q = clean_q.split("\n\n[Instruction:")[0].strip() or question

        if not conversation_history:
            return clean_q

        q_words = clean_q.split()

        # Check for referential pronouns or conversational directives that actually depend on prior turn
        referential_pronouns = r"\b(it|its|this|that|these|those|the above|previous|earlier|former|latter|they|them)\b"
        followup_directives = (
            r"\b(easier|simpler|simplify|break it down|more detail|tell me more|expand on|"
            r"what about|how about|pediatric|formula|calculation|table|pros and cons|"
            r"advantages|disadvantages|complications|troubleshooting|management|steps|"
            r"viva|flashcards?|mcq|quiz|mnemonic|example|case|scenario|difference|compare|"
            r"versus|vs|short|brief|one line|summarize|summary|bullet|points|list|why|"
            r"causes|mechanism|indications|contraindications|precautions|protocol|normal|"
            r"range|dose|dosage|target)\b"
        )

        has_pronoun = bool(re.search(referential_pronouns, clean_q, re.IGNORECASE))
        has_directive = bool(re.search(followup_directives, clean_q, re.IGNORECASE))

        # If prompt is comprehensive (>= 15 words) and not an explicit short follow-up directive,
        # preserve the full query so hybrid retrieval matches all clinical scenario details and variables.
        if len(q_words) >= 15 and not re.search(r"^\s*(?:make|explain|break|summarize|simplify)\s+(?:the\s+above|it|this|that)", clean_q, re.IGNORECASE):
            return clean_q

        # Standalone terms such as "Define ECMO" can go straight to retrieval.
        if not has_pronoun and not has_directive:
            return clean_q

        # Construct prompt for fast Groq query contextualization only when truly needed
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a search query reformulator for a medical perfusion knowledge base. "
                    "Given the recent conversation history and a follow-up user prompt, rewrite the follow-up "
                    "into a concise, standalone keyword search query (maximum 8-10 words) that captures the core medical topic. "
                    "Do NOT answer the question. Output ONLY the standalone search query text."
                )
            }
        ]

        # Add recent conversation turns
        for turn in conversation_history[-3:]:
            messages.append({"role": turn.role, "content": turn.content[:300]})

        messages.append({
            "role": "user",
            "content": f"Follow-up: {clean_q}\nStandalone medical search query:"
        })

        try:
            standalone_query = self._generate_completion(
                messages=messages,
                max_tokens=40,
                temperature=0.0
            ).strip().strip('"').strip("'")
            if standalone_query and len(standalone_query) > 2:
                logger.info(f"Contextualized follow-up query '{clean_q}' -> '{standalone_query}'")
                return standalone_query
        except Exception as e:
            logger.warning(f"Query contextualization failed: {e}. Falling back to combined query.")

        # Fallback: combine last user topic with follow-up
        last_user_query = ""
        for turn in reversed(conversation_history):
            if turn.role == "user":
                last_user_query = re.sub(r"\[Instruction:.*?\]", "", turn.content, flags=re.DOTALL).strip()
                break
        return f"{last_user_query} {clean_q}".strip()

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        conversation_history: Optional[List[ChatMessage]] = None,
        exam_config: Optional[ExamConfig] = None,
        memory_context: str = ""
    ) -> ChatResponse:
        """
        Generate evidence-grounded answer using retrieved chunks, calibrated to exam marks.
        """
        if exam_config is None:
            detected_marks = detect_exam_marks(question)
            exam_config = get_exam_configuration(detected_marks)

        # If no chunks were retrieved or scores are too low, return insufficient evidence immediately
        if not retrieved_chunks:
            return ChatResponse(
                answer=INSUFFICIENT_EVIDENCE_PHRASE,
                grounded=False,
                insufficient_evidence=True,
                citations=[],
                retrieval=RetrievalMeta(method="hybrid", retrieved_chunks=0),
                exam_marks=exam_config.marks if exam_config else None,
                target_words=exam_config.target_words if exam_config else None
            )

        messages = build_chat_messages(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history,
            exam_config=exam_config,
            memory_context=memory_context
        )

        max_tokens = exam_config.recommended_max_tokens if exam_config else None
        cap = read_options().get("max_response_tokens")
        if cap:
            max_tokens = min(cap, max_tokens or cap)
        sentence_count = requested_sentence_count(question) if not exam_config else None
        if sentence_count:
            max_tokens = min(max_tokens or 140 * sentence_count, 140 * sentence_count)

        raw_answer = self._generate_completion(
            messages=messages,
            max_tokens=max_tokens
        )

        # Check if the generated response flagged insufficient evidence
        is_insufficient = (
            INSUFFICIENT_EVIDENCE_PHRASE.lower() in raw_answer.lower()
            or "could not find sufficient" in raw_answer.lower()
            or "insufficient supporting information" in raw_answer.lower()
        )

        citations = [] if is_insufficient else self.build_citations_from_chunks(retrieved_chunks)

        cleaned_answer = clean_generated_answer(raw_answer)
        cleaned_answer = limit_requested_sentences(cleaned_answer, sentence_count)

        return ChatResponse(
            answer=cleaned_answer,
            grounded=not is_insufficient,
            insufficient_evidence=is_insufficient,
            citations=citations,
            retrieval=RetrievalMeta(
                method=retrieved_chunks[0].retrieval_method if retrieved_chunks else "hybrid",
                retrieved_chunks=len(retrieved_chunks)
            ),
            exam_marks=exam_config.marks if exam_config else None,
            target_words=exam_config.target_words if exam_config else None
        )

    def stream_answer(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        conversation_history: Optional[List[ChatMessage]] = None,
        exam_config: Optional[ExamConfig] = None,
        memory_context: str = ""
    ):
        """
        Stream tokens directly using the primary provider (Gemini),
        falling back seamlessly to Groq if the primary provider fails before emitting tokens.
        """
        if not retrieved_chunks:
            yield INSUFFICIENT_EVIDENCE_PHRASE
            return

        messages = build_chat_messages(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history,
            exam_config=exam_config,
            memory_context=memory_context
        )

        max_tokens = exam_config.recommended_max_tokens if exam_config else None
        cap = read_options().get("max_response_tokens")
        if cap:
            max_tokens = min(cap, max_tokens or cap)
        sentence_count = requested_sentence_count(question) if not exam_config else None
        if sentence_count:
            max_tokens = min(max_tokens or 140 * sentence_count, 140 * sentence_count)

        is_gemini_primary = read_options().get("primary_llm", self.primary_provider) == "gemini"
        first_client, first_name = (self.gemini_client, "Gemini") if is_gemini_primary else (self.groq_client, "Groq")
        second_client, second_name = (self.groq_client, "Groq") if is_gemini_primary else (self.gemini_client, "Gemini")

        tokens_emitted = 0
        try:
            for token in first_client.stream_chat_completion(messages=messages, max_tokens=max_tokens):
                if not token or (tokens_emitted == 0 and not token.strip()):
                    continue
                tokens_emitted += 1
                yield token
            if tokens_emitted == 0:
                raise RuntimeError("The primary provider returned an empty answer stream.")
        except Exception as first_err:
            if tokens_emitted == 0:
                logger.warning(
                    f"Primary provider '{first_name}' streaming failed before emitting tokens: {first_err}. "
                    f"Falling back immediately to secondary provider '{second_name}' stream."
                )
                try:
                    for token in second_client.stream_chat_completion(messages=messages, max_tokens=max_tokens):
                        yield token
                except Exception as second_err:
                    logger.error(
                        f"Both streaming providers failed. Primary ({first_name}): {first_err}. "
                        f"Secondary ({second_name}): {second_err}"
                    )
                    raise second_err from first_err
            else:
                logger.error(f"Streaming error mid-stream from '{first_name}': {first_err}")
                raise

    def generate_mcqs(
        self,
        topic: str,
        num_questions: int,
        difficulty: str,
        retrieved_chunks: List[RetrievedChunk]
    ) -> MCQResponse:
        """
        Generate multiple-choice study questions grounded in retrieved passages.
        """
        if not retrieved_chunks:
            return MCQResponse(
                topic=topic,
                questions=[],
                total_questions=0,
                insufficient_evidence=True,
                citations=[]
            )

        messages = build_mcq_messages(
            topic=topic,
            num_questions=num_questions,
            difficulty=difficulty,
            retrieved_chunks=retrieved_chunks
        )

        raw_response = self._generate_completion(
            messages=messages,
            response_format={"type": "json_object"}
        )

        # Parse JSON
        chunk_map = {c.chunk_id: c for c in retrieved_chunks}
        all_citations = self.build_citations_from_chunks(retrieved_chunks)

        try:
            # Extract JSON block if wrapped in markdown code blocks
            clean_json = raw_response.strip()
            if clean_json.startswith("```json"):
                clean_json = clean_json[7:]
            if clean_json.startswith("```"):
                clean_json = clean_json[3:]
            if clean_json.endswith("```"):
                clean_json = clean_json[:-3]
            clean_json = clean_json.strip()

            parsed = json.loads(clean_json)

            if parsed.get("error") == "insufficient_evidence":
                return MCQResponse(
                    topic=topic,
                    questions=[],
                    total_questions=0,
                    insufficient_evidence=True,
                    citations=[]
                )

            questions_data = parsed.get("questions", [])
            mcq_items: List[MCQItem] = []

            for q in questions_data:
                options = [
                    MCQOption(key=opt["key"], text=opt["text"])
                    for opt in q.get("options", [])
                ]

                # Resolve supporting citation if chunk ID specified
                sup_id = q.get("supporting_chunk_id")
                q_citations = []
                if sup_id and sup_id in chunk_map:
                    q_citations = self.build_citations_from_chunks([chunk_map[sup_id]])
                if not q_citations:
                    q_citations = all_citations[:1]

                mcq_items.append(MCQItem(
                    question=q.get("question", ""),
                    options=options,
                    correct_answer=q.get("correct_answer", "A"),
                    explanation=q.get("explanation", ""),
                    citations=q_citations
                ))

            return MCQResponse(
                topic=topic,
                questions=mcq_items,
                total_questions=len(mcq_items),
                insufficient_evidence=False,
                citations=all_citations
            )

        except Exception as e:
            logger.error(f"Failed to parse MCQ JSON output: {e}\nRaw output: {raw_response}")
            return MCQResponse(
                topic=topic,
                questions=[],
                total_questions=0,
                insufficient_evidence=True,
                citations=[]
            )

