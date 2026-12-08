from retrieval.query_expansion import expand_perfusion_query, focus_search_query
from generation.prompts import build_chat_messages
from schemas.retrieval import RetrievedChunk


def test_expand_perfusion_query_abbreviations_and_synonyms():
    expanded = expand_perfusion_query("What is target ACT on CPB?")
    assert "activated clotting time" in expanded.lower()
    assert "cardiopulmonary bypass" in expanded.lower()

    colloquial = expand_perfusion_query("How do we reverse blood thinners after bypass?")
    assert "heparin" in colloquial.lower()

    unrelated = "How do I replace a keyboard keycap?"
    assert expand_perfusion_query(unrelated) == unrelated


def test_focus_search_query_strips_wrappers():
    focused = focus_search_query("Can you please explain in simple words what MUF is from the given documents?")
    assert "can you" not in focused.lower()
    assert "in simple words" not in focused.lower()
    assert "modified ultrafiltration" in focused.lower()


def test_build_chat_messages_adapts_to_question_styles():
    chunk = RetrievedChunk(
        chunk_id="chk_1",
        document_id="doc_1",
        source="cpb.pdf",
        page=10,
        chunk_index=0,
        text="Target ACT during CPB is > 480 seconds after 300-400 IU/kg heparin.",
        score=0.9,
    )

    short_msgs = build_chat_messages("What is the target ACT in one line?", [chunk])
    assert "CONCISE DIRECT LOOKUP" in short_msgs[-1]["content"]
    assert "STRICT DOCUMENT CONFINEMENT" in short_msgs[-1]["content"]

    simple_msgs = build_chat_messages("Explain MUF in simple words", [chunk])
    assert "SIMPLE & INTUITIVE EXPLANATION" in simple_msgs[-1]["content"]

    viva_msgs = build_chat_messages("Give me 5 viva questions on oxygenators", [chunk])
    assert "REQUESTED STUDY / STEP-BY-STEP FORMAT" in viva_msgs[-1]["content"]

    compare_msgs = build_chat_messages("Compare roller pump vs centrifugal pump", [chunk])
    assert "CLINICAL COMPARISON" in compare_msgs[-1]["content"]
