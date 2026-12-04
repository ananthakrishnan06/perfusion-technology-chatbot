import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest

from api import routes_auth
from config import Settings, settings
from generation.answer_generator import AnswerGenerator, clean_generated_answer
from generation.groq_client import GroqClientWrapper
from generation.prompts import build_chat_messages
from ingestion.text_cleaner import TextCleaner
from schemas.chat import ChatMessage, ChatRequest
from schemas.document import ChunkMetadata, DocumentMetadata
from schemas.retrieval import RetrievedChunk
from storage.admin_models import AccountControl
from storage.db import get_session_factory
from storage.db_models import Conversation, Memory, Message, User


def test_contextualize_query_strips_instruction_on_first_turn():
    gen = AnswerGenerator()
    raw = (
        "What is ACT?\n\n"
        "[Instruction: Provide an authentic, evidence-grounded answer covering all relevant clinical and technical details.]"
    )
    assert gen.contextualize_query(raw, None) == "What is ACT?"
    assert gen.contextualize_query(raw, []) == "What is ACT?"


def test_detect_mentioned_documents_avoids_femoral_false_positive(temp_test_env):
    container = temp_test_env["container"]
    galletti_doc = DocumentMetadata(
        document_id="doc_galletti",
        filename="Pierre M. Galletti, Christina T. Mora (auth.).pdf",
        file_hash="hash_galletti",
        file_size_bytes=100,
        total_pages=10,
        total_chunks=1,
        status="indexed",
    )
    other_doc = DocumentMetadata(
        document_id="doc_ghosh",
        filename="Sunith Ghosh CPB.pdf",
        file_hash="hash_ghosh",
        file_size_bytes=100,
        total_pages=10,
        total_chunks=1,
        status="indexed",
    )
    container.metadata_store.add_document(galletti_doc, [
        ChunkMetadata(
            chunk_id="doc_galletti_p1_c0", document_id="doc_galletti",
            source=galletti_doc.filename, page=1, chunk_index=0, text="Galletti CPB text"
        )
    ])
    container.metadata_store.add_document(other_doc, [
        ChunkMetadata(
            chunk_id="doc_ghosh_p1_c0", document_id="doc_ghosh",
            source=other_doc.filename, page=1, chunk_index=0, text="Femoral cannulation text"
        )
    ])

    chat_svc = container.chat_service
    assert chat_svc._detect_mentioned_documents("Explain femoral cannulation in VA ECMO") is None
    assert chat_svc._detect_mentioned_documents("What does Mora say about oxygenators?") == ["doc_galletti"]


def test_ask_about_document_summary_works_in_ask_and_stream(test_client, temp_test_env, monkeypatch):
    container = temp_test_env["container"]
    doc = DocumentMetadata(
        document_id="doc_ghosh_summary",
        filename="Sunith Ghosh CPB.pdf",
        file_hash="hash_summary",
        file_size_bytes=120,
        total_pages=1,
        total_chunks=1,
        status="indexed",
    )
    chunk = ChunkMetadata(
        chunk_id="doc_ghosh_summary_p1_c0",
        document_id="doc_ghosh_summary",
        source=doc.filename,
        page=1,
        chunk_index=0,
        text="Cardiopulmonary bypass utilizes roller or centrifugal pumps and a membrane oxygenator.",
    )
    container.metadata_store.add_document(doc, [chunk])
    container.keyword_search.index_chunks([chunk])

    # Simulate low semantic similarity (< 0.65) on meta-query "introduction overview key principles topics summary"
    monkeypatch.setattr(container.embedding_manager, "embed_query", lambda q: None)
    monkeypatch.setattr(container.vector_store, "search", lambda **kwargs: [(chunk.chunk_id, 0.58)])
    monkeypatch.setattr(container.answer_generator, "_generate_completion", lambda **kwargs: "Key CPB principles summary.")
    monkeypatch.setattr(container.answer_generator, "stream_answer", lambda **kwargs: iter(["Key CPB principles summary."]))

    payload = {
        "question": "Summarize key principles in Sunith Ghosh CPB.pdf\n\n[Instruction: Provide an authentic answer.]",
        "document_ids": ["doc_ghosh_summary"],
    }
    ask_res = test_client.post("/api/v1/chat/ask", json=payload)
    assert ask_res.status_code == 200
    assert ask_res.json()["grounded"] is True
    assert ask_res.json()["citations"][0]["source"] == "Sunith Ghosh CPB.pdf"

    stream_res = test_client.post("/api/v1/chat/stream", json=payload)
    assert stream_res.status_code == 200
    events = [json.loads(line[6:]) for line in stream_res.text.splitlines() if line.startswith("data: ")]
    done = events[-1]
    assert done["type"] == "done"
    assert done["grounded"] is True
    assert done["citations"][0]["source"] == "Sunith Ghosh CPB.pdf"


def test_memory_context_preserved_with_four_turn_history():
    chunk = RetrievedChunk(
        chunk_id="c1", document_id="d1", source="book.pdf", page=1, chunk_index=0,
        text="Heparin target ACT is >480 seconds.", score=0.9
    )
    history = [
        ChatMessage(role="user", content="Turn 1"),
        ChatMessage(role="assistant", content="Reply 1"),
        ChatMessage(role="user", content="Turn 2"),
        ChatMessage(role="assistant", content="Reply 2"),
    ]
    messages = build_chat_messages(
        question="What ACT do we use?",
        retrieved_chunks=[chunk],
        conversation_history=history,
        memory_context="Our institutional ACT target is 480 s."
    )
    assert any("[Stored Clinical Memory]" in m["content"] and "480 s" in m["content"] for m in messages)


def test_clean_generated_answer_preserves_clinical_target_sentences():
    text = (
        "### Clinical Summary\n"
        "- Administer heparin 300-400 IU/kg.\n"
        "Target ACT during CPB should exceed 480 seconds.\n\n"
        "(Word count: 120 words)"
    )
    cleaned = clean_generated_answer(text)
    assert "Target ACT during CPB should exceed 480 seconds." in cleaned
    assert "Word count" not in cleaned


def test_groq_stream_uses_configured_model_and_falls_back_on_timeout():
    wrapper = GroqClientWrapper(api_key="gsk_test", model="llama-3.1-8b-instant")
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("timed out")
        chunk = MagicMock()
        chunk.choices = [MagicMock(delta=MagicMock(content="Fallback token"), finish_reason="stop")]
        return iter([chunk])

    wrapper._create = fake_create
    tokens = list(wrapper.stream_chat_completion(messages=[{"role": "user", "content": "Hi"}]))
    assert tokens == ["Fallback token"]
    assert calls[0]["model"] == "llama-3.1-8b-instant"
    assert "reasoning_effort" not in calls[0]
    assert calls[1]["model"] == "llama-3.3-70b-versatile"


def test_text_cleaner_strips_repeated_footers_with_pymupdf_newlines():
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((50, 50), f"HEADER LINE\nBody content on page {i}\nREPEATED FOOTER")
    raw_pages = [p.get_text("text") for p in doc]
    doc.close()

    cleaned = TextCleaner.strip_repeated_headers_footers(raw_pages, min_pages=3, threshold=0.6)
    for page_text in cleaned:
        assert "HEADER LINE" not in page_text
        assert "REPEATED FOOTER" not in page_text
        assert "Body content on page" in page_text


def test_scanned_pdf_upload_returns_400_on_documents_route(test_client, sample_scanned_pdf_bytes, admin_auth_headers):
    files = [("files", ("scanned.pdf", sample_scanned_pdf_bytes, "application/pdf"))]
    res = test_client.post("/api/v1/documents/upload", files=files, headers=admin_auth_headers)
    assert res.status_code == 400
    assert "no extractable text" in res.json()["detail"].lower()

    admin_res = test_client.post("/api/v1/admin/documents/upload", files=files, headers=admin_auth_headers)
    assert admin_res.status_code == 200
    assert admin_res.json()[0]["processing_status"] == "failed"


def test_conversation_timestamps_have_utc_z_suffix(test_client, verified_registration):
    res = verified_registration(test_client, {
        "email": "tz@example.org", "name": "TZ User", "password": "strongPassword123"
    })
    headers = {"Authorization": "Bearer " + res.json()["token"]}
    conv = test_client.post("/api/v1/conversations", headers=headers, json={"title": "UTC check"}).json()
    assert conv["created_at"].endswith("Z")
    assert conv["updated_at"].endswith("Z")


def test_save_memory_deduplicates_96_to_100_char_keys(temp_test_env):
    conv_svc = temp_test_env["container"].chat_service.conversation_service
    with get_session_factory().begin() as db:
        db.add(User(id="mem_user", email="mem@example.org", name="Mem User"))

    long_key = "k" * 100
    conv_svc.save_memory("mem_user", long_key, "First value")
    conv_svc.save_memory("mem_user", long_key, "Updated value")

    memories = conv_svc.list_memories("mem_user")
    assert len(memories) == 1
    assert memories[0]["key"] == "k" * 95
    assert memories[0]["content"] == "Updated value"


def test_admin_password_change_rejects_whitespace_bypass_and_handles_missing_control(test_client, monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_BOOTSTRAP_EMAIL", "boot@example.invalid")
    monkeypatch.setattr(settings, "ADMIN_BOOTSTRAP_PASSWORD_HASH", routes_auth.hash_password("initial-secret-123"))

    browser = test_client
    login = browser.post(
        "/api/v1/auth/login",
        headers={"X-Perfusion-Session": "cookie"},
        json={"email": "boot@example.invalid", "password": "initial-secret-123"},
    )
    assert login.status_code == 200

    # Whitespace-padded short password must be rejected
    bad_pw = browser.post(
        "/api/v1/admin/password",
        headers={"X-Perfusion-Session": "cookie"},
        json={"current": "initial-secret-123", "replacement": "           x"},
    )
    assert bad_pw.status_code == 422

    # Remove AccountControl row and verify password rotation still succeeds cleanly
    with get_session_factory().begin() as db:
        row = db.get(AccountControl, "perfusion-bootstrap-admin")
        if row:
            db.delete(row)

    ok_pw = browser.post(
        "/api/v1/admin/password",
        headers={"X-Perfusion-Session": "cookie"},
        json={"current": "initial-secret-123", "replacement": "rotated-strong-secret-999"},
    )
    assert ok_pw.status_code == 204


def test_remember_me_false_sets_session_cookie_without_max_age(test_client, verified_registration):
    verified_registration(test_client, {
        "email": "remember@example.org", "name": "Remember User", "password": "strongPassword123"
    })
    res_no = test_client.post(
        "/api/v1/auth/login",
        headers={"X-Perfusion-Session": "cookie"},
        json={"email": "remember@example.org", "password": "strongPassword123", "remember_me": False},
    )
    assert res_no.status_code == 200
    assert "max-age=" not in res_no.headers["set-cookie"].lower()

    res_yes = test_client.post(
        "/api/v1/auth/login",
        headers={"X-Perfusion-Session": "cookie"},
        json={"email": "remember@example.org", "password": "strongPassword123", "remember_me": True},
    )
    assert res_yes.status_code == 200
    assert "max-age=" in res_yes.headers["set-cookie"].lower()


def test_uppercase_primary_llm_provider_settings_and_config_normalization(test_client, admin_auth_headers, monkeypatch):
    s = Settings(PRIMARY_LLM_PROVIDER="GEMINI")
    assert s.PRIMARY_LLM_PROVIDER == "gemini"

    monkeypatch.setattr(settings, "PRIMARY_LLM_PROVIDER", "GEMINI")
    res = test_client.get("/api/v1/admin/settings", headers=admin_auth_headers)
    assert res.status_code == 200
    assert res.json()["primary_llm"] == "gemini"


def test_study_mcq_sanitizes_internal_errors(test_client, temp_test_env, monkeypatch):
    container = temp_test_env["container"]
    monkeypatch.setattr(container.chat_service, "generate_study_mcqs", MagicMock(side_effect=RuntimeError("SECRET_DB_DSN")))
    res = test_client.post("/api/v1/study/mcq", json={"topic": "Oxygenators", "num_questions": 2})
    assert res.status_code == 500
    assert "SECRET_DB_DSN" not in res.json()["detail"]


def test_configure_auth_preserves_controls_and_registration_strips_code(test_client, admin_auth_headers, isolated_backend):
    test_client.put("/api/v1/admin/settings", headers=admin_auth_headers, json={"maintenance": True, "registrations": False})
    conf = test_client.post("/api/v1/auth/configure", headers=admin_auth_headers, json={"google_client_id": "cid-123"})
    assert conf.status_code == 200
    assert conf.json()["maintenance"] is True
    assert conf.json()["registrations"] is False

    test_client.put("/api/v1/admin/settings", headers=admin_auth_headers, json={"maintenance": False, "registrations": True})
    first = test_client.post("/api/v1/auth/register", json={
        "name": "Code User", "email": "codeuser@example.org", "password": "strongPassword123"
    })
    pending = first.json()
    code = isolated_backend["codeuser@example.org"]
    second = test_client.post("/api/v1/auth/register", json={
        "name": "Code User", "email": "codeuser@example.org", "password": "strongPassword123",
        "challenge": pending["challenge"], "verification_code": f"  {code}  "
    })
    assert second.status_code == 200


def test_stream_cleans_up_empty_conversation_on_error(test_client, temp_test_env, verified_registration, monkeypatch):
    reg = verified_registration(test_client, {
        "email": "orphan@example.org", "name": "Orphan User", "password": "strongPassword123"
    })
    headers = {"Authorization": "Bearer " + reg.json()["token"]}
    container = temp_test_env["container"]
    doc = DocumentMetadata(
        document_id="doc_orphan", filename="manual.pdf", file_hash="hash_orphan",
        file_size_bytes=50, total_pages=1, total_chunks=1, status="indexed"
    )
    chunk = ChunkMetadata(
        chunk_id="doc_orphan_p1_c0", document_id="doc_orphan", source="manual.pdf",
        page=1, chunk_index=0, text="CPB pump flow rate details."
    )
    container.metadata_store.add_document(doc, [chunk])
    monkeypatch.setattr(container.hybrid_retriever, "retrieve", lambda **kwargs: [
        RetrievedChunk(chunk_id=chunk.chunk_id, document_id=doc.document_id, source=doc.filename, page=1, chunk_index=0, text=chunk.text, score=0.9)
    ])
    monkeypatch.setattr(container.answer_generator, "stream_answer", MagicMock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(container.answer_generator, "generate_answer", MagicMock(side_effect=RuntimeError("boom")))

    res = test_client.post("/api/v1/chat/stream", headers=headers, json={"question": "Explain pump flow"})
    assert res.status_code == 200
    assert '"type": "error"' in res.text

    convs = test_client.get("/api/v1/conversations", headers=headers).json()["conversations"]
    assert convs == []


def test_frontend_bugfix_markers_present():
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    app_js = (frontend_dir / "app.js").read_text(encoding="utf-8")
    sw_js = (frontend_dir / "sw.js").read_text(encoding="utf-8")
    admin_js = (frontend_dir / "admin.js").read_text(encoding="utf-8")

    assert "SW_BASE" in sw_js and "SW_BASE + 'index.html'" in sw_js
    assert "const recorder = new MediaRecorder(stream);" in app_js
    assert "recorder.mimeType || 'audio/webm'" in app_js
    assert "for (let i = 0; i < event.results.length; ++i)" in app_js
    assert "streamRes && streamRes.status >= 400" in app_js
    assert "stripModelCitationArtifacts" in app_js
    assert 'location.replace("/app/")' in admin_js


def test_clean_generated_answer_strips_tool_citation_brackets():
    from generation.answer_generator import clean_generated_answer

    raw = "Target ACT is >480 s 【5†L9-L10】. Heparin dose is 300-400 U/kg【4:0†source】 [1].\nNext line 【12】."
    cleaned = clean_generated_answer(raw)
    assert "\u3010" not in cleaned
    assert "\u3011" not in cleaned
    assert "\u2020" not in cleaned
    assert "L9-L10" not in cleaned
    assert "Target ACT is >480 s." in cleaned
    assert "Heparin dose is 300-400 U/kg [1]." in cleaned
    assert "Next line." in cleaned
