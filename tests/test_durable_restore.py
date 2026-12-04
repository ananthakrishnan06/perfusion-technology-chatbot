import hashlib
import io
import shutil
import zipfile
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import api.dependencies as deps
from config import settings
from ingestion.text_cleaner import TextCleaner
from main import app
from storage.admin_models import AuditEvent, KnowledgeDocument
from storage.db import get_session_factory


def _docx_bytes(text: str) -> bytes:
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_simulated_restart_with_empty_data_dir_restores_pdf_and_docx_and_retrieval(
    tmp_path, monkeypatch, sample_perfusion_pdf_bytes, admin_auth_headers, auth_headers
):
    """
    Simulate an ephemeral Render redeploy:
    1. Upload PDF + DOCX via admin upload endpoint.
    2. Wipe/swap local data directory to a brand-new empty directory against the same DB.
    3. Restart app lifespan (restore_library + index parity checks).
    4. Verify admin library, chatbot library, previews/downloads, and chatbot retrieval all work.
    """
    data_dir = tmp_path / "live-data"
    monkeypatch.setattr(settings, "BASE_DATA_DIR", data_dir)
    monkeypatch.setattr(settings, "DOCUMENTS_DIR", data_dir / "documents")
    monkeypatch.setattr(settings, "INDICES_DIR", data_dir / "indices")
    monkeypatch.setattr(settings, "METADATA_FILE", data_dir / "metadata.json")
    monkeypatch.setattr(deps, "_container", None)

    docx_payload = _docx_bytes(
        "ECMO cannulation requires meticulous venous drainage monitoring and arterial return pressure checks."
    )

    with TestClient(app) as client:
        pdf_res = client.post(
            "/api/v1/admin/documents/upload",
            files=[("files", ("perfusion_calc_guide.pdf", sample_perfusion_pdf_bytes, "application/pdf"))],
            data={"categories": '{"course":"BSc Perfusion","subject":"Bypass","module":"Pumps"}'},
            headers=admin_auth_headers,
        )
        assert pdf_res.status_code == 200, pdf_res.text
        pdf_id = pdf_res.json()[0]["document_id"]

        docx_res = client.post(
            "/api/v1/admin/documents/upload",
            files=[(
                "files",
                ("ecmo_protocols.docx", docx_payload,
                 "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            )],
            data={"categories": '{"course":"BSc Perfusion","subject":"ECMO","module":"Cannulation"}'},
            headers=admin_auth_headers,
        )
        assert docx_res.status_code == 200, docx_res.text
        docx_id = docx_res.json()[0]["document_id"]

    # Confirm both exist durably in the DB archive and audit log
    with get_session_factory()() as db:
        pdf_row = db.get(KnowledgeDocument, pdf_id)
        docx_row = db.get(KnowledgeDocument, docx_id)
        assert pdf_row is not None and not pdf_row.deleted
        assert docx_row is not None and not docx_row.deleted
        assert hashlib.sha256(pdf_row.pdf).hexdigest() == hashlib.sha256(sample_perfusion_pdf_bytes).hexdigest()
        assert hashlib.sha256(docx_row.pdf).hexdigest() == hashlib.sha256(docx_payload).hexdigest()
        assert len(pdf_row.chunks or []) > 0
        assert len(docx_row.chunks or []) > 0
        uploaded_targets = {
            ev.target for ev in db.query(AuditEvent).filter_by(action="pdf_uploaded").all()
        }
        assert {pdf_id, docx_id}.issubset(uploaded_targets)

    # Simulate ephemeral filesystem wipe: dispose container & point to a completely empty data dir on restart
    container = deps.get_container()
    container.keyword_search._db.close()
    shutil.rmtree(data_dir, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    assert list(data_dir.iterdir()) == []
    monkeypatch.setattr(deps, "_container", None)

    # Restart full FastAPI lifespan against the SAME database and EMPTY local data directory
    with TestClient(app) as restarted:
        restarted_container = deps.get_container()
        monkeypatch.setattr(
            restarted_container.answer_generator,
            "_generate_completion",
            MagicMock(return_value="Restored PDF and DOCX clinical answer."),
        )

        # 1. Both files restored physically on disk
        assert (data_dir / "documents" / f"{pdf_id}.pdf").read_bytes() == sample_perfusion_pdf_bytes
        assert (data_dir / "documents" / f"{docx_id}.docx").read_bytes() == docx_payload

        # 2. Admin library shows both documents + categories
        admin_docs = restarted.get("/api/v1/admin/documents", headers=admin_auth_headers)
        assert admin_docs.status_code == 200
        by_id_admin = {d["document_id"]: d for d in admin_docs.json()}
        assert set(by_id_admin) == {pdf_id, docx_id}
        assert by_id_admin[pdf_id]["subject"] == "Bypass"
        assert by_id_admin[docx_id]["subject"] == "ECMO"

        # 3. Chatbot member library shows both + preview_available=True
        lib_res = restarted.get("/api/v1/documents", headers=auth_headers)
        assert lib_res.status_code == 200
        by_id_lib = {d["document_id"]: d for d in lib_res.json()["documents"]}
        assert set(by_id_lib) == {pdf_id, docx_id}
        assert by_id_lib[pdf_id]["preview_available"] is True
        assert by_id_lib[docx_id]["preview_available"] is True

        # 4. Previews and downloads work for both after restart
        assert restarted.get(f"/api/v1/admin/documents/{pdf_id}/preview?page=1", headers=admin_auth_headers).status_code == 200
        assert "ECMO cannulation" in restarted.get(
            f"/api/v1/admin/documents/{docx_id}/preview?page=1", headers=admin_auth_headers
        ).text
        assert restarted.get(f"/api/v1/documents/{pdf_id}/download", headers=auth_headers).content == sample_perfusion_pdf_bytes
        assert restarted.get(f"/api/v1/documents/{docx_id}/download", headers=auth_headers).content == docx_payload

        # 5. Chatbot hybrid retrieval & chat endpoints search the restored chunks
        search_pdf = restarted.post(
            "/api/v1/retrieval/search",
            json={"query": "target ACT heparin cardiopulmonary bypass", "document_ids": [pdf_id], "top_k": 3},
        )
        assert search_pdf.status_code == 200
        assert search_pdf.json()["total_retrieved"] > 0

        search_docx = restarted.post(
            "/api/v1/retrieval/search",
            json={"query": "ECMO cannulation venous drainage", "document_ids": [docx_id], "top_k": 3},
        )
        assert search_docx.status_code == 200
        assert search_docx.json()["total_retrieved"] > 0

        chat_res = restarted.post(
            "/api/v1/chat/ask",
            json={"question": "How is ECMO cannulation monitored?", "subject": "ECMO", "top_k": 3},
            headers=auth_headers,
        )
        assert chat_res.status_code == 200
        chat_data = chat_res.json()
        assert chat_data["grounded"] is True
        assert any(c["source"] == "ecmo_protocols.docx" for c in chat_data["citations"])

    deps.get_container().keyword_search._db.close()


def test_upload_fails_and_rolls_back_local_state_when_durable_persistence_unavailable(
    test_client, monkeypatch, sample_perfusion_pdf_bytes, admin_auth_headers, auth_headers
):
    """If DB persistence fails or cannot be verified, uploads must fail cleanly and leave zero local artifacts."""
    container = deps.get_container()

    # 1. Verify /api/v1/admin/documents/upload rolls back if verification fails after processing
    monkeypatch.setattr(
        "storage.knowledge_archive.verify_archived_document",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated read-back failure")),
    )
    res_admin = test_client.post(
        "/api/v1/admin/documents/upload",
        files=[("files", ("ephemeral_only.pdf", sample_perfusion_pdf_bytes, "application/pdf"))],
        headers=admin_auth_headers,
    )
    assert res_admin.status_code == 503
    assert "durable" in res_admin.json()["detail"].lower()
    assert container.metadata_store.list_documents() == []
    assert container.vector_store.total_vectors == 0
    assert container.keyword_search.chunk_count() == 0
    assert list(container.document_service.documents_dir.iterdir()) == []
    assert test_client.get("/api/v1/admin/documents", headers=admin_auth_headers).json() == []
    assert test_client.get("/api/v1/documents", headers=auth_headers).json()["total_documents"] == 0

    # 2. Verify /api/v1/documents/upload also fails with 503 & leaves no local traces when DB is unconfigured
    monkeypatch.setattr(settings, "DATABASE_URL", "")
    res_docs = test_client.post(
        "/api/v1/documents/upload",
        files=[("files", ("ephemeral_only_2.pdf", sample_perfusion_pdf_bytes, "application/pdf"))],
        headers=admin_auth_headers,
    )
    assert res_docs.status_code == 503
    assert "durable" in res_docs.json()["detail"].lower()
    assert container.metadata_store.list_documents() == []
    assert container.vector_store.total_vectors == 0
    assert list(container.document_service.documents_dir.iterdir()) == []


def test_replace_and_delete_preserve_existing_document_when_persistence_fails(
    test_client, monkeypatch, sample_perfusion_pdf_bytes, admin_auth_headers
):
    """Failed replace or delete DB persistence must keep the original indexed document intact."""
    first = test_client.post(
        "/api/v1/admin/documents/upload",
        files=[("files", ("original.pdf", sample_perfusion_pdf_bytes, "application/pdf"))],
        headers=admin_auth_headers,
    )
    assert first.status_code == 200
    original_id = first.json()[0]["document_id"]
    container = deps.get_container()
    original_vectors = container.vector_store.total_vectors

    # Break DB commit before replacement & deletion
    monkeypatch.setattr(
        "storage.knowledge_archive.require_durable_storage",
        lambda: (_ for _ in ()).throw(__import__("storage.knowledge_archive", fromlist=["DurableStorageError"]).DurableStorageError("DB down")),
    )
    replacement_docx = _docx_bytes("Replacement perfusion safety text.")
    rep_res = test_client.post(
        "/api/v1/admin/documents/upload",
        files=[("files", ("replacement.docx", replacement_docx,
                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))],
        data={"replace": original_id},
        headers=admin_auth_headers,
    )
    assert rep_res.status_code == 503
    assert container.metadata_store.get_document(original_id) is not None
    assert len(container.metadata_store.list_documents()) == 1
    assert container.vector_store.total_vectors == original_vectors

    del_res = test_client.delete(f"/api/v1/admin/documents/{original_id}", headers=admin_auth_headers)
    assert del_res.status_code == 503
    assert container.metadata_store.get_document(original_id) is not None

    patch_res = test_client.patch(
        f"/api/v1/admin/documents/{original_id}",
        json={"subject": "ShouldNotSave"},
        headers=admin_auth_headers,
    )
    assert patch_res.status_code == 503
    assert container.metadata_store.get_document(original_id).subject == ""


def test_text_cleaner_sanitizes_nul_and_surrogates():
    dirty = "Heparin\x00 dosing \ud800 target ACT"
    cleaned = TextCleaner.normalize_whitespace(dirty)
    assert "\x00" not in cleaned
    cleaned.encode("utf-8")
