import io
import zipfile

from ingestion.docx_loader import DocxLoader
from ingestion.pdf_loader import PDFProcessingError
from generation.prompts import format_context_passages
from schemas.retrieval import RetrievedChunk


def word_file(text="Cardiopulmonary bypass uses an oxygenator and a blood pump."):
    xml = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           '<w:body><w:p><w:r><w:t>' + text + '</w:t></w:r></w:p></w:body></w:document>')
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", xml)
    return output.getvalue()


def test_admin_word_upload_member_read_download_and_delete(test_client, admin_auth_headers, auth_headers):
    content = word_file()
    upload = {"files": ("notes.docx", content,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    for route in ("/api/v1/documents/upload", "/api/v1/admin/documents/upload"):
        assert test_client.post(route, files=upload, headers=auth_headers).status_code == 403

    result = test_client.post("/api/v1/admin/documents/upload", files=upload,
                              headers=admin_auth_headers,
                              data={"categories": '{"subject":"Bypass"}'})
    assert result.status_code == 200, result.text
    document = result.json()[0]
    assert document["processing_status"] == "indexed"
    doc_id = document["document_id"]
    url = f"/api/v1/documents/{doc_id}"

    listed = test_client.get("/api/v1/documents", headers=auth_headers).json()["documents"]
    assert any(row["document_id"] == doc_id and row["preview_available"] for row in listed)
    preview = test_client.get(url + "/preview?page=1", headers=auth_headers)
    assert preview.status_code == 200
    assert preview.headers["content-type"].startswith("text/plain")
    assert "blood pump" in preview.text
    admin_preview = test_client.get(f"/api/v1/admin/documents/{doc_id}/preview?page=1",
                                    headers=admin_auth_headers)
    assert admin_preview.status_code == 200 and "blood pump" in admin_preview.text
    assert test_client.get(url + "/preview?page=2", headers=auth_headers).status_code == 404
    download = test_client.get(url + "/download", headers=auth_headers)
    assert download.content == content
    assert download.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    assert test_client.get(url + "/download").status_code == 401

    detail = test_client.get(url, headers=auth_headers).json()
    assert detail["document"]["total_chunks"] > 0
    from api.dependencies import get_container
    from services.document_service import DocumentService
    from storage.metadata_store import MetadataStore
    from storage.knowledge_archive import restore_library
    from unittest.mock import Mock

    original = get_container().document_service
    fresh_dir = original.documents_dir.parent / "fresh-word-container"
    fresh = DocumentService(metadata_store=MetadataStore(fresh_dir / "metadata.json"),
                            vector_store=Mock(), keyword_search=Mock(),
                            embedding_manager=original.embedding_manager,
                            documents_dir=fresh_dir / "documents")
    restore_library(fresh)
    assert (fresh.documents_dir / (doc_id + ".docx")).read_bytes() == content
    assert fresh.metadata_store.get_all_chunks([doc_id])

    source = RetrievedChunk(chunk_id="example", document_id=doc_id, source="notes.docx",
                            page=1, chunk_index=0, text="Blood pump", score=1.0)
    assert "notes.docx, section 1" in format_context_passages([source])
    assert test_client.delete(url, headers=auth_headers).status_code == 403
    assert test_client.delete(f"/api/v1/admin/documents/{doc_id}", headers=admin_auth_headers).status_code == 200
    assert test_client.get(url + "/download", headers=auth_headers).status_code == 404


def test_word_loader_rejects_invalid_files_and_uses_sections():
    for name, content in (("old.doc", word_file()), ("broken.docx", b"garbage")):
        try:
            DocxLoader.load_and_extract(content, name)
        except PDFProcessingError:
            pass
        else:
            raise AssertionError(f"Accepted invalid Word file: {name}")

    sections, summary = DocxLoader.load_and_extract(word_file("Pump " * 1000), "long.docx")
    assert len(sections) >= 2
    assert summary["total_pages"] == len(sections)
    assert all(len(section.cleaned_text) <= DocxLoader.SECTION_CHARS for section in sections)
