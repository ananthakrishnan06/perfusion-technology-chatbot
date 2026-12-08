import re
from typing import List

from api.pdf_preview import render_document_page
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from config import settings
from ingestion.text_cleaner import TextCleaner
from starlette.concurrency import run_in_threadpool
from storage.admin_state import audit, read_options
from storage.db import get_session_factory
from storage.knowledge_archive import (
    DurableStorageError,
    persist_document_durably,
    require_durable_storage,
    tombstone_document_durably,
)
from schemas.auth import UserProfile
from schemas.document import (
    DocumentDetailResponse,
    LibraryDocument,
    LibraryResponse,
    DocumentUploadBatchResponse,
)
from services.document_service import DocumentService
from api.dependencies import get_document_service, get_current_user

from api.routes_auth import require_admin

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadBatchResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and process PDF or Word documents"
)
async def upload_documents(
    files: List[UploadFile] = File(..., description="PDF or .docx files to ingest"),
    current_user: UserProfile = Depends(require_admin),
    doc_service: DocumentService = Depends(get_document_service),
):
    """
    Ingest PDF and .docx documents into the PerfusionGPT knowledge base.
    Requires administrator authentication and verified durable database storage.
    Validates file extensions and size incrementally, extracts PDF text with PyMuPDF
    or Word text from its OOXML archive,
    performs structure-aware chunking, generates embeddings, and indexes in FAISS and BM25.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files uploaded. Please provide a PDF or .docx file."
        )

    try:
        await run_in_threadpool(require_durable_storage)
    except DurableStorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    max_bytes = min(read_options().get("max_pdf_mb", settings.MAX_UPLOAD_SIZE_MB), settings.MAX_UPLOAD_SIZE_MB) * 1024 * 1024
    if len(files) > 10:
        raise HTTPException(413, "Upload at most 10 documents at a time.")
    batch_bytes = 0
    prepared_files = []
    for f in files:
        raw_name = re.split(r"[/\\]", f.filename or "")[-1][:200]
        filename = TextCleaner.sanitize_text(raw_name).strip() or "unknown"
        # Validate upload size incrementally in chunks before buffering entire payload in RAM
        total_read = 0
        chunks = []
        while True:
            chunk = await f.read(64 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File '{filename}' exceeds maximum allowed upload size of {settings.MAX_UPLOAD_SIZE_MB} MB."
                )
            batch_bytes += len(chunk)
            if batch_bytes > max_bytes:
                raise HTTPException(413, "The upload exceeds the maximum batch size.")
            chunks.append(chunk)

        file_bytes = b"".join(chunks)
        prepared_files.append((file_bytes, filename))

    def _process_and_persist_batch():
        results = []
        for file_bytes, filename in prepared_files:
            result = doc_service.process_pdf_file(file_bytes, filename)
            if result.processing_status == "indexed":
                try:
                    persist_document_durably(
                        doc_service,
                        result.document_id,
                        file_bytes,
                        actor=current_user.sub,
                        action="pdf_uploaded",
                    )
                except DurableStorageError:
                    doc_service.rollback_document(result.document_id)
                    raise
            elif result.processing_status == "failed":
                factory = get_session_factory()
                if factory:
                    with factory.begin() as audit_db:
                        audit(audit_db, current_user.sub, "pdf_index_failed")
            results.append(result)
        total_failed = sum(1 for r in results if r.processing_status == "failed")
        total_uploaded = len(results) - total_failed
        return DocumentUploadBatchResponse(
            results=results,
            total_uploaded=total_uploaded,
            total_failed=total_failed,
        )

    try:
        batch_response = await run_in_threadpool(_process_and_persist_batch)
    except DurableStorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    # If all uploaded files failed, return 400 Bad Request with details
    if batch_response.total_failed > 0 and batch_response.total_uploaded == 0:
        error_msgs = [f"{r.original_filename}: {r.error_details}" for r in batch_response.results]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"All uploaded files failed processing: {'; '.join(error_msgs)}"
        )

    return batch_response


@router.get(
    "",
    response_model=LibraryResponse,
    summary="List all indexed documents"
)
def list_documents(
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service)
):
    """
    Retrieve all registered documents, their identifiers, filenames,
    page counts, chunk counts, and processing statuses.
    Requires verified user authentication.
    """
    documents = [
        LibraryDocument(**doc.model_dump(), preview_available=library_document_path(doc_service, doc, restore_file=False) is not None)
        for doc in doc_service.metadata_store.list_documents()
        if doc.status == "indexed"
    ]
    documents.sort(key=lambda doc: doc.uploaded_at, reverse=True)
    return LibraryResponse(documents=documents, total_documents=len(documents))


def library_document_path(service, document, *, restore_file=True):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", document.document_id):
        return None
    path = service.document_path(document)
    if path.is_file():
        return path
    from storage.knowledge_archive import archived_file_exists, restore_archived_file
    if restore_file:
        return path if restore_archived_file(service, document) else None
    return path if archived_file_exists(document.document_id) else None


@router.get("/{document_id}/preview", summary="Read a page or section from a published document")
def preview_document(
    document_id: str,
    page: int = 1,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
):
    document = doc_service.metadata_store.get_document(document_id)
    path = library_document_path(doc_service, document) if document else None
    if not document or document.status != "indexed" or not path:
        raise HTTPException(404, "This document is unavailable.")
    return render_document_page(path, page)


@router.get("/{document_id}/download", summary="Download a published document")
def download_document(
    document_id: str,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service),
):
    document = doc_service.metadata_store.get_document(document_id)
    path = library_document_path(doc_service, document) if document else None
    if not document or document.status != "indexed" or not path:
        raise HTTPException(404, "This document is unavailable.")
    media_type = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                  if path.suffix.lower() == ".docx" else "application/pdf")
    return FileResponse(path, media_type=media_type, filename=document.filename,
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document details and sample passages"
)
def get_document(
    document_id: str,
    current_user: UserProfile = Depends(get_current_user),
    doc_service: DocumentService = Depends(get_document_service)
):
    """
    Retrieve metadata, page counts, OCR flags, and sample chunks for a specific document.
    Requires verified user authentication.
    """
    doc_detail = doc_service.get_document(document_id)
    if not doc_detail or (doc_detail.document.status != "indexed" and current_user.role != "admin"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found."
        )
    return doc_detail


@router.delete(
    "/{document_id}",
    summary="Delete a document and exclude all its passages"
)
def delete_document(
    document_id: str,
    current_user: UserProfile = Depends(require_admin),
    doc_service: DocumentService = Depends(get_document_service),
):
    """
    Remove a document from the active knowledge base, delete its stored file,
    and rebuild vector and keyword indices to ensure its passages are completely excluded.
    Requires verified administrator authentication and durable tombstone persistence.
    """
    if not doc_service.metadata_store.get_document(document_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found."
        )
    try:
        tombstone_document_durably(document_id, actor=current_user.sub)
    except DurableStorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    doc_service.delete_document(document_id)
    return {
        "status": "success",
        "message": f"Document '{document_id}' successfully removed from knowledge base and indices.",
        "document_id": document_id
    }

