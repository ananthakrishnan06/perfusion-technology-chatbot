"""Durable storage for administrator changes to the local FAISS knowledge base."""
from sqlalchemy.orm import defer

from schemas.document import ChunkMetadata, DocumentMetadata
from storage.admin_models import KnowledgeDocument
from storage.db import get_session_factory


def archive_document(db, service, doc_id):
    doc = service.metadata_store.get_document(doc_id)
    if not doc:
        return
    row = db.get(KnowledgeDocument, doc_id)
    if not row:
        row = KnowledgeDocument(id=doc_id, deleted=False)
        db.add(row)
    row.metadata_json = doc.model_dump()
    row.chunks = [chunk.model_dump() for chunk in service.metadata_store.get_all_chunks([doc_id])]
    path = service.document_path(doc)
    if row.pdf is None and path.is_file():
        row.pdf = path.read_bytes()


def tombstone(db, doc_id):
    row = db.get(KnowledgeDocument, doc_id)
    if not row:
        row = KnowledgeDocument(id=doc_id)
        db.add(row)
    row.deleted = True
    row.pdf = None
    row.chunks = None
    row.metadata_json = None


def restore_library(service):
    factory = get_session_factory()
    if not factory:
        return
    with factory() as db:
        for row in db.query(KnowledgeDocument).options(defer(KnowledgeDocument.pdf), defer(KnowledgeDocument.chunks)).yield_per(10):
            existing = service.metadata_store.get_document(row.id)
            if row.deleted:
                if existing:
                    service.delete_document(row.id)
                for extension in (".pdf", ".docx"):
                    (service.documents_dir / (row.id + extension)).unlink(missing_ok=True)
                continue
            doc = DocumentMetadata.model_validate(row.metadata_json)
            path = service.document_path(doc)
            replace_file = bool(existing and existing.file_hash != doc.file_hash)
            if existing and existing.file_hash == doc.file_hash:
                categories = {key: getattr(doc, key) for key in ("course", "semester", "subject", "module", "topic")}
                updated = existing.model_copy(update=categories)
                if updated != existing:
                    service.metadata_store.add_document(updated, service.metadata_store.get_all_chunks([row.id]))
            else:
                service.restore_document(doc, [ChunkMetadata.model_validate(c) for c in row.chunks or []])
            if (replace_file or not path.exists()) and row.pdf:
                service.documents_dir.mkdir(parents=True, exist_ok=True)
                path.write_bytes(row.pdf)
