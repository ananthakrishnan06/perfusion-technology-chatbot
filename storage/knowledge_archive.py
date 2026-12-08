"""Durable storage for administrator changes to the local FAISS knowledge base."""
import hashlib
import logging

from sqlalchemy import func, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError

from schemas.document import ChunkMetadata, DocumentMetadata
from storage.admin_models import KnowledgeDocument
from storage.admin_state import audit
from storage.db import get_session_factory, is_db_configured

logger = logging.getLogger(__name__)


class DurableStorageError(RuntimeError):
    """Raised when durable PostgreSQL document storage is unavailable or verification fails."""


def require_durable_storage():
    """Return an active DB session factory or raise DurableStorageError if persistence is unavailable."""
    if not is_db_configured():
        raise DurableStorageError("Durable document storage is not configured (DATABASE_URL missing).")
    factory = get_session_factory()
    if not factory:
        raise DurableStorageError("Durable document storage is unavailable.")
    try:
        with factory() as db:
            db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.warning("Durable storage connectivity check failed (%s)", type(exc).__name__)
        raise DurableStorageError(
            "Durable document storage is temporarily unavailable. Check the database connection and try again."
        ) from exc
    return factory


def _run_durable_transaction(operation):
    """Execute a short-lived DB write transaction with one retry on transient connection drops."""
    factory = require_durable_storage()
    last_error = None
    for attempt in range(2):
        try:
            with factory.begin() as db:
                return operation(db)
        except (OperationalError, InterfaceError) as exc:
            last_error = exc
            logger.warning("Transient database error during durable archive (attempt %s): %s", attempt + 1, type(exc).__name__)
            continue
        except DurableStorageError:
            raise
        except SQLAlchemyError as exc:
            logger.error("Database error during durable archive (%s)", type(exc).__name__)
            raise DurableStorageError(
                "Document changes could not be committed to durable storage. Please try again."
            ) from exc
    raise DurableStorageError(
        "Durable document storage connection was interrupted. Please try again."
    ) from last_error


def archive_document(db, service, doc_id, file_bytes=None, *, require_file_bytes=True):
    """Stage document metadata, chunks, and original bytes into the database session."""
    doc = service.metadata_store.get_document(doc_id)
    if not doc:
        raise DurableStorageError(f"Document '{doc_id}' is missing from the local metadata store.")
    row = db.get(KnowledgeDocument, doc_id)
    if not row:
        row = KnowledgeDocument(id=doc_id, deleted=False)
        db.add(row)
    row.deleted = False
    row.metadata_json = doc.model_dump()
    chunks = service.metadata_store.get_all_chunks([doc_id])
    if doc.status == "indexed" and not chunks:
        raise DurableStorageError("Indexed document has no searchable chunks to archive.")
    row.chunks = [chunk.model_dump() for chunk in chunks]
    path = service.document_path(doc)
    raw_bytes = file_bytes if file_bytes is not None else (path.read_bytes() if path.is_file() else row.pdf)
    if require_file_bytes and not raw_bytes:
        raise DurableStorageError("Original document file bytes are missing and cannot be archived durably.")
    if raw_bytes is not None and row.pdf != raw_bytes:
        row.pdf = raw_bytes


def tombstone(db, doc_id):
    row = db.get(KnowledgeDocument, doc_id)
    if not row:
        row = KnowledgeDocument(id=doc_id)
        db.add(row)
    row.deleted = True
    row.pdf = None
    row.chunks = None
    row.metadata_json = None


def verify_archived_document(
    factory,
    doc_id,
    *,
    expected_file_hash=None,
    expected_chunk_count=None,
    expected_status=None,
    require_file_bytes=True,
):
    """Read back a committed archive record from a fresh session to confirm durable persistence."""
    try:
        with factory() as verify_db:
            row = verify_db.get(KnowledgeDocument, doc_id)
            if row is None or row.deleted:
                raise DurableStorageError("Uploaded document could not be verified in durable storage.")
            if not isinstance(row.metadata_json, dict):
                raise DurableStorageError("Archived document metadata is invalid.")
            meta = DocumentMetadata.model_validate(row.metadata_json)
            if meta.document_id != doc_id:
                raise DurableStorageError("Archived document identifier mismatch.")
            if expected_status is not None and meta.status != expected_status:
                raise DurableStorageError("Archived document status mismatch.")
            if expected_file_hash is not None and meta.file_hash != expected_file_hash:
                raise DurableStorageError("Archived document checksum mismatch.")
            chunks = row.chunks or []
            if expected_chunk_count is not None and len(chunks) != expected_chunk_count:
                raise DurableStorageError("Archived document chunk count mismatch.")
            if meta.status == "indexed" and not chunks:
                raise DurableStorageError("Archived indexed document has no searchable chunks.")
            if require_file_bytes:
                if not row.pdf:
                    raise DurableStorageError("Archived document binary content is missing.")
                if expected_file_hash is not None and hashlib.sha256(row.pdf).hexdigest() != expected_file_hash:
                    raise DurableStorageError("Archived document file checksum mismatch.")
    except DurableStorageError:
        raise
    except Exception as exc:
        raise DurableStorageError(
            "Uploaded document could not be verified in durable storage."
        ) from exc


def _verify_step(fn):
    """Run post-commit verification, normalizing unexpected errors into DurableStorageError."""
    try:
        return fn(require_durable_storage())
    except DurableStorageError:
        raise
    except Exception as exc:
        raise DurableStorageError(
            "Document persistence could not be verified in durable storage."
        ) from exc


def persist_document_durably(service, doc_id, file_bytes, *, actor, action, replace_id=None):
    """Archive an uploaded/reprocessed document, commit to PostgreSQL, and verify in a fresh read session."""
    doc = service.metadata_store.get_document(doc_id)
    if not doc:
        raise DurableStorageError("Document metadata is missing after processing.")

    def _write(db):
        archive_document(db, service, doc_id, file_bytes=file_bytes, require_file_bytes=True)
        audit(db, actor, action, doc_id)
        if replace_id:
            tombstone(db, replace_id)
            audit(db, actor, "pdf_replaced", replace_id)

    _run_durable_transaction(_write)

    def _verify(factory):
        verify_archived_document(
            factory,
            doc_id,
            expected_file_hash=doc.file_hash,
            expected_chunk_count=doc.total_chunks,
            expected_status=doc.status,
            require_file_bytes=True,
        )
        if replace_id:
            with factory() as verify_db:
                replaced = verify_db.get(KnowledgeDocument, replace_id)
                if not replaced or not replaced.deleted:
                    raise DurableStorageError("Replaced document tombstone could not be verified in durable storage.")

    _verify_step(_verify)


def tombstone_document_durably(doc_id, *, actor):
    """Persist and verify document deletion in PostgreSQL before deleting local files."""
    def _write(db):
        tombstone(db, doc_id)
        audit(db, actor, "pdf_deleted", doc_id)

    _run_durable_transaction(_write)

    def _verify(factory):
        with factory() as verify_db:
            row = verify_db.get(KnowledgeDocument, doc_id)
            if not row or not row.deleted:
                raise DurableStorageError("Document removal could not be verified in durable storage.")

    _verify_step(_verify)


def update_categories_durably(service, doc_id, categories_dict, *, actor):
    """Persist and verify updated document categories in PostgreSQL and local metadata."""
    doc = service.metadata_store.get_document(doc_id)
    if not doc:
        return None
    updated = doc.model_copy(update=categories_dict)
    chunks = service.metadata_store.get_all_chunks([doc_id])
    path = service.document_path(updated)
    raw_bytes = path.read_bytes() if path.is_file() else None
    require_bytes = path.is_file()

    def _write(db):
        row = db.get(KnowledgeDocument, doc_id)
        if not row:
            row = KnowledgeDocument(id=doc_id, deleted=False)
            db.add(row)
        row.deleted = False
        row.metadata_json = updated.model_dump()
        row.chunks = [chunk.model_dump() for chunk in chunks]
        if raw_bytes is not None and row.pdf != raw_bytes:
            row.pdf = raw_bytes
        elif require_bytes and not row.pdf:
            raise DurableStorageError("Original document bytes could not be saved.")
        audit(db, actor, "pdf_categories_updated", doc_id)

    _run_durable_transaction(_write)
    _verify_step(
        lambda factory: verify_archived_document(
            factory,
            doc_id,
            expected_file_hash=updated.file_hash,
            expected_chunk_count=len(chunks),
            expected_status=updated.status,
            require_file_bytes=bool(raw_bytes),
        )
    )
    service.metadata_store.add_document(updated, chunks)
    return updated


def restore_library(service, *, restore_files=True, restore_existing=True):
    """Restore archived documents, chunks, vector embeddings, BM25 entries, and raw files from PostgreSQL."""
    factory = get_session_factory()
    if not factory:
        logger.warning("Knowledge restore skipped: database session factory is unavailable.")
        return {"checked": 0, "restored": 0, "updated": 0, "deleted": 0, "errors": 0}

    with factory() as db:
        entries = list(
            db.query(
                KnowledgeDocument.id,
                KnowledgeDocument.deleted,
                KnowledgeDocument.metadata_json,
            ).all()
        )

    summary = {"checked": len(entries), "restored": 0, "updated": 0, "deleted": 0, "errors": 0}

    for doc_id, deleted, metadata_json in entries:
        existing = service.metadata_store.get_document(doc_id)
        if deleted:
            if existing:
                service.delete_document(doc_id)
                summary["deleted"] += 1
            for extension in (".pdf", ".docx"):
                (service.documents_dir / (doc_id + extension)).unlink(missing_ok=True)
            continue

        if not isinstance(metadata_json, dict):
            logger.error("Skipping archived document %s with missing or invalid metadata.", doc_id)
            summary["errors"] += 1
            continue

        if existing and not restore_existing:
            continue

        try:
            doc = DocumentMetadata.model_validate(metadata_json)
            path = service.document_path(doc)
            existing_chunks = service.metadata_store.get_all_chunks([doc.document_id]) if existing else []
            replace_file = bool(existing and existing.file_hash != doc.file_hash)
            chunks_mismatch = bool(
                doc.status == "indexed"
                and (len(existing_chunks) == 0 or len(existing_chunks) != doc.total_chunks)
            )
            needs_restore = existing is None or replace_file or chunks_mismatch
            needs_file = restore_files and (replace_file or not path.is_file())

            if not needs_restore and not needs_file:
                categories = {key: getattr(doc, key) for key in ("course", "semester", "subject", "module", "topic")}
                updated = existing.model_copy(update=categories)
                if updated != existing:
                    service.metadata_store.add_document(updated, existing_chunks)
                    summary["updated"] += 1
                continue

            raw_chunks = None
            raw_pdf = None
            if needs_restore:
                with factory() as doc_db:
                    raw_chunks = doc_db.query(KnowledgeDocument.chunks).filter(
                        KnowledgeDocument.id == doc_id,
                        KnowledgeDocument.deleted.is_(False),
                    ).scalar()
            if needs_restore and not raw_chunks:
                with factory() as doc_db:
                    raw_pdf = doc_db.query(KnowledgeDocument.pdf).filter(
                        KnowledgeDocument.id == doc_id,
                        KnowledgeDocument.deleted.is_(False),
                    ).scalar()

            if needs_file:
                service.documents_dir.mkdir(parents=True, exist_ok=True)
                if raw_pdf:
                    path.write_bytes(raw_pdf)
                else:
                    with factory() as doc_db:
                        size = doc_db.query(func.length(KnowledgeDocument.pdf)).filter(
                            KnowledgeDocument.id == doc_id,
                            KnowledgeDocument.deleted.is_(False),
                        ).scalar()
                        if size:
                            temporary = path.with_suffix(path.suffix + ".restoring")
                            try:
                                with temporary.open("wb") as output:
                                    for offset in range(1, size + 1, 1024 * 1024):
                                        block = doc_db.query(func.substr(KnowledgeDocument.pdf, offset, 1024 * 1024)).filter(
                                            KnowledgeDocument.id == doc_id,
                                            KnowledgeDocument.deleted.is_(False),
                                        ).scalar()
                                        if not block:
                                            raise DurableStorageError("Archived document ended during restore.")
                                        output.write(block)
                                temporary.replace(path)
                            finally:
                                temporary.unlink(missing_ok=True)

            if needs_restore:
                chunks = [ChunkMetadata.model_validate(c) for c in (raw_chunks or [])]
                if doc.status == "indexed" and not chunks and raw_pdf:
                    logger.warning("Re-extracting chunks for archived document %s (%s).", doc.document_id, doc.filename)
                    chunks = service.extract_and_chunk(raw_pdf, doc.filename, doc.document_id)
                service.restore_document(doc, chunks)
                summary["restored"] += 1
            else:
                categories = {key: getattr(doc, key) for key in ("course", "semester", "subject", "module", "topic")}
                updated = existing.model_copy(update=categories)
                if updated != existing:
                    service.metadata_store.add_document(updated, existing_chunks)
                    summary["updated"] += 1
        except Exception as exc:
            logger.error("Failed to restore archived document %s (%s): %s", doc_id, type(exc).__name__, exc)
            summary["errors"] += 1

    logger.info(
        "Knowledge archive restore summary: checked=%s, restored=%s, updated=%s, deleted=%s, errors=%s.",
        summary["checked"],
        summary["restored"],
        summary["updated"],
        summary["deleted"],
        summary["errors"],
    )
    return summary


def archived_file_exists(document_id: str) -> bool:
    factory = get_session_factory()
    if not factory:
        return False
    with factory() as db:
        size = db.query(func.length(KnowledgeDocument.pdf)).filter(
            KnowledgeDocument.id == document_id,
            KnowledgeDocument.deleted.is_(False),
        ).scalar()
    return bool(size)


def restore_archived_file(service, document) -> bool:
    """Fetch a missing original in bounded chunks when it is first requested."""
    path = service.document_path(document)
    if path.is_file():
        return True
    factory = get_session_factory()
    if not factory:
        return False
    with factory() as db:
        size = db.query(func.length(KnowledgeDocument.pdf)).filter(
            KnowledgeDocument.id == document.document_id,
            KnowledgeDocument.deleted.is_(False),
        ).scalar()
        if not size:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".restoring")
        try:
            with temporary.open("wb") as output:
                for offset in range(1, size + 1, 1024 * 1024):
                    block = db.query(func.substr(KnowledgeDocument.pdf, offset, 1024 * 1024)).filter(
                        KnowledgeDocument.id == document.document_id,
                        KnowledgeDocument.deleted.is_(False),
                    ).scalar()
                    if not block:
                        raise DurableStorageError("Archived document ended during restore.")
                    output.write(block)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return True
