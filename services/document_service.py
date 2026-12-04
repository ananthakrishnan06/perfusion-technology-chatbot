import logging
import os
import uuid
from time import perf_counter
from functools import wraps
from threading import RLock
from pathlib import Path
from typing import List, Optional, Tuple
from config import settings
from schemas.document import (
    ChunkMetadata,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentMetadata,
    DocumentUploadBatchResponse,
    DocumentUploadResult,
)
from ingestion.pdf_loader import PDFLoader, PDFProcessingError
from ingestion.docx_loader import DocxLoader
from ingestion.chunker import StructureAwareChunker
from storage.metadata_store import MetadataStore
from retrieval.embeddings import EmbeddingManager
from retrieval.vector_store import FAISSVectorStore
from retrieval.keyword_search import BM25KeywordSearch

logger = logging.getLogger(__name__)


def serialized_mutation(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        with self.mutation_lock:
            return method(self, *args, **kwargs)
    return run


class DocumentService:
    """
    Coordinates document ingestion, validation, extraction, chunking,
    indexing in FAISS and BM25, and metadata management.
    """

    def __init__(
        self,
        metadata_store: MetadataStore,
        vector_store: FAISSVectorStore,
        keyword_search: BM25KeywordSearch,
        embedding_manager: Optional[EmbeddingManager] = None,
        chunker: Optional[StructureAwareChunker] = None,
        documents_dir: Optional[Path] = None
    ):
        self.mutation_lock = RLock()
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.keyword_search = keyword_search
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.chunker = chunker or StructureAwareChunker()
        self.documents_dir = documents_dir or settings.DOCUMENTS_DIR

        # Initialize keyword search from loaded metadata on startup
        self._sync_bm25_from_store()

    def _sync_bm25_from_store(self) -> None:
        """Sync the BM25 index with all currently stored chunks."""
        all_chunks = self.metadata_store.get_all_chunks()
        self.keyword_search.index_chunks(all_chunks)

    @staticmethod
    def file_extension(filename: str) -> str:
        return ".docx" if filename.lower().endswith(".docx") else ".pdf"

    def document_path(self, document: DocumentMetadata) -> Path:
        return self.documents_dir / f"{document.document_id}{self.file_extension(document.filename)}"

    @staticmethod
    def _loader_for_filename(filename: str):
        return DocxLoader if filename.lower().endswith(".docx") else PDFLoader

    def extract_and_chunk(self, file_bytes: bytes, filename: str, document_id: str) -> List[ChunkMetadata]:
        """Extract pages from raw PDF/DOCX bytes and produce embedding-fitted chunks."""
        loader = self._loader_for_filename(filename)
        extracted_pages, _ = loader.load_and_extract(file_bytes, filename)
        chunks = self.chunker.chunk_document(
            pages=extracted_pages,
            document_id=document_id,
            source_filename=filename,
        )
        return self.fit_embedding_chunks(chunks)

    @serialized_mutation
    def process_pdf_file(self, file_bytes: bytes, original_filename: str,
                         categories: Optional[dict] = None) -> DocumentUploadResult:
        """
        Process one PDF or DOCX file: validate, extract, chunk, embed, and store.
        """
        started_at = perf_counter()
        # 1. Extract and validate
        try:
            loader = self._loader_for_filename(original_filename)
            extracted_pages, summary = loader.load_and_extract(file_bytes, original_filename)
        except PDFProcessingError as pe:
            return DocumentUploadResult(
                document_id="unassigned",
                original_filename=original_filename,
                processing_status="failed",
                page_count=0,
                chunk_count=0,
                error_details=str(pe)
            )
        except Exception as e:
            return DocumentUploadResult(
                document_id="unassigned",
                original_filename=original_filename,
                processing_status="failed",
                page_count=0,
                chunk_count=0,
                error_details=f"Unexpected extraction failure: {str(e)}"
            )

        file_hash = summary["file_hash"]

        # 2. Check for duplicate document
        existing_doc = self.metadata_store.get_document_by_hash(file_hash)
        if existing_doc:
            return DocumentUploadResult(
                document_id=existing_doc.document_id,
                original_filename=original_filename,
                processing_status="already_indexed",
                page_count=existing_doc.total_pages,
                chunk_count=existing_doc.total_chunks,
                ocr_warning=existing_doc.ocr_warning,
                error_details="Document with identical content hash is already indexed."
            )

        # 3. Generate unique document ID and save raw file safely using internal ID
        document_id = str(uuid.uuid4())
        safe_file_path = self.documents_dir / f"{document_id}{self.file_extension(original_filename)}"
        try:
            self.documents_dir.mkdir(parents=True, exist_ok=True)
            with open(safe_file_path, "wb") as f:
                f.write(file_bytes)
        except Exception as e:
            logger.error(f"Failed to save document to {safe_file_path}: {e}")
            return DocumentUploadResult(
                document_id=document_id,
                original_filename=original_filename,
                processing_status="failed",
                page_count=summary["total_pages"],
                chunk_count=0,
                error_details=f"Failed to store file on disk: {str(e)}"
            )

        # 4. Chunk document
        chunks: List[ChunkMetadata] = self.chunker.chunk_document(
            pages=extracted_pages,
            document_id=document_id,
            source_filename=original_filename
        )
        chunks = self.fit_embedding_chunks(chunks)

        if not chunks:
            safe_file_path.unlink(missing_ok=True)
            if summary["ocr_needed"] and settings.PDF_OCR_LANG:
                error_detail = "No text could be extracted. Check the OCR configuration."
            elif original_filename.lower().endswith(".docx"):
                error_detail = "The document has no readable text. Check the file and try again."
            else:
                error_detail = summary.get("ocr_warning") or "The PDF has no extractable text. Enable OCR and reprocess."
            return DocumentUploadResult(
                document_id=document_id,
                original_filename=original_filename,
                processing_status="failed",
                page_count=summary["total_pages"],
                chunk_count=0,
                ocr_warning=summary["ocr_warning"],
                error_details=error_detail,
            )

        # 5. Embed and Index in FAISS (if chunks exist)
        if chunks:
            try:
                texts = [c.text for c in chunks]
                chunk_ids = [c.chunk_id for c in chunks]
                embeddings = self.embedding_manager.embed_texts(texts)
                self.vector_store.add_vectors(chunk_ids, embeddings)
            except Exception as e:
                logger.error(f"Failed to embed and index chunks for {original_filename}: {e}")
                # Clean up disk file
                if safe_file_path.exists():
                    safe_file_path.unlink()
                return DocumentUploadResult(
                    document_id=document_id,
                    original_filename=original_filename,
                    processing_status="failed",
                    page_count=summary["total_pages"],
                    chunk_count=0,
                    error_details=f"Embedding or vector indexing failed: {str(e)}"
                )

        # 6. Store metadata
        doc_metadata = DocumentMetadata(
            document_id=document_id,
            filename=original_filename,
            file_hash=file_hash,
            file_size_bytes=summary["file_size_bytes"],
            total_pages=summary["total_pages"],
            total_chunks=len(chunks),
            low_text_pages=summary["low_text_pages"],
            ocr_needed=summary["ocr_needed"],
            ocr_warning=summary["ocr_warning"],
            status="indexed",
            **(categories or {})
        )
        self.metadata_store.add_document(doc_metadata, chunks)
        logger.info("Document metadata saved: %s passages, %.1fs elapsed", len(chunks), perf_counter() - started_at)

        # 7. Add only the new passages to the disk-backed keyword index.
        self.keyword_search.add_chunks(chunks)
        logger.info("Document ready for search: %s passages, %.1fs elapsed", len(chunks), perf_counter() - started_at)

        return DocumentUploadResult(
            document_id=document_id,
            original_filename=original_filename,
            processing_status="indexed",
            page_count=summary["total_pages"],
            chunk_count=len(chunks),
            ocr_warning=summary["ocr_warning"]
        )

    def process_batch(self, files: List[Tuple[bytes, str]]) -> DocumentUploadBatchResponse:
        """Process multiple uploaded PDF or Word files."""
        results: List[DocumentUploadResult] = []
        for file_bytes, filename in files:
            res = self.process_pdf_file(file_bytes, filename)
            results.append(res)

        total_failed = sum(1 for r in results if r.processing_status == "failed")
        total_uploaded = len(results) - total_failed

        return DocumentUploadBatchResponse(
            results=results,
            total_uploaded=total_uploaded,
            total_failed=total_failed
        )

    @serialized_mutation
    def restore_document(self, document: DocumentMetadata, chunks: List[ChunkMetadata]) -> None:
        """Restore one archived PDF without embedding the entire library."""
        fitted = self.fit_embedding_chunks(chunks)
        updated = document.model_copy(update={"total_chunks": len(fitted)})
        embeddings = self.embedding_manager.embed_texts([chunk.text for chunk in fitted]) if fitted else None
        old_ids = [chunk.chunk_id for chunk in self.metadata_store.get_all_chunks([document.document_id])]
        if old_ids:
            self.vector_store.remove_vectors(old_ids)
            self.keyword_search.remove_chunks(old_ids)
        if fitted:
            self.vector_store.add_vectors([chunk.chunk_id for chunk in fitted], embeddings)
        self.metadata_store.add_document(updated, fitted)
        self.keyword_search.add_chunks(fitted)

    def list_documents(self) -> DocumentListResponse:
        """List all indexed documents."""
        docs = self.metadata_store.list_documents()
        return DocumentListResponse(documents=docs, total_documents=len(docs))

    def get_document(self, document_id: str) -> Optional[DocumentDetailResponse]:
        """Get document details and sample chunks."""
        doc = self.metadata_store.get_document(document_id)
        if not doc:
            return None

        chunks = self.metadata_store.get_all_chunks(document_ids=[document_id])
        return DocumentDetailResponse(
            document=doc,
            sample_chunks=chunks[:10]  # First 10 chunks as sample
        )

    @serialized_mutation
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and its index entries without re-embedding the library.
        """
        doc = self.metadata_store.get_document(document_id)
        if not doc:
            return False

        chunk_ids = [chunk.chunk_id for chunk in self.metadata_store.get_all_chunks([document_id])]
        self.vector_store.remove_vectors(chunk_ids)
        self.keyword_search.remove_chunks(chunk_ids)
        self.metadata_store.delete_document(document_id)

        # Remove disk file
        file_path = self.document_path(doc)
        if file_path.exists():
            try:
                file_path.unlink()
            except OSError as e:
                logger.warning(f"Could not delete physical PDF file {file_path}: {e}")

        return True

    @serialized_mutation
    def rollback_document(self, document_id: str) -> None:
        """Revert local metadata, index entries, and raw file after an aborted or unverified upload."""
        if not document_id or document_id == "unassigned":
            return
        self.delete_document(document_id)
        for ext in (".pdf", ".docx"):
            (self.documents_dir / f"{document_id}{ext}").unlink(missing_ok=True)

    @serialized_mutation
    def normalize_existing_chunks(self) -> bool:
        changed = False
        for document in self.metadata_store.list_documents():
            original = self.metadata_store.get_all_chunks([document.document_id])
            fitted = self.fit_embedding_chunks(original)
            if fitted != original:
                updated = document.model_copy(update={"total_chunks": len(fitted)})
                self.metadata_store.add_document(updated, fitted)
                changed = True
        return changed

    def fit_embedding_chunks(self, chunks):
        result = []
        for chunk in chunks:
            parts = self.embedding_manager.split_passage(chunk.text)
            if len(parts) == 1:
                result.append(chunk)
                continue
            for index, text in enumerate(parts):
                result.append(chunk.model_copy(update={
                    "chunk_id": f"{chunk.chunk_id}_s{index}", "text": text,
                    "char_count": len(text), "estimated_tokens": self.chunker.estimate_tokens(text),
                }))
        return result

    @serialized_mutation
    def rebuild_indices(self) -> dict:
        """
        Rebuild both FAISS and BM25 indexes from all active chunks currently in metadata store.
        """
        all_chunks = self.metadata_store.get_all_chunks()

        # 1. Rebuild BM25
        self.keyword_search.index_chunks(all_chunks)

        # 2. Rebuild FAISS
        if all_chunks:
            texts = [c.text for c in all_chunks]
            chunk_ids = [c.chunk_id for c in all_chunks]
            embeddings = self.embedding_manager.embed_texts(texts)
            self.vector_store.rebuild(chunk_ids, embeddings)
        else:
            self.vector_store.clear()

        return {
            "status": "success",
            "total_chunks_indexed": len(all_chunks),
            "total_documents": len(self.metadata_store.list_documents())
        }
