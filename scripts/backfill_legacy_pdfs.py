"""Restore original legacy PDFs to the durable archive without changing their IDs.

Dry run by default. Run with --apply only after reviewing the four matched files.
The original PDFs must be present in the local pdfs/ directory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import psycopg
from psycopg.types.json import Json

from config import settings


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Insert verified missing archive records")
    parser.add_argument("--hostaddr", help="Optional database IP if local DNS cannot resolve the Neon host")
    args = parser.parse_args()

    snapshot = json.loads((ROOT / "data" / "metadata.json").read_text(encoding="utf-8"))
    candidates = []
    for doc_id, metadata in snapshot["documents"].items():
        if metadata.get("status") != "indexed" or not metadata.get("filename", "").lower().endswith(".pdf"):
            continue
        source = ROOT / "pdfs" / metadata["filename"]
        if not source.is_file():
            raise RuntimeError(f"Original file is missing: {metadata['filename']}")
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != metadata["file_hash"]:
            raise RuntimeError(f"File hash does not match indexed metadata: {metadata['filename']}")
        chunks = [row for row in snapshot["chunks"].values() if row["document_id"] == doc_id]
        if len(chunks) != metadata["total_chunks"]:
            raise RuntimeError(f"Chunk count does not match indexed metadata: {metadata['filename']}")
        candidates.append((doc_id, metadata, chunks, raw))

    if not settings.DATABASE_URL.strip():
        raise RuntimeError("DATABASE_URL is not configured.")
    connect_args = {"connect_timeout": 10}
    if args.hostaddr:
        connect_args["hostaddr"] = args.hostaddr

    with psycopg.connect(settings.DATABASE_URL, **connect_args) as connection:
        with connection.cursor() as cursor:
            missing = []
            for doc_id, metadata, chunks, raw in candidates:
                cursor.execute(
                    "SELECT deleted, metadata_json->>'file_hash', octet_length(pdf) "
                    "FROM managed_knowledge_documents WHERE id = %s",
                    (doc_id,),
                )
                existing = cursor.fetchone()
                if existing and existing[0]:
                    raise RuntimeError(f"Archived document was deleted; refusing to restore: {metadata['filename']}")
                if existing and existing[1] != metadata["file_hash"]:
                    raise RuntimeError(f"Archived document hash differs; refusing to overwrite: {metadata['filename']}")
                if existing and existing[2]:
                    print(f"Already archived: {metadata['filename']}")
                    continue
                missing.append((doc_id, metadata, chunks, raw))
                print(f"Needs original: {metadata['filename']} ({len(raw)} bytes, {len(chunks)} chunks)")

            if args.apply:
                for doc_id, metadata, chunks, raw in missing:
                    cursor.execute(
                        "INSERT INTO managed_knowledge_documents (id, metadata_json, chunks, pdf, deleted) "
                        "VALUES (%s, %s, %s, %s, false) "
                        "ON CONFLICT (id) DO UPDATE SET pdf = EXCLUDED.pdf "
                        "WHERE managed_knowledge_documents.deleted = false "
                        "AND managed_knowledge_documents.metadata_json->>'file_hash' = EXCLUDED.metadata_json->>'file_hash' "
                        "AND managed_knowledge_documents.pdf IS NULL",
                        (doc_id, Json(metadata), Json(chunks), raw),
                    )
                    if cursor.rowcount != 1:
                        raise RuntimeError(f"Archive changed while restoring: {metadata['filename']}")
                    cursor.execute("SELECT octet_length(pdf) FROM managed_knowledge_documents WHERE id = %s", (doc_id,))
                    if cursor.fetchone()[0] != len(raw):
                        raise RuntimeError(f"Archive read-back failed: {metadata['filename']}")
                connection.commit()
                print(f"Restored {len(missing)} document originals. Restart the backend to make previews available.")
            else:
                connection.rollback()
                print(f"Dry run: {len(missing)} document originals would be restored; no changes made.")


if __name__ == "__main__":
    main()
