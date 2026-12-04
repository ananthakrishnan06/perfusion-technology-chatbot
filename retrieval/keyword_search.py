"""Disk-backed BM25 keyword retrieval for the 512 MB backend."""

import re
import sqlite3
import threading
from pathlib import Path
from typing import List, Optional, Set, Tuple

from config import settings
from schemas.document import ChunkMetadata


class BM25KeywordSearch:
    """Search passage keywords with SQLite FTS5 without a full Python corpus."""

    QUERY_STOPWORDS = {
        "what", "is", "the", "how", "are", "of", "and", "in", "to", "for", "with",
        "during", "does", "do", "explain", "compare", "between", "which", "by", "from",
        "an", "a", "can", "should", "could", "would", "about", "describe"
    }

    def __init__(self, index_dir: Optional[Path] = None):
        self._lock = threading.RLock()
        target_dir = index_dir or settings.INDICES_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(target_dir / "keyword.sqlite", check_same_thread=False)
        self._db.execute("PRAGMA cache_size=-2048")
        self._db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(chunk_id UNINDEXED, tokens)")
        self._db.commit()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        if not text:
            return []
        tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
        expanded = []
        for token in tokens:
            expanded.append(token)
            if "-" in token:
                expanded.extend(part for part in token.split("-") if part)
        return expanded

    def _rows(self, chunks: List[ChunkMetadata]):
        for chunk in chunks:
            yield chunk.chunk_id, " ".join(self.tokenize(chunk.text)) or "empty"

    def index_chunks(self, chunks: List[ChunkMetadata]) -> None:
        """Replace the index in one transaction so a failed rebuild retains the old one."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM passages")
            self._db.executemany("INSERT INTO passages(chunk_id, tokens) VALUES (?, ?)", self._rows(chunks))

    def add_chunks(self, chunks: List[ChunkMetadata]) -> None:
        if not chunks:
            return
        with self._lock, self._db:
            self._db.executemany("DELETE FROM passages WHERE chunk_id = ?", ((c.chunk_id,) for c in chunks))
            self._db.executemany("INSERT INTO passages(chunk_id, tokens) VALUES (?, ?)", self._rows(chunks))

    def chunk_count(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) FROM passages").fetchone()
            return int(row[0]) if row else 0

    def remove_chunks(self, chunk_ids: List[str]) -> None:
        with self._lock, self._db:
            self._db.executemany("DELETE FROM passages WHERE chunk_id = ?", ((cid,) for cid in chunk_ids))

    def search(self, query: str, top_k: int = settings.TOP_K_BM25,
               allowed_chunk_ids: Optional[Set[str]] = None) -> List[Tuple[str, float]]:
        if top_k <= 0:
            return []
        tokens = self.tokenize(query)
        terms = [token for token in tokens if token not in self.QUERY_STOPWORDS] or tokens
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
        statement = ("SELECT chunk_id, bm25(passages) AS score FROM passages "
                     "WHERE passages MATCH ? ORDER BY score")
        parameters = (expression,)
        if allowed_chunk_ids is None:
            statement += " LIMIT ?"
            parameters = (expression, top_k)
        with self._lock:
            results = []
            for chunk_id, score in self._db.execute(statement, parameters):
                if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
                    continue
                results.append((chunk_id, -float(score)))
                if len(results) == top_k:
                    break
            return results

    def clear(self) -> None:
        self.index_chunks([])
