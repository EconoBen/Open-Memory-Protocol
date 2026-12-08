"""Capability-gated adapter protocols, shared FTS5 BM25 index, and seeded UUID factory."""

from __future__ import annotations

import importlib
import random
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


@dataclass
class ImportReport:
    imported: int = 0
    skipped_duplicate: int = 0
    skipped_forgotten: int = 0
    skipped_stale: int = 0
    tombstones_applied: int = 0
    conflicts_created: int = 0
    rejected_checksum_mismatch: int = 0
    dangling_links_kept: int = 0
    errors: list[str] = field(default_factory=list)


@runtime_checkable
class ExchangeCapable(Protocol):
    origin: str

    def export_inline(
        self,
        *,
        selection: str = "snapshot",
        intent: str = "copy",
        format_style: str = "spec_flat",
    ) -> dict[str, Any]: ...

    def import_inline(self, payload: dict[str, Any]) -> ImportReport: ...

    def export_bundle(
        self,
        dest: Path,
        *,
        archive: str | None = None,
        selection: str = "snapshot",
        intent: str = "copy",
    ) -> Path: ...

    def import_bundle(self, src: Path) -> ImportReport: ...


@runtime_checkable
class RuntimeCoreCapable(Protocol):
    def capabilities(self) -> dict[str, Any]: ...

    def lookup(
        self, request: dict[str, Any], *, principal: str = "user:default"
    ) -> dict[str, Any]: ...


@runtime_checkable
class RuntimeCapable(RuntimeCoreCapable, Protocol):
    def remember(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str = "user:default",
        session_user: str | None = None,
    ) -> dict[str, Any]: ...

    def recall(
        self, request: dict[str, Any], *, principal: str = "user:default"
    ) -> dict[str, Any]: ...

    def forget(
        self, request: dict[str, Any], *, principal: str = "user:default"
    ) -> dict[str, Any]: ...


@runtime_checkable
class PassiveCapable(RuntimeCoreCapable, Protocol):
    def observe(self, turn: dict[str, Any], session: dict[str, Any]) -> None: ...

    def decorate(
        self,
        turn: dict[str, Any],
        session: dict[str, Any],
        *,
        deadline_ms: float = 50.0,
    ) -> dict[str, Any]: ...


class DeterministicUUIDFactory:
    """Seeded RFC 9562 UUIDv4 generator shared across ablation arms for exact BM25 tie parity."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def __call__(self) -> str:
        raw = bytearray(self._rng.getrandbits(8) for _ in range(16))
        raw[6] = (raw[6] & 0x0F) | 0x40  # version 4
        raw[8] = (raw[8] & 0x3F) | 0x80  # RFC 9562 variant
        return str(uuid.UUID(bytes=bytes(raw)))


def sanitize_fts5_query(query: str) -> str:
    """Sanitize natural-language queries for SQLite FTS5 MATCH (crash-free OR disjunction)."""
    tokens = _TOKEN_RE.findall(query or "")
    if not tokens:
        return ""
    # Deduplicate preserving order so duplicate query terms don't distort OR clauses
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tok)
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in unique)


class RetrievalIndex:
    """Shared body-only SQLite FTS5 BM25 retrieval core held strictly constant across arms."""

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self._owns_conn = conn is None
        self.conn = conn if conn is not None else sqlite3.connect(":memory:")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                identifier UNINDEXED,
                rev UNINDEXED,
                body,
                tokenize='unicode61'
            )
            """
        )
        self.conn.commit()

    def upsert(self, identifier: str, rev: str, body: str) -> None:
        self.delete(identifier, rev)
        self.conn.execute(
            "INSERT INTO docs_fts (identifier, rev, body) VALUES (?, ?, ?)",
            (identifier, rev, body),
        )
        self.conn.commit()

    def delete(self, identifier: str, rev: str | None = None) -> None:
        if rev is None:
            self.conn.execute(
                "DELETE FROM docs_fts WHERE identifier = ?",
                (identifier,),
            )
        else:
            self.conn.execute(
                "DELETE FROM docs_fts WHERE identifier = ? AND rev = ?",
                (identifier, rev),
            )
        self.conn.commit()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM docs_fts")
        self.conn.commit()

    def search(self, query: str, *, limit: int = 50) -> list[tuple[str, str, float]]:
        """Return [(identifier, rev, positive_score)] with deterministic tie-breaking."""
        fts_query = sanitize_fts5_query(query)
        if not fts_query:
            rows = self.conn.execute(
                """
                SELECT identifier, rev, 0.0 AS rank_score
                FROM docs_fts
                ORDER BY identifier ASC, rev ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [(r[0], r[1], 0.0) for r in rows]

        rows = self.conn.execute(
            """
            SELECT identifier, rev, bm25(docs_fts) AS rank_score
            FROM docs_fts
            WHERE docs_fts MATCH ?
            ORDER BY rank_score ASC, identifier ASC, rev ASC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        # SQLite bm25() returns negative scores where more negative = better match; invert for display
        return [(r[0], r[1], round(-float(r[2]), 6)) for r in rows]

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()


def load_external_adapter(spec: str) -> Any:
    """Dynamically load `--adapter module.path:ClassName` for external/Max integrations."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be 'module.path:ClassName', got: {spec!r}")
    mod_name, cls_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    factory = getattr(module, cls_name)
    return factory()
