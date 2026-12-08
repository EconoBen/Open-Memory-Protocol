"""Conforming OMP v0.6.1 & RUNTIME v0.1 reference store backed by SQLite + shared FTS5."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from omp_eval.adapter import ImportReport, RetrievalIndex
from omp_eval.checksum import compute_checksum, verify_checksum
from omp_eval.interchange import (
    ParsedExport,
    build_inline_export,
    parse_inline_export,
    read_bundle,
    write_bundle,
)
from omp_eval.schema import (
    PROTOCOL_VERSION,
    SYSTEM_OWNED_ON_CREATE,
    SYSTEM_OWNED_ON_REVISE,
    VALID_CONSENT_VALUES,
    VALID_FORGET_REASONS,
    VALID_HINT_CONTRIBUTIONS,
    ValidationError,
    contains_credential,
    is_valid_mime_type,
    is_valid_origin,
    parse_iso8601,
    project_for_runtime,
    utc_now_iso,
    validate_memory_object,
    validate_tombstone,
)

_MAX_ANCESTORS = 64

_REQUEST_CONTROL_KEYS = frozenset(
    {
        "supersedes",
        "space",
        "session_id",
        "provenance_hint",
        "idempotency_key",
        "queue_async",
        "origin",
        "slot_key",
    }
)

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|ok|okay|sure|bye|goodbye|gm|good morning|good night)[!.?\s]*$",
    re.IGNORECASE,
)

_OBSERVE_WORTHY_RE = re.compile(
    r"\b(?:prefer|prefers|preferred|timezone|project|actually|always|never|remember|"
    r"decided|decision|instead|switched|changed|moved|favorite|favourite|use|using|"
    r"called|named|rule|constraint|back off|backoff|deadline|schedule|policy|my |we )\b",
    re.IGNORECASE,
)


@dataclass
class _RevNode:
    origin: str
    identifier: str
    rev: str
    is_forgotten: bool
    is_queued: bool
    supersedes: list[str]
    ancestors: list[str]
    checksum: str | None
    memory: dict[str, Any] | None
    local_imported: dict[str, Any] | None
    created_seq: int


def _principal_kind(principal: str) -> str:
    if principal.startswith(("user:", "human:")):
        return "human"
    if principal.startswith(("system:", "store:")):
        return "system"
    return "agent"


def _extract_supersedes_from_memory(memory: dict[str, Any]) -> list[str]:
    identifier = memory.get("identifier")
    out: list[str] = []
    links = memory.get("links")
    if isinstance(links, list):
        for link in links:
            if (
                isinstance(link, dict)
                and link.get("rel") == "supersedes"
                and link.get("target") == identifier
                and isinstance(link.get("rev"), str)
                and link["rev"]
                and link["rev"] not in out
            ):
                out.append(link["rev"])
    return out


_SelfSQLite = TypeVar("_SelfSQLite", bound="SQLiteOMPStore")


class SQLiteOMPStore:
    """Full conforming SPEC.md v0.6.1 & RUNTIME.md v0.1 store (Exchange + Runtime + Passive)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        origin: str | None = None,
        origin_name: str = "SQLite OMP Store",
        system_fields: str = "ignore",
        shared_memory: bool = False,
        id_factory: Callable[[], str] | None = None,
        check_credentials: bool = True,
        decorate_delay_ms: float = 0.0,
        decorate_error: bool = False,
        principal_permissions: dict[str, set[str]] | None = None,
        readable_spaces: dict[str, set[str]] | None = None,
    ) -> None:
        if system_fields not in {"ignore", "reject"}:
            raise ValueError(f"system_fields must be 'ignore' or 'reject', got {system_fields!r}")
        if origin is not None and not is_valid_origin(origin):
            raise ValidationError(f"Invalid store-qualified origin: {origin!r}")

        self.db_path = str(db_path)
        self.origin_name = origin_name
        self.system_fields = system_fields
        self.shared_memory = shared_memory
        self._id_factory: Callable[[], str] = id_factory or (lambda: str(uuid.uuid4()))
        self.check_credentials = check_credentials
        self.decorate_delay_ms = float(decorate_delay_ms)
        self.decorate_error = bool(decorate_error)
        self._principal_permissions: dict[str, set[str]] | None = (
            {k: set(v) for k, v in principal_permissions.items()}
            if principal_permissions is not None
            else None
        )
        self._readable_spaces: dict[str, set[str]] | None = (
            {k: set(v) for k, v in readable_spaces.items()} if readable_spaces is not None else None
        )

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()
        self._index = RetrievalIndex(conn=self._conn)

        stored_origin = self._get_meta("origin")
        if origin is not None:
            self.origin = origin
            self._set_meta("origin", self.origin)
        elif stored_origin is not None:
            self.origin = stored_origin
        else:
            # Never consume id_factory for origin so ablation arms mint identical memory UUIDs.
            self.origin = f"store:{uuid.uuid4()}"
            self._set_meta("origin", self.origin)

        self._set_meta("origin_name", self.origin_name)
        self._rev_counter = int(self._get_meta("rev_counter") or "0")
        self._seq_counter = int(self._get_meta("seq_counter") or "0")

    def __enter__(self: _SelfSQLite) -> _SelfSQLite:  # noqa: PYI019
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS store_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS revisions (
                origin TEXT NOT NULL,
                identifier TEXT NOT NULL,
                rev TEXT NOT NULL,
                is_forgotten INTEGER NOT NULL DEFAULT 0,
                is_queued INTEGER NOT NULL DEFAULT 0,
                supersedes_json TEXT NOT NULL DEFAULT '[]',
                ancestors_json TEXT NOT NULL DEFAULT '[]',
                checksum TEXT,
                memory_json TEXT,
                local_imported_json TEXT,
                created_seq INTEGER NOT NULL,
                PRIMARY KEY (origin, identifier, rev)
            );
            CREATE INDEX IF NOT EXISTS idx_revisions_id ON revisions (identifier);
            CREATE TABLE IF NOT EXISTS tombstones (
                origin TEXT NOT NULL,
                identifier TEXT NOT NULL,
                rev TEXT NOT NULL DEFAULT '',
                tombstone_json TEXT NOT NULL,
                PRIMARY KEY (origin, identifier, rev)
            );
            CREATE INDEX IF NOT EXISTS idx_tombstones_id ON tombstones (identifier);
            CREATE TABLE IF NOT EXISTS conflicts (
                origin TEXT NOT NULL,
                identifier TEXT NOT NULL,
                conflict_id TEXT NOT NULL,
                PRIMARY KEY (origin, identifier)
            );
            CREATE TABLE IF NOT EXISTS idempotency (
                principal TEXT NOT NULL,
                operation TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (principal, operation, idempotency_key)
            );
            CREATE TABLE IF NOT EXISTS references_blobs (
                ref_path TEXT PRIMARY KEY,
                data BLOB NOT NULL
            );
            """
        )
        self._conn.commit()

    def _get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES (?, ?)",
            (key, value),
        )
        self._conn.commit()

    def _next_seq(self) -> int:
        self._seq_counter += 1
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('seq_counter', ?)",
            (str(self._seq_counter),),
        )
        return self._seq_counter

    def _mint_rev(self, origin: str, identifier: str, body: str) -> str:
        self._rev_counter += 1
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('rev_counter', ?)",
            (str(self._rev_counter),),
        )
        digest = hashlib.sha256(
            f"{origin}\n{identifier}\n{self._rev_counter}\n{body}".encode()
        ).hexdigest()
        return digest[:12]

    def _after_mutation(self) -> None:
        """Extension hook for subclasses (e.g., MarkdownOMPStore) to persist disk state."""

    # ------------------------------------------------------------------
    # Permissions & Access Helpers
    # ------------------------------------------------------------------

    def _has_perm(self, principal: str, perm: str) -> bool:
        if self._principal_permissions is None:
            return True
        perms = self._principal_permissions.get(principal, set())
        if perm == "read":
            return "read" in perms or "write" in perms
        return perm in perms

    def _can_read_memory(self, principal: str, memory: dict[str, Any] | None) -> bool:
        if not self._has_perm(principal, "read"):
            return False
        if memory is None:
            return False
        if self._readable_spaces is None:
            return True
        mem_spaces = set(memory.get("scope") or [])
        if not mem_spaces:
            return True
        allowed = self._readable_spaces.get(principal, set())
        return bool(mem_spaces & allowed)

    def _resolve_write_space(self, principal: str, requested_space: str | None) -> str | None:
        if not self._has_perm(principal, "write"):
            return None
        if requested_space is not None:
            if self._readable_spaces is not None:
                allowed = self._readable_spaces.get(principal, set())
                if requested_space not in allowed:
                    return None
            return requested_space
        if self._readable_spaces is not None:
            allowed = self._readable_spaces.get(principal, set())
            if not allowed:
                return None
            if principal in allowed:
                return principal
            return min(allowed)
        return principal

    # ------------------------------------------------------------------
    # Revision Graph Helpers
    # ------------------------------------------------------------------

    def _load_rev_nodes(self, origin: str, identifier: str) -> dict[str, _RevNode]:
        rows = self._conn.execute(
            """
            SELECT origin, identifier, rev, is_forgotten, is_queued,
                   supersedes_json, ancestors_json, checksum,
                   memory_json, local_imported_json, created_seq
            FROM revisions
            WHERE origin = ? AND identifier = ?
            """,
            (origin, identifier),
        ).fetchall()
        nodes: dict[str, _RevNode] = {}
        for row in rows:
            nodes[row[2]] = _RevNode(
                origin=row[0],
                identifier=row[1],
                rev=row[2],
                is_forgotten=bool(row[3]),
                is_queued=bool(row[4]),
                supersedes=json.loads(row[5]),
                ancestors=json.loads(row[6]),
                checksum=row[7],
                memory=json.loads(row[8]) if row[8] is not None else None,
                local_imported=json.loads(row[9]) if row[9] is not None else None,
                created_seq=int(row[10]),
            )
        return nodes

    @staticmethod
    def _reachable_ancestors(nodes: dict[str, _RevNode], start_rev: str) -> set[str]:
        visited: set[str] = set()
        queue: deque[str] = deque()
        start = nodes.get(start_rev)
        if start is None:
            return visited
        for parent in start.supersedes:
            if parent != start_rev and parent not in visited:
                visited.add(parent)
                queue.append(parent)
        for anc in start.ancestors:
            if anc != start_rev and anc not in visited:
                visited.add(anc)
                queue.append(anc)
        while queue:
            cur_rev = queue.popleft()
            cur = nodes.get(cur_rev)
            if cur is None:
                continue
            for nxt in cur.supersedes:
                if nxt != start_rev and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
            for nxt in cur.ancestors:
                if nxt != start_rev and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return visited

    def _compute_ancestors_list(
        self, nodes: dict[str, _RevNode], supersedes: list[str], own_rev: str
    ) -> list[str]:
        """Nearest-first BFS ancestors list (deduplicated, excludes own_rev, >= 32 when present)."""
        ordered: list[str] = []
        seen: set[str] = {own_rev}
        queue: deque[str] = deque()
        for p in supersedes:
            if p not in seen:
                seen.add(p)
                ordered.append(p)
                queue.append(p)
        while queue and len(ordered) < _MAX_ANCESTORS:
            cur_rev = queue.popleft()
            cur = nodes.get(cur_rev)
            if cur is None:
                continue
            for nxt in cur.supersedes:
                if nxt not in seen:
                    seen.add(nxt)
                    ordered.append(nxt)
                    queue.append(nxt)
                    if len(ordered) >= _MAX_ANCESTORS:
                        break
            if len(ordered) >= _MAX_ANCESTORS:
                break
            for nxt in cur.ancestors:
                if nxt not in seen:
                    seen.add(nxt)
                    ordered.append(nxt)
                    queue.append(nxt)
                    if len(ordered) >= _MAX_ANCESTORS:
                        break
        return ordered

    def _graph_heads(self, nodes: dict[str, _RevNode]) -> list[_RevNode]:
        if not nodes:
            return []
        superseded_revs: set[str] = set()
        for rev in nodes:
            superseded_revs.update(self._reachable_ancestors(nodes, rev))
        heads = [node for rev, node in nodes.items() if rev not in superseded_revs]
        heads.sort(key=lambda n: n.rev)
        return heads

    def _is_forgotten(self, origin: str, identifier: str, rev: str | None = None) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM tombstones WHERE origin = ? AND identifier = ? AND rev = ''",
            (origin, identifier),
        ).fetchone()
        if row is not None:
            return True
        if rev is not None:
            row2 = self._conn.execute(
                "SELECT 1 FROM tombstones WHERE origin = ? AND identifier = ? AND rev = ?",
                (origin, identifier, rev),
            ).fetchone()
            if row2 is not None:
                return True
        return False

    def _get_conflict_id(self, origin: str, identifier: str) -> str | None:
        row = self._conn.execute(
            "SELECT conflict_id FROM conflicts WHERE origin = ? AND identifier = ?",
            (origin, identifier),
        ).fetchone()
        return str(row[0]) if row else None

    def _sync_heads_and_fts(
        self, origin: str, identifier: str
    ) -> tuple[list[_RevNode], str | None, bool]:
        """Recompute heads, sync docs_fts immediately, and update conflicts table.

        Returns (live_heads, conflict_id_or_None, conflict_newly_created).
        """
        nodes = self._load_rev_nodes(origin, identifier)
        graph_heads = self._graph_heads(nodes)
        live_heads = [h for h in graph_heads if not h.is_forgotten]
        indexable_heads = {
            h.rev: h
            for h in live_heads
            if not h.is_queued and h.memory is not None and isinstance(h.memory.get("body"), str)
        }

        # Delete all FTS rows for this identifier (for this origin's revs) that are no longer live heads
        for rev in nodes:
            if rev not in indexable_heads:
                self._index.delete(identifier, rev)
        for rev, node in indexable_heads.items():
            assert node.memory is not None
            self._index.upsert(identifier, rev, node.memory["body"])

        # Update conflicts table based on live heads
        existing_conflict = self._get_conflict_id(origin, identifier)
        newly_created = False
        if len(live_heads) > 1:
            if existing_conflict is None:
                conflict_id = f"conflict:{uuid.uuid4().hex[:12]}"
                self._conn.execute(
                    "INSERT OR REPLACE INTO conflicts (origin, identifier, conflict_id) VALUES (?, ?, ?)",
                    (origin, identifier, conflict_id),
                )
                newly_created = True
            else:
                conflict_id = existing_conflict
        else:
            if existing_conflict is not None:
                self._conn.execute(
                    "DELETE FROM conflicts WHERE origin = ? AND identifier = ?",
                    (origin, identifier),
                )
            conflict_id = None

        self._conn.commit()
        return live_heads, conflict_id, newly_created

    def _find_origins_for_identifier(self, identifier: str) -> list[str]:
        rows = self._conn.execute(
            """
            SELECT DISTINCT origin FROM revisions WHERE identifier = ?
            UNION
            SELECT DISTINCT origin FROM tombstones WHERE identifier = ?
            """,
            (identifier, identifier),
        ).fetchall()
        origins = [str(r[0]) for r in rows]
        origins.sort(key=lambda o: (0 if o == self.origin else 1, o))
        return origins

    def _has_reference(self, body_uri: str) -> bool:
        candidates = [body_uri]
        if body_uri.startswith("references/"):
            candidates.append(body_uri[len("references/") :])
        else:
            candidates.append(f"references/{body_uri}")
        for cand in candidates:
            row = self._conn.execute(
                "SELECT 1 FROM references_blobs WHERE ref_path = ?",
                (cand,),
            ).fetchone()
            if row is not None:
                return True
        return False

    def _is_unfetched_stub(self, memory: dict[str, Any]) -> bool:
        if memory.get("stub") is not True:
            return False
        body = memory.get("body", "")
        body_uri = memory.get("body_uri")
        if isinstance(body_uri, str) and body_uri:
            return not self._has_reference(body_uri)
        return body == ""

    def _mark_dangling_references_to(self, target_id: str, target_rev: str | None = None) -> None:
        """Mark links and evidence referencing a forgotten target as dangling: True (SPEC.md:233)."""
        rows = self._conn.execute(
            "SELECT origin, identifier, rev, memory_json FROM revisions WHERE is_forgotten = 0 AND memory_json IS NOT NULL"
        ).fetchall()
        for row_origin, row_id, row_rev, mem_json in rows:
            mem = json.loads(mem_json)
            changed = False
            links = mem.get("links")
            if isinstance(links, list):
                for link in links:
                    if not isinstance(link, dict):
                        continue
                    # Never mark self-targeting supersedes links as dangling
                    if link.get("rel") == "supersedes" and link.get("target") == row_id:
                        continue
                    if (
                        link.get("target") == target_id
                        and (target_rev is None or link.get("rev") == target_rev)
                        and link.get("dangling") is not True
                    ):
                        link["dangling"] = True
                        changed = True
            evidence = mem.get("evidence")
            if isinstance(evidence, list):
                for ev in evidence:
                    if (
                        isinstance(ev, dict)
                        and ev.get("ref") == target_id
                        and (target_rev is None or ev.get("rev") == target_rev)
                        and ev.get("dangling") is not True
                    ):
                        ev["dangling"] = True
                        changed = True
            if changed:
                self._conn.execute(
                    "UPDATE revisions SET memory_json = ? WHERE origin = ? AND identifier = ? AND rev = ?",
                    (json.dumps(mem, ensure_ascii=False), row_origin, row_id, row_rev),
                )

    def _live_identifiers_set(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT identifier FROM revisions WHERE is_forgotten = 0 AND memory_json IS NOT NULL"
        ).fetchall()
        return {str(r[0]) for r in rows}

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        caps: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "profiles": ["minimal", "audit", "runtime", "passive"],
            "runtime": {
                "calls": {
                    "remember": True,
                    "recall": True,
                    "lookup": True,
                    "forget": True,
                    "observe": True,
                    "decorate": True,
                },
                "bindings": ["python"],
                "system_fields": self.system_fields,
                "recall": {
                    "shape": False,
                    "extra_parameters": [],
                    "risk_assessed": True,
                },
                "async_remember": True,
            },
        }
        if self.shared_memory:
            caps["profiles"].append("shared_memory")
            caps["shared_memory"] = {
                "profile": "endpoint-per-space",
                "default_space": "narrowest",
            }
        return caps

    # ------------------------------------------------------------------
    # Runtime Surface: remember, recall, lookup, forget
    # ------------------------------------------------------------------

    def remember(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str = "user:default",
        session_user: str | None = None,
    ) -> dict[str, Any]:
        return self._remember_internal(
            request,
            principal=principal,
            session_user=session_user,
            session_consent=None,
        )

    def _remember_internal(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str,
        session_user: str | None,
        session_consent: str | None,
    ) -> dict[str, Any]:
        if isinstance(request, str):
            req: dict[str, Any] = {"body": request, "media_type": "text/plain"}
        elif isinstance(request, dict):
            req = copy.deepcopy(request)
        else:
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        idem_key = req.get("idempotency_key")
        if idem_key is not None:
            cached = self._conn.execute(
                "SELECT response_json FROM idempotency WHERE principal = ? AND operation = 'remember' AND idempotency_key = ?",
                (principal, str(idem_key)),
            ).fetchone()
            if cached is not None:
                return json.loads(cached[0])

        identifier = req.get("identifier")
        is_revise = identifier is not None
        protected = SYSTEM_OWNED_ON_REVISE if is_revise else SYSTEM_OWNED_ON_CREATE

        ignored: list[str] = []
        violating = [f for f in sorted(protected) if f in req]
        if violating:
            if self.system_fields == "reject":
                return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
            for f in violating:
                req.pop(f, None)
                ignored.append(f)

        # RUNTIME.md:293 — self-targeting links with rel == "supersedes" are system-owned
        raw_links = req.get("links")
        if isinstance(raw_links, list):
            cleaned_links: list[Any] = []
            had_self_supersedes = False
            for link in raw_links:
                if (
                    isinstance(link, dict)
                    and link.get("rel") == "supersedes"
                    and (
                        (is_revise and link.get("target") == identifier)
                        or (not is_revise and link.get("target") in (None, "", "self"))
                    )
                ):
                    had_self_supersedes = True
                else:
                    cleaned_links.append(link)
            if had_self_supersedes:
                if self.system_fields == "reject":
                    return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
                req["links"] = cleaned_links
                ignored.append("links.supersedes")
        elif raw_links is not None:
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        # RUNTIME.md:171 — validate provenance_hint
        accepted_hints: list[dict[str, str]] = []
        if "provenance_hint" in req and req["provenance_hint"] is not None:
            hints = req["provenance_hint"]
            if not isinstance(hints, list):
                return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
            if session_user is not None:
                allowed_human: str | None = session_user
            elif _principal_kind(principal) == "human":
                allowed_human = principal
            else:
                allowed_human = None

            bad_hint = False
            for entry in hints:
                if (
                    isinstance(entry, dict)
                    and allowed_human is not None
                    and entry.get("id") == allowed_human
                    and entry.get("contribution") in VALID_HINT_CONTRIBUTIONS
                    and "accountable" not in entry
                    and entry.get("kind") in (None, "human")
                ):
                    accepted_hints.append(
                        {"id": entry["id"], "contribution": entry["contribution"]}
                    )
                else:
                    bad_hint = True
            if bad_hint:
                if self.system_fields == "reject":
                    return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
                ignored.append("provenance_hint")

        # Validate body & basic field types
        body = req.get("body")
        if not isinstance(body, str):
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        media_type = req.get("media_type", "text/plain")
        if not is_valid_mime_type(media_type):
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        for ts_key in ("valid_from", "valid_until"):
            if ts_key in req and req[ts_key] is not None:
                try:
                    parse_iso8601(req[ts_key])
                except ValidationError:
                    return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        # SPEC.md:317 — credential guard
        if self.check_credentials and (
            contains_credential(body) or contains_credential(str(req.get("title") or ""))
        ):
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        supersedes = req.get("supersedes")
        if not is_revise and supersedes is not None:
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
        if is_revise:
            if not isinstance(identifier, str) or not identifier:
                return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
            if (
                not isinstance(supersedes, list)
                or not supersedes
                or not all(isinstance(s, str) and s for s in supersedes)
            ):
                return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        # Permissions & Space
        target_space = self._resolve_write_space(principal, req.get("space"))
        if target_space is None:
            return {"receipt": {"outcome": "rejected", "reason": "forbidden"}}

        now = utc_now_iso()
        queue_async = bool(req.get("queue_async", False))

        if is_revise:
            assert isinstance(identifier, str)
            assert isinstance(supersedes, list)
            req_origin = req.get("origin")
            if req_origin is not None:
                mem_origin = str(req_origin)
            else:
                found_origins = self._find_origins_for_identifier(identifier)
                mem_origin = found_origins[0] if found_origins else self.origin

            if self._is_forgotten(mem_origin, identifier):
                return {"receipt": {"outcome": "rejected", "reason": "forgotten"}}

            existing_nodes = self._load_rev_nodes(mem_origin, identifier)
            if not existing_nodes:
                return {"receipt": {"outcome": "rejected", "reason": "unknown_identifier"}}

            # Verify caller can read the existing memory
            readable_any = False
            for node in existing_nodes.values():
                if node.memory is None:
                    # Emptied revision node; allow if principal has read perm
                    if self._has_perm(principal, "read"):
                        readable_any = True
                elif self._can_read_memory(principal, node.memory):
                    readable_any = True
            if not readable_any:
                return {"receipt": {"outcome": "rejected", "reason": "forbidden"}}

            # Every superseded parent rev must name a revision of this memory
            for parent_rev in supersedes:
                if parent_rev not in existing_nodes:
                    return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

            # Determine original created_at & next informational version
            earliest_created: str | None = None
            max_ver = 0
            for node in sorted(existing_nodes.values(), key=lambda n: n.created_seq):
                if node.memory is not None:
                    if earliest_created is None and node.memory.get("created_at"):
                        earliest_created = str(node.memory["created_at"])
                    v = node.memory.get("version")
                    if isinstance(v, int) and v > max_ver:
                        max_ver = v
            created_at = earliest_created or now
            updated_at: str | None = now
            version = max_ver + 1 if max_ver > 0 else len(existing_nodes) + 1
            rev = self._mint_rev(mem_origin, identifier, body)
            ancestors = self._compute_ancestors_list(existing_nodes, supersedes, rev)
            supersedes_links = [
                {"target": identifier, "rev": p, "rel": "supersedes"} for p in supersedes
            ]
        else:
            mem_origin = self.origin
            identifier = self._id_factory()
            created_at = now
            updated_at = None
            version = 1
            rev = self._mint_rev(mem_origin, identifier, body)
            ancestors = []
            supersedes_links = []
            existing_nodes = {}

        # Build provenance (RUNTIME.md:171 + SPEC.md I-3b)
        prov: list[dict[str, Any]] = []
        for hint in accepted_hints:
            prov.append(
                {
                    "id": hint["id"],
                    "kind": "human",
                    "contribution": hint["contribution"],
                    "at": now,
                }
            )
        prov.append(
            {
                "id": principal,
                "kind": _principal_kind(principal),
                "contribution": "authored",
                "at": now,
            }
        )
        human_entries = [p for p in prov if p["kind"] == "human"]
        if len(human_entries) > 1:
            human_entries[0]["accountable"] = True

        # Assemble memory object preserving user fields, evidence/links, and unknown extensions
        memory: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "identifier": identifier,
            "origin": mem_origin,
            "rev": rev,
            "media_type": media_type,
            "created_at": created_at,
            "version": version,
            "provenance": prov,
            "scope": [target_space],
            "access": {
                "owner": session_user or principal,
                "promotion": {
                    "status": "private",
                    "from": target_space,
                    "by": principal,
                    "at": now,
                },
            },
            "risk": "none",
            "body": body,
        }
        if updated_at is not None:
            memory["updated_at"] = updated_at
        if ancestors:
            memory["ancestors"] = ancestors
        if session_consent in VALID_CONSENT_VALUES:
            memory["consent"] = session_consent

        # Copy all writable & unknown extension fields verbatim (never request control keys)
        for key, value in req.items():
            if (
                key in _REQUEST_CONTROL_KEYS
                or key in protected
                or key in {"identifier", "body", "media_type"}
            ):
                continue
            if key == "links":
                continue
            memory[key] = copy.deepcopy(value)

        user_links = list(req.get("links") or []) if isinstance(req.get("links"), list) else []
        all_links = supersedes_links + copy.deepcopy(user_links)
        if all_links:
            memory["links"] = all_links

        memory["checksum"] = compute_checksum(memory, shared_memory=self.shared_memory)

        seq = self._next_seq()
        self._conn.execute(
            """
            INSERT INTO revisions (
                origin, identifier, rev, is_forgotten, is_queued,
                supersedes_json, ancestors_json, checksum,
                memory_json, local_imported_json, created_seq
            ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                mem_origin,
                identifier,
                rev,
                1 if queue_async else 0,
                json.dumps(supersedes if is_revise else [], ensure_ascii=False),
                json.dumps(ancestors, ensure_ascii=False),
                memory["checksum"],
                json.dumps(memory, ensure_ascii=False),
                seq,
            ),
        )
        self._conn.commit()

        live_heads, conflict_id, _ = self._sync_heads_and_fts(mem_origin, identifier)

        if queue_async:
            receipt: dict[str, Any] = {"outcome": "queued"}
        elif len(live_heads) > 1:
            receipt = {
                "outcome": "branched",
                "heads": [h.rev for h in live_heads],
                "conflict": conflict_id,
            }
        elif is_revise:
            receipt = {"outcome": "updated"}
        else:
            receipt = {"outcome": "created"}

        if ignored:
            receipt["ignored"] = ignored

        response: dict[str, Any] = {
            "identifier": identifier,
            "rev": rev,
            "receipt": receipt,
        }

        if idem_key is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO idempotency (principal, operation, idempotency_key, response_json, created_at)
                VALUES (?, 'remember', ?, ?, ?)
                """,
                (principal, str(idem_key), json.dumps(response, ensure_ascii=False), now),
            )
            self._conn.commit()

        self._after_mutation()
        return response

    def flush_queued(self) -> int:
        """Settle all queued asynchronous writes, indexing them into docs_fts."""
        rows = self._conn.execute(
            "SELECT DISTINCT origin, identifier FROM revisions WHERE is_queued = 1"
        ).fetchall()
        if not rows:
            return 0
        self._conn.execute("UPDATE revisions SET is_queued = 0 WHERE is_queued = 1")
        self._conn.commit()
        for row_origin, row_id in rows:
            self._sync_heads_and_fts(str(row_origin), str(row_id))
        self._after_mutation()
        return len(rows)

    def recall(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        if not self._has_perm(principal, "read"):
            return {"results": []}

        query = str(request.get("query", ""))
        limit = int(request.get("limit", 10))
        tags_filter = request.get("tags")
        path_prefix = request.get("path_prefix")
        created_after = (
            parse_iso8601(request["created_after"]) if request.get("created_after") else None
        )
        created_before = (
            parse_iso8601(request["created_before"]) if request.get("created_before") else None
        )
        valid_at = (
            parse_iso8601(request["valid_at"])
            if request.get("valid_at")
            else datetime.now(timezone.utc)
        )
        spaces_filter = set(request["spaces"]) if request.get("spaces") else None

        candidates = self._index.search(query, limit=max(limit * 20, 5000))
        results: list[dict[str, Any]] = []

        for identifier, rev, score in candidates:
            row = self._conn.execute(
                """
                SELECT origin, memory_json
                FROM revisions
                WHERE identifier = ? AND rev = ? AND is_forgotten = 0 AND is_queued = 0
                """,
                (identifier, rev),
            ).fetchone()
            if row is None or row[1] is None:
                continue
            mem_origin = str(row[0])
            memory = json.loads(row[1])

            if not self._can_read_memory(principal, memory):
                continue

            mem_spaces = set(memory.get("scope") or [])
            if spaces_filter is not None and not (mem_spaces & spaces_filter):
                continue

            if memory.get("risk") == "flagged":
                continue

            if tags_filter:
                mem_tags = set(memory.get("tags") or [])
                if not all(t in mem_tags for t in tags_filter):
                    continue

            if path_prefix:
                mem_path = memory.get("path") or ""
                if not str(mem_path).startswith(path_prefix):
                    continue

            if created_after is not None or created_before is not None:
                created_dt = parse_iso8601(memory["created_at"])
                if created_after is not None and created_dt < created_after:
                    continue
                if created_before is not None and created_dt > created_before:
                    continue

            # Half-open validity interval [valid_from, valid_until) vs valid_at
            if memory.get("valid_from") is not None and valid_at < parse_iso8601(
                memory["valid_from"]
            ):
                continue
            if memory.get("valid_until") is not None and valid_at >= parse_iso8601(
                memory["valid_until"]
            ):
                continue

            entry: dict[str, Any] = {
                "memory": project_for_runtime(memory),
                "score": score,
            }
            conflict_id = self._get_conflict_id(mem_origin, identifier)
            if conflict_id is not None:
                entry["conflict"] = conflict_id
            if self.shared_memory and memory.get("scope"):
                entry["space"] = memory["scope"][0]

            results.append(entry)
            if len(results) >= limit:
                break

        return {"results": results}

    def lookup(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        identifier = request.get("identifier")
        rev = request.get("rev")
        req_origin = request.get("origin")

        if not isinstance(identifier, str) or not identifier:
            return {"error": "not_found"}
        if not self._has_perm(principal, "read"):
            return {"error": "not_found"}

        origins = (
            [str(req_origin)]
            if req_origin is not None
            else self._find_origins_for_identifier(identifier)
        )
        if not origins:
            return {"error": "not_found"}

        for mem_origin in origins:
            if self._is_forgotten(mem_origin, identifier):
                continue
            nodes = self._load_rev_nodes(mem_origin, identifier)
            if not nodes:
                continue

            if rev is not None:
                node = nodes.get(str(rev))
                if node is None or node.is_forgotten or node.memory is None:
                    continue
                if not self._can_read_memory(principal, node.memory):
                    continue
                if node.is_queued or self._is_unfetched_stub(node.memory):
                    return {"error": "unavailable"}
                item: dict[str, Any] = {"memory": project_for_runtime(node.memory)}
                conflict_id = self._get_conflict_id(mem_origin, identifier)
                live_head_revs = {h.rev for h in self._graph_heads(nodes) if not h.is_forgotten}
                if conflict_id is not None and node.rev in live_head_revs:
                    item["conflict"] = conflict_id
                return {"results": [item]}

            # rev is None -> return current live heads (NO valid_from/valid_until filtering!)
            graph_heads = self._graph_heads(nodes)
            live_heads = [h for h in graph_heads if not h.is_forgotten and h.memory is not None]
            if not live_heads:
                continue

            readable_heads = [h for h in live_heads if self._can_read_memory(principal, h.memory)]
            if not readable_heads:
                continue

            for h in readable_heads:
                assert h.memory is not None
                if h.is_queued or self._is_unfetched_stub(h.memory):
                    return {"error": "unavailable"}

            conflict_id = (
                self._get_conflict_id(mem_origin, identifier) if len(readable_heads) > 1 else None
            )
            out: list[dict[str, Any]] = []
            for h in sorted(readable_heads, key=lambda n: n.rev):
                assert h.memory is not None
                entry: dict[str, Any] = {"memory": project_for_runtime(h.memory)}
                if conflict_id is not None:
                    entry["conflict"] = conflict_id
                out.append(entry)
            return {"results": out}

        return {"error": "not_found"}

    def forget(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        idem_key = request.get("idempotency_key")
        if idem_key is not None:
            cached = self._conn.execute(
                "SELECT response_json FROM idempotency WHERE principal = ? AND operation = 'forget' AND idempotency_key = ?",
                (principal, str(idem_key)),
            ).fetchone()
            if cached is not None:
                return json.loads(cached[0])

        reason = request.get("reason")
        if reason not in VALID_FORGET_REASONS:
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        identifier = request.get("identifier")
        rev = request.get("rev")
        req_origin = request.get("origin")
        if not isinstance(identifier, str) or not identifier:
            return {"receipt": {"outcome": "rejected", "reason": "invalid"}}

        # Indistinguishable not_found when caller cannot read
        if not self._has_perm(principal, "read"):
            return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        origins = (
            [str(req_origin)]
            if req_origin is not None
            else self._find_origins_for_identifier(identifier)
        )
        if not origins:
            return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        mem_origin = origins[0]

        # Idempotent forget if already forgotten
        if self._is_forgotten(mem_origin, identifier, rev):
            if not self._has_perm(principal, "forget"):
                return {"receipt": {"outcome": "rejected", "reason": "not_found"}}
            return {"receipt": {"outcome": "forgotten"}}

        nodes = self._load_rev_nodes(mem_origin, identifier)
        if not nodes:
            return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        # Verify caller can read this memory before checking forget permission (RUNTIME.md:430-431)
        if rev is not None:
            target_node = nodes.get(str(rev))
            if target_node is None:
                # Check if memory is readable first so unauthorized caller still sees not_found
                any_readable = any(
                    n.memory is not None and self._can_read_memory(principal, n.memory)
                    for n in nodes.values()
                )
                if not any_readable:
                    return {"receipt": {"outcome": "rejected", "reason": "not_found"}}
                return {"receipt": {"outcome": "rejected", "reason": "invalid"}}
            if target_node.memory is not None and not self._can_read_memory(
                principal, target_node.memory
            ):
                return {"receipt": {"outcome": "rejected", "reason": "not_found"}}
        else:
            any_readable = any(
                n.memory is not None and self._can_read_memory(principal, n.memory)
                for n in nodes.values()
            )
            if not any_readable:
                return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        # Memory is readable; now require explicit `forget` permission
        if not self._has_perm(principal, "forget"):
            return {"receipt": {"outcome": "rejected", "reason": "forbidden"}}

        now = utc_now_iso()
        affected_spaces: set[str] = set()
        tombstone: dict[str, Any] = {
            "identifier": identifier,
            "origin": mem_origin,
            "forgotten_at": now,
            "reason": reason,
            "provenance": [
                {
                    "id": principal,
                    "kind": _principal_kind(principal),
                    "contribution": "forgot",
                    "at": now,
                }
            ],
        }

        if rev is not None:
            target_node = nodes[str(rev)]
            tombstone["rev"] = str(rev)
            if target_node.checksum:
                tombstone["checksum"] = target_node.checksum
            if target_node.memory and target_node.memory.get("scope"):
                affected_spaces.update(target_node.memory["scope"])
            # Erase all content fields leaving empty graph node (SPEC.md:231, RUNTIME.md:190)
            self._conn.execute(
                """
                UPDATE revisions
                SET is_forgotten = 1, is_queued = 0, memory_json = NULL
                WHERE origin = ? AND identifier = ? AND rev = ?
                """,
                (mem_origin, identifier, str(rev)),
            )
            self._index.delete(identifier, str(rev))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO tombstones (origin, identifier, rev, tombstone_json)
                VALUES (?, ?, ?, ?)
                """,
                (mem_origin, identifier, str(rev), json.dumps(tombstone, ensure_ascii=False)),
            )
            self._mark_dangling_references_to(identifier, str(rev))
        else:
            for node in nodes.values():
                if node.memory and node.memory.get("scope"):
                    affected_spaces.update(node.memory["scope"])
            # Erase content of EVERY revision under identifier
            self._conn.execute(
                """
                UPDATE revisions
                SET is_forgotten = 1, is_queued = 0, memory_json = NULL
                WHERE origin = ? AND identifier = ?
                """,
                (mem_origin, identifier),
            )
            self._index.delete(identifier)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO tombstones (origin, identifier, rev, tombstone_json)
                VALUES (?, ?, '', ?)
                """,
                (mem_origin, identifier, json.dumps(tombstone, ensure_ascii=False)),
            )
            self._mark_dangling_references_to(identifier, None)

        self._conn.commit()
        self._sync_heads_and_fts(mem_origin, identifier)

        receipt: dict[str, Any] = {"outcome": "forgotten"}
        if affected_spaces:
            receipt["spaces"] = sorted(affected_spaces)
        response = {"receipt": receipt}

        if idem_key is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO idempotency (principal, operation, idempotency_key, response_json, created_at)
                VALUES (?, 'forget', ?, ?, ?)
                """,
                (principal, str(idem_key), json.dumps(response, ensure_ascii=False), now),
            )
            self._conn.commit()

        self._after_mutation()
        return response

    # ------------------------------------------------------------------
    # Passive Surface: observe & decorate (RUNTIME.md §4.6)
    # ------------------------------------------------------------------

    def observe(self, turn: dict[str, Any], session: dict[str, Any]) -> None:
        """Non-blocking side-effect observer saving preferences, facts, and corrections."""
        try:
            content = str(turn.get("content", "")).strip()
            if not content or len(content) < 12 or _GREETING_RE.match(content):
                return
            if not _OBSERVE_WORTHY_RE.search(content):
                return

            # Avoid saving duplicate body content already live in the store
            existing = self._conn.execute(
                "SELECT memory_json FROM revisions WHERE is_forgotten = 0 AND memory_json IS NOT NULL"
            ).fetchall()
            for (mem_json,) in existing:
                mem = json.loads(mem_json)
                if mem.get("body") == content:
                    return

            user_id = session.get("user_id")
            agent_id = session.get("agent_id") or user_id or "agent:observer"
            req: dict[str, Any] = {
                "body": content,
                "media_type": "text/plain",
                "tags": ["observed"],
            }
            if session.get("session_id"):
                req["session_id"] = session["session_id"]
            if user_id:
                req["provenance_hint"] = [{"id": str(user_id), "contribution": "instructed"}]

            consent = session.get("consent")
            self._remember_internal(
                req,
                principal=str(agent_id),
                session_user=str(user_id) if user_id else None,
                session_consent=consent if consent in VALID_CONSENT_VALUES else None,
            )
        except Exception:  # noqa: BLE001 — observe MUST never block or raise to the agent turn
            return

    def decorate(
        self,
        turn: dict[str, Any],
        session: dict[str, Any],
        *,
        deadline_ms: float = 50.0,
    ) -> dict[str, Any]:
        """Deadline-bounded passive decorator that always fails open and stays a subset of recall."""
        safe_turn = copy.deepcopy(turn)
        start = time.perf_counter()
        try:
            if self.decorate_error:
                raise RuntimeError("Injected decorate backend error")

            if self.decorate_delay_ms > 0.0:
                sleep_ms = min(self.decorate_delay_ms, deadline_ms + 2.0)
                time.sleep(sleep_ms / 1000.0)
                if (time.perf_counter() - start) * 1000.0 > deadline_ms:
                    return {"turn": safe_turn, "memories": []}

            content = str(turn.get("content", "")).strip()
            if not content or _GREETING_RE.match(content):
                return {"turn": safe_turn, "memories": []}

            principal = session.get("principal")
            if not principal:
                uid = session.get("user_id")
                aid = session.get("agent_id")
                if self._principal_permissions is not None or self._readable_spaces is not None:
                    known = set(self._principal_permissions or {}) | set(
                        self._readable_spaces or {}
                    )
                    if aid and aid in known and uid not in known:
                        principal = str(aid)
                    else:
                        principal = str(uid or aid or "user:default")
                else:
                    principal = str(uid or aid or "user:default")

            recall_req: dict[str, Any] = {"query": content, "limit": 5}
            if session.get("session_id"):
                recall_req["session_id"] = session["session_id"]

            recalled = self.recall(recall_req, principal=str(principal))
            if (time.perf_counter() - start) * 1000.0 > deadline_ms:
                return {"turn": safe_turn, "memories": []}

            decorated = [
                {
                    "memory": item["memory"],
                    "reason": "relevant to current turn",
                    "score": item.get("score"),
                }
                for item in recalled.get("results", [])
            ]
            return {"turn": safe_turn, "memories": decorated}
        except Exception:  # noqa: BLE001 — decorate MUST fail open on any backend error
            return {"turn": safe_turn, "memories": []}

    # ------------------------------------------------------------------
    # Exchange Surface: export/import inline & bundle
    # ------------------------------------------------------------------

    def _collect_export_records(
        self, selection: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, bytes]]:
        tomb_rows = self._conn.execute(
            "SELECT tombstone_json FROM tombstones ORDER BY origin ASC, identifier ASC, rev ASC"
        ).fetchall()
        tombstones = [json.loads(r[0]) for r in tomb_rows]

        memories: list[dict[str, Any]] = []
        if selection == "history":
            rev_rows = self._conn.execute(
                """
                SELECT memory_json
                FROM revisions
                WHERE is_forgotten = 0 AND is_queued = 0 AND memory_json IS NOT NULL
                ORDER BY identifier ASC, created_seq ASC, rev ASC
                """
            ).fetchall()
            memories = [json.loads(r[0]) for r in rev_rows]
        else:
            # snapshot or selection: export live heads only (omits r1 when sole head r2 is forgotten)
            id_rows = self._conn.execute(
                "SELECT DISTINCT origin, identifier FROM revisions ORDER BY identifier ASC, origin ASC"
            ).fetchall()
            for row_origin, row_id in id_rows:
                if self._is_forgotten(str(row_origin), str(row_id)):
                    continue
                nodes = self._load_rev_nodes(str(row_origin), str(row_id))
                graph_heads = self._graph_heads(nodes)
                for head in graph_heads:
                    if not head.is_forgotten and not head.is_queued and head.memory is not None:
                        memories.append(copy.deepcopy(head.memory))

        refs: dict[str, bytes] = {}
        ref_rows = self._conn.execute("SELECT ref_path, data FROM references_blobs").fetchall()
        all_refs = {str(r[0]): bytes(r[1]) for r in ref_rows}
        for mem in memories:
            uri = mem.get("body_uri")
            if isinstance(uri, str) and uri:
                key = uri.removeprefix("references/")
                if key in all_refs:
                    refs[key] = all_refs[key]
                elif uri in all_refs:
                    refs[key] = all_refs[uri]

        return tombstones, memories, refs

    def _export_profiles(self) -> list[str]:
        profs = ["minimal", "audit"]
        if self.shared_memory:
            profs.append("shared_memory")
        return profs

    def export_inline(
        self,
        *,
        selection: str = "snapshot",
        intent: str = "copy",
        format_style: str = "spec_flat",
    ) -> dict[str, Any]:
        tombstones, memories, _ = self._collect_export_records(selection)
        return build_inline_export(
            origin=self.origin,
            origin_name=self.origin_name,
            tombstones=tombstones,
            memories=memories,
            selection=selection,
            intent=intent,
            profiles=self._export_profiles(),
            format_style=format_style,
        )

    def export_bundle(
        self,
        dest: Path,
        *,
        archive: str | None = None,
        selection: str = "snapshot",
        intent: str = "copy",
    ) -> Path:
        tombstones, memories, refs = self._collect_export_records(selection)
        return write_bundle(
            dest,
            origin=self.origin,
            origin_name=self.origin_name,
            tombstones=tombstones,
            memories=memories,
            references=refs,
            selection=selection,
            intent=intent,
            profiles=self._export_profiles(),
            archive=archive,
        )

    def import_inline(self, payload: dict[str, Any]) -> ImportReport:
        parsed = parse_inline_export(payload)
        return self._apply_parsed_export(parsed)

    def import_bundle(self, src: Path) -> ImportReport:
        parsed = read_bundle(src)
        return self._apply_parsed_export(parsed)

    def _apply_parsed_export(self, parsed: ParsedExport) -> ImportReport:
        report = ImportReport()
        manifest_origin = str(parsed.manifest["origin"])
        selection = str(parsed.manifest.get("selection", "snapshot"))

        # Store bundle reference blobs
        for ref_name, data in parsed.references.items():
            self._conn.execute(
                "INSERT OR REPLACE INTO references_blobs (ref_path, data) VALUES (?, ?)",
                (ref_name, data),
            )

        # Step 1: ALWAYS process tombstones BEFORE memories (SPEC.md §3.3.4 & §4.1)
        for tomb in parsed.tombstones:
            tomb_errors = validate_tombstone(tomb)
            if tomb_errors:
                report.errors.extend(tomb_errors)
                continue

            t_origin = str(tomb.get("origin") or manifest_origin)
            t_id = str(tomb["identifier"])
            t_rev = str(tomb.get("rev") or "")

            stored_tomb = copy.deepcopy(tomb)
            stored_tomb.setdefault("origin", t_origin)

            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO tombstones (origin, identifier, rev, tombstone_json)
                VALUES (?, ?, ?, ?)
                """,
                (t_origin, t_id, t_rev, json.dumps(stored_tomb, ensure_ascii=False)),
            )
            if cur.rowcount > 0:
                report.tombstones_applied += 1

            # Erase any existing covered content immediately
            if t_rev == "":
                self._conn.execute(
                    """
                    UPDATE revisions
                    SET is_forgotten = 1, is_queued = 0, memory_json = NULL
                    WHERE origin = ? AND identifier = ?
                    """,
                    (t_origin, t_id),
                )
                self._index.delete(t_id)
                self._mark_dangling_references_to(t_id, None)
            else:
                self._conn.execute(
                    """
                    UPDATE revisions
                    SET is_forgotten = 1, is_queued = 0, memory_json = NULL
                    WHERE origin = ? AND identifier = ? AND rev = ?
                    """,
                    (t_origin, t_id, t_rev),
                )
                self._index.delete(t_id, t_rev)
                self._mark_dangling_references_to(t_id, t_rev)

            self._sync_heads_and_fts(t_origin, t_id)

        # Build lookup set of live identifiers across existing store + incoming non-forgotten batch
        known_live_ids = self._live_identifiers_set()
        for raw_mem in parsed.memories:
            if isinstance(raw_mem, dict) and isinstance(raw_mem.get("identifier"), str):
                m_o = str(raw_mem.get("origin") or manifest_origin)
                m_i = raw_mem["identifier"]
                m_r = raw_mem.get("rev")
                if not self._is_forgotten(m_o, m_i, str(m_r) if m_r else None):
                    known_live_ids.add(m_i)

        # Step 2: Apply memories by the exact receiving rule (forgotten -> already_held -> stale -> apply)
        touched_ids: set[tuple[str, str]] = set()
        now = utc_now_iso()

        for raw_mem in parsed.memories:
            mem = copy.deepcopy(raw_mem)
            if not isinstance(mem, dict):
                report.errors.append("Memory record must be a JSON object")
                continue

            m_origin = str(mem.get("origin") or manifest_origin)
            # RUNTIME.md:161 — assign receiver-minted rev if exporter omitted it
            if "rev" not in mem or mem["rev"] is None:
                m_id_tmp = str(mem.get("identifier", ""))
                mem["rev"] = self._mint_rev(m_origin, m_id_tmp, str(mem.get("body", "")))

            mem_errors = validate_memory_object(mem, profile="minimal")
            if mem_errors:
                report.errors.extend(mem_errors)
                continue

            m_id = str(mem["identifier"])
            m_rev = str(mem["rev"])

            # 1. Forgotten check
            if self._is_forgotten(m_origin, m_id, m_rev):
                report.skipped_forgotten += 1
                continue

            existing_nodes = self._load_rev_nodes(m_origin, m_id)

            # 2. Already held check (+ SPEC.md:362 immutable checksum conflict rejection)
            if m_rev in existing_nodes:
                existing_node = existing_nodes[m_rev]
                incoming_cs = mem.get("checksum")
                if incoming_cs is None and existing_node.checksum is not None:
                    incoming_cs = compute_checksum(mem, shared_memory=self.shared_memory)
                if (
                    existing_node.checksum is not None
                    and incoming_cs is not None
                    and existing_node.checksum != incoming_cs
                ):
                    report.rejected_checksum_mismatch += 1
                    report.errors.append(
                        f"Checksum conflict on immutable revision ({m_origin}, {m_id}, {m_rev}): "
                        f"held {existing_node.checksum}, incoming {incoming_cs}"
                    )
                else:
                    report.skipped_duplicate += 1
                continue

            # Verify checksum integrity on incoming revision if checksum is present
            if isinstance(mem.get("checksum"), str):
                ok_primary = verify_checksum(mem, shared_memory=self.shared_memory)
                ok_alt = verify_checksum(mem, shared_memory=not self.shared_memory)
                if not ok_primary and not ok_alt:
                    report.rejected_checksum_mismatch += 1
                    report.errors.append(
                        f"Checksum verification failed for ({m_origin}, {m_id}, {m_rev})"
                    )
                    continue

            # Shared-memory narrow-only import: preserve minting origin scope/access in access.imported
            if self.shared_memory and m_origin != self.origin:
                access = mem.get("access")
                if isinstance(access, dict) and isinstance(access.get("imported"), dict):
                    orig_imported = copy.deepcopy(access["imported"])
                else:
                    orig_imported = {}
                    if "scope" in mem and mem["scope"] is not None:
                        orig_imported["scope"] = copy.deepcopy(mem["scope"])
                    if isinstance(access, dict):
                        for k in ("owner", "promotion", "acl"):
                            if k in access:
                                orig_imported[k] = copy.deepcopy(access[k])
                mem["scope"] = [f"imported:{self.origin}"]
                mem["access"] = {
                    "owner": self.origin,
                    "promotion": {
                        "status": "private",
                        "from": m_origin,
                        "by": self.origin,
                        "at": now,
                    },
                    "imported": orig_imported,
                }

            # Keep dangling links marked dangling: True (SPEC.md:313)
            links = mem.get("links")
            if isinstance(links, list):
                for link in links:
                    if not isinstance(link, dict):
                        continue
                    if link.get("rel") == "supersedes" and link.get("target") == m_id:
                        continue
                    if link.get("dangling") is True:
                        report.dangling_links_kept += 1
                    else:
                        target = link.get("target")
                        if not isinstance(target, str) or target not in known_live_ids:
                            link["dangling"] = True
                            report.dangling_links_kept += 1

            supersedes = _extract_supersedes_from_memory(mem)
            ancestors = list(mem.get("ancestors") or [])

            # 3. Stale check: is m_rev superseded by any current graph head?
            current_heads = self._graph_heads(existing_nodes)
            is_stale = any(
                m_rev in self._reachable_ancestors(existing_nodes, head.rev)
                for head in current_heads
            )
            if is_stale:
                report.skipped_stale += 1
                if selection == "history":
                    # Retain historical non-head revision for pinned lookup/history without indexing in FTS
                    seq = self._next_seq()
                    local_imp = {
                        "id": self.origin,
                        "kind": "system",
                        "contribution": "imported",
                        "at": now,
                    }
                    self._conn.execute(
                        """
                        INSERT INTO revisions (
                            origin, identifier, rev, is_forgotten, is_queued,
                            supersedes_json, ancestors_json, checksum,
                            memory_json, local_imported_json, created_seq
                        ) VALUES (?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            m_origin,
                            m_id,
                            m_rev,
                            json.dumps(supersedes, ensure_ascii=False),
                            json.dumps(ancestors, ensure_ascii=False),
                            mem.get("checksum"),
                            json.dumps(mem, ensure_ascii=False),
                            json.dumps(local_imp, ensure_ascii=False),
                            seq,
                        ),
                    )
                continue

            # 4. Apply! Record local imported provenance without modifying mem["provenance"] or minting a rev
            seq = self._next_seq()
            local_imp = {
                "id": self.origin,
                "kind": "system",
                "contribution": "imported",
                "at": now,
            }
            self._conn.execute(
                """
                INSERT INTO revisions (
                    origin, identifier, rev, is_forgotten, is_queued,
                    supersedes_json, ancestors_json, checksum,
                    memory_json, local_imported_json, created_seq
                ) VALUES (?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m_origin,
                    m_id,
                    m_rev,
                    json.dumps(supersedes, ensure_ascii=False),
                    json.dumps(ancestors, ensure_ascii=False),
                    mem.get("checksum"),
                    json.dumps(mem, ensure_ascii=False),
                    json.dumps(local_imp, ensure_ascii=False),
                    seq,
                ),
            )
            self._conn.commit()
            _, _, conflict_created = self._sync_heads_and_fts(m_origin, m_id)
            report.imported += 1
            if conflict_created:
                report.conflicts_created += 1
            touched_ids.add((m_origin, m_id))

        self._conn.commit()
        if touched_ids or report.tombstones_applied > 0 or parsed.references:
            self._after_mutation()
        return report

    def close(self) -> None:
        self._conn.close()
