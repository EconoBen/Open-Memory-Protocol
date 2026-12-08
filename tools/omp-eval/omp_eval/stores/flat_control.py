"""Unstructured flat baseline stores (Arm B1: append-only, Arm B2: naive LWW) without OMP."""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from omp_eval.adapter import ImportReport, RetrievalIndex
from omp_eval.interchange import (
    build_inline_export,
    parse_inline_export,
    read_bundle,
    write_bundle,
)
from omp_eval.schema import PROTOCOL_VERSION, utc_now_iso

_SelfFlat = TypeVar("_SelfFlat", bound="FlatControlStore")


class FlatControlStore:
    """Control baseline without OMP semantics, sharing the exact same body-only FTS5 RetrievalIndex.

    - mode="append": appends every remember() as a new flat text record + created_at
      (ignores supersedes, valid_from/valid_until, tombstones).
    - mode="lww": overwrites in place by slot_key (or identifier), destroying history
      and concurrent branches.
    """

    def __init__(
        self,
        mode: str = "append",
        id_factory: Callable[[], str] | None = None,
        origin: str | None = None,
    ) -> None:
        if mode not in {"append", "lww"}:
            raise ValueError(f"FlatControlStore mode must be 'append' or 'lww', got {mode!r}")
        self.mode = mode
        self._id_factory: Callable[[], str] = id_factory or (lambda: str(uuid.uuid4()))
        # Never consume id_factory for origin so ablation arms mint identical memory UUIDs.
        self.origin: str = origin or f"store:{uuid.uuid4()}"
        self._index = RetrievalIndex()
        self._rev_counter = 0
        # Keyed by (identifier, rev) in append mode or (identifier, rev) with 1 entry per id in lww
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._slot_to_id: dict[str, str] = {}

    def __enter__(self: _SelfFlat) -> _SelfFlat:  # noqa: PYI019
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _next_rev(self) -> str:
        self._rev_counter += 1
        return f"flat-{self._rev_counter}"

    def capabilities(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "profiles": [],
            "runtime": {
                "calls": {
                    "remember": True,
                    "recall": True,
                    "lookup": True,
                    "forget": True,
                    "observe": False,
                    "decorate": False,
                },
                "system_fields": "none",
                "async_remember": False,
            },
            "flat_control": {"mode": self.mode},
        }

    def remember(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str = "user:default",
        session_user: str | None = None,
        slot_key: str | None = None,
    ) -> dict[str, Any]:
        del principal, session_user  # Flat control enforces no trust boundary or provenance rules.
        if isinstance(request, str):
            req: dict[str, Any] = {"body": request, "media_type": "text/plain"}
        else:
            req = copy.deepcopy(request)

        body = str(req.get("body", ""))
        now = req.get("created_at") or utc_now_iso()
        effective_slot = slot_key or req.get("slot_key")

        if self.mode == "lww":
            target_id: str | None = None
            if effective_slot and effective_slot in self._slot_to_id:
                target_id = self._slot_to_id[effective_slot]
            elif req.get("identifier") and any(
                rec_id == req["identifier"] for rec_id, _ in self._records
            ):
                target_id = str(req["identifier"])

            if target_id is not None:
                # Overwrite in place: destroy all prior history / concurrent edits for target_id
                stale_keys = [k for k in self._records if k[0] == target_id]
                for k in stale_keys:
                    del self._records[k]
                self._index.delete(target_id)
                rev = self._next_rev()
                rec = dict(req)
                rec["identifier"] = target_id
                rec["rev"] = rev
                rec["body"] = body
                rec.setdefault("media_type", "text/plain")
                rec.setdefault("created_at", now)
                rec["updated_at"] = now
                self._records[(target_id, rev)] = rec
                self._index.upsert(target_id, rev, body)
                if effective_slot:
                    self._slot_to_id[effective_slot] = target_id
                return {
                    "identifier": target_id,
                    "rev": rev,
                    "receipt": {"outcome": "updated"},
                }

            identifier = self._id_factory()
            rev = self._next_rev()
            rec = dict(req)
            rec["identifier"] = identifier
            rec["rev"] = rev
            rec["body"] = body
            rec.setdefault("media_type", "text/plain")
            rec.setdefault("created_at", now)
            self._records[(identifier, rev)] = rec
            self._index.upsert(identifier, rev, body)
            if effective_slot:
                self._slot_to_id[effective_slot] = identifier
            return {
                "identifier": identifier,
                "rev": rev,
                "receipt": {"outcome": "created"},
            }

        # mode == "append": always append a new flat text record, ignoring supersedes & validity
        identifier = self._id_factory()
        rev = self._next_rev()
        rec = dict(req)
        rec["identifier"] = identifier
        rec["rev"] = rev
        rec["body"] = body
        rec.setdefault("media_type", "text/plain")
        rec["created_at"] = now
        self._records[(identifier, rev)] = rec
        self._index.upsert(identifier, rev, body)
        return {
            "identifier": identifier,
            "rev": rev,
            "receipt": {"outcome": "created"},
        }

    def recall(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        del principal
        query = str(request.get("query", ""))
        limit = int(request.get("limit", 10))
        tags_filter = request.get("tags")
        path_prefix = request.get("path_prefix")

        # Deliberately ignores valid_from/valid_until, supersession, risk, and read-withholding
        candidates = self._index.search(query, limit=max(limit * 20, 5000))
        results: list[dict[str, Any]] = []
        for identifier, rev, score in candidates:
            rec = self._records.get((identifier, rev))
            if rec is None:
                continue
            if tags_filter:
                rec_tags = set(rec.get("tags") or [])
                if not all(t in rec_tags for t in tags_filter):
                    continue
            if path_prefix:
                rec_path = rec.get("path") or ""
                if not str(rec_path).startswith(path_prefix):
                    continue
            results.append({"memory": copy.deepcopy(rec), "score": score})
            if len(results) >= limit:
                break
        return {"results": results}

    def lookup(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        del principal
        identifier = request.get("identifier")
        rev = request.get("rev")
        if not identifier:
            return {"error": "not_found"}

        matches = [
            copy.deepcopy(rec)
            for (rec_id, rec_rev), rec in sorted(self._records.items())
            if rec_id == identifier and (rev is None or rec_rev == rev)
        ]
        if not matches:
            return {"error": "not_found"}
        return {"results": [{"memory": m} for m in matches]}

    def forget(
        self,
        request: dict[str, Any],
        *,
        principal: str = "user:default",
    ) -> dict[str, Any]:
        del principal
        identifier = request.get("identifier")
        rev = request.get("rev")
        if not identifier:
            return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        # Local delete ONLY — records NO tombstone, so stale re-imports resurrect it!
        matching_keys = [
            k for k in self._records if k[0] == identifier and (rev is None or k[1] == rev)
        ]
        if not matching_keys:
            return {"receipt": {"outcome": "rejected", "reason": "not_found"}}

        for k in matching_keys:
            del self._records[k]
            self._index.delete(k[0], k[1])

        if rev is None:
            dead_slots = [s for s, sid in self._slot_to_id.items() if sid == identifier]
            for s in dead_slots:
                del self._slot_to_id[s]

        return {"receipt": {"outcome": "forgotten"}}

    def export_inline(
        self,
        *,
        selection: str = "snapshot",
        intent: str = "copy",
        format_style: str = "spec_flat",
    ) -> dict[str, Any]:
        # Naive flat export: no tombstones emitted
        memories = [copy.deepcopy(rec) for _, rec in sorted(self._records.items())]
        return build_inline_export(
            origin=self.origin,
            tombstones=[],
            memories=memories,
            selection=selection,
            intent=intent,
            format_style=format_style,
        )

    def import_inline(self, payload: dict[str, Any]) -> ImportReport:
        parsed = parse_inline_export(payload)
        return self._import_memories_naively(parsed.memories)

    def export_bundle(
        self,
        dest: Path,
        *,
        archive: str | None = None,
        selection: str = "snapshot",
        intent: str = "copy",
    ) -> Path:
        memories = [copy.deepcopy(rec) for _, rec in sorted(self._records.items())]
        return write_bundle(
            dest,
            origin=self.origin,
            tombstones=[],
            memories=memories,
            selection=selection,
            intent=intent,
            archive=archive,
        )

    def import_bundle(self, src: Path) -> ImportReport:
        parsed = read_bundle(src)
        return self._import_memories_naively(parsed.memories)

    def _import_memories_naively(self, memories: list[dict[str, Any]]) -> ImportReport:
        # Flat naive copy: ignores tombstones completely (allowing resurrection!)
        report = ImportReport()
        for raw in memories:
            mem = copy.deepcopy(raw)
            identifier = str(mem.get("identifier") or self._id_factory())
            rev = str(mem.get("rev") or self._next_rev())
            mem["identifier"] = identifier
            mem["rev"] = rev
            body = str(mem.get("body", ""))
            if self.mode == "lww":
                stale_keys = [k for k in self._records if k[0] == identifier]
                for k in stale_keys:
                    del self._records[k]
                self._index.delete(identifier)
            self._records[(identifier, rev)] = mem
            self._index.upsert(identifier, rev, body)
            report.imported += 1
        return report

    def close(self) -> None:
        self._index.close()
