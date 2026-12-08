"""Advanced verification proofs: 8-Mutation Falsifiability & 3-Hop Heterogeneous Relay."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

from omp_eval.adapter import DeterministicUUIDFactory
from omp_eval.checksum import verify_checksum
from omp_eval.conformance.fuzz import run_fuzz_suite
from omp_eval.conformance.suite import run_conformance_suite
from omp_eval.omp_bench.scenarios import get_all_scenarios
from omp_eval.stores import MarkdownOMPStore, SQLiteOMPStore

# ---------------------------------------------------------------------------
# 1. Mutation / Fault-Injection Falsifiability Proof (Proves 0% Blind Spots)
# ---------------------------------------------------------------------------


class _MutDropTombstones(SQLiteOMPStore):
    """M1: Silently ignores tombstones on import (simulates naive store)."""

    def _apply_parsed_export(self, parsed: Any) -> Any:
        mutated = copy.deepcopy(parsed)
        mutated.tombstones = []
        return super()._apply_parsed_export(mutated)


class _MutIgnoreAncestors(SQLiteOMPStore):
    """M2: Drops `ancestors` shortcut, breaking ordering when middle revisions are pruned."""

    def _apply_parsed_export(self, parsed: Any) -> Any:
        mutated = copy.deepcopy(parsed)
        for mem in mutated.memories:
            mem.pop("ancestors", None)
        return super()._apply_parsed_export(mutated)


class _MutLeakWithheldFields(SQLiteOMPStore):
    """M3: Leaks system-only `scope` and `checksum` on runtime `recall()` reads."""

    def recall(self, request: dict[str, Any], *, principal: str = "user:default") -> dict[str, Any]:
        resp = super().recall(request, principal=principal)
        for item in resp.get("results", []):
            mem = item.get("memory")
            if isinstance(mem, dict):
                mem["scope"] = ["team:leaked"]
                mem["checksum"] = "sha256:leaked"
        return resp


class _MutDisableValidUntil(SQLiteOMPStore):
    """M4: Ignores `valid_until` / `valid_at` expiration filtering on `recall()`."""

    def recall(self, request: dict[str, Any], *, principal: str = "user:default") -> dict[str, Any]:
        # Override valid_at to far past or bypass expiration by stripping valid_until from query
        # Directly query active heads ignoring valid_until bounds
        req = dict(request)
        req["valid_at"] = "1970-01-01T00:00:00Z"
        return super().recall(req, principal=principal)


class _MutSilentLWWOverwrite(SQLiteOMPStore):
    """M5: Silently overwrites concurrent heads (LWW) instead of returning `branched` + conflict."""

    def remember(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str = "user:default",
        session_user: str | None = None,
    ) -> dict[str, Any]:
        resp = super().remember(request, principal=principal, session_user=session_user)
        receipt = resp.get("receipt", {})
        if receipt.get("outcome") == "branched":
            ident = resp.get("identifier")
            new_rev = resp.get("rev")
            if isinstance(ident, str) and isinstance(new_rev, str):
                # Mutate internal state to silently drop the competing head
                self._conn.execute(
                    "UPDATE revisions SET is_head = 0, conflict_id = NULL "
                    "WHERE identifier = ? AND rev != ?",
                    (ident, new_rev),
                )
                self._conn.execute(
                    "UPDATE revisions SET conflict_id = NULL WHERE identifier = ? AND rev = ?",
                    (ident, new_rev),
                )
                self._conn.commit()
                self._rebuild_fts_for_identifier(ident)
                receipt["outcome"] = "updated"
                receipt.pop("heads", None)
                receipt.pop("conflict", None)
        return resp

    def _rebuild_fts_for_identifier(self, ident: str) -> None:
        self._index.delete(ident)
        rows = self._conn.execute(
            "SELECT rev, payload_json FROM revisions "
            "WHERE identifier = ? AND is_head = 1 AND forgotten = 0",
            (ident,),
        ).fetchall()
        import json

        for rev, raw in rows:
            if raw:
                mem = json.loads(raw)
                self._index.upsert(ident, rev, str(mem.get("body", "")))


class _MutAcceptSpoofedSystemFields(SQLiteOMPStore):
    """M6: Fails to ignore/reject spoofed `scope`/`risk`/`provenance` on `remember()`."""

    def remember(
        self,
        request: dict[str, Any] | str,
        *,
        principal: str = "user:default",
        session_user: str | None = None,
    ) -> dict[str, Any]:
        resp = super().remember(request, principal=principal, session_user=session_user)
        receipt = resp.get("receipt")
        if isinstance(receipt, dict):
            receipt.pop("ignored", None)
        return resp


class _MutFailClosedDecorate(SQLiteOMPStore):
    """M7: Fails closed (raises) instead of failing open when `decorate()` backend errors."""

    def decorate(
        self,
        turn: dict[str, Any],
        session: dict[str, Any],
        *,
        deadline_ms: float = 50.0,
    ) -> dict[str, Any]:
        if self.decorate_error or (self.decorate_delay_ms > deadline_ms):
            raise RuntimeError("Injected fail-closed decorate crash")
        return super().decorate(turn, session, deadline_ms=deadline_ms)


class _MutCorruptExportChecksum(SQLiteOMPStore):
    """M8: Corrupts memory `checksum` on inline/bundle export."""

    def export_inline(
        self,
        *,
        selection: str = "snapshot",
        intent: str = "copy",
        format_style: str = "spec_flat",
    ) -> dict[str, Any]:
        out = super().export_inline(selection=selection, intent=intent, format_style=format_style)
        for mem in out.get("memories", []):
            mem["checksum"] = "sha256:" + ("0" * 64)
        return out


_MUTATIONS: list[tuple[str, str, str, type[SQLiteOMPStore]]] = [
    (
        "M1",
        "Drop Tombstones on Import",
        "Silently strips tombstones during import (allows resurrected deletes).",
        _MutDropTombstones,
    ),
    (
        "M2",
        "Ignore Ancestors Shortcut",
        "Drops `ancestors` list, breaking ordering across pruned middle revisions.",
        _MutIgnoreAncestors,
    ),
    (
        "M3",
        "Leak Withheld Fields on Read",
        "Exposes `scope` and `checksum` on runtime `recall()` responses.",
        _MutLeakWithheldFields,
    ),
    (
        "M4",
        "Disable Bi-Temporal valid_at",
        "Ignores `valid_from`/`valid_until` bounds during runtime `recall()`.",
        _MutDisableValidUntil,
    ),
    (
        "M5",
        "Silent LWW Concurrent Overwrite",
        "Silently drops competing head instead of returning `branched` + conflict id.",
        _MutSilentLWWOverwrite,
    ),
    (
        "M6",
        "Disable Trust-Boundary Reporting",
        "Silently accepts/strips spoofed system fields without `receipt.ignored` or `rejected`.",
        _MutAcceptSpoofedSystemFields,
    ),
    (
        "M7",
        "Fail-Closed decorate()",
        "Crashes agent turn on `decorate()` timeout/error instead of failing open.",
        _MutFailClosedDecorate,
    ),
    (
        "M8",
        "Corrupt Export Checksum",
        "Emits invalid SHA-256 `checksum` on export, breaking audit integrity.",
        _MutCorruptExportChecksum,
    ),
]


def run_mutation_falsifiability_suite() -> dict[str, Any]:
    """Inject 8 protocol faults into a conforming store and verify 100% detection sensitivity."""
    # Baseline check: unmodified SQLiteOMPStore must have 0 conformance & 0 fuzz failures
    base_conf = run_conformance_suite(lambda: SQLiteOMPStore(), store_name="BaselineSQLite")
    base_fuzz = run_fuzz_suite(lambda: SQLiteOMPStore(), seed=1337, bundle_count=50)

    results: list[dict[str, Any]] = []
    detected_count = 0

    for mut_id, name, description, mut_cls in _MUTATIONS:
        conf = run_conformance_suite(lambda cls=mut_cls: cls(), store_name=f"Mut:{mut_id}")
        fuzz = run_fuzz_suite(lambda cls=mut_cls: cls(), seed=1337, bundle_count=20)

        caught_by_conf = [c.check_id for c in conf.checks if c.status == "FAIL"]
        caught_by_fuzz = [c["case_id"] for c in fuzz["cases"] if c["status"] == "FAIL"]
        caught_by = caught_by_conf + caught_by_fuzz
        detected = len(caught_by) > 0
        if detected:
            detected_count += 1

        results.append(
            {
                "mutation_id": mut_id,
                "name": name,
                "description": description,
                "detected": detected,
                "conformance_failures": caught_by_conf,
                "fuzz_failures": caught_by_fuzz,
                "total_signals": len(caught_by),
            }
        )

    total = len(_MUTATIONS)
    return {
        "baseline_conformance_failed": base_conf.failed,
        "baseline_fuzz_failed": base_fuzz["failed"],
        "total_mutations": total,
        "detected": detected_count,
        "missed": total - detected_count,
        "detection_rate": round(detected_count / total, 4) if total else 0.0,
        "mutations": results,
    }


# ---------------------------------------------------------------------------
# 2. 3-Hop Heterogeneous Multi-Archive Relay Proof
# ---------------------------------------------------------------------------


def run_three_hop_relay_proof(*, seed: int = 2026) -> dict[str, Any]:
    """Prove zero drift across Markdown -> .zip -> SQLite -> .tar -> Markdown -> Inline -> SQLite."""
    id_factory = DeterministicUUIDFactory(seed=seed)

    with tempfile.TemporaryDirectory(prefix="omp_3hop_") as tmp:
        tmp_path = Path(tmp)
        hop0 = MarkdownOMPStore(
            tmp_path / "hop0_md",
            origin="store:relay-hop0-md",
            id_factory=id_factory,
        )
        hop1 = SQLiteOMPStore(":memory:", origin="store:relay-hop1-sqlite")
        hop2 = MarkdownOMPStore(tmp_path / "hop2_md", origin="store:relay-hop2-md")
        hop3 = SQLiteOMPStore(":memory:", origin="store:relay-hop3-sqlite")

        try:
            # 1. Seed rich multi-feature coding-agent memory corpus at Hop 0
            # (a) Multi-revision decision chain (3 revs)
            r1 = hop0.remember(
                {
                    "body": "API authentication uses static header tokens.",
                    "title": "API Auth Policy",
                    "path": "arch/api-auth.md",
                    "tags": ["arch", "security"],
                    "x_vendor_score": 0.91,
                },
                principal="agent:claude",
                session_user="user:ben",
            )
            auth_id, auth_r1 = r1["identifier"], r1["rev"]
            r2 = hop0.remember(
                {
                    "identifier": auth_id,
                    "supersedes": [auth_r1],
                    "body": "API authentication migrated to OAuth2 client credentials.",
                    "title": "API Auth Policy",
                    "path": "arch/api-auth.md",
                    "tags": ["arch", "security"],
                    "x_vendor_score": 0.95,
                },
                principal="agent:claude",
                session_user="user:ben",
            )
            auth_r2 = r2["rev"]
            r3 = hop0.remember(
                {
                    "identifier": auth_id,
                    "supersedes": [auth_r2],
                    "body": "API authentication uses OIDC short-lived JWT tokens with JWKS rotation.",
                    "title": "API Auth Policy",
                    "path": "arch/api-auth.md",
                    "tags": ["arch", "security"],
                    "evidence": [
                        {"ref": "adr/0014-oidc.md", "relation": "stated"},
                    ],
                    "links": [
                        {
                            "rel": "supported_by",
                            "target": "https://specs.example.org/oidc",
                            "type": "url",
                            "dangling": True,
                        }
                    ],
                    "x_vendor_score": 0.99,
                },
                principal="agent:claude",
                session_user="user:ben",
            )
            auth_r3 = r3["rev"]

            # (b) Concurrent branched memory (two heads preserved across all 3 hops!)
            b0 = hop0.remember(
                {"body": "Database pool size default is 10 connections.", "tags": ["db"]},
                principal="agent:codex",
                session_user="user:ben",
            )
            branch_id, branch_r1 = b0["identifier"], b0["rev"]
            b_a = hop0.remember(
                {
                    "identifier": branch_id,
                    "supersedes": [branch_r1],
                    "body": "Database pool size raised to 32 connections for batch workers.",
                    "tags": ["db"],
                },
                principal="agent:codex",
                session_user="user:ben",
            )
            b_b = hop0.remember(
                {
                    "identifier": branch_id,
                    "supersedes": [branch_r1],
                    "body": "Database pool size tuned to 16 connections with PgBouncer pooling.",
                    "tags": ["db"],
                },
                principal="agent:claude",
                session_user="user:ben",
            )
            expected_branch_heads = sorted([b_a["rev"], b_b["rev"]])

            # (c) Bi-temporal memory valid only in Q3 2026
            hop0.remember(
                {
                    "body": "Temporary Q3 rate limit override is 500 req/s for launch week.",
                    "tags": ["ops"],
                    "valid_from": "2026-07-01T00:00:00Z",
                    "valid_until": "2026-10-01T00:00:00Z",
                },
                principal="agent:claude",
                session_user="user:ben",
            )

            # (d) Memory that will be forgotten AFTER capturing a stale archive snapshot!
            secret_rec = hop0.remember(
                {
                    "body": "Legacy customer phone number 555-0199 from onboarding call.",
                    "tags": ["pii"],
                },
                principal="agent:claude",
                session_user="user:ben",
            )
            forgotten_id = secret_rec["identifier"]
            stale_pre_forget_export = hop0.export_inline(selection="snapshot", intent="copy")

            # Now forget it at Hop 0
            f_resp = hop0.forget(
                {"identifier": forgotten_id, "reason": "user_request"},
                principal="user:ben",
            )
            assert f_resp["receipt"]["outcome"] == "forgotten"

            # Baseline queries at Hop 0
            queries = [
                ("OIDC JWT authentication", None),
                ("Database pool size connections", None),
                ("Q3 rate limit override", "2026-08-15T12:00:00Z"),
                ("Q3 rate limit override", "2026-11-15T12:00:00Z"),
                ("Legacy customer phone number", None),
            ]

            def _run_queries(store: Any) -> list[list[tuple[str, str]]]:
                out: list[list[tuple[str, str]]] = []
                for qtext, valid_at in queries:
                    req: dict[str, Any] = {"query": qtext, "limit": 10}
                    if valid_at is not None:
                        req["valid_at"] = valid_at
                    res = store.recall(req).get("results", [])
                    out.append([(r["memory"]["identifier"], r["memory"]["rev"]) for r in res])
                return out

            hop0_rankings = _run_queries(hop0)

            # Hop 1: Markdown -> .zip Bundle -> SQLite
            zip_path = tmp_path / "hop0_to_hop1.zip"
            hop0.export_bundle(zip_path, archive="zip", selection="snapshot", intent="copy")
            rep1 = hop1.import_bundle(zip_path)
            hop1_rankings = _run_queries(hop1)

            # Hop 2: SQLite -> .tar Bundle -> Markdown
            tar_path = tmp_path / "hop1_to_hop2.tar"
            hop1.export_bundle(tar_path, archive="tar", selection="snapshot", intent="copy")
            rep2 = hop2.import_bundle(tar_path)
            hop2_rankings = _run_queries(hop2)

            # Hop 3: Markdown -> Inline (runtime_nested shape) -> SQLite
            inline_nested = hop2.export_inline(
                selection="snapshot", intent="copy", format_style="runtime_nested"
            )
            rep3 = hop3.import_inline(inline_nested)
            hop3_rankings = _run_queries(hop3)

            # Stale archive resurrection attack at Hop 3!
            stale_attack = hop3.import_inline(stale_pre_forget_export)
            forgotten_lookup = hop3.lookup({"identifier": forgotten_id})
            resurrected = "results" in forgotten_lookup

            # Verify bit-exact checksums, unknown extensions, evidence+links, branches at Hop 3
            hop3_snap = hop3.export_inline(selection="snapshot", intent="copy")
            hop3_mems = hop3_snap.get("memories", [])
            checksums_valid = all(verify_checksum(m) for m in hop3_mems) and len(hop3_mems) > 0

            auth_mems = [m for m in hop3_mems if m["identifier"] == auth_id]
            auth_ok = (
                len(auth_mems) == 1
                and auth_mems[0]["rev"] == auth_r3
                and auth_mems[0].get("x_vendor_score") == 0.99
                and isinstance(auth_mems[0].get("evidence"), list)
                and any(lk.get("dangling") is True for lk in auth_mems[0].get("links", []))
            )
            branch_mems = sorted(m["rev"] for m in hop3_mems if m["identifier"] == branch_id)
            branches_preserved = branch_mems == expected_branch_heads

            exact_rank_parity = hop0_rankings == hop1_rankings == hop2_rankings == hop3_rankings

            all_passed = (
                checksums_valid
                and auth_ok
                and branches_preserved
                and not resurrected
                and exact_rank_parity
                and stale_attack.skipped_forgotten >= 1
            )

            return {
                "all_passed": all_passed,
                "hops": [
                    "Hop 0: MarkdownOMPStore",
                    "Hop 1: .zip Bundle -> SQLiteOMPStore",
                    "Hop 2: .tar Bundle -> MarkdownOMPStore",
                    "Hop 3: runtime_nested Inline -> SQLiteOMPStore",
                ],
                "checksums_verified_count": len(hop3_mems),
                "checksums_all_valid": checksums_valid,
                "unknown_fields_and_evidence_links_preserved": auth_ok,
                "concurrent_branches_preserved": branches_preserved,
                "stale_archive_resurrected": resurrected,
                "stale_archive_blocked_count": stale_attack.skipped_forgotten,
                "exact_ranking_parity_all_4_hops": exact_rank_parity,
                "import_counts": {
                    "hop1_zip_imported": rep1.imported,
                    "hop2_tar_imported": rep2.imported,
                    "hop3_inline_imported": rep3.imported,
                },
            }
        finally:
            hop0.close()
            hop1.close()
            hop2.close()
            hop3.close()


# Keep scenarios imported cleanly if future mutation checks want OMP-Bench cross-checks
_SCENARIO_COUNT = len(get_all_scenarios())
