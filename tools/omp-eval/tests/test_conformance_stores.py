"""Tests for Pillar 3 Conformance & Seeded Fuzz Suite across OMP stores, Flat controls, and mocks."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from omp_eval.adapter import ExchangeCapable, ImportReport, PassiveCapable, RuntimeCoreCapable
from omp_eval.conformance import (
    CheckResult,
    ConformanceReport,
    run_conformance_suite,
    run_fuzz_suite,
)
from omp_eval.interchange import (
    build_inline_export,
    parse_inline_export,
    read_bundle,
    write_bundle,
)
from omp_eval.schema import validate_memory_object, validate_tombstone
from omp_eval.stores.flat_control import FlatControlStore
from omp_eval.stores.markdown_omp import MarkdownOMPStore
from omp_eval.stores.sqlite_omp import SQLiteOMPStore


class MinimalExchangeOnlyMock:
    """Minimal ExchangeCapable-only mock with zero runtime or passive surface."""

    def __init__(self, origin: str = "store:exchange-only-mock") -> None:
        self.origin = origin
        self._memories: dict[tuple[str, str], dict[str, Any]] = {}
        self._tombstones: dict[tuple[str, str | None], dict[str, Any]] = {}
        self._forgotten_ids: set[str] = set()

    def export_inline(
        self,
        *,
        selection: str = "snapshot",
        intent: str = "copy",
        format_style: str = "spec_flat",
    ) -> dict[str, Any]:
        return build_inline_export(
            origin=self.origin,
            tombstones=list(self._tombstones.values()),
            memories=list(self._memories.values()),
            selection=selection,
            intent=intent,
            format_style=format_style,
        )

    def import_inline(self, payload: dict[str, Any]) -> ImportReport:
        parsed = parse_inline_export(payload)
        report = ImportReport()

        for tomb in parsed.tombstones:
            errs = validate_tombstone(tomb)
            if errs:
                report.errors.extend(errs)
                continue
            uid = tomb["identifier"]
            rev = tomb.get("rev")
            self._tombstones[(uid, rev)] = copy.deepcopy(tomb)
            if rev is None:
                self._forgotten_ids.add(uid)
                for key in [k for k in self._memories if k[0] == uid]:
                    del self._memories[key]
            else:
                self._memories.pop((uid, rev), None)
            report.tombstones_applied += 1

        known_ids = {k[0] for k in self._memories} | {m.get("identifier") for m in parsed.memories}
        for mem in parsed.memories:
            errs = validate_memory_object(mem, profile="minimal")
            if errs:
                report.errors.extend(errs)
                continue
            uid = mem["identifier"]
            rev = mem["rev"]
            if uid in self._forgotten_ids or (uid, rev) in self._tombstones:
                report.skipped_forgotten += 1
                continue
            existing = self._memories.get((uid, rev))
            if existing is not None:
                if (
                    existing.get("checksum")
                    and mem.get("checksum")
                    and existing["checksum"] != mem["checksum"]
                ):
                    report.rejected_checksum_mismatch += 1
                    report.errors.append(f"Checksum conflict for {(uid, rev)}")
                    continue
                report.skipped_duplicate += 1
                continue
            stored = copy.deepcopy(mem)
            if isinstance(stored.get("links"), list):
                for lk in stored["links"]:
                    if isinstance(lk, dict) and lk.get("target") and lk["target"] not in known_ids:
                        lk["dangling"] = True
                        report.dangling_links_kept += 1
            self._memories[(uid, rev)] = stored
            report.imported += 1

        return report

    def export_bundle(
        self,
        dest: Path,
        *,
        archive: str | None = None,
        selection: str = "snapshot",
        intent: str = "copy",
    ) -> Path:
        return write_bundle(
            dest,
            origin=self.origin,
            tombstones=list(self._tombstones.values()),
            memories=list(self._memories.values()),
            selection=selection,
            intent=intent,
            archive=archive,
        )

    def import_bundle(self, src: Path) -> ImportReport:
        parsed = read_bundle(src)
        return self.import_inline(
            {
                "manifest": parsed.manifest,
                "tombstones": parsed.tombstones,
                "memories": parsed.memories,
            }
        )


class PassiveOnlyMock:
    """Minimal PassiveCapable-only mock with remember/recall/forget explicitly disabled."""

    def __init__(self) -> None:
        self._observed: list[dict[str, Any]] = []

    def capabilities(self) -> dict[str, Any]:
        return {
            "protocol_version": "0.6",
            "runtime": {
                "calls": {
                    "remember": False,
                    "recall": False,
                    "lookup": "harness-only",
                    "forget": False,
                    "observe": True,
                    "decorate": True,
                }
            },
        }

    def lookup(self, request: dict[str, Any], *, principal: str = "user:default") -> dict[str, Any]:
        return {"error": "not_found"}

    def observe(self, turn: dict[str, Any], session: dict[str, Any]) -> None:
        if "prefer" in turn.get("content", "").lower():
            self._observed.append({"turn": turn, "session": session})

    def decorate(
        self,
        turn: dict[str, Any],
        session: dict[str, Any],
        *,
        deadline_ms: float = 50.0,
    ) -> dict[str, Any]:
        return {"turn": turn, "memories": []}


def test_sqlite_omp_store_conformance_passes() -> None:
    report = run_conformance_suite(
        lambda: SQLiteOMPStore(":memory:"),
        store_name="SQLiteOMPStore",
    )
    assert isinstance(report, ConformanceReport)
    assert all(isinstance(c, CheckResult) for c in report.checks)

    failures = [c for c in report.checks if c.status == "FAIL"]
    assert failures == [], f"Unexpected failures in SQLiteOMPStore: {failures}"
    assert report.failed == 0
    assert report.passed >= 25
    # Markdown profile is N/A on SQLiteOMPStore
    assert report.summary_by_profile["markdown"]["passed"] == 0
    assert report.summary_by_profile["markdown"]["failed"] == 0
    assert report.summary_by_profile["markdown"]["na"] == 5
    # All other profiles passed with 0 failures
    for prof in ("minimal", "audit", "runtime", "passive"):
        assert report.summary_by_profile[prof]["failed"] == 0
        assert report.summary_by_profile[prof]["passed"] > 0


def test_markdown_omp_store_conformance_passes(tmp_path: Path) -> None:
    counter = {"n": 0}

    def factory() -> MarkdownOMPStore:
        counter["n"] += 1
        return MarkdownOMPStore(tmp_path / f"md_{counter['n']}")

    report = run_conformance_suite(factory, store_name="MarkdownOMPStore")
    failures = [c for c in report.checks if c.status == "FAIL"]
    assert failures == [], f"Unexpected failures in MarkdownOMPStore: {failures}"
    assert report.failed == 0
    assert report.na == 0
    assert report.summary_by_profile["markdown"]["passed"] == 5
    for prof in ("minimal", "audit", "markdown", "runtime", "passive"):
        assert report.summary_by_profile[prof]["failed"] == 0
        assert report.summary_by_profile[prof]["passed"] > 0


def test_exchange_only_mock_gets_na_on_runtime_and_passive() -> None:
    mock = MinimalExchangeOnlyMock()
    assert isinstance(mock, ExchangeCapable)
    assert not isinstance(mock, RuntimeCoreCapable)

    report = run_conformance_suite(
        MinimalExchangeOnlyMock,
        store_name="MinimalExchangeOnlyMock",
    )
    assert report.summary_by_profile["minimal"]["failed"] == 0
    assert report.summary_by_profile["minimal"]["passed"] == 11
    assert report.summary_by_profile["runtime"]["failed"] == 0
    assert report.summary_by_profile["runtime"]["passed"] == 0
    assert report.summary_by_profile["runtime"]["na"] == 9
    assert report.summary_by_profile["passive"]["failed"] == 0
    assert report.summary_by_profile["passive"]["na"] == 3
    assert report.summary_by_profile["markdown"]["na"] == 5
    assert report.failed == 0


def test_passive_only_mock_gets_na_on_disabled_runtime_calls() -> None:
    mock = PassiveOnlyMock()
    assert isinstance(mock, PassiveCapable)
    assert isinstance(mock, RuntimeCoreCapable)

    report = run_conformance_suite(
        PassiveOnlyMock,
        store_name="PassiveOnlyMock",
    )
    assert report.failed == 0
    assert report.summary_by_profile["minimal"]["na"] == 11
    assert report.summary_by_profile["runtime"]["passed"] == 1  # lookup only
    assert report.summary_by_profile["runtime"]["na"] == 8
    assert report.summary_by_profile["passive"]["passed"] >= 2


def test_flat_control_store_fails_omp_specific_checks_cleanly() -> None:
    for mode in ("append", "lww"):
        report = run_conformance_suite(
            lambda m=mode: FlatControlStore(mode=m),
            store_name=f"FlatControlStore({mode})",
        )
        assert report.failed > 0
        failed_ids = {c.check_id for c in report.checks if c.status == "FAIL"}
        # FlatControlStore lacks tombstones/anti-resurrection, branching, and trust boundary
        assert "MIN-06" in failed_ids or "RT-01" in failed_ids or "RT-09" in failed_ids
        assert report.summary_by_profile["markdown"]["na"] == 5


def test_fuzz_suite_sqlite_omp_store() -> None:
    result = run_fuzz_suite(
        lambda: SQLiteOMPStore(":memory:"),
        seed=1337,
        bundle_count=1000,
    )
    assert result["all_passed"] is True, f"Fuzz failures: {result['cases']}"
    assert result["failed"] == 0
    assert result["passed"] == 6
    tp = result["throughput"]
    assert tp["bundle_count"] == 1000
    assert tp["export_ms"] > 0
    assert tp["import_ms"] > 0
    assert tp["roundtrip_memories_per_sec"] > 0


def test_fuzz_suite_markdown_omp_store(tmp_path: Path) -> None:
    counter = {"n": 0}

    def factory() -> MarkdownOMPStore:
        counter["n"] += 1
        return MarkdownOMPStore(tmp_path / f"fuzz_md_{counter['n']}")

    result = run_fuzz_suite(
        factory,
        seed=1337,
        bundle_count=120,
    )
    assert result["all_passed"] is True, f"Markdown fuzz failures: {result['cases']}"
    assert result["failed"] == 0
    assert result["passed"] == 6
    assert result["throughput"]["bundle_count"] == 120


def test_capabilities_override_and_markdown_reload_persistence(tmp_path: Path) -> None:
    # 1. capabilities_override cleanly marks disabled profiles N/A without false failures
    override_report = run_conformance_suite(
        lambda: SQLiteOMPStore(":memory:"),
        store_name="SQLiteOMPStore(override)",
        capabilities_override={
            "protocol_version": "0.6",
            "runtime": {
                "calls": {
                    "remember": False,
                    "recall": False,
                    "lookup": True,
                    "forget": False,
                    "observe": False,
                    "decorate": False,
                }
            },
        },
    )
    assert override_report.failed == 0
    assert override_report.summary_by_profile["passive"]["na"] == 3
    assert override_report.summary_by_profile["runtime"]["passed"] == 2  # RT-06 + RT-08
    assert override_report.summary_by_profile["runtime"]["na"] == 7

    # 2. MarkdownOMPStore persists opaque rev + safe path fallback across disk reload
    md_dir = tmp_path / "reload_md"
    store1 = MarkdownOMPStore(md_dir)
    try:
        uid = "22222222-2222-4222-8222-222222222222"
        mem = {
            "identifier": uid,
            "rev": "a/b/../escape#1",
            "origin": "store:reload-test",
            "media_type": "text/markdown",
            "created_at": "2026-09-15T10:00:00Z",
            "path": "../../evil_escape.md",
            "body": "Persisted across reload safely.",
        }
        store1.import_inline(
            build_inline_export(origin="store:reload-test", tombstones=[], memories=[mem])
        )
    finally:
        store1.close()

    assert not (tmp_path / "evil_escape.md").exists()

    store2 = MarkdownOMPStore(md_dir)
    try:
        exported = store2.export_inline(selection="snapshot")
        found = [m for m in exported["memories"] if m["identifier"] == uid]
        assert len(found) == 1
        assert found[0]["rev"] == "a/b/../escape#1"
        assert found[0]["path"] == "../../evil_escape.md"
        assert found[0]["body"] == "Persisted across reload safely."
    finally:
        store2.close()
