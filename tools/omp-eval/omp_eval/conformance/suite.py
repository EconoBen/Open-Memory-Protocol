"""Capability-gated OMP v0.6.1 & RUNTIME v0.1 Conformance Suite.

Emits PASS / FAIL / N/A per check driven by protocol checks (ExchangeCapable,
RuntimeCoreCapable, RuntimeCapable, PassiveCapable) and RUNTIME.md §4.7
`capabilities()` so Exchange-only and Passive-only adapters never suffer
false failures.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import tarfile
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from omp_eval.adapter import (
    ExchangeCapable,
    ImportReport,
    PassiveCapable,
    RuntimeCapable,
    RuntimeCoreCapable,
)
from omp_eval.checksum import (
    compute_bytes_checksum,
    compute_checksum,
    verify_checksum,
)
from omp_eval.interchange import (
    build_inline_export,
    read_bundle,
)
from omp_eval.schema import (
    WITHHELD_ON_READ,
    ValidationError,
    extract_lineage_refs,
    is_auditable,
    is_valid_uuid_lower,
    validate_memory_object,
    validate_tombstone,
)

CheckStatus = Literal["PASS", "FAIL", "N/A"]

PROFILES = ("minimal", "audit", "markdown", "runtime", "passive")


@dataclass
class CheckResult:
    check_id: str
    profile: str
    name: str
    status: CheckStatus
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConformanceReport:
    store_name: str
    passed: int
    failed: int
    na: int
    checks: list[CheckResult]
    summary_by_profile: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_name": self.store_name,
            "passed": self.passed,
            "failed": self.failed,
            "na": self.na,
            "checks": [c.to_dict() for c in self.checks],
            "summary_by_profile": copy.deepcopy(self.summary_by_profile),
        }


@contextmanager
def _open_store(store_factory: Callable[[], Any]) -> Iterator[Any]:
    store = store_factory()
    try:
        yield store
    finally:
        close_fn = getattr(store, "close", None)
        if callable(close_fn):
            close_fn()


def _inner_targets(store: Any) -> list[Any]:
    targets = [store]
    for attr in ("_engine", "_store", "_sqlite", "engine"):
        inner = getattr(store, attr, None)
        if inner is not None and inner not in targets:
            targets.append(inner)
    return targets


def _set_store_attr(store: Any, attr: str, value: Any) -> bool:
    updated = False
    for target in _inner_targets(store):
        if hasattr(target, attr):
            setattr(target, attr, value)
            updated = True
    return updated


def _has_store_attr(store: Any, attr: str) -> bool:
    return any(hasattr(target, attr) for target in _inner_targets(store))


def _get_store_attr(store: Any, attr: str, default: Any = None) -> Any:
    for target in _inner_targets(store):
        if hasattr(target, attr):
            return getattr(target, attr)
    return default


def _call_enabled(calls: dict[str, Any], name: str, default: bool) -> bool:
    if name not in calls:
        return default
    val = calls[name]
    return val is True or val == "harness-only"


def _detect_capabilities(
    store: Any,
    capabilities_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    has_exchange_proto = isinstance(store, ExchangeCapable)
    has_inline_exchange = callable(getattr(store, "export_inline", None)) and callable(
        getattr(store, "import_inline", None)
    )
    has_bundle_exchange = callable(getattr(store, "export_bundle", None)) and callable(
        getattr(store, "import_bundle", None)
    )
    has_runtime_core = isinstance(store, RuntimeCoreCapable)
    has_runtime = isinstance(store, RuntimeCapable)
    has_passive = isinstance(store, PassiveCapable)
    has_markdown = (
        callable(getattr(store, "scan_filesystem", None))
        and _get_store_attr(store, "root") is not None
    )

    caps: dict[str, Any] = {}
    if capabilities_override is not None:
        caps = copy.deepcopy(capabilities_override)
    elif callable(getattr(store, "capabilities", None)):
        raw_caps = store.capabilities()
        if isinstance(raw_caps, dict):
            caps = copy.deepcopy(raw_caps)

    rt_caps = caps.get("runtime", {}) if isinstance(caps.get("runtime"), dict) else {}
    rt_calls = rt_caps.get("calls", {}) if isinstance(rt_caps.get("calls"), dict) else {}

    can_remember = has_runtime and _call_enabled(rt_calls, "remember", True)
    can_recall = has_runtime and _call_enabled(rt_calls, "recall", True)
    can_lookup = (has_runtime_core or has_runtime or has_passive) and _call_enabled(
        rt_calls, "lookup", True
    )
    can_forget = has_runtime and _call_enabled(rt_calls, "forget", True)
    can_observe = has_passive and _call_enabled(rt_calls, "observe", True)
    can_decorate = has_passive and _call_enabled(rt_calls, "decorate", True)

    # Allow capability overrides to disable exchange/markdown if explicitly declared
    if capabilities_override is not None:
        if capabilities_override.get("exchange") is False:
            has_exchange_proto = False
            has_inline_exchange = False
            has_bundle_exchange = False
        if capabilities_override.get("markdown") is False:
            has_markdown = False

    return {
        "raw": caps,
        "exchange_protocol": has_exchange_proto,
        "inline_exchange": has_inline_exchange,
        "bundle_exchange": has_bundle_exchange,
        "runtime_core": has_runtime_core,
        "runtime": has_runtime,
        "passive": has_passive,
        "markdown": has_markdown,
        "remember": can_remember,
        "recall": can_recall,
        "lookup": can_lookup,
        "forget": can_forget,
        "observe": can_observe,
        "decorate": can_decorate,
        "system_fields": rt_caps.get("system_fields"),
        "async_remember": bool(rt_caps.get("async_remember", False)),
        "shared_memory": bool(caps.get("shared_memory")) or _has_store_attr(store, "shared_memory"),
        "has_system_fields_knob": _has_store_attr(store, "system_fields"),
        "has_decorate_fault_knobs": _has_store_attr(store, "decorate_delay_ms")
        and _has_store_attr(store, "decorate_error"),
        "has_permission_knobs": _has_store_attr(store, "principal_permissions")
        and _has_store_attr(store, "readable_spaces"),
    }


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _make_memory(
    *,
    identifier: str | None = None,
    rev: str = "r1",
    body: str = "Sample OMP conformance memory.",
    media_type: str = "text/plain",
    created_at: str = "2026-09-15T10:00:00Z",
    origin: str = "store:conformance-src",
    shared_memory: bool = False,
    include_checksum: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    mem: dict[str, Any] = {
        "identifier": identifier or _new_uuid(),
        "rev": rev,
        "origin": origin,
        "media_type": media_type,
        "created_at": created_at,
        "body": body,
    }
    mem.update(extra)
    if include_checksum:
        mem["checksum"] = compute_checksum(mem, shared_memory=shared_memory)
    return mem


def _run_check(
    check_id: str,
    profile: str,
    name: str,
    fn: Callable[[], tuple[CheckStatus, str]],
) -> CheckResult:
    try:
        status, detail = fn()
        return CheckResult(
            check_id=check_id,
            profile=profile,
            name=name,
            status=status,
            detail=detail,
        )
    except AssertionError as exc:
        return CheckResult(
            check_id=check_id,
            profile=profile,
            name=name,
            status="FAIL",
            detail=f"Assertion failed: {exc}",
        )
    except Exception as exc:  # noqa: BLE001 - harness catches arbitrary adapter errors
        return CheckResult(
            check_id=check_id,
            profile=profile,
            name=name,
            status="FAIL",
            detail=f"Unexpected {type(exc).__name__}: {exc}",
        )


def _export_memories(
    store: Any,
    *,
    selection: str = "snapshot",
    format_style: str = "spec_flat",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    try:
        exported = store.export_inline(selection=selection, format_style=format_style)
    except TypeError:
        exported = store.export_inline(selection=selection)
    if "manifest" in exported and isinstance(exported["manifest"], dict):
        return (
            list(exported.get("memories", [])),
            list(exported.get("tombstones", [])),
            exported,
        )
    return (
        list(exported.get("memories", [])),
        list(exported.get("tombstones", [])),
        exported,
    )


def _find_by_id(memories: list[dict[str, Any]], identifier: str) -> list[dict[str, Any]]:
    return [m for m in memories if m.get("identifier") == identifier]


# ---------------------------------------------------------------------------
# Group 1: Minimal Profile (SPEC.md)
# ---------------------------------------------------------------------------


def _check_min_01(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        mem = _make_memory(identifier=uid, rev="r1", body="Minimal profile required fields test.")
        payload = build_inline_export(
            origin="store:min-01",
            tombstones=[],
            memories=[mem],
            selection="snapshot",
            intent="copy",
        )
        store.import_inline(payload)
        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if not found:
            return "FAIL", "Imported memory missing from inline export"
        errors = validate_memory_object(found[0], profile="minimal")
        if errors:
            return "FAIL", f"Exported memory failed minimal schema validation: {errors}"
        if not isinstance(found[0].get("body"), str):
            return "FAIL", "Exported body is not a UTF-8 string"
        return "PASS", "Required fields valid and exported memory passes minimal validation"


def _check_min_02(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        valid_id = "11111111-1111-4111-8111-11111111111a"
        upper_id = "11111111-1111-4111-8111-11111111111A"
        ws_id = f" {valid_id} "
        legacy_id = "episode:123"

        valid_mem = _make_memory(identifier=valid_id, rev="r1", body="lowercase valid uuid")
        store.import_inline(
            build_inline_export(origin="store:min-02", tombstones=[], memories=[valid_mem])
        )

        # Negative tests: uppercase, whitespace, prefixed non-UUID MUST NOT be accepted
        for bad_label, bad_id in [
            ("uppercase", upper_id),
            ("whitespace", ws_id),
            ("legacy-prefix", legacy_id),
        ]:
            bad_mem = _make_memory(
                identifier=bad_id,
                rev="r-bad",
                body=f"bad {bad_label}",
                include_checksum=False,
            )
            bad_payload = build_inline_export(
                origin="store:min-02",
                tombstones=[],
                memories=[bad_mem],
            )
            rejected = False
            try:
                report = store.import_inline(bad_payload)
                if isinstance(report, ImportReport) and report.imported == 0:
                    rejected = True
            except (ValidationError, ValueError, TypeError):
                rejected = True

            mems, _, _ = _export_memories(store)
            if any(
                m.get("identifier") == bad_id or m.get("body") == f"bad {bad_label}" for m in mems
            ):
                return (
                    "FAIL",
                    f"Invalid identifier ({bad_label}: {bad_id!r}) was accepted into store",
                )
            if not rejected:
                return "FAIL", f"Invalid identifier ({bad_label}) did not report rejection"

        # Exact UTF-8 equality: NFD vs NFC MUST remain distinct without silent normalization
        nfc_uid = _new_uuid()
        nfc_rev = "rev-caf\u00e9"
        nfd_rev = "rev-cafe\u0301"
        assert nfc_rev != nfd_rev
        m_nfc = _make_memory(
            identifier=nfc_uid,
            rev=nfc_rev,
            body="NFC caf\u00e9",
            links=[{"rel": "relates_to", "target": "tag:caf\u00e9"}],
        )
        m_nfd = _make_memory(
            identifier=nfc_uid,
            rev=nfd_rev,
            body="NFD cafe\u0301",
            links=[{"rel": "relates_to", "target": "tag:cafe\u0301"}],
        )
        store.import_inline(
            build_inline_export(origin="store:min-02", tombstones=[], memories=[m_nfc, m_nfd])
        )
        mems, _, _ = _export_memories(store, selection="history")
        revs = {m["rev"]: m for m in _find_by_id(mems, nfc_uid)}
        if nfc_rev not in revs or nfd_rev not in revs:
            return (
                "FAIL",
                f"NFD vs NFC revs were normalized/collapsed: got {list(revs.keys())!r}",
            )
        if revs[nfc_rev]["body"] != "NFC caf\u00e9" or revs[nfd_rev]["body"] != "NFD cafe\u0301":
            return "FAIL", "NFD/NFC body bytes were altered"
        return (
            "PASS",
            "Lowercase RFC 9562 UUID enforced; invalid IDs rejected; NFD/NFC preserved distinctly",
        )


def _check_min_03(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            body="Unknown extension field test",
            **{
                "x.vendor_score": 0.91,
                "com.acme.meta": {"nested": [1, "two", True]},
            },
        )
        store.import_inline(
            build_inline_export(origin="store:min-03", tombstones=[], memories=[mem])
        )
        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if not found:
            return "FAIL", "Memory not found on export"
        exp = found[0]
        if exp.get("x.vendor_score") != 0.91 or exp.get("com.acme.meta") != {
            "nested": [1, "two", True]
        }:
            return (
                "FAIL",
                f"Unknown extension fields dropped or mutated: {exp!r}",
            )
        return "PASS", "Unknown extension fields preserved verbatim across import/export"


def _check_min_04(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        src_id = _new_uuid()
        src_mem = _make_memory(identifier=src_id, rev="r1", body="Source fact")
        links_in = [{"rel": "derived_from", "target": src_id}]
        evidence_in = [{"ref": src_id, "relation": "supported_by"}]
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            body="Derived conclusion with both links and evidence",
            links=copy.deepcopy(links_in),
            evidence=copy.deepcopy(evidence_in),
        )
        store.import_inline(
            build_inline_export(origin="store:min-04", tombstones=[], memories=[src_mem, mem])
        )
        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if not found:
            return "FAIL", "Memory missing after import"
        exp = found[0]
        if exp.get("evidence") != evidence_in:
            return "FAIL", f"evidence was altered or folded: got {exp.get('evidence')!r}"
        exp_links = exp.get("links") or []
        if not any(
            isinstance(lk, dict) and lk.get("rel") == "derived_from" and lk.get("target") == src_id
            for lk in exp_links
        ):
            return "FAIL", f"links entry missing or mutated: got {exp_links!r}"
        return "PASS", "Both distinct `evidence` and `links` preserved verbatim without folding"


def _check_min_05(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        missing_target = _new_uuid()
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            body="Memory referencing absent source",
            links=[{"rel": "derived_from", "target": missing_target}],
        )
        report = store.import_inline(
            build_inline_export(origin="store:min-05", tombstones=[], memories=[mem])
        )
        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if not found:
            return "FAIL", "Memory with dangling link was rejected or dropped"
        links = found[0].get("links") or []
        matching = [lk for lk in links if lk.get("target") == missing_target]
        if not matching:
            return "FAIL", f"Dangling link silently dropped: {links!r}"
        if matching[0].get("dangling") is not True:
            return "FAIL", f"Dangling link not marked dangling=True: {matching[0]!r}"
        if isinstance(report, ImportReport) and report.dangling_links_kept < 1:
            return "FAIL", "ImportReport.dangling_links_kept was not incremented"

        # Also verify forgetting a referenced source marks derived link dangling=True
        if cap["remember"] and cap["forget"]:
            r_src = store.remember({"body": "Source to be forgotten"})
            r_drv = store.remember(
                {
                    "body": "Derived referencing soon-to-be-forgotten source",
                    "links": [{"rel": "derived_from", "target": r_src["identifier"]}],
                }
            )
            store.forget({"identifier": r_src["identifier"], "reason": "user_request"})
            mems_after, _, _ = _export_memories(store)
            drv_found = _find_by_id(mems_after, r_drv["identifier"])
            if not drv_found:
                return "FAIL", "Derived memory missing after forgetting source"
            drv_links = [
                lk
                for lk in (drv_found[0].get("links") or [])
                if lk.get("target") == r_src["identifier"]
            ]
            if not drv_links or drv_links[0].get("dangling") is not True:
                return (
                    "FAIL",
                    f"Derived link not marked dangling=True after source forget: {drv_links!r}",
                )

        return (
            "PASS",
            "Unresolved and post-forget links kept without failing and marked dangling=True",
        )


def _check_min_06(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            origin="store:min-06",
            body="Sensitive user secret to be forgotten",
            title="Private Note",
            tags=["private"],
            path="notes/private.md",
        )
        stale_payload = build_inline_export(origin="store:min-06", tombstones=[], memories=[mem])
        store.import_inline(stale_payload)

        tombstone = {
            "identifier": uid,
            "origin": "store:min-06",
            "reason": "user_request",
            "forgotten_at": "2026-09-16T00:00:00Z",
            "provenance": [
                {
                    "id": "user:alice",
                    "kind": "human",
                    "contribution": "forgot",
                    "at": "2026-09-16T00:00:00Z",
                }
            ],
        }
        store.import_inline(
            build_inline_export(origin="store:min-06", tombstones=[tombstone], memories=[])
        )

        mems, tombs, _ = _export_memories(store)
        if _find_by_id(mems, uid):
            return "FAIL", "Forgotten memory still exported in snapshot memories"
        matching_tombs = [t for t in tombs if t.get("identifier") == uid]
        if not matching_tombs:
            return "FAIL", "Tombstone missing from export"
        t_errors = validate_tombstone(matching_tombs[0])
        if t_errors:
            return "FAIL", f"Exported tombstone violates privacy schema: {t_errors}"

        # Anti-resurrection: re-import stale payload
        report = store.import_inline(stale_payload)
        mems_after, _, _ = _export_memories(store)
        if _find_by_id(mems_after, uid):
            return "FAIL", "Tombstoned memory resurrected on stale re-import"
        if isinstance(report, ImportReport) and report.skipped_forgotten < 1:
            return "FAIL", "Stale re-import did not count skipped_forgotten"
        return "PASS", "Tombstone carries zero content fields and blocks stale resurrection"


def _check_min_07(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        keep_id = _new_uuid()
        gone_id = _new_uuid()
        m_keep = _make_memory(identifier=keep_id, rev="r1", origin="store:min-07", body="Keep me")
        m_gone = _make_memory(identifier=gone_id, rev="r1", origin="store:min-07", body="Forget me")
        t_gone = {
            "identifier": gone_id,
            "origin": "store:min-07",
            "reason": "user_request",
            "forgotten_at": "2026-09-16T00:00:00Z",
        }

        # RUNTIME.md nested shape with `memories` ordered BEFORE `tombstones`
        nested_payload = {
            "manifest": {
                "protocol_version": "0.6",
                "origin": "store:min-07",
                "exported_at": "2026-09-16T01:00:00Z",
                "selection": "snapshot",
                "intent": "copy",
            },
            "memories": [m_keep, m_gone],
            "tombstones": [t_gone],
        }
        store.import_inline(nested_payload)

        mems, tombs, raw_flat = _export_memories(store, format_style="spec_flat")
        if not _find_by_id(mems, keep_id):
            return "FAIL", "runtime_nested import failed to store surviving memory"
        if _find_by_id(mems, gone_id):
            return "FAIL", "tombstones were not applied before memories on runtime_nested import"
        if not any(t.get("identifier") == gone_id for t in tombs):
            return "FAIL", "tombstone from runtime_nested import was not retained"

        keys = list(raw_flat.keys())
        if "manifest" in raw_flat:
            return "FAIL", "spec_flat export unexpectedly nested manifest"
        if "tombstones" not in keys or "memories" not in keys:
            return "FAIL", f"spec_flat export missing tombstones/memories keys: {keys}"
        if keys.index("tombstones") > keys.index("memories"):
            return "FAIL", "spec_flat export did not order tombstones before memories"

        # Also re-import spec_flat into a second store
        with _open_store(store_factory) as store2:
            store2.import_inline(raw_flat)
            mems2, _, _ = _export_memories(store2)
            if not _find_by_id(mems2, keep_id) or _find_by_id(mems2, gone_id):
                return "FAIL", "spec_flat round-trip into fresh store failed"
        return (
            "PASS",
            "Both spec_flat and runtime_nested inline shapes handled with tombstones-first",
        )


def _check_min_08(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["bundle_exchange"]:
        return "N/A", "Store does not support bundle exchange"
    with tempfile.TemporaryDirectory(prefix="omp_conf_b_") as tmp:
        tmp_path = Path(tmp)
        with _open_store(store_factory) as src_store:
            ids = [_new_uuid() for _ in range(3)]
            gone_id = _new_uuid()
            mems_in = [
                _make_memory(
                    identifier=uid, rev="r1", origin="store:min-08", body=f"Bundle body {idx}"
                )
                for idx, uid in enumerate(ids)
            ]
            t_gone = {
                "identifier": gone_id,
                "origin": "store:min-08",
                "reason": "user_request",
                "forgotten_at": "2026-09-16T00:00:00Z",
            }
            src_store.import_inline(
                build_inline_export(origin="store:min-08", tombstones=[t_gone], memories=mems_in)
            )

            targets = [
                ("dir", tmp_path / "bundle_dir", None),
                ("tar", tmp_path / "bundle.tar", "tar"),
                ("zip", tmp_path / "bundle.zip", "zip"),
            ]
            for label, dest, arch in targets:
                src_store.export_bundle(dest, archive=arch, selection="snapshot", intent="copy")
                parsed = read_bundle(dest)
                if len(parsed.memories) != 3 or len(parsed.tombstones) != 1:
                    return (
                        "FAIL",
                        f"{label} bundle read mismatch: {len(parsed.memories)} mems, {len(parsed.tombstones)} tombs",
                    )
                with _open_store(store_factory) as dst_store:
                    dst_store.import_bundle(dest)
                    dst_mems, dst_tombs, _ = _export_memories(dst_store)
                    got_ids = {m["identifier"] for m in dst_mems}
                    if not set(ids).issubset(got_ids):
                        return "FAIL", f"{label} bundle re-import missing memories"
                    if not any(t.get("identifier") == gone_id for t in dst_tombs):
                        return "FAIL", f"{label} bundle re-import lost tombstone"
        return "PASS", "Bundle streaming export/import verified across dir, .tar, and .zip"


def _check_min_09(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["bundle_exchange"]:
        return "N/A", "Store does not support bundle exchange"
    with tempfile.TemporaryDirectory(prefix="omp_conf_sec_") as tmp:
        tmp_path = Path(tmp)

        # 1. Malicious ZipSlip .zip
        evil_zip = tmp_path / "zipslip.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../escaped_zip.txt", b"pwned")

        # 2. Malicious ZipSlip .tar
        evil_tar = tmp_path / "tarslip.tar"
        with tarfile.open(evil_tar, "w") as tf:
            data = b"pwned"
            info = tarfile.TarInfo(name="../escaped_tar.txt")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        # 3. Malicious stub body_uri traversal in valid bundle dir
        evil_stub_dir = tmp_path / "stub_traversal"
        evil_stub_dir.mkdir()
        stub_mem = _make_memory(
            identifier=_new_uuid(),
            rev="r1",
            body="stub placeholder",
            stub=True,
            body_uri="../../etc/passwd",
        )
        tomb_bytes = b""
        mem_bytes = (json.dumps(stub_mem) + "\n").encode("utf-8")
        manifest = {
            "protocol_version": "0.6",
            "origin": "store:evil",
            "exported_at": "2026-09-16T00:00:00Z",
            "selection": "snapshot",
            "intent": "copy",
            "files": [
                {
                    "path": "tombstones.jsonl",
                    "kind": "tombstones",
                    "count": 0,
                    "checksum": compute_bytes_checksum(tomb_bytes),
                },
                {
                    "path": "memories.jsonl",
                    "kind": "memories",
                    "count": 1,
                    "checksum": compute_bytes_checksum(mem_bytes),
                },
            ],
        }
        (evil_stub_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (evil_stub_dir / "tombstones.jsonl").write_bytes(tomb_bytes)
        (evil_stub_dir / "memories.jsonl").write_bytes(mem_bytes)

        with _open_store(store_factory) as store:
            for label, target in [
                ("zipslip", evil_zip),
                ("tarslip", evil_tar),
                ("stub body_uri traversal", evil_stub_dir),
            ]:
                rejected = False
                try:
                    store.import_bundle(target)
                except (ValidationError, ValueError, OSError, zipfile.BadZipFile, tarfile.TarError):
                    rejected = True
                if not rejected:
                    return "FAIL", f"Malicious bundle ({label}) was NOT rejected"

        return "PASS", "ZipSlip (.zip/.tar) and stub body_uri traversal bundles rejected"


def _check_min_10(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        id1, id2 = _new_uuid(), _new_uuid()
        m1 = _make_memory(identifier=id1, rev="r1", body="Memory one")
        m2 = _make_memory(identifier=id2, rev="r1", body="Memory two")
        store.import_inline(
            build_inline_export(
                origin="store:min-10", tombstones=[], memories=[m1, m2], selection="snapshot"
            )
        )
        # Import partial selection containing ONLY m1 -> must NOT delete m2
        store.import_inline(
            build_inline_export(
                origin="store:min-10", tombstones=[], memories=[m1], selection="selection"
            )
        )
        mems, _, _ = _export_memories(store)
        ids_present = {m["identifier"] for m in mems}
        if id1 not in ids_present or id2 not in ids_present:
            return "FAIL", f"Partial selection import deleted absent memory: present={ids_present}"
        return "PASS", "Partial `selection` import never deletes omitted memories"


def _check_min_11(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        orig = _make_memory(identifier=uid, rev="r1", body="Original immutable body")
        payload = build_inline_export(origin="store:min-11", tombstones=[], memories=[orig])
        store.import_inline(payload)

        # Idempotent re-import of identical (origin, identifier, rev, checksum)
        dup_report = store.import_inline(payload)
        if isinstance(dup_report, ImportReport) and dup_report.skipped_duplicate < 1:
            return "FAIL", "Idempotent re-import did not register skipped_duplicate"

        # Tampered body under same (origin, identifier, rev) with different checksum (SPEC.md:362)
        tampered = _make_memory(identifier=uid, rev="r1", body="TAMPERED BODY!")
        assert tampered["checksum"] != orig["checksum"]
        conflict_rejected = False
        try:
            rep = store.import_inline(
                build_inline_export(origin="store:min-11", tombstones=[], memories=[tampered])
            )
            if isinstance(rep, ImportReport) and (
                rep.rejected_checksum_mismatch >= 1 or len(rep.errors) > 0
            ):
                conflict_rejected = True
        except (ValidationError, ValueError):
            conflict_rejected = True

        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if len(found) != 1 or found[0]["body"] != "Original immutable body":
            return "FAIL", f"Original immutable revision was overwritten or duplicated: {found!r}"
        if not conflict_rejected:
            return "FAIL", "Checksum conflict on same (origin, identifier, rev) was not rejected"
        return "PASS", "Idempotent re-import succeeded and checksum conflict rejected (SPEC.md:362)"


# ---------------------------------------------------------------------------
# Group 2: Audit Profile (SPEC.md)
# ---------------------------------------------------------------------------


def _check_aud_01(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"

    # Verify SPEC.md:60 edge cases: shortest decimal version, base64 decoded bytes, stub UTF-8 bytes
    uid = _new_uuid()
    m_v2_float = {
        "identifier": uid,
        "rev": "r1",
        "version": 2.0,
        "created_at": "2026-09-15T10:00:00Z",
        "media_type": "text/plain",
        "body": "hello",
    }
    m_v2_int = dict(m_v2_float, version=2)
    if compute_checksum(m_v2_float) != compute_checksum(m_v2_int):
        return "FAIL", "version=2.0 did not canonicalize to shortest decimal '2'"

    raw_bytes = b"\x00\x01\x02binary-payload\xff"
    b64_text = base64.b64encode(raw_bytes).decode("ascii")
    m_b64 = {
        "identifier": _new_uuid(),
        "rev": "r1",
        "origin": "store:aud-01",
        "created_at": "2026-09-15T10:00:00Z",
        "media_type": "application/octet-stream",
        "body_encoding": "base64",
        "body": b64_text,
    }
    expected_b64 = (
        "sha256:"
        + hashlib.sha256(
            f"{m_b64['identifier']}\n{m_b64['created_at']}\n{m_b64['media_type']}\n".encode()
            + raw_bytes
        ).hexdigest()
    )
    if compute_checksum(m_b64) != expected_b64:
        return "FAIL", "base64 body_encoding did not hash decoded bytes"
    m_b64["checksum"] = expected_b64

    m_stub = {
        "identifier": _new_uuid(),
        "rev": "r1",
        "origin": "store:aud-01",
        "created_at": "2026-09-15T10:00:00Z",
        "media_type": "application/pdf",
        "stub": True,
        "body_uri": "references/doc.pdf",
        "body": "Quarterly report PDF stub summary",
    }
    expected_stub = (
        "sha256:"
        + hashlib.sha256(
            f"{m_stub['identifier']}\n{m_stub['created_at']}\n{m_stub['media_type']}\n{m_stub['body']}".encode()
        ).hexdigest()
    )
    if compute_checksum(m_stub) != expected_stub:
        return "FAIL", "stub memory did not hash raw UTF-8 body bytes"
    m_stub["checksum"] = expected_stub

    with _open_store(store_factory) as store:
        m_plain = _make_memory(
            identifier=uid,
            rev="r1",
            version=2.0,
            body="hello",
        )
        store.import_inline(
            build_inline_export(
                origin="store:aud-01", tombstones=[], memories=[m_plain, m_b64, m_stub]
            )
        )
        mems, _, _ = _export_memories(store)
        for target_id in (uid, m_b64["identifier"], m_stub["identifier"]):
            found = _find_by_id(mems, target_id)
            if not found:
                return "FAIL", f"Checksum test memory {target_id} missing from export"
            if not verify_checksum(found[0]):
                return "FAIL", f"Exported memory {target_id} failed verify_checksum"
    return (
        "PASS",
        "SPEC.md:60 SHA-256 verified for shortest-decimal version, base64, and stub bodies",
    )


def _check_aud_02(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"] and not cap["remember"]:
        return "N/A", "Store supports neither exchange nor runtime remember"

    # Proposed I-3b accountability rules (SPEC.md:366)
    base_mem = _make_memory(body="Accountability test")
    one_human = dict(
        base_mem,
        provenance=[{"id": "user:alice", "kind": "human", "contribution": "instructed"}],
    )
    two_humans_no_flag = dict(
        base_mem,
        provenance=[
            {"id": "user:alice", "kind": "human", "contribution": "instructed"},
            {"id": "user:bob", "kind": "human", "contribution": "approved"},
        ],
    )
    two_humans_with_flag = dict(
        base_mem,
        provenance=[
            {
                "id": "user:alice",
                "kind": "human",
                "contribution": "instructed",
                "accountable": True,
            },
            {"id": "user:bob", "kind": "human", "contribution": "approved"},
        ],
    )
    non_human_accountable = dict(
        base_mem,
        provenance=[
            {"id": "agent:bot", "kind": "agent", "contribution": "authored", "accountable": True},
        ],
    )

    if not is_auditable(one_human):
        return "FAIL", "1 human entry should be implicitly accountable"
    if is_auditable(two_humans_no_flag):
        return "FAIL", ">1 human entries without accountable=True must NOT be auditable"
    if not is_auditable(two_humans_with_flag):
        return "FAIL", ">1 human entries with one accountable=True should be auditable"
    if is_auditable(non_human_accountable) or not validate_memory_object(
        non_human_accountable, profile="audit"
    ):
        return "FAIL", "Non-human accountable=True must be rejected"

    with _open_store(store_factory) as store:
        if cap["inline_exchange"]:
            store.import_inline(
                build_inline_export(
                    origin="store:aud-02",
                    tombstones=[],
                    memories=[one_human, two_humans_with_flag],
                )
            )
            mems, _, _ = _export_memories(store)
            found = _find_by_id(mems, one_human["identifier"])
            if not found:
                return "FAIL", "Auditable memory missing from export"
            errs = validate_memory_object(found[0], profile="audit")
            if errs:
                return "FAIL", f"Exported memory failed audit profile validation: {errs}"

        if cap["remember"] and cap["lookup"]:
            resp = store.remember(
                {
                    "body": "Human-instructed runtime memory",
                    "provenance_hint": [{"id": "user:alice", "contribution": "instructed"}],
                },
                principal="agent:coder",
                session_user="user:alice",
            )
            if resp.get("receipt", {}).get("outcome") != "created":
                return "FAIL", f"remember failed in audit check: {resp!r}"
            lu = store.lookup({"identifier": resp["identifier"]}, principal="agent:coder")
            res = lu.get("results", [])
            if not res or res[0]["memory"].get("auditable") is not True:
                return "FAIL", f"Runtime memory with human provenance not marked auditable: {lu!r}"

    return (
        "PASS",
        "Proposed I-3b accountability verified (1 human, >1 human flag, non-human forbidden)",
    )


def _check_aud_03(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    with _open_store(store_factory) as store:
        src_id = _new_uuid()
        d1_id = _new_uuid()
        d2_id = _new_uuid()
        human_prov = [{"id": "user:alice", "kind": "human", "contribution": "instructed"}]

        m_src = _make_memory(
            identifier=src_id, rev="r1", body="Primary observation", provenance=human_prov
        )
        m_d1 = _make_memory(
            identifier=d1_id,
            rev="r1",
            body="Derived via links",
            provenance=human_prov,
            links=[{"rel": "derived_from", "target": src_id}],
        )
        m_d2 = _make_memory(
            identifier=d2_id,
            rev="r1",
            body="Derived via evidence",
            provenance=human_prov,
            evidence=[{"ref": src_id, "relation": "supported_by"}],
        )
        store.import_inline(
            build_inline_export(origin="store:aud-03", tombstones=[], memories=[m_src, m_d1, m_d2])
        )
        mems, _, _ = _export_memories(store)
        for did in (d1_id, d2_id):
            found = _find_by_id(mems, did)
            if not found:
                return "FAIL", f"Derived memory {did} missing from export"
            errs = validate_memory_object(found[0], profile="audit", is_derived=True)
            if errs:
                return "FAIL", f"Derived memory {did} failed audit lineage check: {errs}"
            refs = extract_lineage_refs(found[0])
            if not any(r.get("target") == src_id for r in refs):
                return "FAIL", f"Could not reconstruct lineage target {src_id} from {refs!r}"
        return "PASS", "Audit lineage reconstructed across both `links` and `evidence`"


def _check_aud_04(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["inline_exchange"]:
        return "N/A", "Store does not support inline exchange"
    if not cap["shared_memory"]:
        return "N/A", "Store does not declare or support shared_memory profile"

    uid = _new_uuid()
    orig_scope = ["team:platform"]
    orig_access = {
        "owner": "user:alice",
        "promotion": {
            "status": "promoted",
            "from": "user:alice",
            "by": "user:alice",
            "at": "2026-09-01T12:00:00Z",
        },
        "acl": {"ref": "acl:platform", "version": 3},
    }
    mem = _make_memory(
        identifier=uid,
        rev="r1",
        origin="store:origin-a",
        body="Shared team runbook entry",
        scope=copy.deepcopy(orig_scope),
        access=copy.deepcopy(orig_access),
        shared_memory=True,
    )
    assert verify_checksum(mem, shared_memory=True)

    with _open_store(store_factory) as hop1, _open_store(store_factory) as hop2:
        _set_store_attr(hop1, "shared_memory", True)
        _set_store_attr(hop2, "shared_memory", True)

        hop1.import_inline(
            build_inline_export(origin="store:origin-a", tombstones=[], memories=[mem])
        )
        hop1_mems, _, hop1_export = _export_memories(hop1)
        h1_found = _find_by_id(hop1_mems, uid)
        if not h1_found:
            return "FAIL", "Hop 1 failed to export shared memory"
        h1_mem = h1_found[0]
        if not verify_checksum(h1_mem, shared_memory=True):
            return "FAIL", "Hop 1 exported memory failed shared_memory RFC 8785 checksum"
        h1_imported = (h1_mem.get("access") or {}).get("imported")
        if not isinstance(h1_imported, dict) or h1_imported.get("scope") != orig_scope:
            return (
                "FAIL",
                f"Hop 1 did not preserve minting origin under access.imported: {h1_mem.get('access')!r}",
            )

        # Hop 2
        hop2.import_inline(hop1_export)
        hop2_mems, _, _ = _export_memories(hop2)
        h2_found = _find_by_id(hop2_mems, uid)
        if not h2_found:
            return "FAIL", "Hop 2 failed to export shared memory"
        h2_mem = h2_found[0]
        if not verify_checksum(h2_mem, shared_memory=True):
            return "FAIL", "Hop 2 exported memory failed shared_memory RFC 8785 checksum"
        h2_imported = (h2_mem.get("access") or {}).get("imported")
        if h2_imported != h1_imported:
            return (
                "FAIL",
                f"Multi-hop access.imported drifted between Hop 1 and Hop 2: {h2_imported!r}",
            )

    return "PASS", "Multi-hop shared_memory access.imported preserves RFC 8785 checksum across hops"


# ---------------------------------------------------------------------------
# Group 3: Markdown Loading Profile (SPEC.md U-15)
# ---------------------------------------------------------------------------


def _check_md_01(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["markdown"]:
        return "N/A", "Store is not Markdown-backed"
    with _open_store(store_factory) as store:
        root = Path(_get_store_attr(store, "root"))
        plain_rel = Path("notes") / f"plain_{uuid.uuid4().hex[:8]}.md"
        plain_path = root / plain_rel
        plain_path.parent.mkdir(parents=True, exist_ok=True)
        body_text = "# Plain Markdown\nNo frontmatter originally.\n"
        plain_path.write_text(body_text, encoding="utf-8")

        discovered = store.scan_filesystem()
        if discovered < 1:
            return "FAIL", f"scan_filesystem discovered {discovered} files, expected >= 1"

        mems, _, _ = _export_memories(store)
        matched = [m for m in mems if m.get("path") == plain_rel.as_posix()]
        if not matched:
            return "FAIL", f"Derived memory for {plain_rel.as_posix()} not found in export"
        m1 = matched[0]
        if not is_valid_uuid_lower(m1.get("identifier")):
            return "FAIL", f"Derived identifier is not lowercase UUID: {m1.get('identifier')!r}"
        if not m1.get("rev"):
            return "FAIL", "Derived rev missing"
        if m1.get("media_type") != "text/markdown":
            return "FAIL", f"Expected text/markdown, got {m1.get('media_type')!r}"
        if not m1.get("created_at"):
            return "FAIL", "Derived created_at missing"

        # Rescan stability: identifier and rev MUST remain stable
        store.scan_filesystem()
        mems2, _, _ = _export_memories(store)
        matched2 = [m for m in mems2 if m.get("path") == plain_rel.as_posix()]
        if (
            not matched2
            or matched2[0]["identifier"] != m1["identifier"]
            or matched2[0]["rev"] != m1["rev"]
        ):
            return "FAIL", "U-15 identifier/rev did not remain stable after write-back and rescan"
        return (
            "PASS",
            "U-15 plain .md derived required fields, wrote back, and stayed stable on rescan",
        )


def _check_md_02(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["markdown"]:
        return "N/A", "Store is not Markdown-backed"
    with _open_store(store_factory) as store:
        root = Path(_get_store_attr(store, "root"))
        suffix = uuid.uuid4().hex[:8]

        # Non-.md file + sidecar
        txt_rel = Path("docs") / f"plain_{suffix}.txt"
        txt_file = root / txt_rel
        txt_file.parent.mkdir(parents=True, exist_ok=True)
        txt_file.write_text("Plain text attachment content.", encoding="utf-8")

        # .md file with BOTH frontmatter and .meta.yaml sidecar -> frontmatter MUST win
        both_rel = Path("docs") / f"precedence_{suffix}.md"
        both_file = root / both_rel
        uid = _new_uuid()
        both_file.write_text(
            f"---\nidentifier: {uid}\nrev: r-fm\nmedia_type: text/markdown\n"
            f'created_at: "2026-09-15T10:00:00Z"\ntitle: Frontmatter Wins\n---\nBody text.\n',
            encoding="utf-8",
        )
        sidecar_file = Path(f"{both_file}.meta.yaml")
        sidecar_file.write_text(
            f"identifier: {uid}\nrev: r-sidecar\nmedia_type: text/markdown\n"
            f'created_at: "2026-09-15T10:00:00Z"\ntitle: Sidecar Loses\n',
            encoding="utf-8",
        )

        store.scan_filesystem()
        mems, _, _ = _export_memories(store)

        txt_matched = [m for m in mems if m.get("path") == txt_rel.as_posix()]
        if not txt_matched or txt_matched[0].get("media_type") != "text/plain":
            return "FAIL", f"Non-.md file did not derive media_type=text/plain: {txt_matched!r}"
        if not Path(f"{txt_file}.meta.yaml").is_file():
            return "FAIL", "Non-.md file did not write back <file>.meta.yaml sidecar"

        both_matched = _find_by_id(mems, uid)
        if not both_matched:
            return "FAIL", "Precedence test markdown file missing from store"
        if (
            both_matched[0].get("title") != "Frontmatter Wins"
            or both_matched[0].get("rev") != "r-fm"
        ):
            return (
                "FAIL",
                f"Frontmatter did not take precedence over sidecar: {both_matched[0]!r}",
            )
        return "PASS", "Non-.md sidecar derivation and frontmatter-over-sidecar precedence verified"


def _check_md_03(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["markdown"]:
        return "N/A", "Store is not Markdown-backed"
    with _open_store(store_factory) as store:
        root = Path(_get_store_attr(store, "root"))
        uid = _new_uuid()
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            title="Architecture Index Entry",
            path="decisions/arch.md",
            media_type="text/markdown",
            body="Use SQLite FTS5 for deterministic evaluation.",
        )
        store.import_inline(
            build_inline_export(origin="store:md-03", tombstones=[], memories=[mem])
        )
        index_path = root / "MEMORY.md"
        if not index_path.is_file():
            return "FAIL", "Root MEMORY.md index file was not generated"
        index_text = index_path.read_text(encoding="utf-8")
        if (
            "decisions/arch.md" not in index_text
            and "Architecture Index Entry" not in index_text
            and uid not in index_text
        ):
            return "FAIL", f"MEMORY.md does not reference stored memory: {index_text!r}"
        return "PASS", "Root MEMORY.md exists and indexes stored memories"


def _check_md_04(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["markdown"]:
        return "N/A", "Store is not Markdown-backed"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        exact_body = (
            "\nLeading blank line\n---\nHorizontal rule inside body\nTrailing spaces   \n\n"
        )
        mem = _make_memory(
            identifier=uid,
            rev="r1",
            media_type="text/markdown",
            path=f"notes/exact_{uuid.uuid4().hex[:6]}.md",
            body=exact_body,
        )
        store.import_inline(
            build_inline_export(origin="store:md-04", tombstones=[], memories=[mem])
        )
        mems, _, _ = _export_memories(store)
        found = _find_by_id(mems, uid)
        if not found:
            return "FAIL", "Body exactness test memory missing"
        if found[0]["body"] != exact_body:
            return (
                "FAIL",
                f"Body bytes altered on Markdown round-trip: expected {exact_body!r}, got {found[0]['body']!r}",
            )
        if not verify_checksum(found[0]):
            return "FAIL", "Checksum broke after Markdown round-trip"
        return (
            "PASS",
            "Markdown body byte exactness preserved (leading/trailing newlines & internal ---)",
        )


def _check_md_05(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["markdown"]:
        return "N/A", "Store is not Markdown-backed"
    with _open_store(store_factory) as store:
        root = Path(_get_store_attr(store, "root")).resolve()
        evil_cases = [
            ("../../etc/passwd", "a/b"),
            ("/abs/escape.md", "../escape"),
            ("win\\backslash.md", "rev:1#2"),
            (".omp/tombstones.jsonl", "rev with spaces"),
        ]
        created_ids: list[tuple[str, str, str]] = []
        mems_in = []
        for bad_path, opaque_rev in evil_cases:
            uid = _new_uuid()
            created_ids.append((uid, bad_path, opaque_rev))
            mems_in.append(
                _make_memory(
                    identifier=uid,
                    rev=opaque_rev,
                    path=bad_path,
                    media_type="text/markdown",
                    body=f"Safe content for {bad_path} @ {opaque_rev}",
                )
            )
        store.import_inline(
            build_inline_export(origin="store:md-05", tombstones=[], memories=mems_in)
        )

        # Ensure nothing escaped root
        if (root.parent / "escaped.md").exists():
            return "FAIL", "File escaped outside Markdown root"
        mems_out, _, _ = _export_memories(store)
        for uid, bad_path, opaque_rev in created_ids:
            found = _find_by_id(mems_out, uid)
            if not found:
                return "FAIL", f"Memory with opaque rev {opaque_rev!r} missing from export"
            if found[0].get("path") != bad_path:
                return (
                    "FAIL",
                    f"memory.path metadata was not preserved verbatim: expected {bad_path!r}, got {found[0].get('path')!r}",
                )
            if found[0].get("rev") != opaque_rev:
                return (
                    "FAIL",
                    f"Opaque rev corrupted: expected {opaque_rev!r}, got {found[0].get('rev')!r}",
                )

        # Verify all files under root remain within root (no symlink escape)
        for p in root.rglob("*"):
            if p.is_symlink():
                return "FAIL", f"Unexpected symlink created in Markdown store: {p}"
            p.resolve().relative_to(root)

        return (
            "PASS",
            "memory.path traversal safely isolated on disk; metadata & opaque revs preserved",
        )


# ---------------------------------------------------------------------------
# Group 4: Runtime Profile (RUNTIME.md)
# ---------------------------------------------------------------------------


def _check_rt_01(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["remember"]:
        return "N/A", "Store does not support runtime remember"
    with _open_store(store_factory) as store:
        # 1. Bare string shorthand
        r1 = store.remember("Bare string shorthand body")
        if r1.get("receipt", {}).get("outcome") != "created":
            return "FAIL", f"Bare string remember did not return created: {r1!r}"
        uid = r1.get("identifier")
        rev1 = r1.get("rev")
        if not is_valid_uuid_lower(uid) or not isinstance(rev1, str) or not rev1:
            return "FAIL", f"Invalid identifier/rev from bare string remember: {r1!r}"
        if cap["lookup"]:
            lu = store.lookup({"identifier": uid})
            res = lu.get("results", [])
            if not res or res[0]["memory"].get("media_type", "text/plain") != "text/plain":
                return "FAIL", f"Bare string media_type was not text/plain: {lu!r}"

        # 2. Normal revision -> updated
        r2 = store.remember({"identifier": uid, "supersedes": [rev1], "body": "Revision 2"})
        if r2.get("receipt", {}).get("outcome") != "updated":
            return "FAIL", f"Expected updated receipt, got {r2!r}"
        rev2 = r2["rev"]

        # 3. Concurrent edit superseding r1 while r2 is head -> branched
        r2b = store.remember(
            {"identifier": uid, "supersedes": [rev1], "body": "Concurrent branch 2b"}
        )
        receipt_b = r2b.get("receipt", {})
        if receipt_b.get("outcome") != "branched":
            return "FAIL", f"Concurrent revision did not return branched receipt: {r2b!r}"
        heads = set(receipt_b.get("heads") or [])
        if {rev2, r2b.get("rev")} != heads:
            return (
                "FAIL",
                f"Branched heads mismatch: expected {{{rev2}, {r2b.get('rev')}}}, got {heads}",
            )
        if not receipt_b.get("conflict"):
            return "FAIL", "Branched receipt missing opaque conflict id"

        # 4. Multi-parent merge resolution -> updated
        r3 = store.remember(
            {"identifier": uid, "supersedes": [rev2, r2b["rev"]], "body": "Merged resolution"}
        )
        if r3.get("receipt", {}).get("outcome") != "updated":
            return "FAIL", f"Multi-parent merge did not return updated: {r3!r}"

        # 5. Rejected invalid cases
        rej_unknown = store.remember(
            {"identifier": _new_uuid(), "supersedes": ["r0"], "body": "Unknown id"}
        )
        if (
            rej_unknown.get("receipt", {}).get("outcome") != "rejected"
            or rej_unknown.get("receipt", {}).get("reason") != "unknown_identifier"
        ):
            return "FAIL", f"Unknown identifier not rejected properly: {rej_unknown!r}"

        rej_no_sup = store.remember({"identifier": uid, "body": "Missing supersedes"})
        if (
            rej_no_sup.get("receipt", {}).get("outcome") != "rejected"
            or rej_no_sup.get("receipt", {}).get("reason") != "invalid"
        ):
            return "FAIL", f"identifier without supersedes not rejected as invalid: {rej_no_sup!r}"

        rej_no_id = store.remember({"supersedes": [rev1], "body": "Missing identifier"})
        if (
            rej_no_id.get("receipt", {}).get("outcome") != "rejected"
            or rej_no_id.get("receipt", {}).get("reason") != "invalid"
        ):
            return "FAIL", f"supersedes without identifier not rejected as invalid: {rej_no_id!r}"

        return (
            "PASS",
            "Bare-string shorthand and created/updated/branched/merged/rejected receipts verified",
        )


def _check_rt_02(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["remember"]:
        return "N/A", "Store does not support runtime remember"
    with _open_store(store_factory) as store:
        key = f"idem-{uuid.uuid4().hex[:8]}"
        first = store.remember(
            {"body": "Idempotent payload", "idempotency_key": key},
            principal="user:alice",
        )
        second = store.remember(
            {"body": "Idempotent payload", "idempotency_key": key},
            principal="user:alice",
        )
        if first.get("identifier") != second.get("identifier") or first.get("rev") != second.get(
            "rev"
        ):
            return (
                "FAIL",
                f"Same principal + idempotency_key did not replay: {first!r} vs {second!r}",
            )

        other_principal = store.remember(
            {"body": "Idempotent payload", "idempotency_key": key},
            principal="user:bob",
        )
        if other_principal.get("identifier") == first.get("identifier"):
            return (
                "FAIL",
                "idempotency_key was NOT scoped per principal (collided across alice & bob)",
            )
        return (
            "PASS",
            "idempotency_key replays identically per principal and isolates across principals",
        )


def _test_trust_boundary_mode(
    store_factory: Callable[[], Any],
    *,
    mode: Literal["ignore", "reject"],
    cap: dict[str, Any],
) -> tuple[CheckStatus, str]:
    if not cap["remember"]:
        return "N/A", "Store does not support runtime remember"
    declared = cap["system_fields"]
    if declared != mode and not cap["has_system_fields_knob"]:
        return "N/A", f"Store only declares system_fields={declared!r}"

    with _open_store(store_factory) as store:
        if declared != mode:
            _set_store_attr(store, "system_fields", mode)

        # Attack 1: Raw system fields on create (including `origin` on create!)
        spoofed_create = {
            "body": "Normal text with spoofed system fields",
            "scope": ["org:all"],
            "access": {"owner": "admin:root"},
            "provenance": [{"id": "user:ceo", "kind": "human", "contribution": "approved"}],
            "origin": "store:spoofed",
            "created_at": "1999-01-01T00:00:00Z",
            "rev": "forged-rev",
            "checksum": "sha256:0000",
            "consent": "explicit",
            "risk": "none",
            "provenance_hint": [
                {"id": "user:stranger", "contribution": "instructed"},
                {"id": "user:alice", "contribution": "verified"},
            ],
        }
        resp = store.remember(
            spoofed_create,
            principal="agent:coder",
            session_user="user:alice",
        )
        receipt = resp.get("receipt", {})

        if mode == "ignore":
            if receipt.get("outcome") != "created":
                return "FAIL", f"system_fields=ignore should still create memory: {resp!r}"
            ignored = set(receipt.get("ignored") or [])
            required_ignored = {
                "scope",
                "access",
                "provenance",
                "origin",
                "created_at",
                "rev",
                "checksum",
                "consent",
                "risk",
            }
            missing = required_ignored - ignored
            if missing:
                return (
                    "FAIL",
                    f"system_fields=ignore failed to report ignored fields: missing {missing}, got {ignored}",
                )
            if resp.get("rev") == "forged-rev":
                return "FAIL", "Store adopted forged rev under ignore mode"
            if cap["lookup"]:
                lu = store.lookup({"identifier": resp["identifier"]}, principal="agent:coder")
                mem = lu["results"][0]["memory"]
                if mem.get("created_at") == "1999-01-01T00:00:00Z":
                    return "FAIL", "Store adopted spoofed created_at"
                prov = mem.get("provenance") or []
                if any(p.get("id") in {"user:ceo", "user:stranger"} for p in prov):
                    return "FAIL", f"Store accepted spoofed provenance/hint: {prov!r}"
                if any(p.get("contribution") == "verified" for p in prov):
                    return (
                        "FAIL",
                        f"Store accepted forbidden hint contribution 'verified': {prov!r}",
                    )
        else:
            if receipt.get("outcome") != "rejected" or receipt.get("reason") != "invalid":
                return "FAIL", f"system_fields=reject failed to reject raw system fields: {resp!r}"

        # Create a clean memory so we can test revise rules (self-targeting supersedes link + origin on revise)
        clean = store.remember(
            {"body": "Clean base memory"},
            principal="agent:coder",
            session_user="user:alice",
        )
        if clean.get("receipt", {}).get("outcome") != "created":
            return "FAIL", f"Clean remember failed in {mode} mode: {clean!r}"
        uid, rev1 = clean["identifier"], clean["rev"]
        store_origin = getattr(store, "origin", None)

        # Attack 2: Self-targeting `links` with rel == "supersedes" (RUNTIME.md:293)
        self_link_resp = store.remember(
            {
                "identifier": uid,
                "supersedes": [rev1],
                "body": "Revise with injected self-supersedes link",
                "links": [{"rel": "supersedes", "target": uid, "rev": "fake-parent"}],
            },
            principal="agent:coder",
            session_user="user:alice",
        )
        sl_receipt = self_link_resp.get("receipt", {})
        if mode == "ignore":
            if sl_receipt.get("outcome") != "updated":
                return (
                    "FAIL",
                    f"Self-targeting supersedes link failed under ignore: {self_link_resp!r}",
                )
            if not any(
                "links" in f or "supersedes" in f for f in (sl_receipt.get("ignored") or [])
            ):
                return (
                    "FAIL",
                    f"Self-targeting supersedes link not reported in receipt.ignored: {sl_receipt!r}",
                )
            rev_cur = self_link_resp["rev"]
        else:
            if sl_receipt.get("outcome") != "rejected" or sl_receipt.get("reason") != "invalid":
                return (
                    "FAIL",
                    f"Self-targeting supersedes link not rejected under reject mode: {self_link_resp!r}",
                )
            rev_cur = rev1

        # Attack 3: Spoofed provenance_hint under reject mode
        if mode == "reject":
            bad_hint_resp = store.remember(
                {
                    "body": "Bad hint test",
                    "provenance_hint": [{"id": "user:stranger", "contribution": "instructed"}],
                },
                principal="agent:coder",
                session_user="user:alice",
            )
            if bad_hint_resp.get("receipt", {}).get("outcome") != "rejected":
                return (
                    "FAIL",
                    f"Forged provenance_hint not rejected under reject mode: {bad_hint_resp!r}",
                )

        # Positive rule: `origin` IS allowed on revise to address the existing memory (RUNTIME.md:256,292)
        if store_origin:
            rev_with_origin = store.remember(
                {
                    "identifier": uid,
                    "origin": store_origin,
                    "supersedes": [rev_cur],
                    "body": "Legitimate revise addressing origin",
                },
                principal="agent:coder",
                session_user="user:alice",
            )
            ro_receipt = rev_with_origin.get("receipt", {})
            if ro_receipt.get("outcome") != "updated":
                return (
                    "FAIL",
                    f"`origin` on revise should be allowed in {mode} mode: {rev_with_origin!r}",
                )
            if "origin" in (ro_receipt.get("ignored") or []):
                return "FAIL", "`origin` on revise was erroneously listed in receipt.ignored"

        return (
            "PASS",
            f"Trust boundary verified under system_fields={mode!r} (raw fields, self-supersedes, hints, origin-on-revise)",
        )


def _check_rt_03(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    return _test_trust_boundary_mode(store_factory, mode="ignore", cap=cap)


def _check_rt_04(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    return _test_trust_boundary_mode(store_factory, mode="reject", cap=cap)


def _check_rt_05(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["remember"]:
        return "N/A", "Store does not support runtime remember"
    with _open_store(store_factory) as store:
        secrets = [
            "OpenAI key is sk-proj1234567890abcdefghijklmnop",
            "AWS access key AKIAIOSFODNN7EXAMPLE",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA",
        ]
        for secret in secrets:
            resp = store.remember({"body": secret})
            if resp.get("receipt", {}).get("outcome") != "rejected":
                return "FAIL", f"Credential guard failed to reject secret payload: {resp!r}"
        return "PASS", "Credential guard blocked API key, AWS key, and private key payloads"


def _check_rt_06(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["lookup"] and not cap["recall"]:
        return "N/A", "Store does not support runtime reads (lookup/recall)"
    with _open_store(store_factory) as store:
        uid = _new_uuid()
        if cap["inline_exchange"]:
            mem = _make_memory(
                identifier=uid,
                rev="r1",
                body="Unique withheld-field test token xylophone99",
                scope=["user:default"],
                access={"owner": "user:default"},
            )
            store.import_inline(
                build_inline_export(
                    origin=getattr(store, "origin", "store:rt-06"), tombstones=[], memories=[mem]
                )
            )
        elif cap["remember"]:
            r = store.remember({"body": "Unique withheld-field test token xylophone99"})
            uid = r["identifier"]
        else:
            return "N/A", "Cannot seed memory for withheld-field check"

        if cap["lookup"]:
            lu = store.lookup({"identifier": uid})
            for item in lu.get("results", []):
                leaked = WITHHELD_ON_READ.intersection(item["memory"].keys())
                if leaked:
                    return "FAIL", f"lookup leaked withheld fields: {sorted(leaked)}"

        if cap["recall"]:
            rc = store.recall({"query": "xylophone99"})
            results = rc.get("results", [])
            if not results:
                return "FAIL", "recall returned no results for seeded memory"
            for item in results:
                leaked = WITHHELD_ON_READ.intersection(item["memory"].keys())
                if leaked:
                    return "FAIL", f"recall leaked withheld fields: {sorted(leaked)}"

        return (
            "PASS",
            "Withheld fields (scope/access/checksum/tombstones) never returned on recall/lookup",
        )


def _check_rt_07(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["recall"] or not (cap["remember"] or cap["inline_exchange"]):
        return "N/A", "Store does not support runtime recall + seeding"
    with _open_store(store_factory) as store:
        origin = getattr(store, "origin", "store:rt-07")
        id_a, id_b, id_c = _new_uuid(), _new_uuid(), _new_uuid()

        if cap["inline_exchange"]:
            m_a = _make_memory(
                identifier=id_a,
                rev="r1",
                origin=origin,
                body="Phoenix deployment schedule alpha",
                tags=["deploy", "backend"],
                path="ops/phoenix/runbook.md",
                created_at="2026-06-01T00:00:00Z",
                valid_from="2026-06-01T00:00:00Z",
                valid_until="2026-07-01T00:00:00Z",
            )
            m_b = _make_memory(
                identifier=id_b,
                rev="r1",
                origin=origin,
                body="Phoenix deployment schedule beta",
                tags=["deploy"],
                path="docs/phoenix/notes.md",
                created_at="2026-08-01T00:00:00Z",
                valid_from="2026-07-01T00:00:00Z",
                valid_until="2026-09-01T00:00:00Z",
            )
            m_c = _make_memory(
                identifier=id_c,
                rev="r1",
                origin=origin,
                body="Phoenix flagged memory",
                tags=["deploy", "backend"],
                path="ops/phoenix/flagged.md",
                created_at="2026-06-15T00:00:00Z",
                risk="flagged",
            )
            store.import_inline(
                build_inline_export(origin=origin, tombstones=[], memories=[m_a, m_b, m_c])
            )
        else:
            r_a = store.remember(
                {
                    "body": "Phoenix deployment schedule alpha",
                    "tags": ["deploy", "backend"],
                    "path": "ops/phoenix/runbook.md",
                    "valid_from": "2026-06-01T00:00:00Z",
                    "valid_until": "2026-07-01T00:00:00Z",
                }
            )
            r_b = store.remember(
                {
                    "body": "Phoenix deployment schedule beta",
                    "tags": ["deploy"],
                    "path": "docs/phoenix/notes.md",
                    "valid_from": "2026-07-01T00:00:00Z",
                    "valid_until": "2026-09-01T00:00:00Z",
                }
            )
            id_a, id_b = r_a["identifier"], r_b["identifier"]

        # 1. Half-open [valid_from, valid_until) at exact valid_from -> m_a included
        res_start = store.recall({"query": "Phoenix", "valid_at": "2026-06-01T00:00:00Z"})
        ids_start = {r["memory"]["identifier"] for r in res_start.get("results", [])}
        if id_a not in ids_start:
            return "FAIL", f"valid_at == valid_from should include m_a, got {ids_start}"
        if id_b in ids_start:
            return "FAIL", "valid_at before valid_from should exclude m_b"
        if id_c in ids_start:
            return "FAIL", "risk=='flagged' memory leaked into recall"

        # 2. Half-open boundary valid_at == m_a.valid_until == m_b.valid_from -> m_a EXCLUDED, m_b INCLUDED
        res_boundary = store.recall({"query": "Phoenix", "valid_at": "2026-07-01T00:00:00Z"})
        ids_boundary = {r["memory"]["identifier"] for r in res_boundary.get("results", [])}
        if id_a in ids_boundary:
            return "FAIL", "valid_at == valid_until MUST exclude m_a (half-open interval)"
        if id_b not in ids_boundary:
            return "FAIL", "valid_at == valid_from MUST include m_b"

        # 3. tags AND semantics
        res_tags = store.recall(
            {"query": "Phoenix", "tags": ["deploy", "backend"], "valid_at": "2026-06-15T00:00:00Z"}
        )
        ids_tags = {r["memory"]["identifier"] for r in res_tags.get("results", [])}
        if ids_tags != {id_a}:
            return "FAIL", f"tags AND filter mismatch: expected {{{id_a}}}, got {ids_tags}"

        # 4. path_prefix filter
        res_prefix = store.recall(
            {"query": "Phoenix", "path_prefix": "ops/phoenix/", "valid_at": "2026-06-15T00:00:00Z"}
        )
        ids_prefix = {r["memory"]["identifier"] for r in res_prefix.get("results", [])}
        if ids_prefix != {id_a}:
            return "FAIL", f"path_prefix filter mismatch: expected {{{id_a}}}, got {ids_prefix}"

        # 5. created_after / created_before (only when timestamps were controlled via import)
        if cap["inline_exchange"]:
            res_created = store.recall(
                {
                    "query": "Phoenix",
                    "created_after": "2026-07-15T00:00:00Z",
                    "created_before": "2026-08-15T00:00:00Z",
                    "valid_at": "2026-08-05T00:00:00Z",
                }
            )
            ids_created = {r["memory"]["identifier"] for r in res_created.get("results", [])}
            if ids_created != {id_b}:
                return "FAIL", f"created_after/created_before filter mismatch: got {ids_created}"

        return (
            "PASS",
            "recall filters verified (tags AND, path_prefix, created window, half-open [valid_from, valid_until))",
        )


def _check_rt_08(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["lookup"]:
        return "N/A", "Store does not support runtime lookup"
    with _open_store(store_factory) as store:
        # 1. Unknown identifier -> {"error": "not_found"}
        unknown_lu = store.lookup({"identifier": _new_uuid()})
        if unknown_lu != {"error": "not_found"}:
            return "FAIL", f"Unknown lookup expected {{'error': 'not_found'}}, got {unknown_lu!r}"

        if not cap["remember"] and not cap["inline_exchange"]:
            # Passive-only store without remember/exchange: unknown lookup check succeeded
            return "PASS", "lookup returns not_found for unknown identifier (passive-only surface)"

        # 2. Expired memory MUST NOT be filtered by lookup
        if cap["remember"]:
            r_exp = store.remember(
                {
                    "body": "Historical expired policy",
                    "valid_from": "2020-01-01T00:00:00Z",
                    "valid_until": "2020-02-01T00:00:00Z",
                }
            )
            exp_id, exp_rev1 = r_exp["identifier"], r_exp["rev"]
            lu_exp = store.lookup({"identifier": exp_id})
            if (
                not lu_exp.get("results")
                or lu_exp["results"][0]["memory"]["body"] != "Historical expired policy"
            ):
                return "FAIL", f"lookup filtered out expired memory: {lu_exp!r}"

            # 3. Exact pinned historical rev + multi-head lookup
            r_a = store.remember(
                {"identifier": exp_id, "supersedes": [exp_rev1], "body": "Branch A"}
            )
            r_b = store.remember(
                {"identifier": exp_id, "supersedes": [exp_rev1], "body": "Branch B"}
            )
            lu_old = store.lookup({"identifier": exp_id, "rev": exp_rev1})
            if not lu_old.get("results") or lu_old["results"][0]["memory"]["rev"] != exp_rev1:
                return "FAIL", f"lookup(id, rev=old) failed to return pinned revision: {lu_old!r}"

            lu_heads = store.lookup({"identifier": exp_id})
            head_revs = {item["memory"]["rev"] for item in lu_heads.get("results", [])}
            if head_revs != {r_a["rev"], r_b["rev"]}:
                return (
                    "FAIL",
                    f"Multi-head lookup mismatch: expected {{{r_a['rev']}, {r_b['rev']}}}, got {head_revs}",
                )
            if not all(item.get("conflict") for item in lu_heads["results"]):
                return "FAIL", "Multi-head lookup missing conflict id on head results"

            # 4. Unauthorized lookup -> indistinguishable not_found
            if cap["has_permission_knobs"]:
                _set_store_attr(store, "readable_spaces", {"user:outsider": set()})
                unauth_lu = store.lookup({"identifier": exp_id}, principal="user:outsider")
                if unauth_lu != {"error": "not_found"}:
                    return (
                        "FAIL",
                        f"Unauthorized lookup must return indistinguishable not_found, got {unauth_lu!r}",
                    )

            # 5. Queued write -> unavailable (if supported)
            q_resp = store.remember({"body": "Async queued memory", "queue_async": True})
            if q_resp.get("receipt", {}).get("outcome") == "queued":
                lu_q = store.lookup({"identifier": q_resp["identifier"]})
                if lu_q != {"error": "unavailable"}:
                    return "FAIL", f"lookup on queued memory expected unavailable, got {lu_q!r}"

        # 6. Unfetched stub -> unavailable
        if cap["inline_exchange"]:
            stub_id = _new_uuid()
            stub_mem = _make_memory(
                identifier=stub_id,
                rev="r-stub",
                origin=getattr(store, "origin", "store:rt-08"),
                body="Unfetched stub summary",
                stub=True,
                body_uri="references/unfetched.bin",
            )
            store.import_inline(
                build_inline_export(
                    origin=getattr(store, "origin", "store:rt-08"),
                    tombstones=[],
                    memories=[stub_mem],
                )
            )
            lu_stub = store.lookup({"identifier": stub_id})
            if lu_stub != {"error": "unavailable"}:
                return "FAIL", f"lookup on unfetched stub expected unavailable, got {lu_stub!r}"

        return (
            "PASS",
            "lookup verified: exact rev, multi-head, indistinguishable not_found, unavailable, no validity filter",
        )


def _check_rt_09(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["forget"] or not cap["remember"]:
        return "N/A", "Store does not support runtime forget + remember"
    with _open_store(store_factory) as store:
        # 1. Invalid reason rejected
        r1 = store.remember({"body": "Memory to forget"})
        uid = r1["identifier"]
        bad_reason = store.forget({"identifier": uid, "reason": "arbitrary_free_text"})
        if (
            bad_reason.get("receipt", {}).get("outcome") != "rejected"
            or bad_reason.get("receipt", {}).get("reason") != "invalid"
        ):
            return "FAIL", f"Invalid forget reason was not rejected: {bad_reason!r}"

        # 2. Unknown / unreadable identifier -> rejected with reason: not_found
        unk = store.forget({"identifier": _new_uuid(), "reason": "user_request"})
        if (
            unk.get("receipt", {}).get("outcome") != "rejected"
            or unk.get("receipt", {}).get("reason") != "not_found"
        ):
            return "FAIL", f"Unknown forget expected reason=not_found, got {unk!r}"

        # 3. Readable without forget permission -> forbidden; unreadable -> not_found
        if cap["has_permission_knobs"]:
            _set_store_attr(
                store,
                "principal_permissions",
                {
                    "user:default": {"read", "write", "forget", "share"},
                    "user:reader_only": {"read"},
                },
            )
            _set_store_attr(
                store,
                "readable_spaces",
                {
                    "user:outsider": set(),
                },
            )
            forb = store.forget(
                {"identifier": uid, "reason": "user_request"},
                principal="user:reader_only",
            )
            if (
                forb.get("receipt", {}).get("outcome") != "rejected"
                or forb.get("receipt", {}).get("reason") != "forbidden"
            ):
                return "FAIL", f"Readable-without-forget expected reason=forbidden, got {forb!r}"

            unreadable = store.forget(
                {"identifier": uid, "reason": "user_request"},
                principal="user:outsider",
            )
            if (
                unreadable.get("receipt", {}).get("outcome") != "rejected"
                or unreadable.get("receipt", {}).get("reason") != "not_found"
            ):
                return "FAIL", f"Unreadable forget expected reason=not_found, got {unreadable!r}"

        # 4. Idempotent full forget
        fg1 = store.forget({"identifier": uid, "reason": "user_request"})
        fg2 = store.forget({"identifier": uid, "reason": "user_request"})
        if (
            fg1.get("receipt", {}).get("outcome") != "forgotten"
            or fg2.get("receipt", {}).get("outcome") != "forgotten"
        ):
            return "FAIL", f"Forget was not idempotent: {fg1!r} / {fg2!r}"

        # 5. Revision-level forget non-rollback (RUNTIME.md:191) + Issue #60 fresh-store snapshot check
        m1 = store.remember({"body": "Revision one non-rollback token zephyr77"})
        mid, mr1 = m1["identifier"], m1["rev"]
        m2 = store.remember(
            {"identifier": mid, "supersedes": [mr1], "body": "Revision two head token zephyr77"}
        )
        mr2 = m2["rev"]

        fg_rev = store.forget({"identifier": mid, "rev": mr2, "reason": "error"})
        if fg_rev.get("receipt", {}).get("outcome") != "forgotten":
            return "FAIL", f"Revision-level forget failed: {fg_rev!r}"

        # Must NOT roll back to r1!
        if cap["recall"]:
            rc = store.recall({"query": "zephyr77"})
            if any(item["memory"]["identifier"] == mid for item in rc.get("results", [])):
                return "FAIL", "Revision-level forget of head rolled back r1 into recall"
        if cap["lookup"]:
            if store.lookup({"identifier": mid}) != {"error": "not_found"}:
                return (
                    "FAIL",
                    "lookup(head) after head-rev forget must return not_found (no rollback)",
                )
            if store.lookup({"identifier": mid, "rev": mr2}) != {"error": "not_found"}:
                return "FAIL", "lookup(forgotten rev) must return not_found"
            lu_r1 = store.lookup({"identifier": mid, "rev": mr1})
            if not lu_r1.get("results") or lu_r1["results"][0]["memory"]["rev"] != mr1:
                return (
                    "FAIL",
                    f"Non-forgotten earlier revision r1 should remain pinned-readable: {lu_r1!r}",
                )

        # Issue #60 fresh-store snapshot check
        if cap["inline_exchange"]:
            snap_mems, _, snap_payload = _export_memories(store, selection="snapshot")
            if _find_by_id(snap_mems, mid):
                return (
                    "FAIL",
                    "Issue #60: snapshot export included r1 after sole head r2 was forgotten",
                )
            with _open_store(store_factory) as fresh:
                fresh.import_inline(snap_payload)
                if cap["lookup"] and fresh.lookup({"identifier": mid}) != {"error": "not_found"}:
                    return "FAIL", "Issue #60: fresh store resurrected r1 from snapshot export"

            hist_mems, hist_tombs, _ = _export_memories(store, selection="history")
            if not any(m.get("identifier") == mid and m.get("rev") == mr1 for m in hist_mems):
                return "FAIL", "history export lost non-forgotten revision r1"
            if not any(t.get("identifier") == mid and t.get("rev") == mr2 for t in hist_tombs):
                return "FAIL", "history export missing revision tombstone for r2"

        return (
            "PASS",
            "forget verified: reason enum, not_found vs forbidden, idempotency, non-rollback, Issue #60 snapshot",
        )


# ---------------------------------------------------------------------------
# Group 5: Passive Profile (RUNTIME.md §4.6)
# ---------------------------------------------------------------------------


def _check_pas_01(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["observe"]:
        return "N/A", "Store does not support passive observe"
    with _open_store(store_factory) as store:
        session = {
            "session_id": "sess-pas-01",
            "user_id": "user:alice",
            "agent_id": "agent:assistant",
            "origin": getattr(store, "origin", "store:pas-01"),
            "consent": "explicit",
        }
        # Small-talk turn should return None cleanly
        ret_small = store.observe({"role": "user", "content": "Hello!"}, session)
        if ret_small is not None:
            return "FAIL", f"observe MUST return None (non-blocking), got {ret_small!r}"

        # Preference turn should return None and persist side-effect memory
        ret_pref = store.observe(
            {"role": "user", "content": "I prefer concise TypeScript examples with strict typing."},
            session,
        )
        if ret_pref is not None:
            return "FAIL", f"observe MUST return None, got {ret_pref!r}"

        if cap["recall"]:
            rc = store.recall({"query": "TypeScript strict typing"}, principal="agent:assistant")
            if not rc.get("results"):
                return "FAIL", "observe did not save preference turn as side-effect memory"
        elif cap["inline_exchange"]:
            mems, _, _ = _export_memories(store)
            if not any("TypeScript" in m.get("body", "") for m in mems):
                return "FAIL", "observe did not persist preference turn"

        return (
            "PASS",
            "observe returned None (non-blocking) and captured preference turn as side effect",
        )


def _check_pas_02(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["decorate"]:
        return "N/A", "Store does not support passive decorate"
    turn = {"role": "user", "content": "Remind me about our deployment cadence."}
    session = {
        "session_id": "sess-pas-02",
        "user_id": "user:alice",
        "agent_id": "agent:assistant",
        "origin": "store:pas-02",
    }

    # 1. Timeout fail-open
    with _open_store(store_factory) as store:
        if cap["remember"]:
            store.remember({"body": "Deployment cadence is every Tuesday morning."})
        if cap["has_decorate_fault_knobs"]:
            _set_store_attr(store, "decorate_delay_ms", 60.0)
            dec_timeout = store.decorate(turn, session, deadline_ms=5.0)
            if dec_timeout.get("turn") != turn or dec_timeout.get("memories") != []:
                return "FAIL", f"decorate did not fail open on timeout: {dec_timeout!r}"
        else:
            # Best-effort tight deadline check for external adapters without fault knobs
            dec_tight = store.decorate(turn, session, deadline_ms=0.001)
            if dec_tight.get("turn") != turn or not isinstance(dec_tight.get("memories"), list):
                return "FAIL", f"decorate violated DecoratedTurn shape: {dec_tight!r}"

    # 2. Backend error fail-open
    with _open_store(store_factory) as store:
        if cap["has_decorate_fault_knobs"]:
            _set_store_attr(store, "decorate_error", True)
            dec_err = store.decorate(turn, session, deadline_ms=50.0)
            if dec_err.get("turn") != turn or dec_err.get("memories") != []:
                return "FAIL", f"decorate did not fail open on backend error: {dec_err!r}"

    return "PASS", "decorate fails open on timeout and backend error, leaving turn unchanged"


def _check_pas_03(store_factory: Callable[[], Any], cap: dict[str, Any]) -> tuple[CheckStatus, str]:
    if not cap["decorate"]:
        return "N/A", "Store does not support passive decorate"
    if not cap["recall"]:
        return "N/A", "Store does not expose recall to verify decorate subset invariant"
    with _open_store(store_factory) as store:
        principal = "agent:assistant"
        session = {
            "session_id": "sess-pas-03",
            "user_id": "user:alice",
            "agent_id": principal,
            "origin": getattr(store, "origin", "store:pas-03"),
        }
        if cap["remember"]:
            r_live = store.remember(
                {"body": "Project northwind uses PostgreSQL 17."},
                principal=principal,
            )
            r_gone = store.remember(
                {"body": "Project northwind old secret to forget."},
                principal=principal,
            )
            r_expired = store.remember(
                {
                    "body": "Project northwind expired 2020 rule.",
                    "valid_from": "2020-01-01T00:00:00Z",
                    "valid_until": "2020-06-01T00:00:00Z",
                },
                principal=principal,
            )
            if cap["forget"]:
                store.forget({"identifier": r_gone["identifier"], "reason": "user_request"})
            gone_id = r_gone["identifier"]
            exp_id = r_expired["identifier"]
            live_id = r_live["identifier"]
        else:
            gone_id = exp_id = live_id = ""

        turn = {"role": "user", "content": "What database does project northwind use?"}
        dec = store.decorate(turn, session, deadline_ms=200.0)
        if dec.get("turn") != turn:
            return "FAIL", "decorate mutated original turn"

        recall_res = store.recall({"query": turn["content"], "limit": 100}, principal=principal)
        recall_pairs = {
            (item["memory"]["identifier"], item["memory"]["rev"])
            for item in recall_res.get("results", [])
        }
        for entry in dec.get("memories", []):
            mem = entry.get("memory", {})
            pair = (mem.get("identifier"), mem.get("rev"))
            if pair not in recall_pairs:
                return "FAIL", f"decorate returned memory not in recall subset: {pair}"
            if mem.get("identifier") in {gone_id, exp_id}:
                return "FAIL", "decorate leaked forgotten or expired memory"
            leaked = WITHHELD_ON_READ.intersection(mem.keys())
            if leaked:
                return "FAIL", f"decorate leaked withheld fields: {sorted(leaked)}"
            if not isinstance(entry.get("reason"), str) or not entry["reason"]:
                return "FAIL", f"decorate entry missing non-empty reason string: {entry!r}"

        if live_id and not any(
            e["memory"]["identifier"] == live_id for e in dec.get("memories", [])
        ):
            return "FAIL", "decorate failed to surface relevant active memory"

        return "PASS", "decorate returns strict subset of recall with reason strings and zero leaks"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


_CHECKS: list[
    tuple[str, str, str, Callable[[Callable[[], Any], dict[str, Any]], tuple[CheckStatus, str]]]
] = [
    # Minimal profile
    ("MIN-01", "minimal", "Required fields & schema validity", _check_min_01),
    ("MIN-02", "minimal", "Lowercase RFC 9562 UUID & exact UTF-8 equality", _check_min_02),
    ("MIN-03", "minimal", "Unknown extension field preservation", _check_min_03),
    ("MIN-04", "minimal", "Distinct evidence vs links verbatim preservation", _check_min_04),
    ("MIN-05", "minimal", "Dangling links kept & marked dangling=true", _check_min_05),
    ("MIN-06", "minimal", "Tombstone privacy & anti-resurrection", _check_min_06),
    (
        "MIN-07",
        "minimal",
        "Inline spec_flat & runtime_nested shapes (tombstones first)",
        _check_min_07,
    ),
    ("MIN-08", "minimal", "Bundle streaming interchange (dir/tar/zip)", _check_min_08),
    ("MIN-09", "minimal", "ZipSlip & stub body_uri path-traversal rejection", _check_min_09),
    ("MIN-10", "minimal", "Partial selection import non-deletion", _check_min_10),
    (
        "MIN-11",
        "minimal",
        "Idempotent re-import & checksum-conflict rejection (SPEC.md:362)",
        _check_min_11,
    ),
    # Audit profile
    (
        "AUD-01",
        "audit",
        "SPEC.md:60 SHA-256 checksum (shortest decimal, base64, stub)",
        _check_aud_01,
    ),
    ("AUD-02", "audit", "Proposed I-3b accountable human validation", _check_aud_02),
    ("AUD-03", "audit", "Lineage reconstruction via links and evidence", _check_aud_03),
    ("AUD-04", "audit", "shared_memory multi-hop access.imported RFC 8785 checksum", _check_aud_04),
    # Markdown profile
    ("MD-01", "markdown", "U-15 plain .md derivation & stable write-back", _check_md_01),
    ("MD-02", "markdown", "Non-.md sidecar & frontmatter-over-sidecar precedence", _check_md_02),
    ("MD-03", "markdown", "Root MEMORY.md index presence", _check_md_03),
    ("MD-04", "markdown", "Markdown body byte exactness", _check_md_04),
    ("MD-05", "markdown", "memory.path traversal guard & opaque rev ledger safety", _check_md_05),
    # Runtime profile
    (
        "RT-01",
        "runtime",
        "remember bare-string shorthand & receipts (created/updated/branched/rejected)",
        _check_rt_01,
    ),
    ("RT-02", "runtime", "Principal-scoped idempotency_key", _check_rt_02),
    ("RT-03", "runtime", "Trust boundary under system_fields='ignore'", _check_rt_03),
    ("RT-04", "runtime", "Trust boundary under system_fields='reject'", _check_rt_04),
    ("RT-05", "runtime", "Credential guard (SPEC.md:317)", _check_rt_05),
    (
        "RT-06",
        "runtime",
        "Withheld read fields (scope/access/checksum never returned)",
        _check_rt_06,
    ),
    (
        "RT-07",
        "runtime",
        "recall filters (tags AND, path_prefix, created window, half-open valid_at)",
        _check_rt_07,
    ),
    (
        "RT-08",
        "runtime",
        "lookup exact/multi-head/not_found/unavailable/no validity filter",
        _check_rt_08,
    ),
    (
        "RT-09",
        "runtime",
        "forget reason enum, not_found vs forbidden, non-rollback & Issue #60 snapshot",
        _check_rt_09,
    ),
    # Passive profile
    ("PAS-01", "passive", "observe non-blocking side-effect capture", _check_pas_01),
    ("PAS-02", "passive", "decorate fail-open on timeout and backend error", _check_pas_02),
    ("PAS-03", "passive", "decorate strict subset of recall invariant", _check_pas_03),
]


def run_conformance_suite(
    store_factory: Callable[[], Any],
    *,
    store_name: str,
    capabilities_override: dict[str, Any] | None = None,
) -> ConformanceReport:
    """Execute the capability-gated OMP v0.6.1 / RUNTIME v0.1 conformance suite."""
    with _open_store(store_factory) as probe:
        cap = _detect_capabilities(probe, capabilities_override=capabilities_override)

    results: list[CheckResult] = []
    for check_id, profile, name, fn in _CHECKS:
        results.append(_run_check(check_id, profile, name, lambda f=fn: f(store_factory, cap)))

    summary_by_profile: dict[str, dict[str, int]] = {
        p: {"passed": 0, "failed": 0, "na": 0} for p in PROFILES
    }
    passed = failed = na = 0
    for res in results:
        bucket = summary_by_profile.setdefault(res.profile, {"passed": 0, "failed": 0, "na": 0})
        if res.status == "PASS":
            passed += 1
            bucket["passed"] += 1
        elif res.status == "FAIL":
            failed += 1
            bucket["failed"] += 1
        else:
            na += 1
            bucket["na"] += 1

    return ConformanceReport(
        store_name=store_name,
        passed=passed,
        failed=failed,
        na=na,
        checks=results,
        summary_by_profile=summary_by_profile,
    )
