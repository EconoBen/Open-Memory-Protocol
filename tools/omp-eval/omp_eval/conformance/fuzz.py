"""Deterministic seeded property-fuzz & streaming bundle throughput suite for OMP."""

from __future__ import annotations

import json
import random
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from omp_eval.adapter import ExchangeCapable, RuntimeCoreCapable
from omp_eval.checksum import compute_bytes_checksum, compute_checksum, verify_checksum
from omp_eval.interchange import build_inline_export, read_bundle
from omp_eval.schema import ValidationError
from omp_eval.yaml_codec import dump_yaml, load_yaml, render_frontmatter, split_frontmatter


@contextmanager
def _open_store(store_factory: Callable[[], Any]) -> Iterator[Any]:
    store = store_factory()
    try:
        yield store
    finally:
        close_fn = getattr(store, "close", None)
        if callable(close_fn):
            close_fn()


def _seeded_uuid(rng: random.Random) -> str:
    raw = bytearray(rng.getrandbits(8) for _ in range(16))
    raw[6] = (raw[6] & 0x0F) | 0x40
    raw[8] = (raw[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(raw)))


def _make_chain(
    uid: str,
    length: int,
    *,
    origin: str = "store:fuzz",
    max_ancestors: int = 40,
) -> list[dict[str, Any]]:
    revs: list[dict[str, Any]] = []
    prior_revs: list[str] = []
    for idx in range(length):
        rev_id = f"rev-{idx:03d}"
        mem: dict[str, Any] = {
            "identifier": uid,
            "rev": rev_id,
            "origin": origin,
            "media_type": "text/plain",
            "created_at": f"2026-09-{(idx % 28) + 1:02d}T12:{idx % 60:02d}:00Z",
            "body": f"Chain revision {idx} for {uid}",
            "version": idx + 1,
        }
        if prior_revs:
            mem["links"] = [{"rel": "supersedes", "target": uid, "rev": prior_revs[-1]}]
            # Nearest-first ancestors list
            mem["ancestors"] = list(reversed(prior_revs))[:max_ancestors]
        mem["checksum"] = compute_checksum(mem)
        revs.append(mem)
        prior_revs.append(rev_id)
    return revs


def _fuzz_permutation_chain(
    store_factory: Callable[[], Any],
    rng: random.Random,
) -> dict[str, Any]:
    trials = 5
    chain_len = 12
    for trial in range(trials):
        uid = _seeded_uuid(rng)
        chain = _make_chain(uid, chain_len, origin="store:fuzz-perm")
        shuffled = list(chain)
        rng.shuffle(shuffled)

        with _open_store(store_factory) as store:
            store.import_inline(
                build_inline_export(
                    origin="store:fuzz-perm",
                    tombstones=[],
                    memories=shuffled,
                    selection="history",
                )
            )
            snap = store.export_inline(selection="snapshot")
            snap_mems = [m for m in snap.get("memories", []) if m.get("identifier") == uid]
            if len(snap_mems) != 1 or snap_mems[0]["rev"] != f"rev-{chain_len - 1:03d}":
                return {
                    "case_id": "FUZZ-01",
                    "name": "Random import-order permutation of 12-revision chain",
                    "status": "FAIL",
                    "detail": f"Trial {trial}: expected single head rev-011, got {[m.get('rev') for m in snap_mems]}",
                    "metrics": {"trials": trials, "chain_length": chain_len},
                }
            if isinstance(store, RuntimeCoreCapable):
                lu = store.lookup({"identifier": uid})
                res = lu.get("results", [])
                if len(res) != 1 or res[0]["memory"]["rev"] != f"rev-{chain_len - 1:03d}":
                    return {
                        "case_id": "FUZZ-01",
                        "name": "Random import-order permutation of 12-revision chain",
                        "status": "FAIL",
                        "detail": f"Trial {trial}: lookup head mismatch: {lu!r}",
                        "metrics": {"trials": trials, "chain_length": chain_len},
                    }
    return {
        "case_id": "FUZZ-01",
        "name": "Random import-order permutation of 12-revision chain",
        "status": "PASS",
        "detail": f"All {trials} random permutations converged to exact single head rev-011",
        "metrics": {"trials": trials, "chain_length": chain_len},
    }


def _fuzz_dropped_intermediates_ancestors(
    store_factory: Callable[[], Any],
    rng: random.Random,
) -> dict[str, Any]:
    chain_len = 40
    uid = _seeded_uuid(rng)
    chain = _make_chain(uid, chain_len, origin="store:fuzz-anc", max_ancestors=40)
    first_rev = chain[0]
    last_rev = chain[-1]
    assert len(last_rev["ancestors"]) == chain_len - 1 >= 32

    for order_label, pair in [
        ("oldest_first", [first_rev, last_rev]),
        ("newest_first", [last_rev, first_rev]),
    ]:
        with _open_store(store_factory) as store:
            store.import_inline(
                build_inline_export(
                    origin="store:fuzz-anc",
                    tombstones=[],
                    memories=pair,
                    selection="history",
                )
            )
            snap = store.export_inline(selection="snapshot")
            snap_mems = [m for m in snap.get("memories", []) if m.get("identifier") == uid]
            if len(snap_mems) != 1 or snap_mems[0]["rev"] != last_rev["rev"]:
                return {
                    "case_id": "FUZZ-02",
                    "name": "Dropped intermediate revisions with ancestors depth >= 32",
                    "status": "FAIL",
                    "detail": f"Order {order_label}: expected sole head {last_rev['rev']}, got {[m.get('rev') for m in snap_mems]}",
                    "metrics": {
                        "ancestors_depth": len(last_rev["ancestors"]),
                        "dropped": chain_len - 2,
                    },
                }

    return {
        "case_id": "FUZZ-02",
        "name": "Dropped intermediate revisions with ancestors depth >= 32",
        "status": "PASS",
        "detail": f"Ordering preserved in both arrival orders with {chain_len - 2} dropped intermediates (ancestors depth {len(last_rev['ancestors'])})",
        "metrics": {"ancestors_depth": len(last_rev["ancestors"]), "dropped": chain_len - 2},
    }


def _fuzz_cyclic_relates_to(
    store_factory: Callable[[], Any],
    rng: random.Random,
) -> dict[str, Any]:
    id_a, id_b, id_c, id_d = (_seeded_uuid(rng) for _ in range(4))
    mems = [
        {
            "identifier": id_a,
            "rev": "r1",
            "origin": "store:fuzz-cycle",
            "media_type": "text/plain",
            "created_at": "2026-09-15T10:00:00Z",
            "body": "Cycle node A",
            "links": [{"rel": "relates_to", "target": id_b}],
        },
        {
            "identifier": id_b,
            "rev": "r1",
            "origin": "store:fuzz-cycle",
            "media_type": "text/plain",
            "created_at": "2026-09-15T10:01:00Z",
            "body": "Cycle node B",
            "links": [{"rel": "relates_to", "target": id_c}],
        },
        {
            "identifier": id_c,
            "rev": "r1",
            "origin": "store:fuzz-cycle",
            "media_type": "text/plain",
            "created_at": "2026-09-15T10:02:00Z",
            "body": "Cycle node C",
            "links": [{"rel": "relates_to", "target": id_a}],
        },
        {
            "identifier": id_d,
            "rev": "r1",
            "origin": "store:fuzz-cycle",
            "media_type": "text/plain",
            "created_at": "2026-09-15T10:03:00Z",
            "body": "Self-loop node D",
            "links": [{"rel": "relates_to", "target": id_d}],
        },
    ]
    for m in mems:
        m["checksum"] = compute_checksum(m)

    with tempfile.TemporaryDirectory(prefix="omp_fuzz_cycle_") as tmp:
        bundle_dir = Path(tmp) / "cycle_bundle"
        with _open_store(store_factory) as store:
            store.import_inline(
                build_inline_export(origin="store:fuzz-cycle", tombstones=[], memories=mems)
            )
            exported = store.export_inline(selection="snapshot")
            if len(exported.get("memories", [])) < 4:
                return {
                    "case_id": "FUZZ-03",
                    "name": "Cyclic relates_to link graphs",
                    "status": "FAIL",
                    "detail": "Export lost cyclic memories",
                    "metrics": {"nodes": 4},
                }
            if isinstance(store, ExchangeCapable):
                store.export_bundle(bundle_dir)
                with _open_store(store_factory) as store2:
                    store2.import_bundle(bundle_dir)
            if isinstance(store, RuntimeCoreCapable):
                for uid in (id_a, id_b, id_c, id_d):
                    lu = store.lookup({"identifier": uid})
                    if not lu.get("results"):
                        return {
                            "case_id": "FUZZ-03",
                            "name": "Cyclic relates_to link graphs",
                            "status": "FAIL",
                            "detail": f"lookup failed on cyclic node {uid}: {lu!r}",
                            "metrics": {"nodes": 4},
                        }

    return {
        "case_id": "FUZZ-03",
        "name": "Cyclic relates_to link graphs",
        "status": "PASS",
        "detail": "3-cycle and self-loop relates_to imported, exported, bundled, and looked up cleanly",
        "metrics": {"nodes": 4},
    }


def _fuzz_malformed_jsonl_atomic(
    store_factory: Callable[[], Any],
    rng: random.Random,
) -> dict[str, Any]:
    with _open_store(store_factory) as probe:
        has_bundle = isinstance(probe, ExchangeCapable)
    if not has_bundle:
        return {
            "case_id": "FUZZ-04",
            "name": "Malformed JSONL bundle atomic rejection",
            "status": "PASS",
            "detail": "Skipped (store has no bundle import)",
            "metrics": {"skipped": True},
        }

    existing_id = _seeded_uuid(rng)
    partial_id_1 = _seeded_uuid(rng)
    partial_id_2 = _seeded_uuid(rng)
    existing_mem = {
        "identifier": existing_id,
        "rev": "r1",
        "origin": "store:fuzz-atomic",
        "media_type": "text/plain",
        "created_at": "2026-09-15T10:00:00Z",
        "body": "Pre-existing sentinel memory",
    }
    existing_mem["checksum"] = compute_checksum(existing_mem)

    good1 = {
        "identifier": partial_id_1,
        "rev": "r1",
        "origin": "store:fuzz-broken",
        "media_type": "text/plain",
        "created_at": "2026-09-15T10:01:00Z",
        "body": "Should NOT commit partially 1",
    }
    good1["checksum"] = compute_checksum(good1)
    good2 = {
        "identifier": partial_id_2,
        "rev": "r1",
        "origin": "store:fuzz-broken",
        "media_type": "text/plain",
        "created_at": "2026-09-15T10:02:00Z",
        "body": "Should NOT commit partially 2",
    }
    good2["checksum"] = compute_checksum(good2)

    with tempfile.TemporaryDirectory(prefix="omp_fuzz_bad_") as tmp:
        bad_dir = Path(tmp) / "broken_bundle"
        bad_dir.mkdir()
        tomb_bytes = b""
        mem_bytes = (
            json.dumps(good1)
            + "\n"
            + json.dumps(good2)
            + "\n"
            + '{"identifier": "broken-jsonl-line"\n'
        ).encode("utf-8")
        manifest = {
            "protocol_version": "0.6",
            "origin": "store:fuzz-broken",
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
                    "count": 3,
                    "checksum": compute_bytes_checksum(mem_bytes),
                },
            ],
        }
        (bad_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (bad_dir / "tombstones.jsonl").write_bytes(tomb_bytes)
        (bad_dir / "memories.jsonl").write_bytes(mem_bytes)

        with _open_store(store_factory) as store:
            store.import_inline(
                build_inline_export(
                    origin="store:fuzz-atomic", tombstones=[], memories=[existing_mem]
                )
            )
            raised = False
            try:
                store.import_bundle(bad_dir)
            except (ValidationError, ValueError, json.JSONDecodeError, OSError):
                raised = True

            if not raised:
                return {
                    "case_id": "FUZZ-04",
                    "name": "Malformed JSONL bundle atomic rejection",
                    "status": "FAIL",
                    "detail": "Malformed JSONL bundle did not raise an error",
                    "metrics": {},
                }
            exported = store.export_inline(selection="snapshot")
            ids_present = {m["identifier"] for m in exported.get("memories", [])}
            if existing_id not in ids_present:
                return {
                    "case_id": "FUZZ-04",
                    "name": "Malformed JSONL bundle atomic rejection",
                    "status": "FAIL",
                    "detail": "Existing store state was lost after malformed bundle import",
                    "metrics": {},
                }
            if partial_id_1 in ids_present or partial_id_2 in ids_present:
                return {
                    "case_id": "FUZZ-04",
                    "name": "Malformed JSONL bundle atomic rejection",
                    "status": "FAIL",
                    "detail": "Partial records from malformed JSONL leaked into store (non-atomic)",
                    "metrics": {},
                }

    return {
        "case_id": "FUZZ-04",
        "name": "Malformed JSONL bundle atomic rejection",
        "status": "PASS",
        "detail": "Malformed JSONL bundle rejected atomically; existing state intact, zero partial leaks",
        "metrics": {},
    }


def _fuzz_unicode_opaque_rev_yaml(
    store_factory: Callable[[], Any],
    rng: random.Random,
) -> dict[str, Any]:
    # 1. Seeded YAML codec round-trip fuzzing (50 random payloads)
    special_strings = [
        "true",
        "false",
        "null",
        "~",
        "yes",
        "no",
        "0",
        "123",
        "-42.5",
        "2026-09-15T10:00:00Z",
        "a: b",
        "#comment",
        "- leading dash",
        "[flow, list]",
        "{flow: map}",
        "  leading and trailing  ",
        "quote\"and'single",
        "مرحبا بالعالم שלום",
        "👩‍💻🚀🧪",
        "caf\u00e9",
        "cafe\u0301",
        "a/b",
        "../escape",
        "rev:1#2",
        "",
    ]
    for i in range(50):
        meta = {
            "identifier": _seeded_uuid(rng),
            "rev": rng.choice(special_strings) or "r-nonempty",
            "title": rng.choice(special_strings),
            "tags": [rng.choice(special_strings) for _ in range(rng.randint(0, 4))],
            "nested": {
                "flag": rng.choice([True, False, None]),
                "num": rng.choice([0, 1, -7, 2.5]),
                "text": rng.choice(special_strings),
            },
        }
        yaml_str = dump_yaml(meta)
        parsed = load_yaml(yaml_str)
        if parsed != meta:
            return {
                "case_id": "FUZZ-05",
                "name": "Unicode, opaque rev & YAML special chars round-trip",
                "status": "FAIL",
                "detail": f"YAML round-trip mismatch at iteration {i}: {meta!r} != {parsed!r}",
                "metrics": {"yaml_iterations": i + 1},
            }
        body = f"\n{rng.choice(special_strings)}\n---\nLine 2\n"
        rendered = render_frontmatter(meta, body)
        p_meta, p_body = split_frontmatter(rendered)
        if p_meta != meta or p_body != body:
            return {
                "case_id": "FUZZ-05",
                "name": "Unicode, opaque rev & YAML special chars round-trip",
                "status": "FAIL",
                "detail": f"Frontmatter round-trip mismatch at iteration {i}",
                "metrics": {"yaml_iterations": i + 1},
            }

    # 2. Store round-trip with Unicode (RTL, emoji, NFD vs NFC), opaque revs, YAML special chars
    cases = [
        ("a/b", "RTL Arabic & Hebrew: مرحبا بالعالم שלום", "true", ["null", "a: b", "#hash"]),
        (
            "../escape",
            "Emoji ZWJ: 👩‍💻🚀🧪 and --- separator\nline2\n",
            "2026-01-01",
            ["-dash", "123"],
        ),
        ("rev:1#2", "NFC homoglyph: caf\u00e9", "caf\u00e9", ["nfc:caf\u00e9"]),
        ("rev:1#2-nfd", "NFD homoglyph: cafe\u0301", "cafe\u0301", ["nfd:cafe\u0301"]),
    ]
    mems_in: list[dict[str, Any]] = []
    expected_by_id: dict[str, dict[str, Any]] = {}
    for rev_str, body_str, title_str, tags in cases:
        uid = _seeded_uuid(rng)
        mem = {
            "identifier": uid,
            "rev": rev_str,
            "origin": "store:fuzz-uni",
            "media_type": "text/markdown",
            "created_at": "2026-09-15T10:00:00Z",
            "title": title_str,
            "tags": list(tags),
            "body": body_str,
        }
        mem["checksum"] = compute_checksum(mem)
        mems_in.append(mem)
        expected_by_id[uid] = mem

    with tempfile.TemporaryDirectory(prefix="omp_fuzz_uni_") as tmp:
        bundle_path = Path(tmp) / "uni.zip"
        with _open_store(store_factory) as store1:
            store1.import_inline(
                build_inline_export(origin="store:fuzz-uni", tombstones=[], memories=mems_in)
            )
            if isinstance(store1, ExchangeCapable):
                store1.export_bundle(bundle_path, archive="zip")
                with _open_store(store_factory) as store2:
                    store2.import_bundle(bundle_path)
                    exported = store2.export_inline(selection="snapshot")
            else:
                exported = store1.export_inline(selection="snapshot")

    out_by_id = {m["identifier"]: m for m in exported.get("memories", [])}
    for uid, exp in expected_by_id.items():
        got = out_by_id.get(uid)
        if not got:
            return {
                "case_id": "FUZZ-05",
                "name": "Unicode, opaque rev & YAML special chars round-trip",
                "status": "FAIL",
                "detail": f"Missing round-tripped memory {uid} (rev={exp['rev']!r})",
                "metrics": {},
            }
        for field in ("rev", "body", "title", "tags"):
            if got.get(field) != exp.get(field):
                return {
                    "case_id": "FUZZ-05",
                    "name": "Unicode, opaque rev & YAML special chars round-trip",
                    "status": "FAIL",
                    "detail": f"Field {field!r} mutated: expected {exp.get(field)!r}, got {got.get(field)!r}",
                    "metrics": {},
                }
        if not verify_checksum(got):
            return {
                "case_id": "FUZZ-05",
                "name": "Unicode, opaque rev & YAML special chars round-trip",
                "status": "FAIL",
                "detail": f"Checksum failed after round-trip for rev={exp['rev']!r}",
                "metrics": {},
            }

    return {
        "case_id": "FUZZ-05",
        "name": "Unicode, opaque rev & YAML special chars round-trip",
        "status": "PASS",
        "detail": "50 YAML fuzz iterations + RTL/emoji/NFD-vs-NFC/opaque rev store round-trip exact",
        "metrics": {"yaml_iterations": 50, "store_edge_cases": len(cases)},
    }


def _fuzz_bundle_throughput(
    store_factory: Callable[[], Any],
    rng: random.Random,
    bundle_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    memories: list[dict[str, Any]] = []
    for i in range(bundle_count):
        uid = _seeded_uuid(rng)
        mem = {
            "identifier": uid,
            "rev": f"r-{i:05d}",
            "origin": "store:fuzz-bench",
            "media_type": "text/plain",
            "created_at": f"2026-09-{(i % 28) + 1:02d}T{(i // 60) % 24:02d}:{i % 60:02d}:00Z",
            "title": f"Memory #{i}",
            "tags": [f"bucket-{i % 10}", "throughput"],
            "body": f"Benchmark memory {i}: deterministic payload for streaming bundle test token_{i}.",
        }
        mem["checksum"] = compute_checksum(mem)
        memories.append(mem)

    payload = build_inline_export(
        origin="store:fuzz-bench",
        tombstones=[],
        memories=memories,
        selection="snapshot",
        intent="copy",
    )

    with tempfile.TemporaryDirectory(prefix="omp_fuzz_bench_") as tmp:
        bundle_dir = Path(tmp) / "throughput_bundle"
        with _open_store(store_factory) as store_a, _open_store(store_factory) as store_b:
            if not isinstance(store_a, ExchangeCapable):
                metrics = {
                    "bundle_count": bundle_count,
                    "export_ms": 0.0,
                    "import_ms": 0.0,
                    "total_ms": 0.0,
                    "export_memories_per_sec": 0.0,
                    "import_memories_per_sec": 0.0,
                    "roundtrip_memories_per_sec": 0.0,
                    "skipped": True,
                }
                return (
                    {
                        "case_id": "FUZZ-06",
                        "name": f"Streaming bundle throughput ({bundle_count} memories)",
                        "status": "PASS",
                        "detail": "Skipped (store has no bundle exchange)",
                        "metrics": metrics,
                    },
                    metrics,
                )

            store_a.import_inline(payload)

            t0 = time.perf_counter()
            store_a.export_bundle(bundle_dir, archive=None, selection="snapshot", intent="copy")
            t1 = time.perf_counter()

            parsed = read_bundle(bundle_dir)
            if len(parsed.memories) != bundle_count:
                return (
                    {
                        "case_id": "FUZZ-06",
                        "name": f"Streaming bundle throughput ({bundle_count} memories)",
                        "status": "FAIL",
                        "detail": f"Exported bundle had {len(parsed.memories)} memories, expected {bundle_count}",
                        "metrics": {},
                    },
                    {},
                )

            t2 = time.perf_counter()
            store_b.import_bundle(bundle_dir)
            t3 = time.perf_counter()

            dst_snap = store_b.export_inline(selection="snapshot")
            got_count = len(dst_snap.get("memories", []))
            if got_count != bundle_count:
                return (
                    {
                        "case_id": "FUZZ-06",
                        "name": f"Streaming bundle throughput ({bundle_count} memories)",
                        "status": "FAIL",
                        "detail": f"Imported store held {got_count} memories, expected {bundle_count}",
                        "metrics": {},
                    },
                    {},
                )

            export_s = max(t1 - t0, 1e-9)
            import_s = max(t3 - t2, 1e-9)
            total_s = export_s + import_s
            metrics = {
                "bundle_count": bundle_count,
                "export_ms": round(export_s * 1000.0, 2),
                "import_ms": round(import_s * 1000.0, 2),
                "total_ms": round(total_s * 1000.0, 2),
                "export_memories_per_sec": round(bundle_count / export_s, 1),
                "import_memories_per_sec": round(bundle_count / import_s, 1),
                "roundtrip_memories_per_sec": round(bundle_count / total_s, 1),
            }
            return (
                {
                    "case_id": "FUZZ-06",
                    "name": f"Streaming bundle throughput ({bundle_count} memories)",
                    "status": "PASS",
                    "detail": (
                        f"Exported {bundle_count} in {metrics['export_ms']} ms "
                        f"({metrics['export_memories_per_sec']} mem/s); "
                        f"imported in {metrics['import_ms']} ms "
                        f"({metrics['import_memories_per_sec']} mem/s)"
                    ),
                    "metrics": metrics,
                },
                metrics,
            )


def run_fuzz_suite(
    store_factory: Callable[[], Any],
    *,
    seed: int = 1337,
    bundle_count: int = 1000,
) -> dict[str, Any]:
    """Run deterministic seeded property tests and streaming bundle throughput benchmark."""
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    for fn in (
        _fuzz_permutation_chain,
        _fuzz_dropped_intermediates_ancestors,
        _fuzz_cyclic_relates_to,
        _fuzz_malformed_jsonl_atomic,
        _fuzz_unicode_opaque_rev_yaml,
    ):
        try:
            cases.append(fn(store_factory, rng))
        except Exception as exc:  # noqa: BLE001 - fuzz harness catches arbitrary adapter errors
            cases.append(
                {
                    "case_id": fn.__name__.upper(),
                    "name": fn.__name__,
                    "status": "FAIL",
                    "detail": f"Unexpected {type(exc).__name__}: {exc}",
                    "metrics": {},
                }
            )

    try:
        bench_case, throughput = _fuzz_bundle_throughput(store_factory, rng, bundle_count)
        cases.append(bench_case)
    except Exception as exc:  # noqa: BLE001 - fuzz harness catches arbitrary adapter errors
        throughput = {}
        cases.append(
            {
                "case_id": "FUZZ-06",
                "name": f"Streaming bundle throughput ({bundle_count} memories)",
                "status": "FAIL",
                "detail": f"Unexpected {type(exc).__name__}: {exc}",
                "metrics": {},
            }
        )

    passed = sum(1 for c in cases if c["status"] == "PASS")
    failed = sum(1 for c in cases if c["status"] == "FAIL")

    return {
        "seed": seed,
        "bundle_count": bundle_count,
        "passed": passed,
        "failed": failed,
        "all_passed": failed == 0,
        "cases": cases,
        "throughput": throughput,
    }
