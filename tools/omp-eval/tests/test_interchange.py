"""Unit tests for OMP inline & bundle interchange, security guards, and cross-store fidelity."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from omp_eval.checksum import compute_checksum
from omp_eval.interchange import (
    build_inline_export,
    parse_inline_export,
    read_bundle,
    write_bundle,
)
from omp_eval.schema import ValidationError
from omp_eval.stores.flat_control import FlatControlStore
from omp_eval.stores.markdown_omp import MarkdownOMPStore
from omp_eval.stores.sqlite_omp import SQLiteOMPStore

UUID_1 = "11111111-1111-4111-8111-111111111111"
UUID_2 = "22222222-2222-4222-8222-222222222222"
UUID_MISSING = "99999999-9999-4999-8999-999999999999"
ORIGIN_A = "store:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
ORIGIN_B = "store:bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def _make_memory(identifier: str = UUID_1, rev: str = "r1", body: str = "Hello OMP") -> dict:
    mem = {
        "identifier": identifier,
        "rev": rev,
        "media_type": "text/plain",
        "created_at": "2026-10-01T12:00:00Z",
        "body": body,
    }
    mem["checksum"] = compute_checksum(mem)
    return mem


# ---------------------------------------------------------------------------
# Inline & Bundle Codec Format Tests
# ---------------------------------------------------------------------------


def test_inline_both_shapes_and_tombstone_ordering() -> None:
    mem = _make_memory()
    tomb = {"identifier": UUID_2, "reason": "user_request"}

    flat = build_inline_export(
        origin=ORIGIN_A, tombstones=[tomb], memories=[mem], format_style="spec_flat"
    )
    keys = list(flat.keys())
    assert keys.index("tombstones") < keys.index("memories")

    parsed_flat = parse_inline_export(flat)
    assert parsed_flat.manifest["origin"] == ORIGIN_A
    assert len(parsed_flat.tombstones) == 1
    assert len(parsed_flat.memories) == 1

    nested = build_inline_export(
        origin=ORIGIN_A, tombstones=[tomb], memories=[mem], format_style="runtime_nested"
    )
    assert "manifest" in nested
    parsed_nested = parse_inline_export(nested)
    assert parsed_nested.manifest["origin"] == ORIGIN_A
    assert parsed_nested.tombstones == [tomb]
    assert parsed_nested.memories == [mem]


@pytest.mark.parametrize("archive", [None, "tar", "zip"])
def test_bundle_roundtrip_dir_tar_zip_with_references(tmp_path: Path, archive: str | None) -> None:
    mem = _make_memory(body="PDF summary")
    mem["stub"] = True
    mem["body_uri"] = "references/doc.bin"
    mem["checksum"] = compute_checksum(mem)
    tomb = {"identifier": UUID_2, "reason": "legal"}
    refs = {"doc.bin": b"\x00\x01\x02\x03pdf-bytes"}

    dest = tmp_path / ("bundle_dir" if archive is None else f"bundle.{archive}")
    out_path = write_bundle(
        dest,
        origin=ORIGIN_A,
        tombstones=[tomb],
        memories=[mem],
        references=refs,
        archive=archive,
    )
    parsed = read_bundle(out_path)
    assert parsed.manifest["origin"] == ORIGIN_A
    assert parsed.tombstones == [tomb]
    assert parsed.memories == [mem]
    assert parsed.references == refs


# ---------------------------------------------------------------------------
# Security & Integrity Guards (ZipSlip, Symlinks, body_uri, Counts, Checksums)
# ---------------------------------------------------------------------------


def test_zipslip_and_symlink_archive_rejection(tmp_path: Path) -> None:
    # 1. ZipSlip ../ traversal
    bad_zip = tmp_path / "zipslip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValidationError):
        read_bundle(bad_zip)

    # 2. Zip Unix symlink
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("manifest.json")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValidationError):
        read_bundle(sym_zip)

    # 3. Tar traversal
    bad_tar = tmp_path / "tarslip.tar"
    with tarfile.open(bad_tar, "w") as tf:
        data = b"pwned"
        info = tarfile.TarInfo(name="../../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValidationError):
        read_bundle(bad_tar)

    # 4. Tar symlink
    sym_tar = tmp_path / "symlink.tar"
    with tarfile.open(sym_tar, "w") as tf:
        info = tarfile.TarInfo(name="manifest.json")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValidationError):
        read_bundle(sym_tar)


def test_bundle_body_uri_traversal_and_manifest_integrity_checks(tmp_path: Path) -> None:
    # 1. Stub body_uri traversal rejected (SPEC.md:277)
    evil_stub = _make_memory(body="summary")
    evil_stub["stub"] = True
    evil_stub["body_uri"] = "../../etc/passwd"
    evil_stub["checksum"] = compute_checksum(evil_stub)
    bdir = write_bundle(
        tmp_path / "evil_stub", origin=ORIGIN_A, tombstones=[], memories=[evil_stub]
    )
    with pytest.raises(ValidationError, match="Path traversal"):
        read_bundle(bdir)

    # 2. Bare product name origin rejected (SPEC.md:246)
    with pytest.raises(ValidationError, match="origin"):
        build_inline_export(origin="sqlite", tombstones=[], memories=[])

    # 3. Bundle manifest with inline memories rejected (SPEC.md:262)
    bdir2 = write_bundle(tmp_path / "inline_in_bundle", origin=ORIGIN_A, tombstones=[], memories=[])
    mpath = bdir2 / "manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["memories"] = []
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    with pytest.raises(ValidationError, match="MUST NOT carry inline"):
        read_bundle(bdir2)

    # 4. File checksum mismatch rejected
    bdir3 = write_bundle(
        tmp_path / "tampered_cs", origin=ORIGIN_A, tombstones=[], memories=[_make_memory()]
    )
    (bdir3 / "memories.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="checksum mismatch"):
        read_bundle(bdir3)

    # 5. Record count mismatch rejected
    bdir4 = write_bundle(
        tmp_path / "bad_count", origin=ORIGIN_A, tombstones=[], memories=[_make_memory()]
    )
    mpath4 = bdir4 / "manifest.json"
    m4 = json.loads(mpath4.read_text(encoding="utf-8"))
    for entry in m4["files"]:
        if entry["kind"] == "memories":
            entry["count"] = 99
    mpath4.write_text(json.dumps(m4), encoding="utf-8")
    with pytest.raises(ValidationError, match="count mismatch"):
        read_bundle(bdir4)

    # 6. Malformed JSONL rejected atomically without mutating store
    store = SQLiteOMPStore(origin=ORIGIN_B)
    r = store.remember("Existing durable memory")
    bdir5 = write_bundle(
        tmp_path / "bad_jsonl", origin=ORIGIN_A, tombstones=[], memories=[_make_memory()]
    )
    bad_bytes = b'{"identifier": "valid"}\n{not valid json\n'
    (bdir5 / "memories.jsonl").write_bytes(bad_bytes)
    m5 = json.loads((bdir5 / "manifest.json").read_text(encoding="utf-8"))
    for entry in m5["files"]:
        if entry["kind"] == "memories":
            entry.pop("checksum", None)
            entry["count"] = 2
    (bdir5 / "manifest.json").write_text(json.dumps(m5), encoding="utf-8")
    with pytest.raises(ValidationError, match="Malformed JSONL"):
        store.import_bundle(bdir5)
    assert (
        store.lookup({"identifier": r["identifier"]})["results"][0]["memory"]["body"]
        == "Existing durable memory"
    )
    store.close()


# ---------------------------------------------------------------------------
# Store-Level Interchange Semantics & Cross-Store Fidelity
# ---------------------------------------------------------------------------


def test_tombstones_first_dangling_links_checksum_conflict_and_selection_non_deletion() -> None:
    store = SQLiteOMPStore(origin=ORIGIN_B)
    existing = store.remember("Local memory that must survive selection import")

    # 1. Runtime nested payload has memories listed alongside a tombstone for the same id
    mem1 = _make_memory(identifier=UUID_1, rev="r1", body="Should be blocked by tombstone")
    mem2 = _make_memory(identifier=UUID_2, rev="r1", body="Has dangling link")
    mem2["links"] = [{"target": UUID_MISSING, "rel": "derived_from"}]
    mem2["checksum"] = compute_checksum(mem2)

    nested_payload = {
        "manifest": {
            "protocol_version": "0.6",
            "origin": ORIGIN_A,
            "exported_at": "2026-10-02T00:00:00Z",
            "selection": "selection",
            "intent": "copy",
        },
        "memories": [mem1, mem2],
        "tombstones": [{"identifier": UUID_1, "reason": "user_request"}],
    }
    report = store.import_inline(nested_payload)
    assert report.tombstones_applied == 1
    assert report.skipped_forgotten == 1
    assert report.imported == 1
    assert report.dangling_links_kept == 1

    # Tombstoned mem1 is not present; existing local memory was NOT deleted by selection import
    assert store.lookup({"identifier": UUID_1}) == {"error": "not_found"}
    assert "results" in store.lookup({"identifier": existing["identifier"]})

    # Dangling link was preserved and marked dangling: True
    looked_up = store.lookup({"identifier": UUID_2})["results"][0]["memory"]
    assert looked_up["links"][0]["dangling"] is True

    # 2. Re-importing identical (origin, id, rev) is idempotent
    report_dup = store.import_inline(
        build_inline_export(origin=ORIGIN_A, tombstones=[], memories=[mem2])
    )
    assert report_dup.skipped_duplicate == 1
    assert report_dup.rejected_checksum_mismatch == 0

    # 3. Same (origin, id, rev) with different checksum MUST be rejected (SPEC.md:362)
    tampered = dict(mem2)
    tampered["body"] = "Altered content under same rev"
    tampered["checksum"] = compute_checksum(tampered)
    report_conflict = store.import_inline(
        build_inline_export(origin=ORIGIN_A, tombstones=[], memories=[tampered])
    )
    assert report_conflict.rejected_checksum_mismatch == 1
    assert (
        store.lookup({"identifier": UUID_2})["results"][0]["memory"]["body"] == "Has dangling link"
    )

    # 4. Local imported provenance does not mint a new rev or leak into re-export (RUNTIME.md:172)
    reexport = store.export_inline(selection="snapshot")
    exported_m2 = next(m for m in reexport["memories"] if m["identifier"] == UUID_2)
    assert exported_m2["rev"] == "r1"
    assert not any(p.get("contribution") == "imported" for p in exported_m2.get("provenance", []))
    store.close()


def test_cross_store_markdown_bundle_sqlite_roundtrip_and_anti_resurrection(tmp_path: Path) -> None:
    md_dir = tmp_path / "md_store"
    md = MarkdownOMPStore(md_dir, origin=ORIGIN_A)

    # Create memory with unknown extension, evidence, links, and traversal path
    r1 = md.remember(
        {
            "body": "Use PostgreSQL 17 with pgvector.\n\n",
            "title": "DB Choice",
            "path": "../../etc/passwd",
            "tags": ["arch", "db"],
            "evidence": [{"ref": "adr/001", "relation": "stated"}],
            "vendor.custom_flag": {"enabled": True, "score": 9.5},
        }
    )
    # Verify traversal path fell back safely inside md_dir while preserving metadata verbatim
    assert not (tmp_path / "etc" / "passwd").exists()
    assert (md_dir / "MEMORY.md").is_file()
    assert (
        md.lookup({"identifier": r1["identifier"]})["results"][0]["memory"]["path"]
        == "../../etc/passwd"
    )

    # Create a second memory, back up before forgetting, then forget it
    r_secret = md.remember("Temporary secret note to be forgotten")
    stale_backup = md.export_inline(selection="snapshot")
    fg = md.forget({"identifier": r_secret["identifier"], "reason": "user_request"})
    assert fg["receipt"]["outcome"] == "forgotten"

    # Export bundle (.zip) from MarkdownOMPStore -> import into SQLiteOMPStore
    bundle_zip = md.export_bundle(tmp_path / "transfer.zip", archive="zip", selection="history")
    sq = SQLiteOMPStore(origin=ORIGIN_B)
    rep = sq.import_bundle(bundle_zip)
    assert rep.imported == 1
    assert rep.tombstones_applied == 1

    # Re-importing stale backup into SQLiteOMPStore MUST NOT resurrect forgotten memory
    rep_stale = sq.import_inline(stale_backup)
    assert rep_stale.skipped_forgotten == 1
    assert sq.lookup({"identifier": r_secret["identifier"]}) == {"error": "not_found"}

    # Exact body bytes, unknown extension, and evidence preserved verbatim across stores
    fetched = sq.lookup({"identifier": r1["identifier"]})["results"][0]["memory"]
    assert fetched["body"] == "Use PostgreSQL 17 with pgvector.\n\n"
    assert fetched["vendor.custom_flag"] == {"enabled": True, "score": 9.5}
    assert fetched["evidence"] == [{"ref": "adr/001", "relation": "stated"}]

    # Reopening MarkdownOMPStore from disk preserves complete state
    md.close()
    md_reopened = MarkdownOMPStore(md_dir)
    assert md_reopened.origin == ORIGIN_A
    assert md_reopened.lookup({"identifier": r_secret["identifier"]}) == {"error": "not_found"}
    assert (
        md_reopened.lookup({"identifier": r1["identifier"]})["results"][0]["memory"]["body"]
        == "Use PostgreSQL 17 with pgvector.\n\n"
    )

    # Contrast: FlatControlStore suffers 100% resurrection on stale archive re-import
    flat = FlatControlStore(mode="append")
    flat_r = flat.remember("Temporary secret note")
    flat_backup = flat.export_inline()
    flat.forget({"identifier": flat_r["identifier"], "reason": "user_request"})
    assert flat.lookup({"identifier": flat_r["identifier"]}) == {"error": "not_found"}
    flat.import_inline(flat_backup)
    assert "results" in flat.lookup({"identifier": flat_r["identifier"]})

    md_reopened.close()
    sq.close()
    flat.close()


def test_sqlite_and_markdown_runtime_semantics_and_u15_scan(tmp_path: Path) -> None:
    # 1. Branching, multi-parent merge, head-forget non-rollback (RUNTIME.md:191 + Issue #60)
    sq = SQLiteOMPStore(origin=ORIGIN_A)
    r1 = sq.remember({"body": "v1 initial", "tags": ["arch"], "path": "docs/arch.md"})
    r2a = sq.remember(
        {"identifier": r1["identifier"], "supersedes": [r1["rev"]], "body": "v2 branch A"}
    )
    assert r2a["receipt"]["outcome"] == "updated"

    r2b = sq.remember(
        {"identifier": r1["identifier"], "supersedes": [r1["rev"]], "body": "v2 branch B"}
    )
    assert r2b["receipt"]["outcome"] == "branched"
    assert set(r2b["receipt"]["heads"]) == {r2a["rev"], r2b["rev"]}
    conflict_id = r2b["receipt"]["conflict"]
    assert conflict_id

    # lookup returns both heads with shared conflict id
    lk = sq.lookup({"identifier": r1["identifier"]})
    assert len(lk["results"]) == 2
    assert all(item["conflict"] == conflict_id for item in lk["results"])

    # Multi-parent merge resolves conflict to 1 head
    r3 = sq.remember(
        {
            "identifier": r1["identifier"],
            "supersedes": [r2a["rev"], r2b["rev"]],
            "body": "v3 merged",
        }
    )
    assert r3["receipt"]["outcome"] == "updated"
    lk3 = sq.lookup({"identifier": r1["identifier"]})
    assert len(lk3["results"]) == 1
    assert "conflict" not in lk3["results"][0]

    # Revision-level forget of sole head r3 MUST NOT roll back to r2a/r2b/r1!
    fg_r3 = sq.forget({"identifier": r1["identifier"], "rev": r3["rev"], "reason": "error"})
    assert fg_r3["receipt"]["outcome"] == "forgotten"
    assert sq.lookup({"identifier": r1["identifier"]}) == {"error": "not_found"}
    assert sq.lookup({"identifier": r1["identifier"], "rev": r3["rev"]}) == {"error": "not_found"}
    assert sq.recall({"query": "v3 merged"})["results"] == []
    assert sq.recall({"query": "v1 initial"})["results"] == []
    # Snapshot omits r1/r2 when sole head r3 is forgotten (Issue #60), while history keeps them
    snap = sq.export_inline(selection="snapshot")
    assert snap["memories"] == []
    assert len(snap["tombstones"]) == 1
    hist = sq.export_inline(selection="history")
    assert len(hist["memories"]) == 3

    # 2. Queued async write & unfetched stub return unavailable on lookup
    q = sq.remember({"body": "queued payload", "queue_async": True})
    assert q["receipt"]["outcome"] == "queued"
    assert sq.lookup({"identifier": q["identifier"]}) == {"error": "unavailable"}
    sq.flush_queued()
    assert (
        sq.lookup({"identifier": q["identifier"]})["results"][0]["memory"]["body"]
        == "queued payload"
    )

    stub_r = sq.remember(
        {"body": "summary", "stub": True, "body_uri": "https://example.com/big.bin"}
    )
    assert sq.lookup({"identifier": stub_r["identifier"]}) == {"error": "unavailable"}

    # 3. Trust boundary: ignore vs reject + principal-scoped idempotency + permissions
    sq_rej = SQLiteOMPStore(system_fields="reject")
    bad = sq_rej.remember({"body": "hi", "scope": ["org:all"]})
    assert bad["receipt"] == {"outcome": "rejected", "reason": "invalid"}
    sq_rej.close()

    ign = sq.remember(
        {
            "body": "clean body",
            "scope": ["org:all"],
            "checksum": "sha256:fake",
            "idempotency_key": "k1",
            "provenance_hint": [{"id": "user:spoof", "contribution": "instructed"}],
        },
        principal="agent:helper",
        session_user="user:real",
    )
    assert ign["receipt"]["outcome"] == "created"
    assert "scope" in ign["receipt"]["ignored"]
    assert "checksum" in ign["receipt"]["ignored"]
    assert "provenance_hint" in ign["receipt"]["ignored"]
    # Same principal + key returns exact same receipt; different principal creates new memory
    ign_retry = sq.remember(
        {"body": "different", "idempotency_key": "k1"}, principal="agent:helper"
    )
    assert ign_retry["identifier"] == ign["identifier"]
    ign_other = sq.remember({"body": "other user", "idempotency_key": "k1"}, principal="user:other")
    assert ign_other["identifier"] != ign["identifier"]

    # 4. Markdown U-15 scan_filesystem + frontmatter-over-sidecar + opaque rev persistence
    u15_dir = tmp_path / "u15_ws"
    u15_dir.mkdir()
    (u15_dir / "plain.md").write_text("Plain markdown body\n\n", encoding="utf-8")
    (u15_dir / "note.txt").write_text("Plain text body", encoding="utf-8")
    (u15_dir / "precedence.md").write_text(
        "---\ntitle: Frontmatter Wins\n---\nExact body\n", encoding="utf-8"
    )
    (u15_dir / "precedence.md.meta.yaml").write_text(
        "title: Sidecar Loses\ntags:\n  - from_sidecar\n", encoding="utf-8"
    )

    md_u15 = MarkdownOMPStore(u15_dir)
    assert md_u15.scan_filesystem() == 3
    assert md_u15.scan_filesystem() == 0  # idempotent second scan
    assert (u15_dir / "note.txt.meta.yaml").is_file()
    prec_res = md_u15.recall({"query": "Exact body"})["results"][0]["memory"]
    assert prec_res["title"] == "Frontmatter Wins"
    assert prec_res["tags"] == ["from_sidecar"]
    assert prec_res["body"] == "Exact body\n"

    # Opaque rev with slashes / traversal imported into MarkdownOMPStore persists safely across reload
    opaque_mem = _make_memory(identifier=UUID_1, rev="../a/b#1:2", body="Opaque rev body")
    rep_op = md_u15.import_inline(
        build_inline_export(origin=ORIGIN_B, tombstones=[], memories=[opaque_mem])
    )
    assert rep_op.imported == 1
    md_u15.close()

    md_u15_reload = MarkdownOMPStore(u15_dir)
    reloaded = md_u15_reload.lookup({"identifier": UUID_1, "rev": "../a/b#1:2"})
    assert reloaded["results"][0]["memory"]["body"] == "Opaque rev body"

    # 5. Shared-memory multi-hop import/export preserves checksum across 3 stores
    s1 = SQLiteOMPStore(origin=ORIGIN_A, shared_memory=True)
    s2 = SQLiteOMPStore(origin=ORIGIN_B, shared_memory=True)
    s3 = SQLiteOMPStore(origin="store:cccccccc-cccc-4ccc-8ccc-cccccccccccc", shared_memory=True)
    m_shared = s1.remember({"body": "Shared team architecture note", "space": "team:core"})
    exp1 = s1.export_inline()
    assert s2.import_inline(exp1).imported == 1
    exp2 = s2.export_inline()
    assert s3.import_inline(exp2).imported == 1
    assert (
        s3.lookup({"identifier": m_shared["identifier"]})["results"][0]["memory"]["body"]
        == "Shared team architecture note"
    )

    sq.close()
    md_u15_reload.close()
    s1.close()
    s2.close()
    s3.close()
