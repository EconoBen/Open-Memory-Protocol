"""OMP v0.6.1 & RUNTIME v0.1 Inline and Bundle (dir/tar/zip) streaming interchange codec."""

from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omp_eval.checksum import compute_bytes_checksum
from omp_eval.schema import (
    PROTOCOL_VERSION,
    VALID_INTENTS,
    VALID_SELECTIONS,
    ValidationError,
    is_valid_origin,
    parse_iso8601,
    utc_now_iso,
)


@dataclass
class ParsedExport:
    manifest: dict[str, Any]
    tombstones: list[dict[str, Any]]
    memories: list[dict[str, Any]]
    references: dict[str, bytes]


def _validate_relative_safe_path(rel_path: str, *, allow_dir_trailing_slash: bool = False) -> str:
    """Enforce ZipSlip / path-traversal protection on archive entries and stub body_uri paths."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValidationError(f"Empty or invalid relative path: {rel_path!r}")
    if "\\" in rel_path:
        raise ValidationError(f"Backslash not allowed in relative path: {rel_path!r}")
    if rel_path.startswith("/") or os.path.isabs(rel_path):
        raise ValidationError(f"Absolute path not allowed: {rel_path!r}")
    check = rel_path[:-1] if (allow_dir_trailing_slash and rel_path.endswith("/")) else rel_path
    parts = check.split("/")
    for part in parts:
        if part in {"", ".", ".."}:
            raise ValidationError(f"Path traversal or empty segment rejected: {rel_path!r}")
    return rel_path


def _resolve_within_root(root: Path, rel_path: str) -> Path:
    safe = _validate_relative_safe_path(rel_path, allow_dir_trailing_slash=True)
    root_resolved = root.resolve()
    candidate = root_resolved / safe.rstrip("/")
    # Reject symlinks escaping root
    if candidate.is_symlink():
        raise ValidationError(f"Symlink rejected in bundle: {rel_path!r}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValidationError(f"Path escapes bundle root: {rel_path!r}") from exc
    return resolved


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate required manifest fields (SPEC.md §4.1)."""
    if not isinstance(manifest, dict):
        raise ValidationError("Manifest must be a JSON object")
    for req in ("protocol_version", "origin", "exported_at", "intent"):
        if req not in manifest:
            raise ValidationError(f"Manifest missing required field: {req}")
    if not isinstance(manifest["protocol_version"], str) or not manifest["protocol_version"]:
        raise ValidationError("Manifest protocol_version must be a non-empty string")
    if not is_valid_origin(manifest["origin"]):
        raise ValidationError(
            f"Manifest origin must be store-unique (not a bare product name): {manifest['origin']!r}"
        )
    parse_iso8601(manifest["exported_at"])
    if manifest["intent"] not in VALID_INTENTS:
        raise ValidationError(f"Invalid transfer intent: {manifest['intent']!r}")
    selection = manifest.get("selection", "snapshot")
    if selection not in VALID_SELECTIONS:
        raise ValidationError(f"Invalid selection: {selection!r}")


def build_inline_export(
    *,
    origin: str,
    tombstones: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    selection: str = "snapshot",
    intent: str = "copy",
    profiles: list[str] | None = None,
    origin_name: str | None = None,
    exported_at: str | None = None,
    format_style: str = "spec_flat",
) -> dict[str, Any]:
    """Build an inline export in SPEC.md §4.1 flat format (default) or RUNTIME.md nested format."""
    manifest_fields: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "origin": origin,
        "exported_at": exported_at or utc_now_iso(),
        "selection": selection,
        "intent": intent,
    }
    if origin_name:
        manifest_fields["origin_name"] = origin_name
    if profiles:
        manifest_fields["profiles"] = list(profiles)
    media_types = sorted({m["media_type"] for m in memories if "media_type" in m})
    if media_types:
        manifest_fields["media_types"] = media_types

    validate_manifest(manifest_fields)

    if format_style == "runtime_nested":
        return {
            "manifest": manifest_fields,
            "tombstones": list(tombstones),
            "memories": list(memories),
        }

    # SPEC.md §4.1 L261: flat JSON object with tombstones ordered before memories
    out = dict(manifest_fields)
    out["tombstones"] = list(tombstones)
    out["memories"] = list(memories)
    return out


def parse_inline_export(payload: dict[str, Any]) -> ParsedExport:
    """Accept BOTH SPEC.md §4.1 flat and RUNTIME.md nested inline formats."""
    if not isinstance(payload, dict):
        raise ValidationError("Inline export payload must be a JSON object")

    if "manifest" in payload and isinstance(payload["manifest"], dict):
        manifest = dict(payload["manifest"])
        tombstones = payload.get("tombstones", [])
        memories = payload.get("memories", [])
    else:
        manifest = {k: v for k, v in payload.items() if k not in {"tombstones", "memories"}}
        tombstones = payload.get("tombstones", [])
        memories = payload.get("memories", [])

    validate_manifest(manifest)
    if not isinstance(tombstones, list) or not isinstance(memories, list):
        raise ValidationError("tombstones and memories must be lists")

    return ParsedExport(
        manifest=manifest,
        tombstones=tombstones,
        memories=memories,
        references={},
    )


def _iter_jsonl_lines(stream: io.TextIOBase) -> Iterator[dict[str, Any]]:
    for line_no, raw_line in enumerate(stream, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Malformed JSONL at line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"JSONL line {line_no} must be a JSON object")
        yield obj


def write_bundle(
    dest: Path,
    *,
    origin: str,
    tombstones: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    references: dict[str, bytes] | None = None,
    selection: str = "snapshot",
    intent: str = "copy",
    profiles: list[str] | None = None,
    origin_name: str | None = None,
    exported_at: str | None = None,
    archive: str | None = None,
) -> Path:
    """Write an OMP v0.6.1 Bundle as a directory, `.tar`, or `.zip` archive."""
    refs = references or {}
    tomb_bytes = "".join(
        json.dumps(t, ensure_ascii=False, separators=(",", ":")) + "\n" for t in tombstones
    ).encode("utf-8")
    mem_bytes = "".join(
        json.dumps(m, ensure_ascii=False, separators=(",", ":")) + "\n" for m in memories
    ).encode("utf-8")

    files_entries: list[dict[str, Any]] = [
        {
            "path": "tombstones.jsonl",
            "kind": "tombstones",
            "count": len(tombstones),
            "checksum": compute_bytes_checksum(tomb_bytes),
        },
        {
            "path": "memories.jsonl",
            "kind": "memories",
            "count": len(memories),
            "checksum": compute_bytes_checksum(mem_bytes),
        },
    ]
    if refs:
        for ref_name in refs:
            _validate_relative_safe_path(f"references/{ref_name}")
        files_entries.append(
            {
                "path": "references/",
                "kind": "references",
                "count": len(refs),
            }
        )

    manifest: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "origin": origin,
        "exported_at": exported_at or utc_now_iso(),
        "selection": selection,
        "intent": intent,
        "files": files_entries,
    }
    if origin_name:
        manifest["origin_name"] = origin_name
    if profiles:
        manifest["profiles"] = list(profiles)
    media_types = sorted({m["media_type"] for m in memories if "media_type" in m})
    if media_types:
        manifest["media_types"] = media_types
    validate_manifest(manifest)

    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    if archive is None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "manifest.json").write_bytes(manifest_bytes)
        (dest / "tombstones.jsonl").write_bytes(tomb_bytes)
        (dest / "memories.jsonl").write_bytes(mem_bytes)
        if refs:
            ref_dir = dest / "references"
            ref_dir.mkdir(parents=True, exist_ok=True)
            for ref_name, data in refs.items():
                target = _resolve_within_root(dest, f"references/{ref_name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        return dest

    if archive == "zip":
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest_bytes)
            zf.writestr("tombstones.jsonl", tomb_bytes)
            zf.writestr("memories.jsonl", mem_bytes)
            for ref_name, data in refs.items():
                zf.writestr(f"references/{ref_name}", data)
        return dest

    if archive == "tar":
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w") as tf:
            for arcname, data in [
                ("manifest.json", manifest_bytes),
                ("tombstones.jsonl", tomb_bytes),
                ("memories.jsonl", mem_bytes),
                *[(f"references/{k}", v) for k, v in refs.items()],
            ]:
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return dest

    raise ValidationError(f"Unsupported archive format: {archive!r}")


def _extract_archive_safely(src: Path, tmp_dir: Path) -> Path:
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                # Reject Unix symlinks inside zip (external_attr mode 0o120000)
                if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValidationError(f"Symlink entry rejected in zip: {member.filename!r}")
                target = _resolve_within_root(tmp_dir, member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member.filename))
        return tmp_dir

    if tarfile.is_tarfile(src):
        with tarfile.open(src, "r:*") as tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                if member.issym() or member.islnk():
                    raise ValidationError(f"Symlink/hardlink rejected in tar: {member.name!r}")
                target = _resolve_within_root(tmp_dir, member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    target.write_bytes(extracted.read())
        return tmp_dir

    raise ValidationError(f"Unsupported bundle source: {src}")


def read_bundle(src: Path) -> ParsedExport:
    """Read and validate an OMP v0.6.1 Bundle (dir, `.tar`, or `.zip`) with streaming JSONL."""
    if src.is_dir():
        return _read_bundle_dir(src)

    with tempfile.TemporaryDirectory(prefix="omp_bundle_") as tmp:
        root = _extract_archive_safely(src, Path(tmp))
        return _read_bundle_dir(root)


def _read_bundle_dir(root: Path) -> ParsedExport:
    manifest_path = _resolve_within_root(root, "manifest.json")
    if not manifest_path.is_file():
        raise ValidationError("Bundle missing manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid manifest.json: {exc}") from exc

    validate_manifest(manifest)
    if "memories" in manifest or "tombstones" in manifest:
        raise ValidationError(
            "Bundle manifest MUST NOT carry inline memories or tombstones (SPEC.md:262)"
        )

    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        raise ValidationError("Bundle manifest requires files list")

    tombstones: list[dict[str, Any]] = []
    memories: list[dict[str, Any]] = []
    references: dict[str, bytes] = {}

    # Process tombstones files first, then memories, then references (SPEC.md §4.1)
    ordered = sorted(
        files_list,
        key=lambda e: {"tombstones": 0, "memories": 1, "references": 2}.get(str(e.get("kind")), 3),
    )

    for entry in ordered:
        if not isinstance(entry, dict):
            raise ValidationError("Invalid file entry in manifest.files")
        rel_path = entry.get("path")
        kind = entry.get("kind")
        expected_count = entry.get("count")
        expected_checksum = entry.get("checksum")

        if kind not in {"tombstones", "memories", "references"}:
            raise ValidationError(f"Unknown file kind in manifest: {kind!r}")
        if not isinstance(expected_count, int) or expected_count < 0:
            raise ValidationError(f"Invalid count for {rel_path!r}: {expected_count!r}")

        target = _resolve_within_root(root, str(rel_path))
        if kind == "references":
            if not target.is_dir():
                raise ValidationError(f"References directory not found: {rel_path!r}")
            actual_files = sorted(p for p in target.rglob("*") if p.is_file() or p.is_symlink())
            if len(actual_files) != expected_count:
                raise ValidationError(
                    f"Reference file count mismatch: expected {expected_count}, got {len(actual_files)}"
                )
            for ref_file in actual_files:
                if ref_file.is_symlink():
                    raise ValidationError(f"Symlink rejected in references/: {ref_file}")
                rel_to_refs = ref_file.relative_to(target).as_posix()
                _validate_relative_safe_path(rel_to_refs)
                references[rel_to_refs] = ref_file.read_bytes()
            continue

        if not target.is_file():
            raise ValidationError(f"Bundle record file missing: {rel_path!r}")
        raw_bytes = target.read_bytes()
        if expected_checksum is not None:
            actual_checksum = compute_bytes_checksum(raw_bytes)
            if actual_checksum != expected_checksum:
                raise ValidationError(
                    f"File checksum mismatch for {rel_path!r}: expected {expected_checksum}, got {actual_checksum}"
                )

        # Stream line by line without loading parsed list until validated
        parsed_count = 0
        with io.StringIO(raw_bytes.decode("utf-8")) as stream:
            for record in _iter_jsonl_lines(stream):
                parsed_count += 1
                if kind == "tombstones":
                    tombstones.append(record)
                else:
                    # Validate stub body_uri path traversal if relative (SPEC.md:277)
                    if record.get("stub") is True and isinstance(record.get("body_uri"), str):
                        uri = record["body_uri"]
                        if "://" not in uri:
                            _validate_relative_safe_path(uri)
                    memories.append(record)

        if parsed_count != expected_count:
            raise ValidationError(
                f"Record count mismatch in {rel_path!r}: expected {expected_count}, got {parsed_count}"
            )

    return ParsedExport(
        manifest=manifest,
        tombstones=tombstones,
        memories=memories,
        references=references,
    )
