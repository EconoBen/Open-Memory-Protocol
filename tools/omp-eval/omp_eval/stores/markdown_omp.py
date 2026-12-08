"""Conforming OMP v0.6.1 Markdown Loading Profile (U-15) + Runtime/Passive store."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omp_eval.checksum import compute_checksum
from omp_eval.schema import PROTOCOL_VERSION, is_valid_uuid_lower
from omp_eval.stores.sqlite_omp import SQLiteOMPStore, _extract_supersedes_from_memory
from omp_eval.yaml_codec import dump_yaml, load_yaml, render_frontmatter, split_frontmatter


class MarkdownOMPStore(SQLiteOMPStore):
    """OMP store backed by a Markdown workspace (`MEMORY.md` + frontmatter/sidecars) and `.omp/` ledger."""

    def __init__(
        self,
        root: Path,
        *,
        origin: str | None = None,
        origin_name: str = "Markdown OMP Store",
        system_fields: str = "ignore",
        shared_memory: bool = False,
        id_factory: Callable[[], str] | None = None,
        check_credentials: bool = True,
        decorate_delay_ms: float = 0.0,
        decorate_error: bool = False,
        principal_permissions: dict[str, set[str]] | None = None,
        readable_spaces: dict[str, set[str]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._omp_dir = self.root / ".omp"
        self._meta_path = self._omp_dir / "meta.json"
        self._revs_dir = self._omp_dir / "revisions"
        self._tombstones_path = self._omp_dir / "tombstones.jsonl"
        self._idempotency_path = self._omp_dir / "idempotency.json"
        self._conflicts_path = self._omp_dir / "conflicts.json"
        self._disk_map_path = self._omp_dir / "disk_map.json"
        self._refs_dir = self._omp_dir / "references"

        # Reload persisted origin if reopening an existing MarkdownOMPStore root
        persisted_meta: dict[str, Any] = {}
        if self._meta_path.is_file():
            try:
                persisted_meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                persisted_meta = {}

        effective_origin = origin or persisted_meta.get("origin")
        super().__init__(
            db_path=":memory:",
            origin=effective_origin,
            origin_name=origin_name,
            system_fields=system_fields,
            shared_memory=shared_memory,
            id_factory=id_factory,
            check_credentials=check_credentials,
            decorate_delay_ms=decorate_delay_ms,
            decorate_error=decorate_error,
            principal_permissions=principal_permissions,
            readable_spaces=readable_spaces,
        )

        # Caches to keep disk syncs fast (O(1) changed files per mutation)
        self._written_rev_cache: dict[str, str] = {}
        self._written_user_cache: dict[str, str] = {}
        # Maps (origin, identifier, rev) -> relative POSIX disk path managed by store
        self._managed_disk_paths: dict[tuple[str, str, str], str] = {}
        # Preserve files discovered via scan_filesystem without rewriting unless needed
        self._preserve_user_paths: set[str] = set()

        if persisted_meta:
            self._load_ledger_from_disk(persisted_meta)
        else:
            self._write_meta()
            self._write_memory_index({})

    def capabilities(self) -> dict[str, Any]:
        caps = super().capabilities()
        if "markdown" not in caps["profiles"]:
            caps["profiles"].append("markdown")
        caps["markdown"] = {
            "root_index": "MEMORY.md",
            "u15_derivation": True,
            "sidecar_suffix": ".meta.yaml",
        }
        return caps

    def _export_profiles(self) -> list[str]:
        profs = super()._export_profiles()
        if "markdown" not in profs:
            profs.append("markdown")
        return profs

    # ------------------------------------------------------------------
    # Path Safety & Ledger Filenames
    # ------------------------------------------------------------------

    def _rev_ledger_path(self, origin: str, identifier: str, rev: str) -> Path:
        url_safe_id = urllib.parse.quote(identifier, safe="")
        sha256_rev = hashlib.sha256(rev.encode("utf-8")).hexdigest()
        if origin == self.origin:
            filename = f"{sha256_rev}.json"
        else:
            origin_tag = hashlib.sha256(origin.encode("utf-8")).hexdigest()[:8]
            filename = f"{sha256_rev}_{origin_tag}.json"
        return self._revs_dir / url_safe_id / filename

    def _is_safe_user_rel_path(self, rel_path: Any) -> bool:
        if not isinstance(rel_path, str) or not rel_path:
            return False
        if "\\" in rel_path:
            return False
        if rel_path.startswith("/") or os.path.isabs(rel_path):
            return False
        parts = rel_path.split("/")
        if any(p in {"", ".", ".."} for p in parts):
            return False
        if parts[0] == ".omp":
            return False
        if rel_path == "MEMORY.md" or rel_path.endswith(".meta.yaml"):
            return False

        root_resolved = self.root.resolve()
        # Reject any existing symlink component along the path
        cur = self.root
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                return False

        try:
            resolved = (root_resolved / rel_path).resolve()
            resolved.relative_to(root_resolved)
        except ValueError:
            return False
        return True

    def _allocate_safe_disk_path(
        self,
        memory: dict[str, Any],
        identifier: str,
        rev: str,
        used_paths: set[str],
    ) -> str:
        candidate = memory.get("path")
        if self._is_safe_user_rel_path(candidate) and str(candidate) not in used_paths:
            return str(candidate)

        # Safe fallback on disk while preserving memory["path"] metadata verbatim!
        fallback = f"memories/{identifier}.md"
        if fallback not in used_paths:
            return fallback
        rev_hash = hashlib.sha256(rev.encode("utf-8")).hexdigest()[:8]
        return f"memories/{identifier}__{rev_hash}.md"

    # ------------------------------------------------------------------
    # Disk Persistence & Reload
    # ------------------------------------------------------------------

    def _write_meta(self) -> None:
        self._omp_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "origin": self.origin,
            "origin_name": self.origin_name,
            "rev_counter": self._rev_counter,
            "seq_counter": self._seq_counter,
        }
        self._meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def _load_ledger_from_disk(self, persisted_meta: dict[str, Any]) -> None:
        self._rev_counter = int(persisted_meta.get("rev_counter", 0))
        self._seq_counter = int(persisted_meta.get("seq_counter", 0))
        self._set_meta("rev_counter", str(self._rev_counter))
        self._set_meta("seq_counter", str(self._seq_counter))

        # Load tombstones
        if self._tombstones_path.is_file():
            for raw_line in self._tombstones_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                tomb = json.loads(line)
                t_origin = str(tomb.get("origin") or self.origin)
                t_id = str(tomb["identifier"])
                t_rev = str(tomb.get("rev") or "")
                self._conn.execute(
                    "INSERT OR REPLACE INTO tombstones (origin, identifier, rev, tombstone_json) VALUES (?, ?, ?, ?)",
                    (t_origin, t_id, t_rev, json.dumps(tomb, ensure_ascii=False)),
                )

        # Load revisions
        touched: set[tuple[str, str]] = set()
        if self._revs_dir.is_dir():
            for rev_file in sorted(self._revs_dir.rglob("*.json")):
                if not rev_file.is_file() or rev_file.is_symlink():
                    continue
                raw_text = rev_file.read_text(encoding="utf-8")
                rec = json.loads(raw_text)
                self._written_rev_cache[str(rev_file)] = raw_text
                r_origin = str(rec["origin"])
                r_id = str(rec["identifier"])
                r_rev = str(rec["rev"])
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO revisions (
                        origin, identifier, rev, is_forgotten, is_queued,
                        supersedes_json, ancestors_json, checksum,
                        memory_json, local_imported_json, created_seq
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r_origin,
                        r_id,
                        r_rev,
                        1 if rec.get("is_forgotten") else 0,
                        1 if rec.get("is_queued") else 0,
                        json.dumps(rec.get("supersedes", []), ensure_ascii=False),
                        json.dumps(rec.get("ancestors", []), ensure_ascii=False),
                        rec.get("checksum"),
                        json.dumps(rec["memory"], ensure_ascii=False)
                        if rec.get("memory") is not None
                        else None,
                        json.dumps(rec["local_imported"], ensure_ascii=False)
                        if rec.get("local_imported") is not None
                        else None,
                        int(rec.get("created_seq", 0)),
                    ),
                )
                touched.add((r_origin, r_id))

        # Load conflicts
        if self._conflicts_path.is_file():
            conflicts_data = json.loads(self._conflicts_path.read_text(encoding="utf-8"))
            for item in conflicts_data:
                self._conn.execute(
                    "INSERT OR REPLACE INTO conflicts (origin, identifier, conflict_id) VALUES (?, ?, ?)",
                    (item["origin"], item["identifier"], item["conflict_id"]),
                )

        # Load idempotency cache
        if self._idempotency_path.is_file():
            idem_data = json.loads(self._idempotency_path.read_text(encoding="utf-8"))
            for item in idem_data:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO idempotency (principal, operation, idempotency_key, response_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        item["principal"],
                        item["operation"],
                        item["idempotency_key"],
                        json.dumps(item["response"], ensure_ascii=False),
                        item["created_at"],
                    ),
                )

        # Load managed disk path map
        if self._disk_map_path.is_file():
            disk_map_data = json.loads(self._disk_map_path.read_text(encoding="utf-8"))
            for item in disk_map_data:
                self._managed_disk_paths[(item["origin"], item["identifier"], item["rev"])] = item[
                    "disk_path"
                ]

        # Load references
        if self._refs_dir.is_dir():
            for ref_file in sorted(self._refs_dir.rglob("*")):
                if ref_file.is_file() and not ref_file.is_symlink():
                    rel = ref_file.relative_to(self._refs_dir).as_posix()
                    self._conn.execute(
                        "INSERT OR REPLACE INTO references_blobs (ref_path, data) VALUES (?, ?)",
                        (rel, ref_file.read_bytes()),
                    )

        self._conn.commit()
        for r_origin, r_id in sorted(touched):
            self._sync_heads_and_fts(r_origin, r_id)

    def _write_memory_index(
        self, live_entries: dict[tuple[str, str, str], tuple[str, dict[str, Any]]]
    ) -> None:
        lines = [
            "# MEMORY.md",
            "",
            f"Origin: `{self.origin}`",
            "",
        ]
        if not live_entries:
            lines.append("_No active memories._")
        else:
            for (_, identifier, rev), (disk_path, mem) in sorted(
                live_entries.items(), key=lambda kv: (kv[1][0], kv[0][1], kv[0][2])
            ):
                label = mem.get("title") or mem.get("path") or identifier
                lines.append(f"- [{label}]({disk_path}) (`{identifier}` @ `{rev}`)")
        content = "\n".join(lines) + "\n"
        index_path = self.root / "MEMORY.md"
        if self._written_user_cache.get("MEMORY.md") != content:
            index_path.write_text(content, encoding="utf-8")
            self._written_user_cache["MEMORY.md"] = content

    def _remove_user_file(self, rel_path: str) -> None:
        if not self._is_safe_user_rel_path(rel_path):
            return
        full_path = self.root / rel_path
        if full_path.is_file() and not full_path.is_symlink():
            full_path.unlink()
        sidecar = Path(f"{full_path}.meta.yaml")
        if sidecar.is_file() and not sidecar.is_symlink():
            sidecar.unlink()
        self._written_user_cache.pop(rel_path, None)
        self._written_user_cache.pop(f"{rel_path}.meta.yaml", None)

    def _after_mutation(self) -> None:
        self._sync_to_disk()

    def _sync_to_disk(self) -> None:
        self._omp_dir.mkdir(parents=True, exist_ok=True)
        self._write_meta()

        # 1. Sync .omp/revisions/<url_safe_id>/<sha256_rev>.json
        rev_rows = self._conn.execute(
            """
            SELECT origin, identifier, rev, is_forgotten, is_queued,
                   supersedes_json, ancestors_json, checksum,
                   memory_json, local_imported_json, created_seq
            FROM revisions
            """
        ).fetchall()

        for row in rev_rows:
            r_origin, r_id, r_rev = str(row[0]), str(row[1]), str(row[2])
            rec = {
                "origin": r_origin,
                "identifier": r_id,
                "rev": r_rev,
                "is_forgotten": bool(row[3]),
                "is_queued": bool(row[4]),
                "supersedes": json.loads(row[5]),
                "ancestors": json.loads(row[6]),
                "checksum": row[7],
                "memory": json.loads(row[8]) if row[8] is not None else None,
                "local_imported": json.loads(row[9]) if row[9] is not None else None,
                "created_seq": int(row[10]),
            }
            ledger_file = self._rev_ledger_path(r_origin, r_id, r_rev)
            serialized = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            cache_key = str(ledger_file)
            if self._written_rev_cache.get(cache_key) != serialized:
                ledger_file.parent.mkdir(parents=True, exist_ok=True)
                ledger_file.write_text(serialized, encoding="utf-8")
                self._written_rev_cache[cache_key] = serialized

        # 2. Sync .omp/tombstones.jsonl
        tomb_rows = self._conn.execute(
            "SELECT tombstone_json FROM tombstones ORDER BY origin ASC, identifier ASC, rev ASC"
        ).fetchall()
        tomb_content = "".join(f"{r[0]}\n" for r in tomb_rows)
        self._tombstones_path.write_text(tomb_content, encoding="utf-8")

        # 3. Sync .omp/conflicts.json
        conflict_rows = self._conn.execute(
            "SELECT origin, identifier, conflict_id FROM conflicts ORDER BY origin ASC, identifier ASC"
        ).fetchall()
        conflicts_list = [
            {"origin": r[0], "identifier": r[1], "conflict_id": r[2]} for r in conflict_rows
        ]
        self._conflicts_path.write_text(
            json.dumps(conflicts_list, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # 4. Sync .omp/idempotency.json
        idem_rows = self._conn.execute(
            "SELECT principal, operation, idempotency_key, response_json, created_at FROM idempotency"
        ).fetchall()
        idem_list = [
            {
                "principal": r[0],
                "operation": r[1],
                "idempotency_key": r[2],
                "response": json.loads(r[3]),
                "created_at": r[4],
            }
            for r in idem_rows
        ]
        self._idempotency_path.write_text(
            json.dumps(idem_list, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # 5. Sync .omp/references/
        ref_rows = self._conn.execute("SELECT ref_path, data FROM references_blobs").fetchall()
        for ref_path, data in ref_rows:
            if self._is_safe_user_rel_path(str(ref_path)):
                dest = self._refs_dir / str(ref_path)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(bytes(data))

        # 6. Project live heads to user-facing Markdown / sidecar files + MEMORY.md
        id_rows = self._conn.execute(
            "SELECT DISTINCT origin, identifier FROM revisions ORDER BY identifier ASC, origin ASC"
        ).fetchall()
        live_entries: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
        used_paths: set[str] = set()

        for row_origin, row_id in id_rows:
            o_str, i_str = str(row_origin), str(row_id)
            if self._is_forgotten(o_str, i_str):
                continue
            nodes = self._load_rev_nodes(o_str, i_str)
            for head in self._graph_heads(nodes):
                if head.is_forgotten or head.is_queued or head.memory is None:
                    continue
                key = (o_str, i_str, head.rev)
                # Prefer already-assigned safe disk path if still unused
                existing_disk = self._managed_disk_paths.get(key)
                if (
                    existing_disk
                    and self._is_safe_user_rel_path(existing_disk)
                    and existing_disk not in used_paths
                ):
                    disk_path = existing_disk
                else:
                    disk_path = self._allocate_safe_disk_path(
                        head.memory, i_str, head.rev, used_paths
                    )
                used_paths.add(disk_path)
                live_entries[key] = (disk_path, head.memory)

        # Remove user-facing files for superseded / forgotten memories that are no longer active
        old_disk_paths = set(self._managed_disk_paths.values())
        new_disk_paths = {dp for dp, _ in live_entries.values()}
        for obsolete in old_disk_paths - new_disk_paths:
            self._remove_user_file(obsolete)

        # Write active live head files
        new_managed: dict[tuple[str, str, str], str] = {}
        for key, (disk_path, mem) in live_entries.items():
            new_managed[key] = disk_path
            if disk_path in self._preserve_user_paths:
                continue
            full_path = self.root / disk_path
            meta = {k: v for k, v in mem.items() if k != "body"}
            body = str(mem.get("body", ""))
            if disk_path.lower().endswith(".md"):
                rendered = render_frontmatter(meta, body)
                if self._written_user_cache.get(disk_path) != rendered:
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_text(rendered, encoding="utf-8")
                    self._written_user_cache[disk_path] = rendered
            else:
                sidecar_rel = f"{disk_path}.meta.yaml"
                sidecar_text = dump_yaml(meta) + "\n"
                if self._written_user_cache.get(disk_path) != body:
                    full_path.parent.mkdir(parents=True, exist_ok=True)
                    full_path.write_text(body, encoding="utf-8")
                    self._written_user_cache[disk_path] = body
                if self._written_user_cache.get(sidecar_rel) != sidecar_text:
                    Path(f"{full_path}.meta.yaml").write_text(sidecar_text, encoding="utf-8")
                    self._written_user_cache[sidecar_rel] = sidecar_text

        self._managed_disk_paths = new_managed
        disk_map_list = [
            {"origin": k[0], "identifier": k[1], "rev": k[2], "disk_path": dp}
            for k, dp in sorted(new_managed.items())
        ]
        self._disk_map_path.write_text(
            json.dumps(disk_map_list, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self._write_memory_index(live_entries)

    # ------------------------------------------------------------------
    # SPEC.md:345 U-15 Filesystem Discovery & Derivation
    # ------------------------------------------------------------------

    def scan_filesystem(self) -> int:
        """Discover plain `.md` and non-`.md` files under `root`, derive missing U-15 fields, and write back."""
        discovered = 0
        root_resolved = self.root.resolve()
        touched: set[tuple[str, str]] = set()

        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            # Never descend into .omp/ or symlinked directories
            dirnames[:] = sorted(
                d for d in dirnames if d != ".omp" and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if fname.endswith(".meta.yaml"):
                    continue
                file_path = Path(dirpath) / fname
                if file_path.is_symlink():
                    continue
                try:
                    file_path.resolve().relative_to(root_resolved)
                except ValueError:
                    continue

                rel_path = file_path.relative_to(self.root).as_posix()
                if rel_path == "MEMORY.md":
                    continue

                sidecar_path = Path(f"{file_path}.meta.yaml")
                sidecar_meta: dict[str, Any] | None = None
                if sidecar_path.is_file() and not sidecar_path.is_symlink():
                    loaded_sc = load_yaml(sidecar_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_sc, dict):
                        sidecar_meta = loaded_sc

                is_md = file_path.suffix.lower() == ".md"
                raw_text = file_path.read_text(encoding="utf-8")
                if is_md:
                    fm, body = split_frontmatter(raw_text)
                    # SPEC.md:345 U-15: frontmatter wins where both exist
                    if sidecar_meta and fm is not None:
                        meta = {**sidecar_meta, **fm}
                    elif fm is not None:
                        meta = dict(fm)
                    elif sidecar_meta is not None:
                        meta = dict(sidecar_meta)
                    else:
                        meta = {}
                else:
                    body = raw_text
                    meta = dict(sidecar_meta) if sidecar_meta is not None else {}

                needs_writeback = False
                if not meta.get("path"):
                    meta["path"] = rel_path
                    needs_writeback = True

                if not is_valid_uuid_lower(meta.get("identifier")):
                    meta["identifier"] = self._id_factory()
                    needs_writeback = True

                mem_origin = str(meta.get("origin") or self.origin)
                mem_id = str(meta["identifier"])

                if not isinstance(meta.get("rev"), str) or not meta["rev"]:
                    meta["rev"] = self._mint_rev(mem_origin, mem_id, body)
                    needs_writeback = True

                if not isinstance(meta.get("media_type"), str) or not meta["media_type"]:
                    meta["media_type"] = "text/markdown" if is_md else "text/plain"
                    needs_writeback = True

                if not isinstance(meta.get("created_at"), str) or not meta["created_at"]:
                    st = file_path.stat()
                    ts = getattr(st, "st_birthtime", None) or st.st_mtime
                    meta["created_at"] = (
                        datetime.fromtimestamp(ts, tz=timezone.utc)
                        .replace(microsecond=0)
                        .isoformat()
                        .replace("+00:00", "Z")
                    )
                    needs_writeback = True

                mem_rev = str(meta["rev"])

                # Skip if already forgotten or already held in ledger
                if self._is_forgotten(mem_origin, mem_id, mem_rev):
                    continue
                existing = self._conn.execute(
                    "SELECT 1 FROM revisions WHERE origin = ? AND identifier = ? AND rev = ?",
                    (mem_origin, mem_id, mem_rev),
                ).fetchone()
                if existing is not None:
                    continue

                mem: dict[str, Any] = copy.deepcopy(meta)
                mem.setdefault("protocol_version", PROTOCOL_VERSION)
                mem.setdefault("origin", mem_origin)
                mem["body"] = body
                if not isinstance(mem.get("checksum"), str):
                    mem["checksum"] = compute_checksum(mem, shared_memory=self.shared_memory)
                    meta["checksum"] = mem["checksum"]

                # Write derived U-15 fields back to frontmatter or sidecar so they stay stable
                if needs_writeback:
                    if is_md:
                        rendered = render_frontmatter(meta, body)
                        file_path.write_text(rendered, encoding="utf-8")
                        self._written_user_cache[rel_path] = rendered
                    else:
                        sidecar_text = dump_yaml(meta) + "\n"
                        sidecar_path.write_text(sidecar_text, encoding="utf-8")
                        self._written_user_cache[f"{rel_path}.meta.yaml"] = sidecar_text
                else:
                    # Preserve existing user file untouched
                    self._preserve_user_paths.add(rel_path)

                supersedes = _extract_supersedes_from_memory(mem)
                ancestors = list(mem.get("ancestors") or [])
                seq = self._next_seq()
                self._conn.execute(
                    """
                    INSERT INTO revisions (
                        origin, identifier, rev, is_forgotten, is_queued,
                        supersedes_json, ancestors_json, checksum,
                        memory_json, local_imported_json, created_seq
                    ) VALUES (?, ?, ?, 0, 0, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        mem_origin,
                        mem_id,
                        mem_rev,
                        json.dumps(supersedes, ensure_ascii=False),
                        json.dumps(ancestors, ensure_ascii=False),
                        mem.get("checksum"),
                        json.dumps(mem, ensure_ascii=False),
                        seq,
                    ),
                )
                self._managed_disk_paths[(mem_origin, mem_id, mem_rev)] = rel_path
                touched.add((mem_origin, mem_id))
                discovered += 1

        if discovered > 0:
            self._conn.commit()
            for o_str, i_str in sorted(touched):
                self._sync_heads_and_fts(o_str, i_str)
            self._sync_to_disk()
            self._preserve_user_paths.clear()

        return discovered
