"""LongMemEval (xiaowu0162/longmemeval-cleaned) loader, distractor pooler, and runner."""

from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from omp_eval.benchmarks.base import (
    BenchmarkCase,
    BenchmarkQuestion,
    SessionRecord,
    run_benchmark_ablation,
)
from omp_eval.schema import ValidationError, parse_iso8601

LONGMEMEVAL_S_CLEANED_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)
LONGMEMEVAL_ORACLE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_oracle.json"
)
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "omp-eval"
DEFAULT_SMOKE_FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "longmemeval_smoke.json"
)

_LME_DT_RE = re.compile(
    r"^(?P<y>\d{4})[/-](?P<m>\d{1,2})[/-](?P<d>\d{1,2})"
    r"(?:\s*\([A-Za-z]+\))?"
    r"(?:\s+(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?)?"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_lme_datetime(raw: str | None, fallback_index: int = 0) -> datetime:
    """Parse LongMemEval dates like '2023/05/30 (Tue) 23:40' or ISO-8601 into UTC datetime."""
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        try:
            return parse_iso8601(s)
        except (ValidationError, ValueError):
            # Fall through to LongMemEval date format parser
            m = _LME_DT_RE.match(s)
        if m:
            try:
                return datetime(
                    int(m.group("y")),
                    int(m.group("m")),
                    int(m.group("d")),
                    int(m.group("H") or 0),
                    int(m.group("M") or 0),
                    int(m.group("S") or 0),
                    tzinfo=timezone.utc,
                )
            except ValueError:
                pass
    return datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc) + timedelta(days=fallback_index)


def _download_file(url: str, dest: Path, *, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "omp-eval/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
        tmp_dest.replace(dest)
        return dest
    except Exception as exc:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download LongMemEval dataset from {url}: {exc}") from exc


def resolve_longmemeval_dataset(
    *,
    lme_mode: str = "s-cleaned",
    cache_dir: Path | None = None,
    fixture_path: Path | None = None,
) -> tuple[Path, str, str]:
    """Return `(dataset_path, dataset_source, sha256_hex)` for the requested `--lme-mode`."""
    mode = lme_mode.strip().lower()
    if mode == "smoke":
        path = fixture_path or DEFAULT_SMOKE_FIXTURE
        if not path.is_file():
            raise FileNotFoundError(f"LongMemEval smoke fixture not found: {path}")
        return (path, "offline_smoke_fixture", _sha256_file(path))

    cdir = cache_dir or DEFAULT_CACHE_DIR
    if mode == "s-cleaned":
        cached = cdir / "longmemeval_s_cleaned.json"
        if not cached.is_file():
            _download_file(LONGMEMEVAL_S_CLEANED_URL, cached)
        return (cached, "official_dataset", _sha256_file(cached))

    if mode == "pooled-oracle":
        cached = cdir / "longmemeval_oracle.json"
        if not cached.is_file():
            _download_file(LONGMEMEVAL_ORACLE_URL, cached)
        return (cached, "pooled_oracle_40", _sha256_file(cached))

    raise ValueError(
        f"Unsupported lme_mode {lme_mode!r}; expected one of 's-cleaned', 'pooled-oracle', 'smoke'"
    )


def _sanitize_turns(raw_turns: Any) -> tuple[list[dict[str, Any]], str]:
    """Strip oracle keys (`has_answer`, etc.) strictly before building SessionRecord."""
    clean_turns: list[dict[str, Any]] = []
    lines: list[str] = []
    if not isinstance(raw_turns, list):
        return ([], "")
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "user").strip()
        content = str(turn.get("content") or "").strip()
        clean_turns.append({"role": role, "content": content})
        lines.append(f"{role}: {content}")
    return (clean_turns, "\n".join(lines))


def _item_category(item: dict[str, Any]) -> tuple[str, bool]:
    qid = str(item.get("question_id") or "")
    ans_sids = item.get("answer_session_ids")
    is_abs = qid.endswith("_abs") or not ans_sids
    raw_type = str(item.get("question_type") or "unknown").strip()
    category = "abstention" if is_abs else raw_type
    return (category, is_abs)


def _stratify_items(items: list[dict[str, Any]], max_questions: int | None) -> list[dict[str, Any]]:
    if max_questions is None or max_questions >= len(items):
        return list(items)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        cat, _ = _item_category(item)
        buckets[cat].append(item)

    cat_names = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < max_questions:
        progressed = False
        for cat in cat_names:
            if len(selected) >= max_questions:
                break
            bucket = buckets[cat]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                progressed = True
        if not progressed:
            break
        round_idx += 1
    return selected


def _build_session_records_for_item(item: dict[str, Any]) -> list[tuple[datetime, SessionRecord]]:
    h_ids = item.get("haystack_session_ids") or []
    h_dates = item.get("haystack_dates") or []
    h_sessions = item.get("haystack_sessions") or []

    out: list[tuple[datetime, SessionRecord]] = []
    seen_sids: set[str] = set()
    for idx, raw_turns in enumerate(h_sessions):
        sid = str(h_ids[idx]) if idx < len(h_ids) else f"session_{idx}"
        if sid in seen_sids:
            sid = f"{sid}_{idx}"
        seen_sids.add(sid)
        raw_dt = h_dates[idx] if idx < len(h_dates) else None
        dt = _parse_lme_datetime(raw_dt, fallback_index=idx)
        clean_turns, raw_text = _sanitize_turns(raw_turns)
        out.append(
            (
                dt,
                SessionRecord(
                    session_id=sid,
                    timestamp_iso=_format_utc(dt),
                    turns=clean_turns,
                    raw_text=raw_text,
                ),
            )
        )
    return out


def _deterministic_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(digest[:16], 16)


def load_longmemeval_cases(
    *,
    lme_mode: str = "s-cleaned",
    max_questions: int | None = 50,
    cache_dir: Path | None = None,
    fixture_path: Path | None = None,
    pool_size: int = 40,
    seed: int = 42,
) -> tuple[list[BenchmarkCase], dict[str, Any]]:
    """Load LongMemEval questions into `BenchmarkCase` objects with provenance metadata."""
    dataset_path, dataset_source, sha256_hex = resolve_longmemeval_dataset(
        lme_mode=lme_mode,
        cache_dir=cache_dir,
        fixture_path=fixture_path,
    )
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise TypeError(f"Expected JSON list in LongMemEval file: {dataset_path}")

    mode = lme_mode.strip().lower()

    # For pooled-oracle, build the global distractor pool from ALL items in the oracle file
    # before stratifying, so every question has rich pre-question_date distractors.
    global_pool: list[tuple[str, datetime, SessionRecord]] = []
    if mode == "pooled-oracle":
        for item in raw_items:
            src_qid = str(item.get("question_id") or "")
            for dt, rec in _build_session_records_for_item(item):
                global_pool.append((src_qid, dt, rec))

    selected_items = _stratify_items(raw_items, max_questions)
    cases: list[BenchmarkCase] = []
    category_counts: dict[str, int] = defaultdict(int)
    session_counts: list[int] = []

    for idx, item in enumerate(selected_items):
        qid = str(item.get("question_id") or f"lme_q{idx}")
        category, is_abs = _item_category(item)
        category_counts[category] += 1

        q_dt = _parse_lme_datetime(item.get("question_date"), fallback_index=idx + 365)
        q_date_iso = _format_utc(q_dt)

        own_records = _build_session_records_for_item(item)
        existing_sids = {rec.session_id for _, rec in own_records}
        existing_texts = {rec.raw_text for _, rec in own_records}

        if mode == "pooled-oracle" and len(own_records) < pool_size:
            # Filter distractors STRICTLY to OTHER questions with session_date <= question_date
            candidates = [
                (src_qid, dt, rec)
                for (src_qid, dt, rec) in global_pool
                if src_qid != qid and dt <= q_dt and rec.raw_text not in existing_texts
            ]
            rng = random.Random(_deterministic_seed(seed, qid))
            rng.shuffle(candidates)

            needed = pool_size - len(own_records)
            added = 0
            for src_qid, dt, rec in candidates:
                if added >= needed:
                    break
                if rec.raw_text in existing_texts:
                    continue
                # Prefix pooled distractor session_id to guarantee zero collision with gold IDs
                pooled_sid = f"pool_{src_qid}_{rec.session_id}"
                while pooled_sid in existing_sids:
                    pooled_sid = f"{pooled_sid}_{added}"
                existing_sids.add(pooled_sid)
                existing_texts.add(rec.raw_text)
                own_records.append(
                    (
                        dt,
                        SessionRecord(
                            session_id=pooled_sid,
                            timestamp_iso=rec.timestamp_iso,
                            turns=rec.turns,
                            raw_text=rec.raw_text,
                        ),
                    )
                )
                added += 1

        # Order sessions chronologically
        own_records.sort(key=lambda pair: (pair[0], pair[1].session_id))
        sessions = [rec for _, rec in own_records]
        session_counts.append(len(sessions))

        raw_ans = item.get("answer")
        ans_str = None if is_abs else ("" if raw_ans is None else str(raw_ans))
        gold_sids = (
            [] if is_abs else [str(s) for s in (item.get("answer_session_ids") or []) if str(s)]
        )

        question = BenchmarkQuestion(
            question_id=qid,
            conversation_id=qid,
            category=category,
            question=str(item.get("question") or ""),
            question_date_iso=q_date_iso,
            gold_session_ids=gold_sids,
            answer=ans_str,
            is_abstention=is_abs,
            adversarial_answer=None,
        )
        cases.append(BenchmarkCase(case_id=qid, sessions=sessions, questions=[question]))

    mean_sessions = round(sum(session_counts) / len(session_counts), 2) if session_counts else 0.0
    metadata = {
        "dataset_name": "longmemeval",
        "dataset_source": dataset_source,
        "lme_mode": mode,
        "dataset_sha256": sha256_hex,
        "dataset_path": str(dataset_path),
        "n_questions": len(cases),
        "k_conversations": len(cases),
        "mean_sessions_per_question": mean_sessions,
        "category_counts": dict(sorted(category_counts.items())),
    }
    return (cases, metadata)


def run_longmemeval_benchmark(
    *,
    lme_mode: str = "s-cleaned",
    max_questions: int | None = 50,
    cache_dir: Path | None = None,
    fixture_path: Path | None = None,
    top_k: int = 5,
    pool_size: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Pillar 1 Track 1A & Track 1B ablations on LongMemEval."""
    cases, meta = load_longmemeval_cases(
        lme_mode=lme_mode,
        max_questions=max_questions,
        cache_dir=cache_dir,
        fixture_path=fixture_path,
        pool_size=pool_size,
        seed=seed,
    )
    return run_benchmark_ablation(
        cases,
        dataset_name="longmemeval",
        dataset_source=meta["dataset_source"],
        dataset_sha256=meta["dataset_sha256"],
        top_k=top_k,
        seed=seed,
        extra_metadata={
            "lme_mode": meta["lme_mode"],
            "dataset_path": meta["dataset_path"],
            "k_conversations": meta["k_conversations"],
            "mean_sessions_per_question": meta["mean_sessions_per_question"],
            "category_counts": meta["category_counts"],
        },
    )
