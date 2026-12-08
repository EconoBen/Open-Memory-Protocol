"""LoCoMo (snap-research/locomo) dataset loader, stratification, and ablation runner."""

from __future__ import annotations

import hashlib
import json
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

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "omp-eval"
DEFAULT_SMOKE_FIXTURE = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "locomo_smoke.json"
)

# Official snap-research/locomo category mapping (task_eval/evaluation.py)
LOCOMO_CATEGORIES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
_DIA_ID_RE = re.compile(r"D(\d+):\d+")

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_LOCOMO_DT_RE = re.compile(
    r"(?:(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>am|pm)\s+on\s+)?"
    r"(?:(?P<day1>\d{1,2})\s+(?P<mon1>[A-Za-z]+),?\s+(?P<year1>\d{4})"
    r"|(?P<mon2>[A-Za-z]+)\s+(?P<day2>\d{1,2}),?\s+(?P<year2>\d{4}))",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_locomo_datetime(raw: str | None, fallback_index: int) -> str:
    """Parse LoCoMo timestamps like '1:56 pm on 8 May, 2023' or ISO-8601 into UTC ISO."""
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        try:
            return _format_utc(parse_iso8601(s))
        except (ValidationError, ValueError):
            # Fall through to natural-language LoCoMo timestamp parser
            m = _LOCOMO_DT_RE.search(s)
        else:
            m = None
        if m:
            mon_str = (m.group("mon1") or m.group("mon2") or "").lower()
            month = _MONTH_MAP.get(mon_str)
            day = int(m.group("day1") or m.group("day2"))
            year = int(m.group("year1") or m.group("year2"))
            hour = int(m.group("hour")) if m.group("hour") else 12
            minute = int(m.group("minute")) if m.group("minute") else 0
            ampm = (m.group("ampm") or "").lower()
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            if month is not None:
                try:
                    dt = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
                    return _format_utc(dt)
                except ValueError:
                    pass

    base = datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc) + timedelta(days=fallback_index)
    return _format_utc(base)


def _download_file(url: str, dest: Path, *, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "omp-eval/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        tmp_dest.write_bytes(data)
        tmp_dest.replace(dest)
        return dest
    except Exception as exc:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download LoCoMo dataset from {url}: {exc}") from exc


def resolve_locomo_dataset(
    *,
    cache_dir: Path | None = None,
    offline_smoke: bool = False,
    fixture_path: Path | None = None,
) -> tuple[Path, str, str]:
    """Return `(dataset_path, dataset_source, sha256_hex)`.

    Falls back to offline smoke fixture ONLY when `offline_smoke=True`.
    """
    if offline_smoke:
        path = fixture_path or DEFAULT_SMOKE_FIXTURE
        if not path.is_file():
            raise FileNotFoundError(f"LoCoMo offline smoke fixture not found: {path}")
        return (path, "offline_smoke_fixture", _sha256_file(path))

    cdir = cache_dir or DEFAULT_CACHE_DIR
    cached = cdir / "locomo10.json"
    if not cached.is_file():
        _download_file(LOCOMO_URL, cached)
    return (cached, "official_dataset", _sha256_file(cached))


def _extract_gold_session_ids(evidence: Any, valid_session_ids: set[str]) -> list[str]:
    if not evidence:
        return []
    items = evidence if isinstance(evidence, list) else [evidence]
    seen: set[str] = set()
    gold: list[str] = []
    for item in items:
        for num in _DIA_ID_RE.findall(str(item)):
            sid = f"session_{int(num)}"
            if sid not in seen and (not valid_session_ids or sid in valid_session_ids):
                seen.add(sid)
                gold.append(sid)
    return gold


def _stratify_locomo_questions(
    per_conv_questions: list[list[BenchmarkQuestion]],
    max_questions: int | None,
) -> list[list[BenchmarkQuestion]]:
    """Stratify selection across ALL conversations x ALL 5 categories.

    With 10 conversations x 5 categories and max_questions=50, selects 1 question per
    category per conversation (N=50, K=10).
    """
    if max_questions is None:
        return per_conv_questions

    total_available = sum(len(qs) for qs in per_conv_questions)
    if max_questions >= total_available:
        return per_conv_questions

    cat_order = [LOCOMO_CATEGORIES[i] for i in (1, 2, 3, 4, 5)]
    buckets: dict[tuple[int, str], list[BenchmarkQuestion]] = defaultdict(list)
    for conv_idx, qs in enumerate(per_conv_questions):
        for q in qs:
            buckets[(conv_idx, q.category)].append(q)

    n_convs = len(per_conv_questions)
    if n_convs == 0:
        return []

    selected_per_conv: list[list[BenchmarkQuestion]] = [[] for _ in per_conv_questions]
    bucket_pos: dict[tuple[int, str], int] = defaultdict(int)
    selected_count = 0

    # Walk (conv_offset, cat) so every 5 selections covers all 5 categories and rotates across conversations;
    # for 10 convs x 5 cats and max_questions=50, yields exact 1 question per (conv, cat) cell.
    max_rounds = max((len(v) for v in buckets.values()), default=0)
    for round_idx in range(max_rounds):
        for conv_offset in range(n_convs):
            for cat_idx, cat in enumerate(cat_order):
                if selected_count >= max_questions:
                    return selected_per_conv
                conv_idx = (conv_offset + cat_idx) % n_convs
                bucket = buckets.get((conv_idx, cat))
                pos = bucket_pos[(conv_idx, cat)]
                if bucket and pos < len(bucket) and pos <= round_idx:
                    selected_per_conv[conv_idx].append(bucket[pos])
                    bucket_pos[(conv_idx, cat)] = pos + 1
                    selected_count += 1

    # Fallback drain if any sparse (conv, cat) bucket still has remaining items
    while selected_count < max_questions:
        progressed = False
        for cat in cat_order:
            for conv_idx in range(n_convs):
                if selected_count >= max_questions:
                    break
                bucket = buckets.get((conv_idx, cat))
                pos = bucket_pos[(conv_idx, cat)]
                if bucket and pos < len(bucket):
                    selected_per_conv[conv_idx].append(bucket[pos])
                    bucket_pos[(conv_idx, cat)] = pos + 1
                    selected_count += 1
                    progressed = True
            if selected_count >= max_questions:
                break
        if not progressed:
            break

    return selected_per_conv


def load_locomo_cases(
    *,
    max_questions: int | None = 50,
    cache_dir: Path | None = None,
    offline_smoke: bool = False,
    fixture_path: Path | None = None,
) -> tuple[list[BenchmarkCase], dict[str, Any]]:
    """Load LoCoMo conversations into `BenchmarkCase` objects with provenance metadata."""
    dataset_path, dataset_source, sha256_hex = resolve_locomo_dataset(
        cache_dir=cache_dir,
        offline_smoke=offline_smoke,
        fixture_path=fixture_path,
    )
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise TypeError(f"Expected JSON list in LoCoMo file: {dataset_path}")

    conv_sessions_list: list[tuple[str, list[SessionRecord]]] = []
    conv_questions_list: list[list[BenchmarkQuestion]] = []

    for conv_idx, entry in enumerate(raw_data):
        conv_id = str(entry.get("sample_id") or f"conv-{conv_idx + 1}")
        conv_obj = entry.get("conversation", {})

        session_nums: list[int] = []
        for key in conv_obj:
            m = _SESSION_KEY_RE.match(key)
            if m and isinstance(conv_obj[key], list):
                session_nums.append(int(m.group(1)))
        session_nums.sort()

        sessions: list[SessionRecord] = []
        valid_sids: set[str] = set()
        last_ts_iso = _parse_locomo_datetime(None, 0)

        for s_num in session_nums:
            sid = f"session_{s_num}"
            valid_sids.add(sid)
            raw_dt = conv_obj.get(f"session_{s_num}_date_time")
            ts_iso = _parse_locomo_datetime(raw_dt, s_num)
            last_ts_iso = ts_iso

            raw_turns = conv_obj.get(sid, [])
            clean_turns: list[dict[str, Any]] = []
            lines: list[str] = []
            for turn in raw_turns:
                if not isinstance(turn, dict):
                    continue
                speaker = str(turn.get("speaker") or "").strip()
                text = str(turn.get("text") or "").strip()
                caption = str(turn.get("blip_caption") or "").strip()
                if caption:
                    text = f"{text} [image: {caption}]".strip()
                dia_id = str(turn.get("dia_id") or "").strip()
                clean_turns.append({"speaker": speaker, "dia_id": dia_id, "text": text})
                prefix = f"[{dia_id}] " if dia_id else ""
                if speaker:
                    lines.append(f"{prefix}{speaker}: {text}")
                else:
                    lines.append(f"{prefix}{text}")

            sessions.append(
                SessionRecord(
                    session_id=sid,
                    timestamp_iso=ts_iso,
                    turns=clean_turns,
                    raw_text="\n".join(lines),
                )
            )

        # Questions are evaluated after the conversation concludes
        try:
            q_date_iso = _format_utc(parse_iso8601(last_ts_iso) + timedelta(days=1))
        except (ValidationError, ValueError):
            q_date_iso = last_ts_iso

        questions: list[BenchmarkQuestion] = []
        for q_idx, qa in enumerate(entry.get("qa", [])):
            if not isinstance(qa, dict):
                continue
            raw_cat = qa.get("category")
            try:
                cat_int = int(raw_cat)
            except (TypeError, ValueError):
                cat_int = 4
            cat_name = LOCOMO_CATEGORIES.get(cat_int, str(raw_cat))
            q_id = f"{conv_id}_q{q_idx}"

            if cat_int == 5:
                # Category 5 (adversarial): no "answer" key; read "adversarial_answer"
                adv = qa.get("adversarial_answer")
                questions.append(
                    BenchmarkQuestion(
                        question_id=q_id,
                        conversation_id=conv_id,
                        category=cat_name,
                        question=str(qa.get("question") or ""),
                        question_date_iso=q_date_iso,
                        gold_session_ids=[],
                        answer=None,
                        is_abstention=True,
                        adversarial_answer=str(adv) if adv is not None else None,
                    )
                )
            else:
                raw_ans = qa.get("answer")
                ans_str = "" if raw_ans is None else str(raw_ans)
                gold_sids = _extract_gold_session_ids(qa.get("evidence"), valid_sids)
                questions.append(
                    BenchmarkQuestion(
                        question_id=q_id,
                        conversation_id=conv_id,
                        category=cat_name,
                        question=str(qa.get("question") or ""),
                        question_date_iso=q_date_iso,
                        gold_session_ids=gold_sids,
                        answer=ans_str,
                        is_abstention=False,
                        adversarial_answer=None,
                    )
                )

        conv_sessions_list.append((conv_id, sessions))
        conv_questions_list.append(questions)

    stratified = _stratify_locomo_questions(conv_questions_list, max_questions)
    cases: list[BenchmarkCase] = []
    category_counts: dict[str, int] = defaultdict(int)
    for (conv_id, sessions), selected_qs in zip(conv_sessions_list, stratified):
        if not selected_qs:
            continue
        for q in selected_qs:
            category_counts[q.category] += 1
        cases.append(BenchmarkCase(case_id=conv_id, sessions=sessions, questions=selected_qs))

    metadata = {
        "dataset_name": "locomo",
        "dataset_source": dataset_source,
        "dataset_sha256": sha256_hex,
        "dataset_path": str(dataset_path),
        "n_conversations": len(cases),
        "k_conversations": len(cases),
        "n_questions": sum(len(c.questions) for c in cases),
        "category_counts": dict(sorted(category_counts.items())),
    }
    return (cases, metadata)


def run_locomo_benchmark(
    *,
    max_questions: int | None = 50,
    cache_dir: Path | None = None,
    offline_smoke: bool = False,
    fixture_path: Path | None = None,
    top_k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Pillar 1 Track 1A & Track 1B ablations on LoCoMo."""
    cases, meta = load_locomo_cases(
        max_questions=max_questions,
        cache_dir=cache_dir,
        offline_smoke=offline_smoke,
        fixture_path=fixture_path,
    )
    return run_benchmark_ablation(
        cases,
        dataset_name="locomo",
        dataset_source=meta["dataset_source"],
        dataset_sha256=meta["dataset_sha256"],
        top_k=top_k,
        seed=seed,
        extra_metadata={
            "dataset_path": meta["dataset_path"],
            "n_conversations": meta["n_conversations"],
            "k_conversations": meta["k_conversations"],
            "category_counts": meta["category_counts"],
        },
    )
