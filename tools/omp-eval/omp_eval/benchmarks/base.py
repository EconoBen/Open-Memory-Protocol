"""Core benchmark abstractions, QuestionBlindObserver, and 4-arm ablation runner."""

from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from omp_eval.adapter import DeterministicUUIDFactory
from omp_eval.benchmarks.metrics import (
    answer_span_containment,
    estimate_tokens,
    hit_at_k,
    locomo_token_f1,
    mcnemar_test,
    mrr,
    ndcg_at_k,
    paired_bootstrap_ci,
    recall_at_k,
)
from omp_eval.schema import ValidationError, parse_iso8601, project_for_model
from omp_eval.stores.flat_control import FlatControlStore
from omp_eval.stores.markdown_omp import MarkdownOMPStore
from omp_eval.stores.sqlite_omp import SQLiteOMPStore

LifecycleAction = Literal["create", "supersede", "time_scoped"]


@dataclass
class SessionRecord:
    session_id: str
    timestamp_iso: str
    turns: list[dict[str, Any]]
    raw_text: str


@dataclass
class BenchmarkQuestion:
    question_id: str
    conversation_id: str
    category: str
    question: str
    question_date_iso: str | None
    gold_session_ids: list[str]
    answer: str | None
    is_abstention: bool = False
    adversarial_answer: str | None = None


@dataclass
class BenchmarkCase:
    case_id: str
    sessions: list[SessionRecord]
    questions: list[BenchmarkQuestion]


@dataclass
class LifecycleEvent:
    slot_key: str
    session_id: str
    body: str
    action: LifecycleAction
    created_at: str
    valid_from: str | None = None
    valid_until: str | None = None


# ---------------------------------------------------------------------------
# Date parsing helpers (pure Python, zero external dependencies)
# ---------------------------------------------------------------------------

_MONTHS: dict[str, int] = {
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

_MONTH_PAT = (
    r"(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
)

_DATE_TOKEN_PAT = (
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    rf"|{_MONTH_PAT}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_PAT}(?:,?\s+\d{{4}})?"
    rf"|{_MONTH_PAT}\s+\d{{4}})"
)

_RANGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\bfrom\s+(?P<start>{_DATE_TOKEN_PAT})\s+(?:to|through|until|-)\s+(?P<end>{_DATE_TOKEN_PAT})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bbetween\s+(?P<start>{_DATE_TOKEN_PAT})\s+and\s+(?P<end>{_DATE_TOKEN_PAT})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bstarting\s+(?P<start>{_DATE_TOKEN_PAT})\s+(?:until|through|to)\s+(?P<end>{_DATE_TOKEN_PAT})\b",
        re.IGNORECASE,
    ),
)

_UNTIL_PATTERN = re.compile(
    rf"\b(?:until|through|till|ending(?:\s+on)?)\s+(?P<end>{_DATE_TOKEN_PAT})\b",
    re.IGNORECASE,
)

_QUERY_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:on|during|in|as\s+of|at|around)\s+(?P<date>{_DATE_TOKEN_PAT})\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!after\s)(?<!since\s)\b(?P<date>\d{4}-\d{2}-\d{2})\b", re.IGNORECASE),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _safe_parse_iso(ts: str | None) -> datetime:
    if not ts:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    try:
        return parse_iso8601(ts)
    except (ValidationError, ValueError):
        return datetime(1970, 1, 1, tzinfo=timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_natural_date(
    raw: str, *, default_year: int | None = None
) -> tuple[datetime, bool] | None:
    """Parse a natural or ISO date string into `(utc_midnight_dt, is_month_only)`."""
    s = raw.strip().rstrip(".,;:!?")
    if not s:
        return None

    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m:
        try:
            return (
                datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc),
                False,
            )
        except ValueError:
            return None

    m = re.fullmatch(
        rf"({_MONTH_PAT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        month = _MONTHS[m.group(1).lower()]
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else default_year
        if year is None:
            return None
        try:
            return (datetime(year, month, day, tzinfo=timezone.utc), False)
        except ValueError:
            return None

    m = re.fullmatch(
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PAT})(?:,?\s+(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        day = int(m.group(1))
        month = _MONTHS[m.group(2).lower()]
        year = int(m.group(3)) if m.group(3) else default_year
        if year is None:
            return None
        try:
            return (datetime(year, month, day, tzinfo=timezone.utc), False)
        except ValueError:
            return None

    m = re.fullmatch(rf"({_MONTH_PAT})\s+(\d{{4}})", s, re.IGNORECASE)
    if m:
        month = _MONTHS[m.group(1).lower()]
        year = int(m.group(2))
        try:
            return (datetime(year, month, 1, tzinfo=timezone.utc), True)
        except ValueError:
            return None

    return None


def parse_query_date_iso(question: BenchmarkQuestion) -> str | None:
    """Resolve query-time `valid_at` strictly from question text or `question_date_iso`.

    Never accesses gold labels, session metadata, or any oracle field.
    """
    q_text = question.question or ""
    default_year: int | None = None
    if question.question_date_iso:
        default_year = _safe_parse_iso(question.question_date_iso).year

    # Do not override with an earlier date if the question asks about current state "after/since <date>"
    if not re.search(r"\b(?:after|since)\s+" + _DATE_TOKEN_PAT, q_text, re.IGNORECASE):
        for pat in _QUERY_DATE_PATTERNS:
            match = pat.search(q_text)
            if match:
                parsed = _parse_natural_date(match.group("date"), default_year=default_year)
                if parsed is not None:
                    dt, is_month_only = parsed
                    # Use midday (or mid-month) UTC so half-open [start, end+1d) matches cleanly
                    if is_month_only:
                        dt = dt + timedelta(days=14, hours=12)
                    else:
                        dt = dt + timedelta(hours=12)
                    return _format_utc(dt)

    return question.question_date_iso


# ---------------------------------------------------------------------------
# QuestionBlindObserver (STRICT ANTI-LEAKAGE)
# ---------------------------------------------------------------------------

_LOCATION_UPDATE_RE = re.compile(
    r"\b(?:i\s+(?:just\s+|recently\s+)?(?:moved|relocated)\s+(?:from\s+(?P<old>[A-Za-z0-9\s'-]{2,40}?)\s+)?to\b"
    r"|moved\s+to\b|relocated\s+to\b|now\s+live\s+in\b|living\s+in\s+.+\s+now\b)",
    re.IGNORECASE,
)
_LOCATION_BASE_RE = re.compile(
    r"\b(?:i\s+live\s+in|i(?:'m|\s+am)\s+based\s+in|i\s+reside\s+in|i\s+currently\s+live\s+in|"
    r"my\s+home\s+is\s+in)\b",
    re.IGNORECASE,
)

_JOB_UPDATE_RE = re.compile(
    r"\b(?:started\s+working\s+(?:at|as|for)|promoted\s+to|new\s+job\s+(?:at|as|is)|"
    r"switched\s+jobs|changed\s+jobs|joined\s+[A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*)?\s+as|"
    r"left\s+(?P<old>[A-Za-z0-9\s&.-]{2,35}?)\s+(?:to\s+join|for))\b",
    re.IGNORECASE,
)
_JOB_BASE_RE = re.compile(
    r"\b(?:i\s+work\s+(?:as|at|for)|my\s+job\s+is|my\s+role\s+is|"
    r"i(?:'m|\s+am)\s+(?:a|an)\s+[\w\s-]{2,30}?(?:engineer|developer|designer|manager|teacher|"
    r"doctor|nurse|analyst|researcher|lawyer|architect|scientist|consultant|director|writer))\b",
    re.IGNORECASE,
)

_FAVORITE_UPDATE_RE = re.compile(
    r"\b(?:my\s+(?:new\s+)?favorite\s+(?P<noun>[a-z][a-z_-]{1,24})\s+is\s+now\b|"
    r"my\s+new\s+favorite\s+(?P<noun2>[a-z][a-z_-]{1,24})\s+is\b|"
    r"favorite\s+(?P<noun3>[a-z][a-z_-]{1,24})\s+changed\s+to\b)",
    re.IGNORECASE,
)
_FAVORITE_BASE_RE = re.compile(
    r"\bmy\s+favorite\s+(?P<noun>[a-z][a-z_-]{1,24})\s+is\b",
    re.IGNORECASE,
)

_SCHEDULE_UPDATE_RE = re.compile(
    r"\b(?:rescheduled\b|moved\s+(?:my|our|the)\s+(?:meeting|standup|appointment|class|session|call|schedule)\s+to\b|"
    r"changed\s+(?:my|our|the)\s+(?:meeting|standup|appointment|class|session|call|schedule)\s+to\b|"
    r"updated\s+(?:my|our|the)\s+(?:meeting|standup|appointment|class|session|call|schedule)\s+to\b)",
    re.IGNORECASE,
)
_SCHEDULE_BASE_RE = re.compile(
    r"\b(?:my|our|the)\s+(?:meeting|standup|appointment|class|session|call|schedule)\s+is\s+(?:on|at|every)\b",
    re.IGNORECASE,
)

_PROJECT_UPDATE_RE = re.compile(
    r"\b(?:renamed\s+(?:the|our|my)\s+project\s+to|project\s+is\s+now\s+called|"
    r"changed\s+(?:the|our|my)\s+project\s+name\s+to|project\s+name\s+is\s+now)\b",
    re.IGNORECASE,
)
_PROJECT_BASE_RE = re.compile(
    r"\b(?:project\s+is\s+called|working\s+on\s+project|project\s+named|our\s+project\s+name\s+is)\b",
    re.IGNORECASE,
)

_TOOL_SWITCH_RE = re.compile(
    r"\b(?:switched\s+from\s+(?P<old>[A-Za-z0-9+#._-]+(?:\s+[A-Za-z0-9+#._-]+)?)\s+to\s+(?P<new>[A-Za-z0-9+#._-]+)|"
    r"migrated\s+from\s+(?P<old2>[A-Za-z0-9+#._-]+(?:\s+[A-Za-z0-9+#._-]+)?)\s+to\s+(?P<new2>[A-Za-z0-9+#._-]+)|"
    r"replaced\s+(?P<old3>[A-Za-z0-9+#._-]+)\s+with\s+(?P<new3>[A-Za-z0-9+#._-]+)|"
    r"changed\s+my\s+(?:editor|ide|browser|database|language|framework|os|tool)\s+to\b|"
    r"switched\s+to\s+[A-Za-z0-9+#._-]+\s+(?:for|as)\b)",
    re.IGNORECASE,
)
_TOOL_BASE_RE = re.compile(
    r"\b(?:my\s+(?:favorite\s+)?(?:editor|ide|browser|database|language|framework|os|tool)\s+is|"
    r"i\s+(?:currently\s+)?use\s+[A-Za-z0-9+#._-]+\s+(?:for|as)|"
    r"i\s+prefer\s+[A-Za-z0-9+#._-]+)\b",
    re.IGNORECASE,
)

_GENERIC_SLOT_UPDATE_RE = re.compile(
    r"\b(?:changed\s+my\s+(?P<slot>[a-z][a-z_\s-]{1,25}?)\s+to\b|"
    r"updated\s+my\s+(?P<slot2>[a-z][a-z_\s-]{1,25}?)\s+to\b|"
    r"my\s+(?P<slot3>[a-z][a-z_\s-]{1,25}?)\s+is\s+now\b|"
    r"my\s+new\s+(?P<slot4>[a-z][a-z_\s-]{1,25}?)\s+is\b)",
    re.IGNORECASE,
)

_COMMON_PROFILE_SLOTS = (
    "plan|diet|phone|address|email|team|hobby|pet|gym|membership|subscription|"
    "budget|goal|car|doctor|dentist|bank|insurance|advisor|manager|partner|"
    "spouse|school|major|degree|commute|rent|salary|apartment|office|timezone"
)
_GENERIC_SLOT_BASE_RE = re.compile(
    rf"\bmy\s+(?P<slot>{_COMMON_PROFILE_SLOTS})\s+is\b",
    re.IGNORECASE,
)

_CONTRASTIVE_RE = re.compile(
    r"\b(?:actually\b.+?\binstead\s+of\s+(?P<old>[A-Za-z0-9\s'-]{2,40})|"
    r"instead\s+of\s+(?P<old2>[A-Za-z0-9\s'-]{2,40})|"
    r"no\s+longer\s+(?:use|go\s+to|live\s+in|work\s+at|have|like|prefer|eat|subscribe\s+to)?\s*(?P<old3>[A-Za-z0-9\s'-]{2,40})|"
    r"used\s+to\s+(?:be|use|live\s+in|go\s+to|work\s+at|have|prefer)?\s*(?P<old4>[A-Za-z0-9\s'-]{2,40}?)(?:,|\s+but|\s+and)?\s+now\b)",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "been",
        "were",
        "they",
        "their",
        "about",
        "into",
        "just",
        "very",
        "some",
        "more",
        "also",
        "than",
        "then",
        "when",
        "what",
        "where",
        "which",
        "will",
        "would",
        "could",
        "should",
        "there",
    }
)


def _normalize_slot_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned[:40] or "general"


def _infer_time_scoped_slot(sentence: str) -> str:
    low = sentence.lower()
    if any(w in low for w in ("staying", "visiting", "trip", "traveling", "in ", "vacation")):
        return "location"
    if any(w in low for w in ("meeting", "conference", "class", "schedule", "sprint", "standup")):
        return "schedule"
    if any(w in low for w in ("project", "assignment", "contract", "internship")):
        return "project_name"
    return "temporary_event"


class QuestionBlindObserver:
    """Strictly question-blind linguistic observer emitting canonical LifecycleEvents.

    ANTI-LEAKAGE CONTRACT:
    - `observe_sessions` takes ONLY `sessions: Sequence[SessionRecord]`.
    - It NEVER receives questions, answers, categories, gold session IDs, or evidence.
    - Open-ended facts leave `valid_until=None`.
    - Explicitly time-bounded spans emit `action="time_scoped"` with `[valid_from, valid_until)`
      and NO `supersedes` edge.
    """

    def observe_sessions(self, sessions: Sequence[SessionRecord]) -> list[LifecycleEvent]:
        ordered = sorted(
            enumerate(sessions),
            key=lambda pair: (_safe_parse_iso(pair[1].timestamp_iso), pair[0]),
        )
        events: list[LifecycleEvent] = []
        # Tracks permanent active slots seen so far: slot_key -> last LifecycleEvent
        active_slots: dict[str, LifecycleEvent] = {}

        for _, sess in ordered:
            sess_dt = _safe_parse_iso(sess.timestamp_iso)
            sess_year = sess_dt.year
            residual_lines: list[str] = []

            turns = sess.turns if sess.turns else [{"role": "user", "content": sess.raw_text}]
            for turn in turns:
                speaker_raw = str(turn.get("speaker") or turn.get("role") or "user").strip()
                text = str(turn.get("text") or turn.get("content") or "").strip()
                if not text:
                    continue

                role_low = speaker_raw.lower()
                prefix = f"{speaker_raw}: " if speaker_raw else ""

                # Never extract user-profile supersessions from assistant turns; keep in episodic body
                if role_low == "assistant":
                    residual_lines.append(f"{prefix}{text}")
                    continue

                actor = (
                    "user" if role_low in {"", "user", "human"} else _normalize_slot_token(role_low)
                )
                sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
                kept_sentences: list[str] = []

                for sent in sentences:
                    # 1. Time-bounded intervals -> action="time_scoped" (NO supersedes!)
                    ts_event = self._match_time_scoped(
                        sent=sent,
                        body=f"{prefix}{sent}",
                        actor=actor,
                        session_id=sess.session_id,
                        created_at=sess.timestamp_iso,
                        default_year=sess_year,
                    )
                    if ts_event is not None:
                        events.append(ts_event)
                        continue

                    # 2. Explicit update or canonical slot declaration
                    slot_match = self._match_slot_statement(
                        sent=sent,
                        actor=actor,
                        active_slots=active_slots,
                    )
                    if slot_match is not None:
                        slot_key, _is_explicit_update = slot_match
                        action: LifecycleAction = (
                            "supersede" if slot_key in active_slots else "create"
                        )
                        ev = LifecycleEvent(
                            slot_key=slot_key,
                            session_id=sess.session_id,
                            body=f"{prefix}{sent}",
                            action=action,
                            created_at=sess.timestamp_iso,
                            valid_from=None,
                            valid_until=None,
                        )
                        events.append(ev)
                        active_slots[slot_key] = ev
                        continue

                    kept_sentences.append(sent)

                if kept_sentences:
                    residual_lines.append(f"{prefix}{' '.join(kept_sentences)}")

            if residual_lines:
                events.append(
                    LifecycleEvent(
                        slot_key=f"episodic:{sess.session_id}",
                        session_id=sess.session_id,
                        body="\n".join(residual_lines),
                        action="create",
                        created_at=sess.timestamp_iso,
                        valid_from=None,
                        valid_until=None,
                    )
                )

        return events

    def _match_time_scoped(
        self,
        *,
        sent: str,
        body: str,
        actor: str,
        session_id: str,
        created_at: str,
        default_year: int,
    ) -> LifecycleEvent | None:
        for pat in _RANGE_PATTERNS:
            m = pat.search(sent)
            if m:
                start_parsed = _parse_natural_date(m.group("start"), default_year=default_year)
                end_parsed = _parse_natural_date(m.group("end"), default_year=default_year)
                if start_parsed and end_parsed:
                    start_dt, _ = start_parsed
                    end_dt, end_is_month = end_parsed
                    if end_is_month:
                        # End of month -> first day of next month
                        next_month = (end_dt.replace(day=28) + timedelta(days=4)).replace(day=1)
                        valid_until_dt = next_month
                    else:
                        # Half-open [valid_from, valid_until): inclusive English end date -> +1 day
                        valid_until_dt = end_dt + timedelta(days=1)
                    if valid_until_dt > start_dt:
                        slot_name = _infer_time_scoped_slot(sent)
                        return LifecycleEvent(
                            slot_key=f"{actor}:{slot_name}",
                            session_id=session_id,
                            body=body,
                            action="time_scoped",
                            created_at=created_at,
                            valid_from=_format_utc(start_dt),
                            valid_until=_format_utc(valid_until_dt),
                        )

        m_until = _UNTIL_PATTERN.search(sent)
        if m_until:
            end_parsed = _parse_natural_date(m_until.group("end"), default_year=default_year)
            if end_parsed:
                end_dt, end_is_month = end_parsed
                start_dt = _safe_parse_iso(created_at)
                if end_is_month:
                    valid_until_dt = (end_dt.replace(day=28) + timedelta(days=4)).replace(day=1)
                else:
                    valid_until_dt = end_dt + timedelta(days=1)
                if valid_until_dt > start_dt:
                    slot_name = _infer_time_scoped_slot(sent)
                    return LifecycleEvent(
                        slot_key=f"{actor}:{slot_name}",
                        session_id=session_id,
                        body=body,
                        action="time_scoped",
                        created_at=created_at,
                        valid_from=_format_utc(start_dt),
                        valid_until=_format_utc(valid_until_dt),
                    )
        return None

    def _find_matching_active_slot(
        self,
        old_phrase: str | None,
        actor: str,
        active_slots: dict[str, LifecycleEvent],
    ) -> str | None:
        if not old_phrase:
            return None
        tokens = [
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9+#._-]{3,}", old_phrase)
            if tok.lower() not in _STOPWORDS
        ]
        if not tokens:
            return None
        best_slot: str | None = None
        best_hits = 0
        prefix = f"{actor}:"
        for slot_key, ev in active_slots.items():
            if not slot_key.startswith(prefix):
                continue
            body_low = ev.body.lower()
            hits = sum(1 for tok in tokens if tok in body_low)
            if hits > best_hits:
                best_hits = hits
                best_slot = slot_key
        return best_slot if best_hits > 0 else None

    def _match_slot_statement(
        self,
        *,
        sent: str,
        actor: str,
        active_slots: dict[str, LifecycleEvent],
    ) -> tuple[str, bool] | None:
        # 1. Location
        if _LOCATION_UPDATE_RE.search(sent):
            return (f"{actor}:location", True)
        if _LOCATION_BASE_RE.search(sent):
            return (f"{actor}:location", False)

        # 2. Job / Role
        if _JOB_UPDATE_RE.search(sent):
            return (f"{actor}:job", True)
        if _JOB_BASE_RE.search(sent):
            return (f"{actor}:job", False)

        # 3. Favorite <noun>
        m = _FAVORITE_UPDATE_RE.search(sent)
        if m:
            noun = m.group("noun") or m.group("noun2") or m.group("noun3")
            return (f"{actor}:favorite_{_normalize_slot_token(noun)}", True)
        m = _FAVORITE_BASE_RE.search(sent)
        if m:
            return (f"{actor}:favorite_{_normalize_slot_token(m.group('noun'))}", False)

        # 4. Schedule
        if _SCHEDULE_UPDATE_RE.search(sent):
            return (f"{actor}:schedule", True)
        if _SCHEDULE_BASE_RE.search(sent):
            return (f"{actor}:schedule", False)

        # 5. Project name
        if _PROJECT_UPDATE_RE.search(sent):
            return (f"{actor}:project_name", True)
        if _PROJECT_BASE_RE.search(sent):
            return (f"{actor}:project_name", False)

        # 6. Tool / tech preference (with cross-slot binding if <old> belongs to another slot)
        m = _TOOL_SWITCH_RE.search(sent)
        if m:
            old_term = m.group("old") or m.group("old2") or m.group("old3")
            matched_existing = self._find_matching_active_slot(old_term, actor, active_slots)
            if matched_existing:
                return (matched_existing, True)
            return (f"{actor}:tool_preference", True)
        if _TOOL_BASE_RE.search(sent):
            return (f"{actor}:tool_preference", False)

        # 7. Generic "changed/updated my <slot> to ..." / "my <slot> is now ..."
        m = _GENERIC_SLOT_UPDATE_RE.search(sent)
        if m:
            raw_slot = m.group("slot") or m.group("slot2") or m.group("slot3") or m.group("slot4")
            return (f"{actor}:{_normalize_slot_token(raw_slot)}", True)
        m = _GENERIC_SLOT_BASE_RE.search(sent)
        if m:
            return (f"{actor}:{_normalize_slot_token(m.group('slot'))}", False)

        # 8. Generic contrastive correction ("actually ... instead of <old>", "no longer <old>", "used to <old> now ...")
        m = _CONTRASTIVE_RE.search(sent)
        if m:
            old_term = m.group("old") or m.group("old2") or m.group("old3") or m.group("old4")
            matched_existing = self._find_matching_active_slot(old_term, actor, active_slots)
            if matched_existing:
                return (matched_existing, True)
            return (f"{actor}:update_{_normalize_slot_token(old_term or 'state')}", True)

        return None


# ---------------------------------------------------------------------------
# 4-Arm Ablation Runner (Track 1A Neutrality & Track 1B Lifecycle Lift)
# ---------------------------------------------------------------------------


def _extract_id_rev(response: dict[str, Any]) -> tuple[str, str]:
    receipt = response.get("receipt")
    if isinstance(receipt, dict):
        ident = receipt.get("identifier")
        rev = receipt.get("rev")
        if isinstance(ident, str) and isinstance(rev, str):
            return (ident, rev)
    mem = response.get("memory")
    if isinstance(mem, dict):
        ident = mem.get("identifier")
        rev = mem.get("rev")
        if isinstance(ident, str) and isinstance(rev, str):
            return (ident, rev)
    ident = response.get("identifier")
    rev = response.get("rev")
    if isinstance(ident, str):
        return (ident, str(rev or "1"))
    raise RuntimeError(f"Could not extract identifier/rev from remember response: {response!r}")


def _best_sentence_f1(retrieved_texts: Sequence[str], gold: Any, category: str) -> float:
    if not retrieved_texts or gold is None:
        return 0.0
    best = 0.0
    for text in retrieved_texts:
        # Score full chunk as well as individual sentences/lines for clean deterministic proxy
        score = locomo_token_f1(text, gold, category)
        best = max(best, score)
        for part in _SENTENCE_SPLIT_RE.split(text):
            cleaned = part.strip()
            if not cleaned:
                continue
            # Strip speaker/dia prefix if present for cleaner token precision
            stripped = re.sub(r"^(?:\[[^\]]+\]\s*)?[A-Za-z0-9_-]+:\s*", "", cleaned)
            s_score = locomo_token_f1(stripped or cleaned, gold, category)
            best = max(best, s_score)
    return best


def _dedupe_session_ids(
    results: Sequence[dict[str, Any]],
    rev_to_session: dict[tuple[str, str], str],
    id_to_session: dict[str, str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Map recall results to ordered unique session IDs and deduplicated memory objects."""
    seen_sessions: set[str] = set()
    session_ids: list[str] = []
    memories: list[dict[str, Any]] = []
    for item in results:
        mem = item.get("memory", item)
        if not isinstance(mem, dict):
            continue
        ident = str(mem.get("identifier", ""))
        rev = str(mem.get("rev", ""))
        sid = rev_to_session.get((ident, rev)) or id_to_session.get(ident)
        if sid is None:
            continue
        memories.append(mem)
        if sid not in seen_sessions:
            seen_sessions.add(sid)
            session_ids.append(sid)
    return (session_ids, memories)


def _summarize_arm_records(
    records: Sequence[dict[str, Any]],
    *,
    include_stale: bool = False,
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        out: dict[str, Any] = {
            "n_answerable": 0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "ndcg_at_5": 0.0,
            "token_f1": 0.0,
            "answer_span_containment": 0.0,
        }
        if include_stale:
            out["stale_session_suppression_rate"] = 1.0
            out["stale_eligible_queries"] = 0
        return out

    out = {
        "n_answerable": n,
        "recall_at_1": round(sum(r["recall_at_1"] for r in records) / n, 6),
        "recall_at_3": round(sum(r["recall_at_3"] for r in records) / n, 6),
        "recall_at_5": round(sum(r["recall_at_5"] for r in records) / n, 6),
        "mrr": round(sum(r["mrr"] for r in records) / n, 6),
        "ndcg_at_5": round(sum(r["ndcg_at_5"] for r in records) / n, 6),
        "token_f1": round(sum(r["token_f1"] for r in records) / n, 6),
        "answer_span_containment": round(sum(r["answer_span_containment"] for r in records) / n, 6),
    }
    if include_stale:
        eligible = [r for r in records if r.get("has_stale_sessions")]
        out["stale_eligible_queries"] = len(eligible)
        if eligible:
            intrusions = sum(1 for r in eligible if r.get("stale_intrusion"))
            out["stale_session_suppression_rate"] = round(1.0 - (intrusions / len(eligible)), 6)
        else:
            out["stale_session_suppression_rate"] = 1.0
    return out


def _compare_arms(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    return {
        "n": len(recs_a),
        "recall_at_1_mcnemar": mcnemar_test(
            [r["hit_at_1"] for r in recs_a],
            [r["hit_at_1"] for r in recs_b],
        ),
        "recall_at_3_mcnemar": mcnemar_test(
            [r["hit_at_3"] for r in recs_a],
            [r["hit_at_3"] for r in recs_b],
        ),
        "recall_at_5_mcnemar": mcnemar_test(
            [r["hit_at_5"] for r in recs_a],
            [r["hit_at_5"] for r in recs_b],
        ),
        "recall_at_1_bootstrap": paired_bootstrap_ci(
            [r["recall_at_1"] for r in recs_a],
            [r["recall_at_1"] for r in recs_b],
            seed=seed,
        ),
        "recall_at_5_bootstrap": paired_bootstrap_ci(
            [r["recall_at_5"] for r in recs_a],
            [r["recall_at_5"] for r in recs_b],
            seed=seed,
        ),
        "mrr_bootstrap": paired_bootstrap_ci(
            [r["mrr"] for r in recs_a],
            [r["mrr"] for r in recs_b],
            seed=seed,
        ),
        "ndcg_at_5_bootstrap": paired_bootstrap_ci(
            [r["ndcg_at_5"] for r in recs_a],
            [r["ndcg_at_5"] for r in recs_b],
            seed=seed,
        ),
        "token_f1_bootstrap": paired_bootstrap_ci(
            [r["token_f1"] for r in recs_a],
            [r["token_f1"] for r in recs_b],
            seed=seed,
        ),
        "answer_span_containment_bootstrap": paired_bootstrap_ci(
            [r["answer_span_containment"] for r in recs_a],
            [r["answer_span_containment"] for r in recs_b],
            seed=seed,
        ),
    }


def _evaluate_query_record(
    q: BenchmarkQuestion,
    session_ids: list[str],
    retrieved_memories: list[dict[str, Any]],
    *,
    top_k: int,
    stale_session_ids: set[str] | None = None,
) -> dict[str, Any]:
    texts = [str(m.get("body", "")) for m in retrieved_memories[:top_k]]
    r1 = recall_at_k(session_ids, q.gold_session_ids, 1)
    r3 = recall_at_k(session_ids, q.gold_session_ids, 3)
    r5 = recall_at_k(session_ids, q.gold_session_ids, top_k)
    mrr_val = mrr(session_ids, q.gold_session_ids)
    ndcg_val = ndcg_at_k(session_ids, q.gold_session_ids, top_k)
    f1_val = _best_sentence_f1(texts, q.answer, q.category)
    span_val = answer_span_containment(texts, q.answer, category=q.category)

    gold_set = set(q.gold_session_ids)
    non_gold_stale = (stale_session_ids or set()) - gold_set
    stale_intrusion = any(sid in non_gold_stale for sid in session_ids[:top_k])

    return {
        "question_id": q.question_id,
        "conversation_id": q.conversation_id,
        "category": q.category,
        "retrieved_session_ids": session_ids[:top_k],
        "gold_session_ids": list(q.gold_session_ids),
        "recall_at_1": r1,
        "recall_at_3": r3,
        "recall_at_5": r5,
        "hit_at_1": hit_at_k(session_ids, q.gold_session_ids, 1, require_all=True),
        "hit_at_3": hit_at_k(session_ids, q.gold_session_ids, 3, require_all=True),
        "hit_at_5": hit_at_k(session_ids, q.gold_session_ids, top_k, require_all=True),
        "mrr": mrr_val,
        "ndcg_at_5": ndcg_val,
        "token_f1": f1_val,
        "answer_span_containment": span_val,
        "has_stale_sessions": bool(non_gold_stale),
        "stale_intrusion": stale_intrusion,
    }


def _evaluate_abstention_record(
    q: BenchmarkQuestion,
    session_ids: list[str],
    retrieved_memories: list[dict[str, Any]],
    scores: list[float],
    *,
    top_k: int,
) -> dict[str, Any]:
    texts = [str(m.get("body", "")) for m in retrieved_memories[:top_k]]
    adv_contained = 0.0
    if q.adversarial_answer:
        adv_contained = answer_span_containment(texts, q.adversarial_answer, category=q.category)
    return {
        "question_id": q.question_id,
        "conversation_id": q.conversation_id,
        "category": q.category,
        "retrieved_session_ids": session_ids[:top_k],
        "retrieved_count": len(session_ids[:top_k]),
        "top1_score": scores[0] if scores else 0.0,
        "adversarial_answer_contained": adv_contained,
    }


def _summarize_abstention_records(
    abs_by_arm: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    arms = list(abs_by_arm.keys())
    count = len(abs_by_arm[arms[0]]) if arms else 0
    per_arm: dict[str, Any] = {}
    for arm, recs in abs_by_arm.items():
        if not recs:
            per_arm[arm] = {
                "count": 0,
                "mean_retrieved_count": 0.0,
                "mean_top1_score": 0.0,
                "adversarial_answer_containment_rate": 0.0,
            }
            continue
        per_arm[arm] = {
            "count": len(recs),
            "mean_retrieved_count": round(sum(r["retrieved_count"] for r in recs) / len(recs), 6),
            "mean_top1_score": round(sum(r["top1_score"] for r in recs) / len(recs), 6),
            "adversarial_answer_containment_rate": round(
                sum(r["adversarial_answer_contained"] for r in recs) / len(recs), 6
            ),
        }

    parity_c_b1 = True
    parity_d_c = True
    if "omp_native" in abs_by_arm and "flat_append" in abs_by_arm:
        parity_c_b1 = all(
            a["retrieved_session_ids"] == b["retrieved_session_ids"]
            for a, b in zip(abs_by_arm["omp_native"], abs_by_arm["flat_append"])
        )
    if "omp_roundtrip" in abs_by_arm and "omp_native" in abs_by_arm:
        parity_d_c = all(
            a["retrieved_session_ids"] == b["retrieved_session_ids"]
            for a, b in zip(abs_by_arm["omp_roundtrip"], abs_by_arm["omp_native"])
        )

    return {
        "count": count,
        "by_arm": per_arm,
        "exact_parity_omp_native_vs_flat_append": parity_c_b1,
        "exact_parity_omp_roundtrip_vs_omp_native": parity_d_c,
    }


def _group_by_category(
    records_by_arm: dict[str, list[dict[str, Any]]],
    *,
    include_stale: bool = False,
) -> dict[str, dict[str, Any]]:
    categories: list[str] = sorted(
        {r["category"] for recs in records_by_arm.values() for r in recs}
    )
    out: dict[str, dict[str, Any]] = {}
    for cat in categories:
        out[cat] = {
            arm: _summarize_arm_records(
                [r for r in recs if r["category"] == cat],
                include_stale=include_stale,
            )
            for arm, recs in records_by_arm.items()
        }
    return out


def _run_track_1a(
    cases: Sequence[BenchmarkCase],
    *,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    """Track 1A: Pure Protocol Neutrality & Transport Fidelity across Arms A, B1, C, D."""
    arms = ("stateless", "flat_append", "omp_native", "omp_roundtrip")
    ans_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    abs_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    model_proj_tokens_list: list[int] = []
    full_json_tokens_list: list[int] = []
    raw_md_retrieved_tokens_list: list[int] = []
    raw_md_all_sessions_tokens_list: list[int] = []
    tokenizer_method = "heuristic:chars_div_4"

    for case in cases:
        b1_store = FlatControlStore(
            mode="append",
            id_factory=DeterministicUUIDFactory(seed=seed),
            origin="flat:bench:append",
        )
        c_store = SQLiteOMPStore(
            ":memory:",
            origin="omp:bench:sqlite",
            id_factory=DeterministicUUIDFactory(seed=seed),
            check_credentials=False,
        )
        with tempfile.TemporaryDirectory(prefix="omp_t1a_rt_") as tmp:
            tmp_path = Path(tmp)
            md_store = MarkdownOMPStore(
                tmp_path / "md_store",
                origin="omp:bench:markdown",
                id_factory=DeterministicUUIDFactory(seed=seed),
                check_credentials=False,
            )
            d_store = SQLiteOMPStore(
                ":memory:",
                origin="omp:bench:sqlite_rt",
                id_factory=DeterministicUUIDFactory(seed=seed + 1000),
                check_credentials=False,
            )
            try:
                b1_rev_map: dict[tuple[str, str], str] = {}
                b1_id_map: dict[str, str] = {}
                c_rev_map: dict[tuple[str, str], str] = {}
                c_id_map: dict[str, str] = {}
                d_rev_map: dict[tuple[str, str], str] = {}
                d_id_map: dict[str, str] = {}

                for sess in case.sessions:
                    req = {"body": sess.raw_text}
                    ident_b1, rev_b1 = _extract_id_rev(b1_store.remember(req))
                    b1_rev_map[(ident_b1, rev_b1)] = sess.session_id
                    b1_id_map[ident_b1] = sess.session_id

                    ident_c, rev_c = _extract_id_rev(c_store.remember(req))
                    c_rev_map[(ident_c, rev_c)] = sess.session_id
                    c_id_map[ident_c] = sess.session_id

                    ident_d, rev_d = _extract_id_rev(md_store.remember(req))
                    d_rev_map[(ident_d, rev_d)] = sess.session_id
                    d_id_map[ident_d] = sess.session_id

                # Round-trip Arm D: MarkdownOMPStore -> Bundle -> SQLiteOMPStore
                bundle_dir = tmp_path / "bundle"
                md_store.export_bundle(bundle_dir, selection="snapshot", intent="copy")
                d_store.import_bundle(bundle_dir)

                # Snapshot full JSON objects from Arm C for accurate Token Economics comparison
                c_inline = c_store.export_inline(selection="snapshot", intent="copy")
                full_mem_by_id: dict[str, dict[str, Any]] = {
                    m["identifier"]: m for m in c_inline.get("memories", [])
                }

                # Full Raw Markdown dump of the case (what a naive Markdown harness injects)
                md_root = tmp_path / "md_store"
                all_md_files = sorted(p for p in md_root.rglob("*.md") if ".omp" not in p.parts)
                all_md_dump = "\n\n".join(p.read_text(encoding="utf-8") for p in all_md_files)
                all_md_toks, tokenizer_method = estimate_tokens(all_md_dump)

                # Map identifier -> raw markdown file text on disk (skipping MEMORY.md index)
                md_file_by_id: dict[str, str] = {}
                for p in all_md_files:
                    if p.name == "MEMORY.md":
                        continue
                    txt = p.read_text(encoding="utf-8")
                    m_id = re.search(
                        r"^identifier:\s*['\"]?([0-9a-f-]{36})['\"]?\s*$",
                        txt,
                        re.MULTILINE,
                    )
                    if m_id:
                        md_file_by_id[m_id.group(1)] = txt

                fetch_limit = max(top_k * 2, 10)
                arm_stores: dict[str, tuple[Any, dict[tuple[str, str], str], dict[str, str]]] = {
                    "flat_append": (b1_store, b1_rev_map, b1_id_map),
                    "omp_native": (c_store, c_rev_map, c_id_map),
                    "omp_roundtrip": (d_store, d_rev_map, d_id_map),
                }

                for q in case.questions:
                    is_abs = q.is_abstention or not q.gold_session_ids

                    # Arm A: Stateless
                    if is_abs:
                        abs_records["stateless"].append(
                            _evaluate_abstention_record(q, [], [], [], top_k=top_k)
                        )
                    else:
                        ans_records["stateless"].append(
                            _evaluate_query_record(q, [], [], top_k=top_k)
                        )

                    for arm_name, (store, rev_map, id_map) in arm_stores.items():
                        resp = store.recall({"query": q.question, "limit": fetch_limit})
                        results = resp.get("results", [])
                        sess_ids, mems = _dedupe_session_ids(results, rev_map, id_map)
                        scores = [float(r.get("score", 0.0)) for r in results]

                        if arm_name == "omp_native":
                            top_mems = mems[:top_k]
                            proj_json = json.dumps(
                                [project_for_model(m) for m in top_mems],
                                ensure_ascii=False,
                            )
                            full_json = json.dumps(
                                [full_mem_by_id.get(m.get("identifier", ""), m) for m in top_mems],
                                ensure_ascii=False,
                            )
                            ret_md_dump = "\n\n".join(
                                md_file_by_id.get(
                                    str(m.get("identifier", "")), str(m.get("body", ""))
                                )
                                for m in top_mems
                            )
                            p_toks, tokenizer_method = estimate_tokens(proj_json)
                            f_toks, _ = estimate_tokens(full_json)
                            rm_toks, _ = estimate_tokens(ret_md_dump)
                            model_proj_tokens_list.append(p_toks)
                            full_json_tokens_list.append(f_toks)
                            raw_md_retrieved_tokens_list.append(rm_toks)
                            raw_md_all_sessions_tokens_list.append(all_md_toks)

                        if is_abs:
                            abs_records[arm_name].append(
                                _evaluate_abstention_record(q, sess_ids, mems, scores, top_k=top_k)
                            )
                        else:
                            ans_records[arm_name].append(
                                _evaluate_query_record(q, sess_ids, mems, top_k=top_k)
                            )
            finally:
                b1_store.close()
                c_store.close()
                md_store.close()
                d_store.close()

    overall = {arm: _summarize_arm_records(ans_records[arm], include_stale=False) for arm in arms}
    by_category = _group_by_category(ans_records, include_stale=False)
    comparisons = {
        "omp_native_vs_flat_append": _compare_arms(
            ans_records["omp_native"], ans_records["flat_append"], seed=seed
        ),
        "omp_roundtrip_vs_omp_native": _compare_arms(
            ans_records["omp_roundtrip"], ans_records["omp_native"], seed=seed
        ),
        "omp_native_vs_stateless": _compare_arms(
            ans_records["omp_native"], ans_records["stateless"], seed=seed
        ),
    }

    exact_rank_d_c = all(
        a["retrieved_session_ids"] == b["retrieved_session_ids"]
        for a, b in zip(ans_records["omp_roundtrip"], ans_records["omp_native"])
    )
    exact_rank_c_b1 = all(
        a["retrieved_session_ids"] == b["retrieved_session_ids"]
        for a, b in zip(ans_records["omp_native"], ans_records["flat_append"])
    )

    n_tok = len(model_proj_tokens_list)
    mean_proj = sum(model_proj_tokens_list) / n_tok if n_tok else 0.0
    mean_full = sum(full_json_tokens_list) / n_tok if n_tok else 0.0
    mean_raw_md_ret = sum(raw_md_retrieved_tokens_list) / n_tok if n_tok else 0.0
    mean_raw_md_all = sum(raw_md_all_sessions_tokens_list) / n_tok if n_tok else 0.0
    savings_vs_full_pct = round((1.0 - mean_proj / mean_full) * 100.0, 2) if mean_full > 0 else 0.0
    savings_vs_raw_md_ret_pct = (
        round((1.0 - mean_proj / mean_raw_md_ret) * 100.0, 2) if mean_raw_md_ret > 0 else 0.0
    )
    savings_vs_raw_md_all_pct = (
        round((1.0 - mean_proj / mean_raw_md_all) * 100.0, 2) if mean_raw_md_all > 0 else 0.0
    )

    return {
        "overall": overall,
        "by_category": by_category,
        "comparisons": comparisons,
        "neutrality_checks": {
            "delta_d_minus_c_recall_at_5": round(
                overall["omp_roundtrip"]["recall_at_5"] - overall["omp_native"]["recall_at_5"], 6
            ),
            "delta_c_minus_b1_recall_at_5": round(
                overall["omp_native"]["recall_at_5"] - overall["flat_append"]["recall_at_5"], 6
            ),
            "delta_d_minus_c_mrr": round(
                overall["omp_roundtrip"]["mrr"] - overall["omp_native"]["mrr"], 6
            ),
            "delta_c_minus_b1_mrr": round(
                overall["omp_native"]["mrr"] - overall["flat_append"]["mrr"], 6
            ),
            "exact_ranking_parity_d_vs_c": exact_rank_d_c,
            "exact_ranking_parity_c_vs_b1": exact_rank_c_b1,
        },
        "token_economics": {
            "tokenizer": tokenizer_method,
            "n_queries": n_tok,
            "mean_model_projection_tokens": round(mean_proj, 2),
            "mean_full_json_tokens": round(mean_full, 2),
            "mean_raw_markdown_retrieved_tokens": round(mean_raw_md_ret, 2),
            "mean_raw_markdown_all_sessions_tokens": round(mean_raw_md_all, 2),
            "savings_vs_full_json_pct": savings_vs_full_pct,
            "savings_vs_raw_markdown_retrieved_pct": savings_vs_raw_md_ret_pct,
            "savings_vs_raw_markdown_all_sessions_pct": savings_vs_raw_md_all_pct,
        },
        "abstention_neutrality": _summarize_abstention_records(abs_records),
    }


def _ingest_lifecycle_events_omp(
    store: SQLiteOMPStore | MarkdownOMPStore,
    events: Sequence[LifecycleEvent],
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    slot_heads: dict[str, tuple[str, str]] = {}
    rev_map: dict[tuple[str, str], str] = {}
    id_map: dict[str, str] = {}

    for ev in events:
        if ev.action == "supersede" and ev.slot_key in slot_heads:
            prev_id, prev_rev = slot_heads[ev.slot_key]
            req: dict[str, Any] = {
                "identifier": prev_id,
                "supersedes": [prev_rev],
                "body": ev.body,
            }
            if ev.valid_from is not None:
                req["valid_from"] = ev.valid_from
            if ev.valid_until is not None:
                req["valid_until"] = ev.valid_until
            ident, rev = _extract_id_rev(store.remember(req))
            slot_heads[ev.slot_key] = (ident, rev)
            rev_map[(ident, rev)] = ev.session_id
            id_map[ident] = ev.session_id
        elif ev.action == "time_scoped":
            # Explicitly NO `supersedes` edge; scoped strictly by half-open [valid_from, valid_until)
            req = {"body": ev.body}
            if ev.valid_from is not None:
                req["valid_from"] = ev.valid_from
            if ev.valid_until is not None:
                req["valid_until"] = ev.valid_until
            ident, rev = _extract_id_rev(store.remember(req))
            rev_map[(ident, rev)] = ev.session_id
            id_map[ident] = ev.session_id
        else:
            req = {"body": ev.body}
            if ev.valid_from is not None:
                req["valid_from"] = ev.valid_from
            if ev.valid_until is not None:
                req["valid_until"] = ev.valid_until
            ident, rev = _extract_id_rev(store.remember(req))
            slot_heads[ev.slot_key] = (ident, rev)
            rev_map[(ident, rev)] = ev.session_id
            id_map[ident] = ev.session_id

    return (rev_map, id_map)


def _compute_stale_sessions(
    events: Sequence[LifecycleEvent],
    valid_at_iso: str | None,
) -> set[str]:
    """Identify sessions superseded by later events or expired relative to `valid_at_iso`."""
    stale: set[str] = set()
    slot_latest_session: dict[str, str] = {}
    valid_at_dt = _safe_parse_iso(valid_at_iso) if valid_at_iso else None

    for ev in events:
        if ev.action == "supersede":
            if ev.slot_key in slot_latest_session:
                prev_sid = slot_latest_session[ev.slot_key]
                if prev_sid != ev.session_id:
                    stale.add(prev_sid)
            slot_latest_session[ev.slot_key] = ev.session_id
        elif ev.action == "time_scoped":
            if valid_at_dt is not None:
                vf_dt = _safe_parse_iso(ev.valid_from) if ev.valid_from else None
                vu_dt = _safe_parse_iso(ev.valid_until) if ev.valid_until else None
                if (vf_dt is not None and valid_at_dt < vf_dt) or (
                    vu_dt is not None and valid_at_dt >= vu_dt
                ):
                    stale.add(ev.session_id)
        else:
            slot_latest_session[ev.slot_key] = ev.session_id

    return stale


def _run_track_1b(
    cases: Sequence[BenchmarkCase],
    *,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    """Track 1B: Question-Blind Shared-Observer Lifecycle Lift across B1, B2, C, D."""
    observer = QuestionBlindObserver()
    arms = ("flat_append", "flat_lww", "omp_native", "omp_roundtrip")
    ans_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    abs_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    event_counts: dict[str, int] = defaultdict(int)

    for case in cases:
        # STRICT ANTI-LEAKAGE: observer sees ONLY case.sessions!
        events = observer.observe_sessions(case.sessions)
        for ev in events:
            event_counts[ev.action] += 1

        b1_store = FlatControlStore(
            mode="append",
            id_factory=DeterministicUUIDFactory(seed=seed),
            origin="flat:bench:append",
        )
        b2_store = FlatControlStore(
            mode="lww",
            id_factory=DeterministicUUIDFactory(seed=seed),
            origin="flat:bench:lww",
        )
        c_store = SQLiteOMPStore(
            ":memory:",
            origin="omp:bench:sqlite",
            id_factory=DeterministicUUIDFactory(seed=seed),
            check_credentials=False,
        )
        with tempfile.TemporaryDirectory(prefix="omp_t1b_rt_") as tmp:
            tmp_path = Path(tmp)
            md_store = MarkdownOMPStore(
                tmp_path / "md_store",
                origin="omp:bench:markdown",
                id_factory=DeterministicUUIDFactory(seed=seed),
                check_credentials=False,
            )
            d_store = SQLiteOMPStore(
                ":memory:",
                origin="omp:bench:sqlite_rt",
                id_factory=DeterministicUUIDFactory(seed=seed + 1000),
                check_credentials=False,
            )
            try:
                # Arm B1: Flat Append-Only (ignores supersedes, slot_key, valid_from/valid_until)
                b1_rev_map: dict[tuple[str, str], str] = {}
                b1_id_map: dict[str, str] = {}
                for ev in events:
                    ident, rev = _extract_id_rev(
                        b1_store.remember({"body": ev.body, "created_at": ev.created_at})
                    )
                    b1_rev_map[(ident, rev)] = ev.session_id
                    b1_id_map[ident] = ev.session_id

                # Arm B2: Flat Naive LWW (overwrites in place by slot_key; ignores validity intervals)
                b2_rev_map: dict[tuple[str, str], str] = {}
                b2_id_map: dict[str, str] = {}
                for ev in events:
                    ident, rev = _extract_id_rev(
                        b2_store.remember(
                            {"body": ev.body, "created_at": ev.created_at},
                            slot_key=ev.slot_key,
                        )
                    )
                    b2_rev_map[(ident, rev)] = ev.session_id
                    b2_id_map[ident] = ev.session_id

                # Arm C: OMP Native (SQLiteOMPStore)
                c_rev_map, c_id_map = _ingest_lifecycle_events_omp(c_store, events)

                # Arm D: OMP Roundtrip (MarkdownOMPStore -> Bundle -> SQLiteOMPStore)
                d_rev_map, d_id_map = _ingest_lifecycle_events_omp(md_store, events)
                bundle_dir = tmp_path / "bundle"
                md_store.export_bundle(bundle_dir, selection="snapshot", intent="copy")
                d_store.import_bundle(bundle_dir)

                fetch_limit = max(top_k * 5, 25)
                arm_stores = {
                    "flat_append": (b1_store, b1_rev_map, b1_id_map),
                    "flat_lww": (b2_store, b2_rev_map, b2_id_map),
                    "omp_native": (c_store, c_rev_map, c_id_map),
                    "omp_roundtrip": (d_store, d_rev_map, d_id_map),
                }

                for q in case.questions:
                    is_abs = q.is_abstention or not q.gold_session_ids
                    valid_at = parse_query_date_iso(q)
                    stale_sids = _compute_stale_sessions(events, valid_at)

                    for arm_name, (store, rev_map, id_map) in arm_stores.items():
                        req: dict[str, Any] = {"query": q.question, "limit": fetch_limit}
                        if valid_at is not None and arm_name in {"omp_native", "omp_roundtrip"}:
                            req["valid_at"] = valid_at
                        resp = store.recall(req)
                        results = resp.get("results", [])
                        sess_ids, mems = _dedupe_session_ids(results, rev_map, id_map)
                        scores = [float(r.get("score", 0.0)) for r in results]

                        if is_abs:
                            abs_records[arm_name].append(
                                _evaluate_abstention_record(q, sess_ids, mems, scores, top_k=top_k)
                            )
                        else:
                            ans_records[arm_name].append(
                                _evaluate_query_record(
                                    q,
                                    sess_ids,
                                    mems,
                                    top_k=top_k,
                                    stale_session_ids=stale_sids,
                                )
                            )
            finally:
                b1_store.close()
                b2_store.close()
                c_store.close()
                md_store.close()
                d_store.close()

    overall = {arm: _summarize_arm_records(ans_records[arm], include_stale=True) for arm in arms}
    by_category = _group_by_category(ans_records, include_stale=True)
    comparisons = {
        "omp_native_vs_flat_append": _compare_arms(
            ans_records["omp_native"], ans_records["flat_append"], seed=seed
        ),
        "omp_native_vs_flat_lww": _compare_arms(
            ans_records["omp_native"], ans_records["flat_lww"], seed=seed
        ),
        "omp_roundtrip_vs_omp_native": _compare_arms(
            ans_records["omp_roundtrip"], ans_records["omp_native"], seed=seed
        ),
    }

    return {
        "observer_event_counts": {
            "create": event_counts["create"],
            "supersede": event_counts["supersede"],
            "time_scoped": event_counts["time_scoped"],
        },
        "overall": overall,
        "by_category": by_category,
        "comparisons": comparisons,
        "roundtrip_fidelity": {
            "delta_d_minus_c_recall_at_5": round(
                overall["omp_roundtrip"]["recall_at_5"] - overall["omp_native"]["recall_at_5"], 6
            ),
            "delta_d_minus_c_mrr": round(
                overall["omp_roundtrip"]["mrr"] - overall["omp_native"]["mrr"], 6
            ),
            "exact_ranking_parity_d_vs_c": all(
                a["retrieved_session_ids"] == b["retrieved_session_ids"]
                for a, b in zip(ans_records["omp_roundtrip"], ans_records["omp_native"])
            ),
        },
        "abstention_neutrality": _summarize_abstention_records(abs_records),
    }


def run_benchmark_ablation(
    cases: Sequence[BenchmarkCase],
    *,
    dataset_name: str,
    dataset_source: str,
    dataset_sha256: str,
    top_k: int = 5,
    seed: int = 42,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run controlled Track 1A (Neutrality) and Track 1B (Lifecycle Lift) ablations."""
    total_questions = sum(len(c.questions) for c in cases)
    n_abstention = sum(
        1 for c in cases for q in c.questions if q.is_abstention or not q.gold_session_ids
    )
    n_answerable = total_questions - n_abstention
    n_sessions = sum(len(c.sessions) for c in cases)

    track_1a = _run_track_1a(cases, top_k=top_k, seed=seed)
    track_1b = _run_track_1b(cases, top_k=top_k, seed=seed)

    metadata: dict[str, Any] = {
        "dataset_name": dataset_name,
        "dataset_source": dataset_source,
        "dataset_sha256": dataset_sha256,
        "n_cases": len(cases),
        "n_sessions": n_sessions,
        "n_questions": total_questions,
        "n_answerable": n_answerable,
        "n_abstention": n_abstention,
        "top_k": top_k,
        "seed": seed,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return {
        "metadata": metadata,
        "track_1a": track_1a,
        "track_1b": track_1b,
    }
