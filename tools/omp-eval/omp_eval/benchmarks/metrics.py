"""Retrieval, answer-scoring, token-estimation, and paired statistical metrics."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from typing import Any

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")

_TIKTOKEN_ENC: Any | None = None
_TIKTOKEN_CHECKED: bool = False


def _get_tiktoken_encoder() -> Any | None:
    """Load tiktoken cl100k_base once if installed and usable offline."""
    global _TIKTOKEN_ENC, _TIKTOKEN_CHECKED
    if _TIKTOKEN_CHECKED:
        return _TIKTOKEN_ENC
    _TIKTOKEN_CHECKED = True
    try:
        import tiktoken  # type: ignore[import-not-found]

        _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
    except (ImportError, OSError, ValueError, RuntimeError):
        _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """Fraction of unique gold IDs appearing in the top-k retrieved IDs.

    Returns 0.0 safely if `gold_ids` is empty or `k <= 0` (never raises ZeroDivisionError).
    """
    if k <= 0 or not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    if not gold_set:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & gold_set) / len(gold_set)


def hit_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int,
    *,
    require_all: bool = True,
) -> bool:
    """Binary top-k retrieval hit for McNemar's paired test."""
    if k <= 0 or not gold_ids:
        return False
    gold_set = set(gold_ids)
    top_k = set(retrieved_ids[:k])
    if require_all:
        return gold_set.issubset(top_k)
    return bool(top_k & gold_set)


def mrr(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    """Mean Reciprocal Rank for a single query (reciprocal rank of first gold hit)."""
    if not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """Binary-relevance NDCG@k with duplicate-hit protection and zero-division guard."""
    if k <= 0 or not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    seen: set[str] = set()
    dcg = 0.0
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in gold_set and rid not in seen:
            seen.add(rid)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_set), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def normalize_answer(text: Any) -> str:
    """Normalize answers with mandatory numeric coercion (LoCoMo int answers)."""
    if text is None:
        return ""
    s = str(text).lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: Any, gold: Any) -> float:
    """Bag-of-words token-level F1 after `normalize_answer`."""
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(gold_toks)
    return 2.0 * precision * recall / (precision + recall)


def _normalize_locomo_category(category: int | str | None) -> str:
    if category is None:
        return ""
    cat_str = str(category).strip().lower()
    mapping = {
        "1": "multi-hop",
        "2": "temporal",
        "3": "open-domain",
        "4": "single-hop",
        "5": "adversarial",
    }
    return mapping.get(cat_str, cat_str)


def locomo_token_f1(pred: Any, gold: Any, category: int | str | None = None) -> float:
    """Official LoCoMo token F1 normalization across categories 1-5.

    - Category 1 (multi-hop): comma-separated sub-answer phrase-split partial F1
      matching `snap-research/locomo` `evaluation.py`.
    - Category 3 (open-domain): `str(gold).split(";")[0].strip()`.
    - Numeric answers are always coerced via `str(...)`.
    """
    pred_str = "" if pred is None else str(pred)
    gold_str = "" if gold is None else str(gold)
    cat = _normalize_locomo_category(category)

    if cat == "open-domain":
        gold_str = gold_str.split(";")[0].strip()
        return token_f1(pred_str, gold_str)

    if cat == "multi-hop":
        gold_parts = [part.strip() for part in gold_str.split(",") if part.strip()]
        if not gold_parts:
            return token_f1(pred_str, gold_str)
        pred_parts = [part.strip() for part in pred_str.split(",") if part.strip()]
        if not pred_parts:
            return 0.0
        # Match snap-research/locomo: for each gold sub-answer, take max F1 over pred sub-phrases
        scores = [max(token_f1(p, g) for p in pred_parts) for g in gold_parts]
        return sum(scores) / len(scores)

    return token_f1(pred_str, gold_str)


def answer_span_containment(
    retrieved_texts: Sequence[str],
    gold: Any,
    *,
    category: int | str | None = None,
) -> float:
    """Check whether normalized gold answer span(s) appear in concatenated retrieved texts."""
    if gold is None:
        return 0.0
    gold_str = str(gold)
    cat = _normalize_locomo_category(category)
    if cat == "open-domain":
        gold_str = gold_str.split(";")[0].strip()

    norm_retrieved_concat = normalize_answer(" ".join(retrieved_texts))
    if not norm_retrieved_concat:
        return 0.0

    if cat == "multi-hop" and "," in gold_str:
        parts = [normalize_answer(p) for p in gold_str.split(",")]
        parts = [p for p in parts if p]
        if not parts:
            return 0.0
        hits = sum(1 for p in parts if p in norm_retrieved_concat)
        return hits / len(parts)

    norm_gold = normalize_answer(gold_str)
    if not norm_gold:
        return 0.0
    return 1.0 if norm_gold in norm_retrieved_concat else 0.0


def estimate_tokens(text: str) -> tuple[int, str]:
    """Estimate token count using tiktoken if available, else calibrated heuristic.

    Returns `(count, method_label)` so reports explicitly label the tokenizer used.
    """
    enc = _get_tiktoken_encoder()
    if enc is not None:
        if not text:
            return (0, "tiktoken:cl100k_base")
        return (len(enc.encode(text)), "tiktoken:cl100k_base")
    if not text:
        return (0, "heuristic:chars_div_4")
    return (max(1, round(len(text) / 4.0)), "heuristic:chars_div_4")


def mcnemar_test(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> dict[str, Any]:
    """Paired McNemar's test for binary outcomes (hits_a vs hits_b).

    - b = count(A=1, B=0), c = count(A=0, B=1).
    - b + c == 0 -> p_value = 1.0, method = "exact_zero_discordant".
    - b + c < 25 -> exact two-sided binomial using math.comb, method = "exact_binomial".
    - Else -> continuity-corrected chi-squared with erfc p-value, method = "chi2_cc".
    """
    if len(hits_a) != len(hits_b):
        raise ValueError(
            f"mcnemar_test inputs must have equal length: {len(hits_a)} != {len(hits_b)}"
        )
    b = 0
    c = 0
    for a, b_val in zip(hits_a, hits_b):
        a_bool = bool(a)
        b_bool = bool(b_val)
        if a_bool and not b_bool:
            b += 1
        elif not a_bool and b_bool:
            c += 1

    n_discordant = b + c
    if n_discordant == 0:
        return {
            "b": 0,
            "c": 0,
            "n_discordant": 0,
            "n_total": len(hits_a),
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_zero_discordant",
        }

    if n_discordant < 25:
        k = min(b, c)
        tail_sum = sum(math.comb(n_discordant, i) for i in range(k + 1))
        p_value = min(1.0, (2.0 * tail_sum) / (2**n_discordant))
        return {
            "b": b,
            "c": c,
            "n_discordant": n_discordant,
            "n_total": len(hits_a),
            "statistic": float(k),
            "p_value": round(p_value, 6),
            "method": "exact_binomial",
        }

    chi2 = ((abs(b - c) - 1.0) ** 2) / n_discordant
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b": b,
        "c": c,
        "n_discordant": n_discordant,
        "n_total": len(hits_a),
        "statistic": round(chi2, 6),
        "p_value": round(p_value, 6),
        "method": "chi2_cc",
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired percentile bootstrap 95% confidence interval for mean(vals_a - vals_b)."""
    if len(vals_a) != len(vals_b):
        raise ValueError(
            f"paired_bootstrap_ci inputs must have equal length: {len(vals_a)} != {len(vals_b)}"
        )
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    if n == 0:
        return {
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n": 0,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total / n)

    boot_means.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1)))

    return {
        "mean_diff": round(mean_diff, 6),
        "ci_low": round(boot_means[lo_idx], 6),
        "ci_high": round(boot_means[hi_idx], 6),
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
    }
