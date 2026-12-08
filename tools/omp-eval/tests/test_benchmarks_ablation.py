"""Tests for Pillar 1 public benchmark ablations (LoCoMo, LongMemEval, metrics, observer)."""

from __future__ import annotations

import shutil
from pathlib import Path

from omp_eval.benchmarks import (
    BenchmarkCase,
    BenchmarkQuestion,
    QuestionBlindObserver,
    SessionRecord,
    answer_span_containment,
    estimate_tokens,
    load_locomo_cases,
    load_longmemeval_cases,
    locomo_token_f1,
    mcnemar_test,
    mrr,
    ndcg_at_k,
    normalize_answer,
    paired_bootstrap_ci,
    parse_query_date_iso,
    recall_at_k,
    run_benchmark_ablation,
    run_locomo_benchmark,
    run_longmemeval_benchmark,
    token_f1,
)
from omp_eval.schema import parse_iso8601

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Metrics & Statistics Tests
# ---------------------------------------------------------------------------


def test_retrieval_metrics_and_zero_division_guards() -> None:
    assert recall_at_k(["s1", "s2", "s3"], ["s2"], 1) == 0.0
    assert recall_at_k(["s1", "s2", "s3"], ["s2"], 3) == 1.0
    assert recall_at_k(["s1", "s2", "s3"], ["s1", "s4"], 3) == 0.5
    assert mrr(["s1", "s2", "s3"], ["s2"]) == 0.5
    assert mrr(["s1", "s2"], ["s9"]) == 0.0
    assert ndcg_at_k(["s1", "s2"], ["s1"], 5) == 1.0
    assert 0.0 < ndcg_at_k(["s2", "s1"], ["s1"], 5) < 1.0

    # Zero-division guards on empty gold_ids (abstention) or k <= 0
    assert recall_at_k(["s1", "s2"], [], 5) == 0.0
    assert recall_at_k(["s1", "s2"], ["s1"], 0) == 0.0
    assert mrr(["s1", "s2"], []) == 0.0
    assert ndcg_at_k(["s1", "s2"], [], 5) == 0.0
    assert ndcg_at_k(["s1", "s2"], ["s1"], 0) == 0.0


def test_locomo_normalization_and_answer_span() -> None:
    # Numeric coercion
    assert normalize_answer(2023) == "2023"
    assert token_f1("2023", 2023) == 1.0
    assert locomo_token_f1("3", 3, category=4) == 1.0

    # Category 1 (multi-hop): comma-separated sub-answer phrase-split partial F1
    assert locomo_token_f1("Kyoto, Paris", "Kyoto, Paris", category=1) == 1.0
    assert locomo_token_f1("Kyoto, Berlin", "Kyoto, Paris", category=1) == 0.5
    assert locomo_token_f1("Kyoto", "Kyoto, Paris", category="multi-hop") == 0.5

    # Category 3 (open-domain): split(";")[0].strip()
    assert locomo_token_f1("Seattle", "Seattle; relocated in July 2023", category=3) == 1.0
    assert locomo_token_f1("Seattle", "Seattle; extra explanation", category="open-domain") == 1.0

    # Answer-span containment
    assert (
        answer_span_containment(["She moved to Seattle in July."], "Seattle; moved", category=3)
        == 1.0
    )
    assert answer_span_containment(["Visited Kyoto and Paris."], "Kyoto, Paris", category=1) == 1.0
    assert answer_span_containment(["Visited Kyoto only."], "Kyoto, Paris", category=1) == 0.5
    assert answer_span_containment(["Adopted 3 dogs."], 3, category=4) == 1.0


def test_estimate_tokens_returns_count_and_method() -> None:
    zero_count, method = estimate_tokens("")
    assert zero_count == 0
    assert method in {"tiktoken:cl100k_base", "heuristic:chars_div_4"}

    count, method2 = estimate_tokens("Open Memory Protocol evaluation suite")
    assert isinstance(count, int) and count >= 1
    assert method2 == method


def test_mcnemar_exact_binomial_zero_discordant_and_chi2() -> None:
    # b + c == 0 -> exact_zero_discordant, p_value = 1.0
    res_zero = mcnemar_test([True, False, True], [True, False, True])
    assert res_zero["b"] == 0 and res_zero["c"] == 0
    assert res_zero["p_value"] == 1.0
    assert res_zero["method"] == "exact_zero_discordant"

    # b + c < 25 -> exact_binomial via math.comb: b=6, c=0 => 2 * C(6,0) / 2^6 = 2/64 = 0.03125
    res_binom = mcnemar_test([True] * 6 + [False] * 4, [False] * 10)
    assert res_binom["b"] == 6 and res_binom["c"] == 0
    assert res_binom["method"] == "exact_binomial"
    assert res_binom["p_value"] == 0.03125

    # b + c >= 25 -> continuity-corrected chi2
    res_chi2 = mcnemar_test([True] * 30 + [False] * 5, [False] * 30 + [True] * 5)
    assert res_chi2["b"] == 30 and res_chi2["c"] == 5
    assert res_chi2["method"] == "chi2_cc"
    assert 0.0 <= res_chi2["p_value"] < 0.001


def test_paired_bootstrap_ci() -> None:
    same = paired_bootstrap_ci([0.5, 1.0, 0.0], [0.5, 1.0, 0.0], seed=42)
    assert same["mean_diff"] == 0.0
    assert same["ci_low"] == 0.0
    assert same["ci_high"] == 0.0
    assert same["n"] == 3

    lift = paired_bootstrap_ci([1.0] * 10, [0.0] * 10, seed=42)
    assert lift["mean_diff"] == 1.0
    assert lift["ci_low"] == 1.0
    assert lift["ci_high"] == 1.0

    empty = paired_bootstrap_ci([], [])
    assert empty["n"] == 0 and empty["mean_diff"] == 0.0


# ---------------------------------------------------------------------------
# QuestionBlindObserver & Track 1A / 1B Ablation Tests
# ---------------------------------------------------------------------------


def test_question_blind_observer_emits_create_supersede_and_time_scoped() -> None:
    sessions = [
        SessionRecord(
            session_id="s1",
            timestamp_iso="2024-01-10T10:00:00Z",
            turns=[{"role": "user", "content": "I live in Austin. My favorite editor is Vim."}],
            raw_text="user: I live in Austin. My favorite editor is Vim.",
        ),
        SessionRecord(
            session_id="s2",
            timestamp_iso="2024-02-25T10:00:00Z",
            turns=[
                {
                    "role": "user",
                    "content": "From 2024-03-01 to 2024-03-15 I am staying in Tokyo for a summit.",
                }
            ],
            raw_text="user: From 2024-03-01 to 2024-03-15 I am staying in Tokyo for a summit.",
        ),
        SessionRecord(
            session_id="s3",
            timestamp_iso="2024-04-01T10:00:00Z",
            turns=[
                {"role": "user", "content": "I moved to Seattle. I switched from Vim to Neovim."}
            ],
            raw_text="user: I moved to Seattle. I switched from Vim to Neovim.",
        ),
    ]
    observer = QuestionBlindObserver()
    events = observer.observe_sessions(sessions)

    actions = [ev.action for ev in events]
    assert "create" in actions
    assert "supersede" in actions
    assert "time_scoped" in actions

    loc_events = [ev for ev in events if ev.slot_key == "user:location"]
    # Austin (create), Tokyo (time_scoped), Seattle (supersede)
    assert [ev.action for ev in loc_events] == ["create", "time_scoped", "supersede"]
    assert loc_events[0].valid_until is None
    assert loc_events[1].valid_from == "2024-03-01T00:00:00Z"
    assert loc_events[1].valid_until == "2024-03-16T00:00:00Z"
    assert loc_events[2].valid_until is None

    # Query-text-only date parser
    q_dated = BenchmarkQuestion(
        question_id="q1",
        conversation_id="c1",
        category="temporal-reasoning",
        question="Where was I staying on 2024-03-10?",
        question_date_iso="2024-04-15T12:00:00Z",
        gold_session_ids=["s2"],
        answer="Tokyo",
    )
    assert parse_query_date_iso(q_dated) == "2024-03-10T12:00:00Z"


def test_track_1a_exact_parity_including_forced_bm25_tie() -> None:
    # Two sessions with identical BM25 scores for query "alpha beta" force tie-breaking on identifier ASC
    case = BenchmarkCase(
        case_id="tie-case",
        sessions=[
            SessionRecord(
                session_id="tie_s1",
                timestamp_iso="2024-01-01T00:00:00Z",
                turns=[{"role": "user", "content": "alpha beta gamma"}],
                raw_text="alpha beta gamma",
            ),
            SessionRecord(
                session_id="tie_s2",
                timestamp_iso="2024-01-02T00:00:00Z",
                turns=[{"role": "user", "content": "alpha beta delta"}],
                raw_text="alpha beta delta",
            ),
            SessionRecord(
                session_id="other_s3",
                timestamp_iso="2024-01-03T00:00:00Z",
                turns=[{"role": "user", "content": "completely unrelated topic"}],
                raw_text="completely unrelated topic",
            ),
        ],
        questions=[
            BenchmarkQuestion(
                question_id="q_tie",
                conversation_id="tie-case",
                category="single-hop",
                question="alpha beta",
                question_date_iso="2024-02-01T00:00:00Z",
                gold_session_ids=["tie_s1"],
                answer="gamma",
            )
        ],
    )

    result = run_benchmark_ablation(
        [case],
        dataset_name="synthetic_tie",
        dataset_source="unit_test",
        dataset_sha256="0" * 64,
        top_k=5,
    )
    t1a = result["track_1a"]
    checks = t1a["neutrality_checks"]
    assert checks["delta_d_minus_c_recall_at_5"] == 0.0
    assert checks["delta_c_minus_b1_recall_at_5"] == 0.0
    assert checks["delta_d_minus_c_mrr"] == 0.0
    assert checks["delta_c_minus_b1_mrr"] == 0.0
    assert checks["exact_ranking_parity_d_vs_c"] is True
    assert checks["exact_ranking_parity_c_vs_b1"] is True

    # Model projection must reduce tokens vs full OMP JSON
    tok = t1a["token_economics"]
    assert tok["mean_model_projection_tokens"] < tok["mean_full_json_tokens"]
    assert tok["savings_vs_full_json_pct"] > 0.0


def test_track_1b_question_blind_lift_over_flat_append_and_flat_lww() -> None:
    # Case 1: Supersession lift over flat_append (old session has denser lexical overlap)
    case_update = BenchmarkCase(
        case_id="lift-update",
        sessions=[
            SessionRecord(
                session_id="s_old",
                timestamp_iso="2024-01-01T10:00:00Z",
                turns=[
                    {
                        "role": "user",
                        "content": "I live in Austin and my current residence city home is Austin.",
                    }
                ],
                raw_text="user: I live in Austin and my current residence city home is Austin.",
            ),
            SessionRecord(
                session_id="s_new",
                timestamp_iso="2024-04-01T10:00:00Z",
                turns=[{"role": "user", "content": "I moved to Seattle as my city residence."}],
                raw_text="user: I moved to Seattle as my city residence.",
            ),
        ],
        questions=[
            BenchmarkQuestion(
                question_id="q_upd",
                conversation_id="lift-update",
                category="knowledge-update",
                question="What is my current city residence home?",
                question_date_iso="2024-05-01T10:00:00Z",
                gold_session_ids=["s_new"],
                answer="Seattle",
            )
        ],
    )

    # Case 2: Bi-temporal lift over BOTH flat_append (expired stays active) and flat_lww (overwrites permanent home)
    case_bitemporal = BenchmarkCase(
        case_id="lift-bitemporal",
        sessions=[
            SessionRecord(
                session_id="s_perm",
                timestamp_iso="2024-01-05T10:00:00Z",
                turns=[
                    {"role": "user", "content": "I live in Denver as my permanent home location."}
                ],
                raw_text="user: I live in Denver as my permanent home location.",
            ),
            SessionRecord(
                session_id="s_temp",
                timestamp_iso="2024-02-28T10:00:00Z",
                turns=[
                    {
                        "role": "user",
                        "content": "From 2024-03-01 to 2024-03-15 I am staying in Tokyo for a temporary location summit.",
                    }
                ],
                raw_text="user: From 2024-03-01 to 2024-03-15 I am staying in Tokyo for a temporary location summit.",
            ),
        ],
        questions=[
            BenchmarkQuestion(
                question_id="q_perm_after_trip",
                conversation_id="lift-bitemporal",
                category="temporal-reasoning",
                question="Where is my permanent home location?",
                question_date_iso="2024-04-15T12:00:00Z",
                gold_session_ids=["s_perm"],
                answer="Denver",
            )
        ],
    )

    result = run_benchmark_ablation(
        [case_update, case_bitemporal],
        dataset_name="synthetic_lift",
        dataset_source="unit_test",
        dataset_sha256="1" * 64,
        top_k=5,
    )
    t1b = result["track_1b"]
    overall = t1b["overall"]

    # OMP Native & Roundtrip achieve 100% Recall@1 and 100% Stale-Session Suppression
    assert overall["omp_native"]["recall_at_1"] == 1.0
    assert overall["omp_roundtrip"]["recall_at_1"] == 1.0
    assert overall["omp_native"]["stale_session_suppression_rate"] == 1.0

    # Strictly beats flat_append on Recall@1 and stale suppression
    assert overall["omp_native"]["recall_at_1"] > overall["flat_append"]["recall_at_1"]
    assert (
        overall["omp_native"]["stale_session_suppression_rate"]
        > overall["flat_append"]["stale_session_suppression_rate"]
    )
    # Strictly beats flat_lww on Recall@5 (flat_lww overwrote permanent Denver with temporary Tokyo!)
    assert overall["omp_native"]["recall_at_5"] > overall["flat_lww"]["recall_at_5"]
    assert t1b["roundtrip_fidelity"]["delta_d_minus_c_recall_at_5"] == 0.0
    assert t1b["roundtrip_fidelity"]["exact_ranking_parity_d_vs_c"] is True


# ---------------------------------------------------------------------------
# LoCoMo & LongMemEval End-to-End Smoke Tests
# ---------------------------------------------------------------------------


def test_locomo_loader_categories_stratification_and_ablation() -> None:
    cases, meta = load_locomo_cases(max_questions=5, offline_smoke=True)
    assert len(cases) == 2
    assert meta["dataset_source"] == "offline_smoke_fixture"
    assert len(meta["dataset_sha256"]) == 64
    assert meta["n_questions"] == 5
    # Stratified 1 per category across all 5 official categories
    assert set(meta["category_counts"].keys()) == {
        "multi-hop",
        "temporal",
        "open-domain",
        "single-hop",
        "adversarial",
    }

    all_cases, _ = load_locomo_cases(max_questions=None, offline_smoke=True)
    all_qs = [q for c in all_cases for q in c.questions]
    cat5_qs = [q for q in all_qs if q.category == "adversarial"]
    assert len(cat5_qs) == 2
    for q in cat5_qs:
        assert q.is_abstention is True
        assert q.answer is None
        assert q.adversarial_answer is not None
        assert q.gold_session_ids == []

    # Numeric answer coercion on cat 4 / cat 2
    numeric_qs = [q for q in all_qs if q.answer in {"3", "2021"}]
    assert len(numeric_qs) == 2

    # Full ablation run on smoke fixture
    res = run_locomo_benchmark(max_questions=None, offline_smoke=True)
    assert res["metadata"]["dataset_source"] == "offline_smoke_fixture"
    assert res["metadata"]["n_abstention"] == 2
    assert res["track_1a"]["neutrality_checks"]["delta_d_minus_c_recall_at_5"] == 0.0
    assert res["track_1a"]["neutrality_checks"]["delta_c_minus_b1_recall_at_5"] == 0.0
    assert res["track_1a"]["abstention_neutrality"]["count"] == 2
    assert res["track_1b"]["roundtrip_fidelity"]["delta_d_minus_c_recall_at_5"] == 0.0


def test_longmemeval_smoke_abstention_anti_leakage_and_pooled_oracle(tmp_path: Path) -> None:
    # 1. Smoke mode: verify has_answer stripping and _abs isolation
    cases, meta = load_longmemeval_cases(lme_mode="smoke", max_questions=None)
    assert meta["dataset_source"] == "offline_smoke_fixture"
    assert len(cases) == 7

    abs_cases = [c for c in cases if c.questions[0].is_abstention]
    assert len(abs_cases) == 1
    assert abs_cases[0].questions[0].question_id.endswith("_abs")
    assert abs_cases[0].questions[0].gold_session_ids == []

    # Verify oracle field `has_answer` was stripped from every turn
    for c in cases:
        for s in c.sessions:
            for turn in s.turns:
                assert "has_answer" not in turn

    # 2. Pooled-oracle mode using a cached oracle JSON in tmp_path
    shutil.copyfile(FIXTURES_DIR / "longmemeval_smoke.json", tmp_path / "longmemeval_oracle.json")
    pooled_cases, pooled_meta = load_longmemeval_cases(
        lme_mode="pooled-oracle",
        max_questions=None,
        cache_dir=tmp_path,
        pool_size=10,
    )
    assert pooled_meta["dataset_source"] == "pooled_oracle_40"
    for c in pooled_cases:
        q = c.questions[0]
        q_dt = parse_iso8601(q.question_date_iso or "2099-01-01T00:00:00Z")
        pooled_sids = [s for s in c.sessions if s.session_id.startswith("pool_")]
        assert len(pooled_sids) >= 1
        for ps in pooled_sids:
            # Strict temporal constraint: session_date <= question_date
            assert parse_iso8601(ps.timestamp_iso) <= q_dt
            # Must come from another question
            assert not ps.session_id.startswith(f"pool_{q.question_id}_")

    # 3. End-to-end LongMemEval ablation on smoke fixture (with _abs ZeroDivisionError guard)
    res = run_longmemeval_benchmark(lme_mode="smoke", max_questions=None)
    assert res["metadata"]["n_abstention"] == 1
    assert res["metadata"]["n_answerable"] == 6
    assert res["track_1a"]["neutrality_checks"]["delta_d_minus_c_recall_at_5"] == 0.0
    assert res["track_1a"]["neutrality_checks"]["delta_c_minus_b1_recall_at_5"] == 0.0
    assert res["track_1a"]["abstention_neutrality"]["count"] == 1
    assert res["track_1b"]["roundtrip_fidelity"]["delta_d_minus_c_recall_at_5"] == 0.0
    assert (
        res["track_1b"]["overall"]["omp_native"]["stale_session_suppression_rate"]
        >= res["track_1b"]["overall"]["flat_append"]["stale_session_suppression_rate"]
    )
