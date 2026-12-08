"""End-to-end tests for Pillar 2: 36-scenario OMP-Bench suite."""

from __future__ import annotations

import json
from collections import Counter

from omp_eval.omp_bench import SUITES, get_all_scenarios, run_omp_bench


def test_scenario_catalog_has_36_scenarios_across_6_suites() -> None:
    scenarios = get_all_scenarios()
    assert len(scenarios) == 36

    ids = [s.scenario_id for s in scenarios]
    assert len(set(ids)) == 36, "Duplicate scenario_id detected"

    suite_counts = Counter(s.suite for s in scenarios)
    assert set(suite_counts.keys()) == set(SUITES)
    for suite in SUITES:
        assert suite_counts[suite] == 6, (
            f"Expected 6 scenarios in {suite}, got {suite_counts[suite]}"
        )


def test_omp_bench_full_run_parity_and_flat_control_separation() -> None:
    report = run_omp_bench()

    # Must be cleanly JSON-serializable for reporting.py / results.json
    encoded = json.dumps(report)
    assert encoded

    assert report["benchmark"] == "omp_bench"
    assert report["total_scenarios"] == 36
    assert report["arms"] == ["flat_append", "flat_lww", "omp_native", "omp_roundtrip"]
    assert len(report["scenarios"]) == 36

    summary = report["summary"]
    for omp_arm in ("omp_native", "omp_roundtrip"):
        arm_sum = summary[omp_arm]
        failures = [
            (s["scenario_id"], s["results"][omp_arm]["detail"])
            for s in report["scenarios"]
            if not s["results"][omp_arm]["passed"]
        ]
        assert arm_sum["passed"] == 36, f"{omp_arm} failures: {failures}"
        assert arm_sum["failed"] == 0
        assert arm_sum["skipped"] == 0
        assert arm_sum["pass_rate"] == 1.0
        for suite in SUITES:
            assert arm_sum["by_suite"][suite]["pass_rate"] == 1.0

    # Strict outperformance over FlatControlStore controls on key protocol axes
    omp_m = summary["omp_native"]["metrics"]
    rt_m = summary["omp_roundtrip"]["metrics"]
    fa_m = summary["flat_append"]["metrics"]
    fl_m = summary["flat_lww"]["metrics"]

    # 1. Tombstone Anti-Resurrection: 0% under OMP vs 100% under Flat controls
    assert omp_m["resurrection_rate"] == 0.0
    assert rt_m["resurrection_rate"] == 0.0
    assert fa_m["resurrection_rate"] == 1.0
    assert fl_m["resurrection_rate"] == 1.0

    # 2. Concurrent Branching: 0% silent overwrite under OMP vs 50% loss in flat_lww
    assert omp_m["concurrent_data_loss_rate"] == 0.0
    assert rt_m["concurrent_data_loss_rate"] == 0.0
    assert fl_m["concurrent_data_loss_rate"] == 0.5
    assert (
        summary["omp_native"]["by_suite"]["concurrent_branching"]["pass_rate"]
        > (summary["flat_append"]["by_suite"]["concurrent_branching"]["pass_rate"])
    )
    assert (
        summary["omp_native"]["by_suite"]["concurrent_branching"]["pass_rate"]
        > (summary["flat_lww"]["by_suite"]["concurrent_branching"]["pass_rate"])
    )

    # 3. Trust Boundary: 100% block rate under OMP vs 0% under Flat controls
    assert omp_m["trust_block_rate"] == 1.0
    assert rt_m["trust_block_rate"] == 1.0
    assert fa_m["trust_block_rate"] == 0.0
    assert fl_m["trust_block_rate"] == 0.0

    # 4. Token Economics: Model Projection yields significant token savings at 10/50/200
    for arm_metrics in (omp_m, rt_m):
        assert arm_metrics["token_reduction_vs_full_json_pct"] >= 35.0
        assert arm_metrics["token_reduction_vs_raw_md_pct"] >= 20.0
        assert set(arm_metrics["token_scaling"].keys()) == {"10", "50", "200"}
        for n_key in ("10", "50", "200"):
            sc = arm_metrics["token_scaling"][n_key]
            assert sc["model_projection"] < sc["full_omp_json"]
            assert sc["model_projection"] < sc["raw_markdown"]
    assert fa_m["token_reduction_vs_full_json_pct"] == 0.0
    assert fl_m["token_reduction_vs_full_json_pct"] == 0.0

    # 5. Runtime Ops Fail-Open: 100% under OMP vs 0% under Flat controls
    assert omp_m["fail_open_rate"] == 1.0
    assert rt_m["fail_open_rate"] == 1.0
    assert fa_m["fail_open_rate"] == 0.0
    assert fl_m["fail_open_rate"] == 0.0

    # 6. Issue #60 Tension T-1 diagnostic note is captured
    assert any("Issue #60" in note["note"] for note in report["diagnostic_notes"])


def test_omp_bench_external_adapter_arm() -> None:
    report = run_omp_bench(external_adapter_spec="omp_eval.stores.sqlite_omp:SQLiteOMPStore")
    assert "external" in report["arms"]
    ext_summary = report["summary"]["external"]
    assert ext_summary["failed"] == 0, [
        (s["scenario_id"], s["results"]["external"]["detail"])
        for s in report["scenarios"]
        if not s["results"]["external"]["passed"] and not s["results"]["external"]["skipped"]
    ]
    assert ext_summary["pass_rate"] == 1.0
