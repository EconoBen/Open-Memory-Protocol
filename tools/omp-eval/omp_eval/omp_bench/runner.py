"""Execution and metric aggregation runner for the 36-scenario OMP-Bench suite."""

from __future__ import annotations

from typing import Any

from omp_eval.omp_bench.scenarios import (
    STANDARD_ARMS,
    SUITES,
    ArmContext,
    Scenario,
    ScenarioOutcome,
    estimate_tokens,
    get_all_scenarios,
)


def _safe_rate(numerator: float, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)


def _run_scenario_for_arm(
    scenario: Scenario,
    arm: str,
    *,
    external_adapter_spec: str | None = None,
    seed: int = 100,
) -> ScenarioOutcome:
    with ArmContext(arm, external_adapter_spec=external_adapter_spec, seed=seed) as ctx:
        try:
            return scenario.evaluate(ctx)
        except Exception as exc:  # noqa: BLE001
            return ScenarioOutcome(
                passed=False,
                detail=f"Unhandled {type(exc).__name__}: {exc}",
            )


def _aggregate_arm_summary(
    arm: str,
    scenario_records: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(scenario_records)
    passed = 0
    failed = 0
    skipped = 0

    by_suite: dict[str, dict[str, Any]] = {
        suite: {"passed": 0, "failed": 0, "skipped": 0, "total": 0, "pass_rate": 0.0}
        for suite in SUITES
    }

    resurrection_flags: list[bool] = []
    concurrent_losses: list[float] = []
    trust_blocks: list[bool] = []
    fail_opens: list[bool] = []
    red_json_vals: list[float] = []
    red_md_vals: list[float] = []
    token_scaling: dict[str, dict[str, Any]] = {}

    for rec in scenario_records:
        suite = rec["suite"]
        arm_res = rec["results"][arm]
        by_suite[suite]["total"] += 1

        if arm_res["skipped"]:
            skipped += 1
            by_suite[suite]["skipped"] += 1
        elif arm_res["passed"]:
            passed += 1
            by_suite[suite]["passed"] += 1
        else:
            failed += 1
            by_suite[suite]["failed"] += 1

        metrics = arm_res.get("metrics") or {}
        if "resurrected" in metrics:
            resurrection_flags.append(bool(metrics["resurrected"]))
        if "concurrent_loss_fraction" in metrics:
            concurrent_losses.append(float(metrics["concurrent_loss_fraction"]))
        if "trust_blocked" in metrics:
            trust_blocks.append(bool(metrics["trust_blocked"]))
        if "fail_open_ok" in metrics:
            fail_opens.append(bool(metrics["fail_open_ok"]))
        if "memory_count" in metrics:
            n_key = str(metrics["memory_count"])
            red_j = float(metrics.get("token_reduction_vs_full_json_pct", 0.0))
            red_m = float(metrics.get("token_reduction_vs_raw_md_pct", 0.0))
            red_json_vals.append(red_j)
            red_md_vals.append(red_m)
            token_scaling[n_key] = {
                "raw_markdown": int(metrics.get("tokens_raw_markdown", 0)),
                "full_omp_json": int(metrics.get("tokens_full_omp_json", 0)),
                "model_projection": int(metrics.get("tokens_model_projection", 0)),
                "reduction_vs_full_json_pct": red_j,
                "reduction_vs_raw_md_pct": red_m,
            }

    for suite_stats in by_suite.values():
        eff = suite_stats["total"] - suite_stats["skipped"]
        suite_stats["pass_rate"] = _safe_rate(suite_stats["passed"], eff)

    effective_total = total - skipped
    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total": total,
        "pass_rate": _safe_rate(passed, effective_total),
        "by_suite": by_suite,
        "metrics": {
            "resurrection_rate": _safe_rate(
                sum(1 for x in resurrection_flags if x), len(resurrection_flags)
            ),
            "concurrent_data_loss_rate": _safe_rate(sum(concurrent_losses), len(concurrent_losses)),
            "trust_block_rate": _safe_rate(sum(1 for x in trust_blocks if x), len(trust_blocks)),
            "token_reduction_vs_full_json_pct": round(sum(red_json_vals) / len(red_json_vals), 2)
            if red_json_vals
            else 0.0,
            "token_reduction_vs_raw_md_pct": round(sum(red_md_vals) / len(red_md_vals), 2)
            if red_md_vals
            else 0.0,
            "fail_open_rate": _safe_rate(sum(1 for x in fail_opens if x), len(fail_opens)),
            "token_scaling": token_scaling,
        },
    }


def run_omp_bench(
    *,
    external_adapter_spec: str | None = None,
    seed: int = 100,
) -> dict[str, Any]:
    """Run all 36 OMP-Bench scenarios across all arms and return structured report dict."""
    scenarios = get_all_scenarios()
    arms: list[str] = list(STANDARD_ARMS)
    if external_adapter_spec:
        arms.append("external")

    _, tokenizer_method = estimate_tokens("omp-eval token counter probe")

    scenario_records: list[dict[str, Any]] = []
    seen_notes: set[str] = set()
    diagnostic_notes: list[dict[str, str]] = []

    for idx, scenario in enumerate(scenarios):
        per_arm_results: dict[str, dict[str, Any]] = {}
        for arm in arms:
            outcome = _run_scenario_for_arm(
                scenario,
                arm,
                external_adapter_spec=external_adapter_spec,
                seed=seed + idx * 17,
            )
            per_arm_results[arm] = {
                "passed": outcome.passed,
                "skipped": outcome.skipped,
                "detail": outcome.detail,
                "metrics": outcome.metrics,
                "diagnostic_note": outcome.diagnostic_note,
            }
            if outcome.diagnostic_note and outcome.diagnostic_note not in seen_notes:
                seen_notes.add(outcome.diagnostic_note)
                diagnostic_notes.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "suite": scenario.suite,
                        "note": outcome.diagnostic_note,
                    }
                )

        scenario_records.append(
            {
                "scenario_id": scenario.scenario_id,
                "suite": scenario.suite,
                "title": scenario.title,
                "description": scenario.description,
                "spec_ref": scenario.spec_ref,
                "results": per_arm_results,
            }
        )

    summary = {arm: _aggregate_arm_summary(arm, scenario_records) for arm in arms}

    return {
        "benchmark": "omp_bench",
        "total_scenarios": len(scenarios),
        "suites": list(SUITES),
        "arms": arms,
        "external_adapter_spec": external_adapter_spec,
        "tokenizer_method": tokenizer_method,
        "summary": summary,
        "scenarios": scenario_records,
        "diagnostic_notes": diagnostic_notes,
    }
