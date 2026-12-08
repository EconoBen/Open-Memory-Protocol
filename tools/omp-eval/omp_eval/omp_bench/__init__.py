"""Pillar 2: Custom 36-scenario OMP-Bench protocol evaluation suite."""

from __future__ import annotations

from omp_eval.omp_bench.runner import run_omp_bench
from omp_eval.omp_bench.scenarios import SUITES, Scenario, ScenarioOutcome, get_all_scenarios

__all__ = [
    "SUITES",
    "Scenario",
    "ScenarioOutcome",
    "get_all_scenarios",
    "run_omp_bench",
]
