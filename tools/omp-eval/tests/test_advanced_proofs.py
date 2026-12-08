"""Tests for advanced verification proofs: 8-Mutation Falsifiability & 3-Hop Relay."""

from __future__ import annotations

from omp_eval.conformance.advanced import (
    run_mutation_falsifiability_suite,
    run_three_hop_relay_proof,
)


def test_mutation_falsifiability_detects_all_8_injected_faults() -> None:
    report = run_mutation_falsifiability_suite()
    assert report["baseline_conformance_failed"] == 0
    assert report["baseline_fuzz_failed"] == 0
    assert report["total_mutations"] == 8
    assert report["detected"] == 8
    assert report["missed"] == 0
    assert report["detection_rate"] == 1.0
    for mut in report["mutations"]:
        assert mut["detected"] is True, f"Mutation {mut['mutation_id']} was NOT caught!"
        assert mut["total_signals"] >= 1


def test_three_hop_heterogeneous_relay_zero_drift_and_zero_resurrection() -> None:
    report = run_three_hop_relay_proof()
    assert report["all_passed"] is True
    assert report["checksums_all_valid"] is True
    assert report["unknown_fields_and_evidence_links_preserved"] is True
    assert report["concurrent_branches_preserved"] is True
    assert report["stale_archive_resurrected"] is False
    assert report["stale_archive_blocked_count"] >= 1
    assert report["exact_ranking_parity_all_4_hops"] is True
