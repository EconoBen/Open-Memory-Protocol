"""End-to-end tests for CLI and Markdown/JSON report generation."""

from __future__ import annotations

import json
from pathlib import Path

from omp_eval.cli import main


def test_cli_all_offline_smoke_generates_valid_reports(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc = main(
        [
            "all",
            "--offline-smoke",
            "--output-dir",
            str(out_dir),
            "--bundle-count",
            "50",
            "--max-questions",
            "10",
        ]
    )
    assert rc == 0

    json_path = out_dir / "results.json"
    md_path = out_dir / "REPORT.md"
    deck_path = out_dir / "deck.html"
    assert json_path.is_file()
    assert md_path.is_file()
    assert deck_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "conformance" in data
    assert "advanced" in data
    assert data["advanced"]["mutation_falsifiability"]["detection_rate"] == 1.0
    assert data["advanced"]["three_hop_relay"]["all_passed"] is True
    assert "omp_bench" in data
    assert "benchmarks" in data
    assert len(data["spec_tensions"]) == 6

    deck_html = deck_path.read_text(encoding="utf-8")
    assert "Proving the Open Memory Protocol Works" in deck_html
    assert "8/8 Mutation Falsifiability" in deck_html
    assert "Protocol Isolation" in deck_html

    # Conformance sanity
    assert data["conformance"]["stores"]["SQLiteOMPStore"]["failed"] == 0
    assert data["conformance"]["stores"]["MarkdownOMPStore"]["failed"] == 0
    assert data["conformance"]["stores"]["FlatControlStore(append)"]["failed"] > 0

    # OMP-Bench sanity
    assert data["omp_bench"]["summary"]["omp_native"]["pass_rate"] == 1.0
    assert data["omp_bench"]["summary"]["omp_roundtrip"]["pass_rate"] == 1.0
    assert data["omp_bench"]["summary"]["flat_append"]["pass_rate"] < 1.0

    # Benchmarks Track 1A parity sanity
    for bench_name in ("locomo", "longmemeval"):
        neut = data["benchmarks"][bench_name]["track_1a"]["neutrality_checks"]
        assert neut["delta_d_minus_c_recall_at_5"] == 0.0
        assert neut["delta_c_minus_b1_recall_at_5"] == 0.0

    md = md_path.read_text(encoding="utf-8")
    assert "Pillar 1 — Controlled Ablations on Public Memory Benchmarks" in md
    assert "Pillar 2 — Custom `OMP-Bench`" in md
    assert "Pillar 3 — Capability-Gated Conformance & Seeded Fuzz Scorecard" in md
    assert "6 Spec/Runtime Tensions Discovered" in md
    assert "offline_smoke_fixture" in md
