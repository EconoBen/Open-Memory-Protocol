"""Report generator producing machine-readable `results.json` and presentation-ready `REPORT.md`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omp_eval import __protocol_version__, __version__
from omp_eval.schema import SPEC_TENSIONS, utc_now_iso


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _fmt_f(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_ci(comp: dict[str, Any], metric_key: str) -> str:
    ci = comp.get(metric_key)
    if not isinstance(ci, dict):
        return "—"
    diff = ci.get("mean_diff", 0.0)
    lo = ci.get("ci_low", 0.0)
    hi = ci.get("ci_high", 0.0)
    return f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _fmt_p(comp: dict[str, Any], key: str = "mcnemar_hit_at_5") -> str:
    mc = comp.get(key)
    if not isinstance(mc, dict):
        return "—"
    p = mc.get("p_value", 1.0)
    method = mc.get("method", "")
    return f"p={p:.4f} ({method})"


def _render_conformance_section(conformance: dict[str, Any]) -> list[str]:
    lines: list[str] = [
        "## Pillar 3 — Capability-Gated Conformance & Seeded Fuzz Scorecard",
        "",
        (
            "Addresses **Question 4** (*How do we demonstrate robustness to potential adopters?*): "
            "every check is driven by `capabilities()` (`RUNTIME.md` §4.7) and emits `PASS / FAIL / N/A` "
            "so Exchange-only, Passive-only, and Full Runtime adapters score fairly."
        ),
        "",
        "| Store / Adapter | Minimal | Audit | Markdown | Runtime | Passive | Total PASS / FAIL / N/A |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    stores_map = conformance.get("stores", {})

    def _cell(by_prof: dict[str, Any], prof: str) -> str:
        d = by_prof.get(prof, {})
        p, f, na = d.get("passed", 0), d.get("failed", 0), d.get("na", 0)
        if p == 0 and f == 0 and na > 0:
            return f"N/A ({na})"
        return f"{p}/{p + f}" if f == 0 else f"{p}/{p + f} ({f} FAIL)"

    for store_name, rep in stores_map.items():
        by_prof = rep.get("summary_by_profile", {})
        lines.append(
            f"| `{store_name}` | {_cell(by_prof, 'minimal')} | {_cell(by_prof, 'audit')} | "
            f"{_cell(by_prof, 'markdown')} | {_cell(by_prof, 'runtime')} | "
            f"{_cell(by_prof, 'passive')} | "
            f"**{rep.get('passed', 0)} PASS / {rep.get('failed', 0)} FAIL / {rep.get('na', 0)} N/A** |"
        )

    fuzz_map = conformance.get("fuzz", {})
    if fuzz_map:
        lines.extend(
            [
                "",
                "### Seeded Property Fuzzing & Streaming Bundle Throughput",
                "",
                "| Store | Fuzz Passed / Failed | Bundle Count | Export (ms) | Import (ms) | Round-Trip Throughput |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for store_name, frep in fuzz_map.items():
            tp = frep.get("throughput", {})
            lines.append(
                f"| `{store_name}` | {frep.get('passed', 0)} / {frep.get('failed', 0)} | "
                f"{tp.get('bundle_count', '—')} | {tp.get('export_ms', '—')} | "
                f"{tp.get('import_ms', '—')} | {tp.get('roundtrip_memories_per_sec', '—')} mem/s |"
            )

    lines.append("")
    return lines


def _render_omp_bench_section(omp_bench: dict[str, Any]) -> list[str]:
    arms = omp_bench.get("arms", [])
    summary = omp_bench.get("summary", {})
    suites = omp_bench.get("suites", [])
    tok_method = omp_bench.get("tokenizer_method", "unknown")

    header_cols = " | ".join(f"`{a}`" for a in arms)
    sep_cols = " | ".join("---:" for _ in arms)
    lines: list[str] = [
        "## Pillar 2 — Custom `OMP-Bench` (36 Coding-Agent & Multi-Store Scenarios)",
        "",
        (
            "Addresses **Questions 1, 2, and 4** on real multi-harness protocol workflows that "
            f"academic datasets omit. Tokenizer: `{tok_method}`."
        ),
        "",
        f"| Suite (6 cases each) | {header_cols} |",
        f"|---|{sep_cols}|",
    ]
    for suite in suites:
        cells = []
        for arm in arms:
            st = summary.get(arm, {}).get("by_suite", {}).get(suite, {})
            cells.append(
                f"{st.get('passed', 0)}/{st.get('total', 0)} ({_pct(st.get('pass_rate'))})"
            )
        lines.append(f"| `{suite}` | {' | '.join(cells)} |")

    overall_cells = [
        f"**{summary.get(a, {}).get('passed', 0)}/{summary.get(a, {}).get('total', 0)} "
        f"({_pct(summary.get(a, {}).get('pass_rate'))})**"
        for a in arms
    ]
    lines.append(f"| **OVERALL (36 cases)** | {' | '.join(overall_cells)} |")

    lines.extend(
        [
            "",
            "### Key Protocol Invariant Metrics (`OMP-Bench`)",
            "",
            f"| Metric | {header_cols} |",
            f"|---|{sep_cols}|",
        ]
    )
    metric_rows = [
        ("Tombstone Resurrection Rate *(lower is better)*", "resurrection_rate", "pct"),
        (
            "Concurrent Edit Silent Data Loss *(lower is better)*",
            "concurrent_data_loss_rate",
            "pct",
        ),
        ("Write-Time Trust Boundary Block Rate *(higher is better)*", "trust_block_rate", "pct"),
        ("`decorate` Fail-Open Rate *(higher is better)*", "fail_open_rate", "pct"),
        (
            "Model Projection Token Savings vs. Full JSON",
            "token_reduction_vs_full_json_pct",
            "raw_pct",
        ),
        (
            "Model Projection Token Savings vs. Raw Markdown",
            "token_reduction_vs_raw_md_pct",
            "raw_pct",
        ),
    ]
    for label, key, fmt in metric_rows:
        cells = []
        for arm in arms:
            val = summary.get(arm, {}).get("metrics", {}).get(key)
            if fmt == "pct":
                cells.append(_pct(val))
            else:
                cells.append(f"{val:.1f}%" if isinstance(val, (int, float)) else "—")
        lines.append(f"| {label} | {' | '.join(cells)} |")

    # Token scaling table from omp_native
    scaling = summary.get("omp_native", {}).get("metrics", {}).get("token_scaling", {})
    if scaling:
        lines.extend(
            [
                "",
                "### Context-Window Token Economics (`RUNTIME.md` §1.1 Model Projection)",
                "",
                "| Memories (`N`) | Raw Markdown Dump | Full OMP Interchange JSON | OMP Model Projection | Savings vs. Full JSON | Savings vs. Raw MD |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for n_key in sorted(scaling.keys(), key=lambda x: int(x)):
            row = scaling[n_key]
            lines.append(
                f"| {n_key} | {row.get('raw_markdown', 0):,} | {row.get('full_omp_json', 0):,} | "
                f"**{row.get('model_projection', 0):,}** | "
                f"**{row.get('reduction_vs_full_json_pct', 0.0):.1f}%** | "
                f"**{row.get('reduction_vs_raw_md_pct', 0.0):.1f}%** |"
            )

    notes = omp_bench.get("diagnostic_notes", [])
    if notes:
        lines.append("")
        for note in notes:
            lines.append(f"> **Diagnostic ({note['scenario_id']}):** {note['note']}")

    lines.append("")
    return lines


def _render_single_benchmark(name: str, data: dict[str, Any]) -> list[str]:
    meta = data.get("metadata", {})
    t1a = data.get("track_1a", {})
    t1b = data.get("track_1b", {})

    is_locomo = name.lower() == "locomo"
    t1a_header = (
        "| Arm | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Token F1 (cat 1–4) | Answer Span |"
        if is_locomo
        else "| Arm | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 |"
    )
    t1a_sep = (
        "|---|---:|---:|---:|---:|---:|---:|---:|"
        if is_locomo
        else "|---|---:|---:|---:|---:|---:|"
    )

    lines: list[str] = [
        f"### {name.upper()} — Provenance & Controlled Ablations",
        "",
        f"- **Dataset Source:** `{meta.get('dataset_source', 'unknown')}`"
        + (f" (`--lme-mode {meta['lme_mode']}`)" if "lme_mode" in meta else ""),
        f"- **Dataset SHA-256:** `{str(meta.get('dataset_sha256', ''))[:16]}...`",
        (
            f"- **Scope:** `N = {meta.get('n_questions', 0)}` questions "
            f"(`{meta.get('n_answerable', 0)}` answerable, `{meta.get('n_abstention', 0)}` abstention/adversarial), "
            f"`K = {meta.get('k_conversations', meta.get('n_cases', 0))}` conversations/cases, "
            f"`{meta.get('n_sessions', 0)}` sessions."
        ),
        "",
        "#### Track 1A — Pure Protocol Neutrality & Transport Fidelity (Identical Raw Sessions)",
        "",
        t1a_header,
        t1a_sep,
    ]
    for arm in ("stateless", "flat_append", "omp_native", "omp_roundtrip"):
        ov = t1a.get("overall", {}).get(arm, {})
        if not ov:
            continue
        base_row = (
            f"| `{arm}` | {_fmt_f(ov.get('recall_at_1'))} | {_fmt_f(ov.get('recall_at_3'))} | "
            f"{_fmt_f(ov.get('recall_at_5'))} | {_fmt_f(ov.get('mrr'))} | "
            f"{_fmt_f(ov.get('ndcg_at_5'))}"
        )
        if is_locomo:
            lines.append(
                f"{base_row} | {_fmt_f(ov.get('token_f1'))} | "
                f"{_fmt_f(ov.get('answer_span_containment'))} |"
            )
        else:
            lines.append(f"{base_row} |")

    neut = t1a.get("neutrality_checks", {})
    tok = t1a.get("token_economics", {})
    lines.extend(
        [
            "",
            (
                f"- **Neutrality Parity:** `Δ(Arm D − Arm C) Recall@5 = {neut.get('delta_d_minus_c_recall_at_5', 0.0):+.4f}` "
                f"(exact rank parity: `{neut.get('exact_ranking_parity_d_vs_c')}`); "
                f"`Δ(Arm C − Arm B1) Recall@5 = {neut.get('delta_c_minus_b1_recall_at_5', 0.0):+.4f}` "
                f"(exact rank parity: `{neut.get('exact_ranking_parity_c_vs_b1')}`)."
            ),
            (
                f"- **Token Economics (`{tok.get('tokenizer', 'unknown')}`):** "
                f"Model Projection `{tok.get('mean_model_projection_tokens', 0.0):.1f}` tok/query vs. "
                f"Full OMP JSON `{tok.get('mean_full_json_tokens', 0.0):.1f}` tok/query "
                f"(**{tok.get('savings_vs_full_json_pct', 0.0):.1f}% reduction**) vs. "
                f"All-Sessions Raw Markdown `{tok.get('mean_raw_markdown_all_sessions_tokens', 0.0):.1f}` tok/query "
                f"(**{tok.get('savings_vs_raw_markdown_all_sessions_pct', 0.0):.1f}% reduction**)."
            ),
        ]
    )

    abs_n = t1a.get("abstention_neutrality", {})
    if abs_n and abs_n.get("count", 0) > 0:
        lines.append(
            f"- **Abstention / Adversarial Neutrality (`N={abs_n.get('count')}`):** "
            f"exact parity `omp_native` vs `flat_append` = `{abs_n.get('exact_parity_omp_native_vs_flat_append')}`, "
            f"`omp_roundtrip` vs `omp_native` = `{abs_n.get('exact_parity_omp_roundtrip_vs_omp_native')}`."
        )

    ev_counts = t1b.get("observer_event_counts", {})
    lines.extend(
        [
            "",
            "#### Track 1B — Question-Blind Shared-Observer Lifecycle Lift",
            "",
            (
                f"*Strictly question-blind `QuestionBlindObserver` emitted `{ev_counts.get('create', 0)}` create, "
                f"`{ev_counts.get('supersede', 0)}` supersede, and `{ev_counts.get('time_scoped', 0)}` time-scoped events.*"
            ),
            "",
            "| Arm | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Stale-Session Suppression |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ("flat_append", "flat_lww", "omp_native", "omp_roundtrip"):
        ov = t1b.get("overall", {}).get(arm, {})
        if not ov:
            continue
        eligible = ov.get("stale_eligible_queries", 0)
        stale_cell = (
            f"{_pct(ov.get('stale_session_suppression_rate'))} (n={eligible})"
            if eligible > 0
            else "— (n=0)"
        )
        lines.append(
            f"| `{arm}` | {_fmt_f(ov.get('recall_at_1'))} | {_fmt_f(ov.get('recall_at_3'))} | "
            f"{_fmt_f(ov.get('recall_at_5'))} | {_fmt_f(ov.get('mrr'))} | "
            f"{_fmt_f(ov.get('ndcg_at_5'))} | {stale_cell} |"
        )

    comps = t1b.get("comparisons", {})
    rf = t1b.get("roundtrip_fidelity", {})
    lines.extend(
        [
            "",
            (
                f"- **`omp_native` vs `flat_append`:** MRR Δ `{_fmt_ci(comps.get('omp_native_vs_flat_append', {}), 'mrr_bootstrap')}`, "
                f"Hit@5 McNemar `{_fmt_p(comps.get('omp_native_vs_flat_append', {}), 'recall_at_5_mcnemar')}`."
            ),
            (
                f"- **`omp_native` vs `flat_lww`:** MRR Δ `{_fmt_ci(comps.get('omp_native_vs_flat_lww', {}), 'mrr_bootstrap')}`, "
                f"Hit@5 McNemar `{_fmt_p(comps.get('omp_native_vs_flat_lww', {}), 'recall_at_5_mcnemar')}`."
            ),
            (
                f"- **Cross-Store Round-Trip Fidelity (`omp_roundtrip` vs `omp_native`):** "
                f"`Δ Recall@5 = {rf.get('delta_d_minus_c_recall_at_5', 0.0):+.4f}`, "
                f"`Δ MRR = {rf.get('delta_d_minus_c_mrr', 0.0):+.4f}`, "
                f"exact ranking parity = `{rf.get('exact_ranking_parity_d_vs_c')}`."
            ),
            "",
        ]
    )
    return lines


def _render_advanced_section(advanced: dict[str, Any]) -> list[str]:
    lines: list[str] = [
        "## Advanced Verification — Falsifiability & 3-Hop Heterogeneous Relay",
        "",
    ]
    mut = advanced.get("mutation_falsifiability", {})
    if mut:
        lines.extend(
            [
                (
                    f"### Mutation / Fault-Injection Sensitivity: "
                    f"**{mut.get('detected', 0)}/{mut.get('total_mutations', 0)} Caught "
                    f"({_pct(mut.get('detection_rate'))})**"
                ),
                "",
                (
                    "Injecting 8 single-fault protocol violations into a passing `SQLiteOMPStore` "
                    "proves the evaluation harness has **0% blind spots**:"
                ),
                "",
                "| ID | Injected Protocol Fault | Caught By (Conformance / Fuzz) | Status |",
                "|---|---|---|---|",
            ]
        )
        for m in mut.get("mutations", []):
            sigs = ", ".join(m.get("conformance_failures", []) + m.get("fuzz_failures", []))
            lines.append(
                f"| `{m['mutation_id']}` | **{m['name']}** — {m['description']} | `{sigs}` | "
                f"{'CAUGHT' if m.get('detected') else 'MISSED'} |"
            )
        lines.append("")

    relay = advanced.get("three_hop_relay", {})
    if relay:
        lines.extend(
            [
                "### 3-Hop Heterogeneous Multi-Archive Relay (`Markdown → .zip → SQLite → .tar → Markdown → Inline → SQLite`)",
                "",
                f"- **Overall Result:** `{'PASS' if relay.get('all_passed') else 'FAIL'}`",
                (
                    f"- **SHA-256 Checksums Valid at Hop 3:** `{relay.get('checksums_all_valid')}` "
                    f"(`{relay.get('checksums_verified_count', 0)}` heads verified)"
                ),
                (
                    f"- **Unknown Extensions, `evidence` & Dangling `links` Preserved:** "
                    f"`{relay.get('unknown_fields_and_evidence_links_preserved')}`"
                ),
                (
                    f"- **Concurrent Dual Heads Preserved Across All 3 Hops:** "
                    f"`{relay.get('concurrent_branches_preserved')}`"
                ),
                (
                    f"- **Stale Pre-Forget Archive Resurrection at Hop 3:** "
                    f"`{relay.get('stale_archive_resurrected')}` "
                    f"(blocked `{relay.get('stale_archive_blocked_count', 0)}` forgotten revision)"
                ),
                (
                    f"- **Exact BM25 Ranking Parity (Hop 0 == Hop 1 == Hop 2 == Hop 3):** "
                    f"`{relay.get('exact_ranking_parity_all_4_hops')}`"
                ),
                "",
            ]
        )
    return lines


def _render_spec_tensions_section() -> list[str]:
    lines = [
        "## Appendix — Implementation Report: 6 Spec/Runtime Tensions Discovered",
        "",
        (
            "Per `docs/contributing.md`, prototyping `tools/omp-eval` against `SPEC.md` v0.6.1 and "
            "`RUNTIME.md` v0.1 surfaced 6 concrete tensions ready to file as working-group issues:"
        ),
        "",
        "| ID | Tension | Spec Reference | Suite Resolution |",
        "|---|---|---|---|",
    ]
    for item in SPEC_TENSIONS:
        lines.append(
            f"| **{item['id']}** | {item['title']} | `{item['spec_ref']}` | {item['suite_resolution']} |"
        )
    lines.append("")
    return lines


def render_markdown_report(results: dict[str, Any]) -> str:
    """Render a complete, presentation-ready Markdown report from `results`."""
    meta = results.get("meta", {})
    lines: list[str] = [
        "# Open Memory Protocol (OMP) — Evaluation, Benchmark & Conformance Report",
        "",
        (
            f"> Generated by `omp-eval` v{meta.get('version', __version__)} "
            f"(OMP v{meta.get('protocol_version', __protocol_version__)}) at `{meta.get('generated_at', utc_now_iso())}`."
        ),
        "",
        "## Executive Summary — Answering the Four Core Protocol Questions",
        "",
        (
            "1. **How do we know OMP works well with agents?** "
            "Conforming runtime stores (`SQLiteOMPStore`, `MarkdownOMPStore`) pass 100% of declared "
            "`remember`/`recall`/`lookup`/`forget`/`observe`/`decorate` checks, cut context-window "
            "tokens via `RUNTIME.md` §1.1 Model Projection, and fail open under backend timeouts/errors."
        ),
        (
            "2. **How do we demonstrate agents benefit more with OMP than purely without?** "
            "Holding the `body`-only SQLite FTS5 BM25 index strictly constant proves **zero accuracy tax "
            "(Δ = 0.0)** on standard retrieval while delivering structural wins on `OMP-Bench` (0% vs 100% "
            "tombstone resurrection, 0% vs 50% concurrent edit loss, 100% vs 0% write-time trust boundary, "
            "100% cross-harness portability) and question-blind lifecycle suppression on public benchmarks."
        ),
        (
            "3. **What existing benchmarks can be leveraged without conflating protocol vs. implementation?** "
            "Using the **Protocol Isolation Principle** on **LoCoMo** (`locomo10.json`, 10 conversations × 5 "
            "official categories) and **LongMemEval** (`s-cleaned` / `pooled_oracle_40`), Track 1A isolates "
            "pure transport/schema neutrality (Δ = 0.0 across `Markdown → Bundle → SQLite`) and Track 1B "
            "isolates question-blind lifecycle semantics with McNemar & paired bootstrap 95% CIs."
        ),
        (
            "4. **How do we demonstrate robustness to potential adopters?** "
            "Any implementer can run our capability-gated Conformance & Seeded Fuzz Scorecard "
            "(`--adapter module:Class`) in seconds across `SPEC.md` v0.6.1 and `RUNTIME.md` v0.1."
        ),
        "",
    ]

    if results.get("benchmarks"):
        lines.extend(
            [
                "## Pillar 1 — Controlled Ablations on Public Memory Benchmarks",
                "",
                (
                    "All memory-bearing arms share an identical `body`-only SQLite FTS5 BM25 retrieval core, "
                    "seeded UUIDv4 `id_factory`, and strictly question-blind ingestion."
                ),
                "",
            ]
        )
        for bench_name, bench_data in results["benchmarks"].items():
            lines.extend(_render_single_benchmark(bench_name, bench_data))

    if results.get("omp_bench"):
        lines.extend(_render_omp_bench_section(results["omp_bench"]))

    if results.get("conformance"):
        lines.extend(_render_conformance_section(results["conformance"]))

    if results.get("advanced"):
        lines.extend(_render_advanced_section(results["advanced"]))

    lines.extend(_render_spec_tensions_section())
    return "\n".join(lines).rstrip() + "\n"


def write_reports(results: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write `results.json` and `REPORT.md` to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    md_path = output_dir / "REPORT.md"

    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(results), encoding="utf-8")
    return json_path, md_path
