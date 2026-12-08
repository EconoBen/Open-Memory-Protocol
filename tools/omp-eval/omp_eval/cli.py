"""Command-line interface for `omp-eval`."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

from omp_eval import __protocol_version__, __version__
from omp_eval.adapter import load_external_adapter
from omp_eval.benchmarks.locomo import run_locomo_benchmark
from omp_eval.benchmarks.longmemeval import run_longmemeval_benchmark
from omp_eval.conformance import (
    run_conformance_suite,
    run_fuzz_suite,
    run_mutation_falsifiability_suite,
    run_three_hop_relay_proof,
)
from omp_eval.deck import write_deck
from omp_eval.omp_bench import run_omp_bench
from omp_eval.reporting import write_reports
from omp_eval.schema import SPEC_TENSIONS, utc_now_iso
from omp_eval.stores import FlatControlStore, MarkdownOMPStore, SQLiteOMPStore


def _run_conformance_block(
    *,
    external_adapter: str | None = None,
    bundle_count: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    stores_reports: dict[str, Any] = {}
    fuzz_reports: dict[str, Any] = {}

    sqlite_rep = run_conformance_suite(lambda: SQLiteOMPStore(), store_name="SQLiteOMPStore")
    stores_reports["SQLiteOMPStore"] = sqlite_rep.to_dict()
    fuzz_reports["SQLiteOMPStore"] = run_fuzz_suite(
        lambda: SQLiteOMPStore(), seed=seed, bundle_count=bundle_count
    )

    def _mk_markdown() -> MarkdownOMPStore:
        tmp = tempfile.mkdtemp(prefix="omp_eval_md_")
        return MarkdownOMPStore(Path(tmp))

    md_rep = run_conformance_suite(_mk_markdown, store_name="MarkdownOMPStore")
    stores_reports["MarkdownOMPStore"] = md_rep.to_dict()
    fuzz_reports["MarkdownOMPStore"] = run_fuzz_suite(
        _mk_markdown, seed=seed, bundle_count=min(bundle_count, 250)
    )

    flat_rep = run_conformance_suite(
        lambda: FlatControlStore(mode="append"), store_name="FlatControlStore(append)"
    )
    stores_reports["FlatControlStore(append)"] = flat_rep.to_dict()

    if external_adapter:
        ext_rep = run_conformance_suite(
            lambda: load_external_adapter(external_adapter),
            store_name=f"external:{external_adapter}",
        )
        stores_reports[f"external:{external_adapter}"] = ext_rep.to_dict()
        fuzz_reports[f"external:{external_adapter}"] = run_fuzz_suite(
            lambda: load_external_adapter(external_adapter),
            seed=seed,
            bundle_count=min(bundle_count, 250),
        )

    return {"stores": stores_reports, "fuzz": fuzz_reports}


def _run_benchmarks_block(
    *,
    lme_mode: str = "pooled-oracle",
    max_questions: int = 50,
    cache_dir: Path | None = None,
    offline_smoke: bool = False,
    top_k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    locomo_res = run_locomo_benchmark(
        max_questions=max_questions,
        cache_dir=cache_dir,
        offline_smoke=offline_smoke,
        top_k=top_k,
        seed=seed,
    )
    effective_lme_mode = "smoke" if offline_smoke else lme_mode
    lme_res = run_longmemeval_benchmark(
        lme_mode=effective_lme_mode,
        max_questions=max_questions,
        cache_dir=cache_dir,
        top_k=top_k,
        seed=seed,
    )
    return {
        "locomo": locomo_res,
        "longmemeval": lme_res,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omp-eval",
        description="Open Memory Protocol (OMP v0.6.1 / RUNTIME v0.1) evaluation & conformance suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--output-dir",
            type=Path,
            default=Path("out"),
            help="Directory to write results.json and REPORT.md (default: ./out)",
        )
        p.add_argument(
            "--adapter",
            type=str,
            default=None,
            help="Optional external adapter as 'module.path:ClassName'",
        )

    p_conf = sub.add_parser("conformance", help="Run Pillar 3 Conformance & Fuzz Scorecard")
    _add_common(p_conf)
    p_conf.add_argument("--bundle-count", type=int, default=1000)
    p_conf.add_argument("--seed", type=int, default=1337)

    p_ob = sub.add_parser("omp-bench", help="Run Pillar 2 36-scenario custom OMP-Bench")
    _add_common(p_ob)
    p_ob.add_argument("--seed", type=int, default=100)

    p_bm = sub.add_parser("benchmarks", help="Run Pillar 1 LoCoMo & LongMemEval ablations")
    _add_common(p_bm)
    p_bm.add_argument(
        "--lme-mode",
        choices=("s-cleaned", "pooled-oracle", "smoke"),
        default="pooled-oracle",
    )
    p_bm.add_argument("--max-questions", type=int, default=50)
    p_bm.add_argument("--cache-dir", type=Path, default=None)
    p_bm.add_argument("--offline-smoke", action="store_true")
    p_bm.add_argument("--top-k", type=int, default=5)
    p_bm.add_argument("--seed", type=int, default=42)

    p_all = sub.add_parser("all", help="Run all 3 pillars and generate full REPORT.md")
    _add_common(p_all)
    p_all.add_argument(
        "--lme-mode",
        choices=("s-cleaned", "pooled-oracle", "smoke"),
        default="pooled-oracle",
    )
    p_all.add_argument("--max-questions", type=int, default=50)
    p_all.add_argument("--cache-dir", type=Path, default=None)
    p_all.add_argument("--offline-smoke", action="store_true")
    p_all.add_argument("--bundle-count", type=int, default=1000)
    p_all.add_argument("--top-k", type=int, default=5)
    p_all.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    results: dict[str, Any] = {
        "meta": {
            "tool": "omp-eval",
            "version": __version__,
            "protocol_version": __protocol_version__,
            "command": args.command,
            "generated_at": utc_now_iso(),
        },
        "spec_tensions": SPEC_TENSIONS,
    }

    if args.command in ("conformance", "all"):
        results["conformance"] = _run_conformance_block(
            external_adapter=args.adapter,
            bundle_count=args.bundle_count,
            seed=args.seed if args.command == "conformance" else 1337,
        )
        results["advanced"] = {
            "mutation_falsifiability": run_mutation_falsifiability_suite(),
            "three_hop_relay": run_three_hop_relay_proof(),
        }

    if args.command in ("omp-bench", "all"):
        results["omp_bench"] = run_omp_bench(
            external_adapter_spec=args.adapter,
            seed=args.seed if args.command == "omp-bench" else 100,
        )

    if args.command in ("benchmarks", "all"):
        results["benchmarks"] = _run_benchmarks_block(
            lme_mode=args.lme_mode,
            max_questions=args.max_questions,
            cache_dir=args.cache_dir,
            offline_smoke=args.offline_smoke,
            top_k=args.top_k,
            seed=args.seed,
        )

    json_path, md_path = write_reports(results, args.output_dir)
    deck_path = write_deck(results, args.output_dir)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {deck_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
