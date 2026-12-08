# `omp-eval` — Open Memory Protocol Evaluation, Benchmark & Conformance Suite

A zero-core-dependency Python evaluation harness targeting **[`SPEC.md`](../../SPEC.md) (v0.6.1)** and **[`RUNTIME.md`](../../RUNTIME.md) (v0.1 proposal)** for the Open Memory Protocol Initiative (OMPI).

## Why This Exists (Answering the Four Core Protocol Questions)

1. **How do we know OMP works well with agents?**
   Evaluates end-to-end runtime ergonomics (`remember`, `recall`, `lookup`, `forget`, `observe`, `decorate`), `RUNTIME.md` §1.1 **Model Projection** context-window token efficiency, and fail-open `decorate` latency behavior.
2. **How do we demonstrate agents benefit more with OMP than purely without?**
   Runs controlled multi-arm ablations comparing unstructured flat controls (`FlatControlStore` append-only and last-write-wins) against OMP-wrapped (`SQLiteOMPStore`) and cross-store migrated (`MarkdownOMPStore → OMP Bundle → SQLiteOMPStore`) arms.
3. **What existing benchmarks can be leveraged without conflating protocol vs. implementation?**
   *Directly addressing the critique that public memory benchmarks test specific memory implementations rather than a protocol:* `omp-eval` enforces the **Protocol Isolation Principle**. All memory-bearing arms share the **exact same `body`-only SQLite FTS5 BM25 retrieval core**, **shared seeded UUIDv4 factory**, and **strictly question-blind ingestion**:
   - **Track 1A (Pure Protocol Neutrality & Transport Fidelity):** Identical raw session chunks ingested into Flat Append-Only, OMP Native, and OMP Cross-Store Round-Trip across **LoCoMo** (`locomo10.json`, all 10 conversations × 5 official categories) and **LongMemEval** (`longmemeval_s_cleaned` / `pooled_oracle_40`, including `_abs` abstention neutrality). Proves **Δ = 0.0** retrieval penalty while measuring Model Projection token savings.
   - **Track 1B (Question-Blind Lifecycle Lift):** A single question-blind `QuestionBlindObserver` emits canonical `(create | supersede | time_scoped)` events without ever reading questions, answers, or labels; feeding that identical stream to all arms isolates the structural value of `supersedes` and `[valid_from, valid_until)` bi-temporal filtering.
4. **How do we demonstrate robustness to potential adopters?**
   - **`OMP-Bench` (36 deterministic scenarios × 6 suites):** Coding-agent harness migration, supersession & `ancestors` ordering, tombstone anti-resurrection (including Issue #60), concurrent branching & merge resolution, write-time trust boundary & Audit Profile lineage, and token economics / fail-open runtime ops.
   - **Capability-Gated Conformance & Seeded Fuzz Scorecard:** Composable `ExchangeCapable`, `RuntimeCoreCapable`, `RuntimeCapable`, and `PassiveCapable` protocols emit `PASS / FAIL / N/A` driven by `capabilities()`, so Exchange-only, Passive-only, and Full Runtime implementations can run the suite with `--adapter module:Class`.

## Quickstart

```bash
pip install -e "tools/omp-eval[dev]"

# Run unit & spec tests
pytest tools/omp-eval/tests/ -v

# Run full evaluation suite (Conformance + Fuzz + 36-scenario OMP-Bench + LoCoMo & LongMemEval)
omp-eval all --output-dir tools/omp-eval/out --lme-mode pooled-oracle --max-questions 50

# Or against full LongMemEval-S (~277 MB cached in ~/.cache/omp-eval/)
omp-eval all --output-dir tools/omp-eval/out --lme-mode s-cleaned --max-questions 50

# Run strictly offline smoke mode (zero network)
omp-eval all --output-dir tools/omp-eval/out --offline-smoke
```

## Plugging In Your Own OMP Implementation

Implement any subset of the capability-gated protocols in `omp_eval.adapter` (`ExchangeCapable`, `RuntimeCoreCapable`, `RuntimeCapable`, `PassiveCapable`) and pass `--adapter`:

```bash
omp-eval conformance --adapter my_pkg.omp_adapter:MyOMPStore
omp-eval omp-bench --adapter my_pkg.omp_adapter:MyOMPStore
```

## License

Apache 2.0 (see [LICENSE](../../LICENSE)).
