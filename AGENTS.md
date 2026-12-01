# AGENTS.md

Conventions for agents working in a `kern-<model>` repository.

## Principles

- **Source of truth**: `model.toml`, `precision.toml`, `kernels.toml`, `source/`, and `scripts/` define the model package. Never commit build outputs (`build/`, `artifacts/`), machine-local `kern.toml`, or workflow runtime state (`.kern/`).
- **Zero-JIT runtime**: `kern` loads standalone `.cubin` blobs strictly by SHA-256 and executes verified schema v7 manifests with no Python or JIT compiler at serving time.
- **Prior art first**: Before writing a new kernel, search [`kern-atlas`](https://github.com/pegainfer-project/kern-atlas) and `kern/kernel_index/` for existing implementations or extraction recipes. Record copied or adapted files in `upstreams.json` and pinned submodules in `kernels.toml`.
- **Reproducible builds**: Compile CUDA from the repo root with `-Xcicc --orig_src_path_name,<relpath>` so cubin hashes never depend on the clone path.
- **Self-contained generator**: `scripts/gen.py` must run without importing `$KERN/tools` and emit valid `schema_version = 7` JSON verified by `kern verify`.

## Verification Gates

1. **Level 0 (Operator)**: Every custom or extracted kernel passes math unit tests (`tests/unit/`) and `compute-sanitizer --tool memcheck`.
2. **Level 1 (Invariants)**: Manifest passes `kern verify` and reference-free runtime checks (`tests/invariants/`): greedy coherence, chunk-size invariance, prefill-vs-decode KV consistency, eager-vs-graph, and multi-sequence batching.
3. **Level 2 (Acceptance)**: End-to-end serving matches published Model Card benchmarks (`tests/e2e/`, e.g., GSM8K).
4. **Stage 2 (Optimization)**: After Stage 1 passes, freeze `smoke_reference.parquet` via `kern test e2e-logits record` on [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts), then optimize using [`kern-skills`](https://github.com/pegainfer-project/kern-skills) (`kern-optimize`, `gpu-roofline`, `ncu-report-skill`, `KernelWiki`).

## Commits

- Conventional Commits: `<type>: <subject>` (optional scope, e.g., `perf(moe): vectorize scale loads`).
- **One line only**: no commit body, no `Co-Authored-By`, and no other trailers.
- Lowercase subject, no trailing period, one logical change per commit.
- Never mix kernel/manifest changes with ephemeral state under `.kern/` or `artifacts/`.

Examples:
- `feat: add sm_120a rmsnorm cubin and unit test`
- `perf(attn): fuse rope into qk prologue`
- `fix(gen): align kv page table stride for fp8 cache`
