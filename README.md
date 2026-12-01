# kern-template

Template repository for [`kern`](https://github.com/pegainfer-project/kern) model packages (`kern-<model>`).

Each `kern-<model>` repo builds and verifies deployment artifacts for a target matrix of `model × gpu_arch × precision × workload`:

```text
artifacts/
├── manifests/<sm_arch>/<profile>.json          # Verified kern schema v7 manifest
└── kernels/<sm_arch>/<module>-<sha12>.cubin    # Content-addressed device cubins
```

## Quick Start

1. **Create a new `kern-<model>` repo from this template** (via GitHub *Use this template* or a fresh clone):
   ```bash
   git clone <this-template-url> kern-<model>
   cd kern-<model>
   rm -rf .git && git init
   ```
2. **Stage 1 — Bringup** (run inside `kern-<model>`):
   Invoke the global **`kern-bringup`** skill from [`kern-skills`](https://github.com/pegainfer-project/kern-skills) with your checkpoint path/ID, architecture reference (e.g., HF `modeling_*.py` or PR link), target GPU arch, and precision policy.
   `kern-bringup` walks through:
   - Filling `model.toml`, `precision.toml`, `kernels.toml`, and `upstreams.json`
   - Searching [`kern-atlas`](https://github.com/pegainfer-project/kern-atlas) before writing or extracting kernels (NVCC / Triton AOT / CuTe DSL)
   - Implementing `scripts/gen.py` to emit verified v7 manifests into `artifacts/`
   - Passing Level 0 (op unit tests) → Level 1 (reference-free invariants) → Level 2 (Model Card benchmarks such as GSM8K via `kern-serve`)
   - Freezing `smoke_reference.parquet` on [`Pegainfer/kern-prompts`](https://huggingface.co/datasets/Pegainfer/kern-prompts) for Stage 2
3. **Stage 2 — Performance Optimization** (run inside `kern-<model>`):
   Invoke the global **`kern-optimize`** skill from [`kern-skills`](https://github.com/pegainfer-project/kern-skills) with your GPU, time budget, and workload. All campaign state lives under `.kern/optimize/` (gitignored) and survives reboots or quota exhaustion.

## Repository Layout

```text
kern-<model>/
├── model.toml                  # Model identity, checkpoint, supported arches, profiles
├── precision.toml              # Weight, KV cache, state, and compute precision policy
├── kernels.toml                # Declarative AOT build spec (NVCC, Triton AOT, CuTe DSL, prebuilt)
├── upstreams.json              # File-level provenance and SHA-256 lock for copied/adapted sources
├── source/                     # Handwritten CUDA, thin C++ wrappers, ABI probes, DSL specs
├── third_party/                # Pinned git submodules (FlashInfer, DeepGEMM, FlashMLA, ...)
├── prebuilt/                   # Closed-recipe prebuilt cubins only (SHA-256 pinned + provenance)
├── scripts/
│   ├── build.py                # Incremental reproducible cubin builder -> build/<sm>/ & artifacts/kernels/<sm>/
│   ├── gen.py                  # Self-contained Manifest v7 generator -> artifacts/manifests/<sm>/
│   └── check.py                # Static provenance, hash, and `kern verify` checker
├── tests/
│   ├── unit/                   # Level 0: per-operator math tests & compute-sanitizer
│   ├── invariants/             # Level 1: reference-free chunk / prefill-decode / graph / batch invariants
│   └── e2e/                    # Level 2: kern-serve + lm-eval (GSM8K / HumanEval / ...) acceptance
├── workloads/
│   ├── serve.toml              # Primary `kern bench` workload
│   └── guard.toml              # Anti-regression sweep across non-primary shapes
├── results/                    # Committed accuracy & benchmark summaries
└── artifacts/                  # Generated manifests & cubins (gitignored; shipped via release/HF)
```

## Build & Verify Commands

```bash
# Build kernels incrementally for a target SM architecture
python3 scripts/build.py --arch sm_120a

# Generate & statically verify a deployment manifest
python3 scripts/gen.py --arch sm_120a --profile serve --checkpoint /path/to/weights

# Run repository integrity, provenance, and `kern verify` checks
python3 scripts/check.py
```

## Local & Generated Directories

The following paths are gitignored and should never be committed:

- **`.kern/<workflow>/`**: Ephemeral workflow state written by skills (`kern-bringup`, `kern-optimize`, etc.).
- **`build/` & `artifacts/`**: Generated compiler outputs, staged cubins, and verified manifests (rebuilt from source or distributed via releases / Hugging Face).
- **`kern.toml`**: Machine-local `kern` CLI config containing host-specific weight and tokenizer paths.
