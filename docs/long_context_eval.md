# Long-Context Quantization Evaluation on `Ling-3.0-flash-fp4` (GraphWalks, Up to 180K Tokens)

In [explore/weight_compression.md](explore/weight_compression.md), we adopted `hybrid_pareto` as the default small-batch weight compression recipe. This report evaluates it across `Ling-3.0-flash-fp4`'s native 256K context window using **120 paired GraphWalks problems (240 runs, 1.52M output tokens, `1.3K → 180K` input tokens)** comparing the uncompressed FP8 baseline (`none`) against `hybrid_pareto`.

> **Bottom Line**: Across exact graph retrieval and 20K+ token reasoning chains up to **`180K` input tokens**, **`hybrid_pareto` shows no measurable accuracy loss** (all `N = 120`: `ΔF1 = -0.0140, p = 0.53`; completed `N = 101`: `ΔF1 = +0.0032, p = 0.84`; `>= 90K`: `ΔF1 = -0.0032, p = 0.94`; speculative accept length `AL = 2.493 vs. 2.491`), while delivering **`+10%–17%`** BS=1 decode speedup with zero TTFT regression.

---

## 1. Motivation

`Ling-3.0-flash-fp4` (124B total / 5.1B active) combines **35 KDA linear-attention layers + 7 Gated MLA attention layers** plus 1 MTP speculative draft layer. On GB10 (`sm_121a`, `230 GB/s` cold read bandwidth), small-batch decode is memory-bandwidth-bound, so `hybrid_pareto` (`lowbit_max_m = 32`) splits precision by batch size and layer sensitivity:

- **Decode (`M <= 32`)**: Startup derivation compresses the **75.1%** non-residual-writing FP8 linear layers (`kda.qkvfg`, `mla.q`, `dense_mlp`) to `INT4_MSE_ASYM_G64`, protects the **24.9%** residual-stream writers (`kda.o`, `shared_experts`, `mla.dense`) in `FP6_E2M3_G128`, and compresses Target `lm_head` from INT8 to `INT6_G128`.
- **Prefill (`M >= 33`) & Other Weights**: Untouched (original FP8 Tensor Core prefill, MXFP4 MoE, routers, MLA `kv_a/kv_b`, `mtp.eh_proj`). Passing `--compression-recipe none` reverts to the pure FP8 + INT8 `lm_head` baseline.

`hybrid_pareto` previously passed 46,449-position `e2e-logits` (`mean KL = 6.92e-3`) and short-context 5-shot GSM8K (`98.0%`), leaving two long-context risks untested:

1. **Autoregressive error compounding**: `e2e-logits` uses teacher forcing and only checks one-step drift; real `<think>` chains run 10K–24K tokens where small perturbations can compound.
2. **Ultra-long exact retrieval**: At `90K–180K` tokens, 7 MLA layers must locate exact target edges among thousands of distractors while 35 KDA layers carry fixed-size recurrent state across the sequence. If compression blurs attention sharpness or adds residual noise, exact recall drops before prose fluency does.

---

## 2. Dataset, Experimental Design & Metrics

### 2.1 GraphWalks Dataset and Length Distribution

We use OpenAI's **GraphWalks** (`graphwalks_128k_and_shorter.parquet`, **750 problems**). Each prompt lists directed edges followed by a graph query, requiring a set formatted on the final line:

```text
The graph has the following edges:
45c48cce2e -> a87ff679a2
d3d9446802 -> 8f14e45fce
...  (44 to 8,716 directed edges)

Operation:
- [parents] Find the parents of node 8f14e45fce.
- [bfs]     Perform a BFS from node 8f14e45fce and return only the nodes at exactly depth 4.

Final Answer: [node1, node2, ...]   # or Final Answer: [] for the empty set
```

Four properties make it well suited here: **(1) no world-knowledge shortcuts** — nodes are random 10-character hex IDs requiring exact context lookup and copying; **(2) deterministic set grading** directly against `answer_nodes` with no LLM judge; **(3) two complementary tasks** — `parents` (400 rows, single-hop reverse lookup, `0–9` gold nodes in our sample, mean `~1.9K` output tokens) probes exact needle retrieval, while `bfs` (350 rows, exact-depth $d \in [1, 39]$ traversal, `0–338` gold nodes, mean `~13K` output tokens) layers multi-hop long-chain reasoning on top; **(4) `15.1%` legitimate empty-set answers** (113/750; 18/120 in our sample), which catch hallucinations and induce long exhaustive verification chains.

**Why a file named `128k` reaches `180K` tokens here**: Prompts split into 8 doubling character tiers (`2.7K → 219.5K` chars). The `128k` label reflects GPT-4o's `o200k_base` tokenizer; under `Ling-3.0-flash-fp4`'s tokenizer, random hex hashes average only **`~1.22` chars/token**, stretching the top tier to **`179,913–180,327` input tokens (`~180K`)** — past 128K into native 256K. Stage 1 skips `T1/T2` and places **76.7% (92 problems)** at `>= 22K` and **40.0% (48 problems)** at `90K–180K`:

| Tier | Dataset Rows (`parents`/`bfs`) | Prompt Chars | Actual Edges | Measured Ling-3.0 Input Tokens | Stage 1 Sample (`parents`/`bfs`) |
|---|---:|---:|---:|---:|---:|
| `T0_1k` | 75 (50 / 25) | `2.7K–2.8K` | `44–46` | `~1.35K` (`1,339–1,377`) | **12** (8 / 4) |
| `T1_3k` | 75 (50 / 25) | `4.4K–4.6K` | `112–115` | `~2.7K` | — |
| `T2_6k` | 100 (50 / 50) | `7.8K–8.0K` | `248–252` | `~5.6K` | — |
| `T3_11k` | 100 (50 / 50) | `14.6K–14.8K` | `520–525` | `~11.2K` (`11,123–11,305`) | **16** (10 / 6) |
| `T4_22k` | 100 (50 / 50) | `28.3K–28.5K` | `1,068–1,071` | `~22.5K` (`22,377–22,620`) | **20** (12 / 8) |
| `T5_45k` | 100 (50 / 50) | `55.6K–55.8K` | `2,160–2,163` | `~44.9K` (`44,722–45,072`) | **24** (14 / 10) |
| `T6_90k` | 100 (50 / 50) | `110.2K–110.4K` | `4,344–4,348` | `~89.9K` (`89,648–90,315`) | **24** (14 / 10) |
| `T7_180k` | 100 (50 / 50) | `219.5K–219.6K` | `8,715–8,716` | **`~180.1K`** (`179,913–180,327`) | **24** (14 / 10) |
| **Total** | **750** (400 / 350) | — | — | **`8.21M` input tok × 2** | **120** (72 / 48) |

### 2.2 Controlled Setup

- **Single independent variable**: `Ling-3.0-flash-fp4` natively supports `max_position_embeddings = 262,144`. After verifying 64-bit KV offsets and 16,384-block support in `scripts/gen.py` and `source/mla_ops.cu`, we unlocked `max_context = 262,144` in `model.toml` with zero kernel changes. Both arms share identical server flags (`--max-seqs 4 --seq-slots 8 --capacity 524288 --rows 4`, `MTP k=3` dynamic tree), sampling (`T = 0.6, top_p = 0.95, top_k = 29, enable_thinking = True`), and per-question seeds (`seed = 308534008 + row_idx`), toggling **only `--compression-recipe none` vs. `hybrid_pareto`**.
- **Two-stage run**: **Pilot (`N = 8`, serial BS=1, `max_tokens = 16,384`)** across `T0/T4/T6/T7 × parents/bfs` for uncontended TTFT and BS=1 decode TPS. After a 209-node `180K bfs` hit 16K in the pilot, **Stage 1 (`N = 120`)** raised the cap to **`max_tokens = 24,576`** with client concurrency `conc=4` (`<=90K`) and `conc=2` (`180K`).

### 2.3 Metrics Reference

Below, **`hp`** denotes `hybrid_pareto`:

| Metric | Definition | How to Read It |
|---|---|---|
| **`N`** | Paired problem count | Each problem runs once on `none` and once on `hp` (`N = 120` = 240 runs). |
| **`Precision` / `Recall` / `F1`** | $P = \frac{\lvert \hat{S} \cap S \rvert}{\lvert \hat{S} \rvert}$, $R = \frac{\lvert \hat{S} \cap S \rvert}{\lvert S \rvert}$, $\text{F1} = \frac{2PR}{P+R}$ | `Precision` catches extra/hallucinated nodes; `Recall` catches missed ones; `F1` is their harmonic mean (official score). Example: 3 of 4 true nodes found with 0 extras gives `P = 1.00, R = 0.75, F1 = 0.857`. Exact empty-set match scores `1.0`; unparseable/truncated outputs score `0.0`. |
| **`EM`** | Exact Match ($\hat{S} = S$ with valid parse; `F1 == 1.0`) | Share of exact set matches with zero missing or extra nodes. |
| **`ΔF1` & `W / T / L`** | $\text{F1}_{\text{hp}} - \text{F1}_{\text{none}}$; Win / Tie / Loss counts | Positive `ΔF1` favors `hp`; with no systematic loss, wins and losses stay roughly balanced. |
| **95% CI & `p`** | 10,000-draw paired Bootstrap CI / sign-flip permutation test | **CI spanning `0`** and **`p >> 0.05`** (e.g., `0.5–0.96`) mean the delta sits within random noise. |
| **`BOTH finish=stop`** | Subset where both runs finished naturally (`N = 101`) | Hitting `max_tokens = 24,576` (`finish=length`) forces `F1 = 0.0`. Separating the other 19 (`15` double-truncations + `4` one-sided) isolates true accuracy from cap cliffs. |
| **`AL`** | Weighted mean tokens committed per speculative round (`1.0–4.0`) | Depends on target/draft token probability ratios; any real target-distribution drift pulls `AL` down. |
| **`TTFT` / `Decode TPS`** | Time to First Token / generation rate (`tok/s`) | Prefill latency and decode throughput, respectively. |

---

## 3. Results

### 3.1 Accuracy: Overall, By Task, and Across Lengths (Stage 1, `N = 120`)

| Slice | N | `none → hp` F1 | `ΔF1` (95% CI) | `p` | Precision | Recall | EM | Trunc | W / T / L |
|---|---:|---|---|---:|---|---|---|---|---|
| **OVERALL (All)** | 120 | `0.7794 → 0.7654` | `-0.0140` `[-0.055, +0.027]` | 0.53 | `0.840 → 0.820` | `0.756 → 0.748` | `60.0% → 60.8%` | `16 → 18` | `11 / 97 / 12` |
| **BOTH `finish=stop`** | **101** | `0.8963 →` **`0.8995`** | **`+0.0032`** `[-0.024, +0.033]` | 0.84 | `0.968 → 0.964` | `0.868 → 0.879` | **`68.3% → 71.3%`** | `0 → 0` | **`10 / 82 / 9`** |
| `parents` (all) | 72 | `0.8749 → 0.8594` | `-0.0155` `[-0.055, +0.016]` | 0.45 | `0.979 → 0.949` | `0.829 → 0.818` | `61.1% → 62.5%` | `0 → 1` | `8 / 56 / 8` |
| `parents` (`BOTH stop`) | 71 | `0.8731 → 0.8715` | `-0.0016` `[-0.026, +0.022]` | 0.90 | `0.979 → 0.962` | `0.827 → 0.829` | `60.6% → 63.4%` | `0 → 0` | `8 / 56 / 7` |
| `bfs` (all) | 48 | `0.6362 → 0.6245` | `-0.0117` `[-0.097, +0.071]` | 0.91 | `0.631 → 0.625` | `0.645 → 0.644` | `58.3% → 58.3%` | `16 → 17` | `3 / 41 / 4` |
| `bfs` (`BOTH stop`) | 30 | `0.9512 →` **`0.9658`** | **`+0.0146`** `[-0.061, +0.103]` | 0.75 | `0.943 → 0.967` | `0.965 → 0.997` | **`86.7% → 90.0%`** | `0 → 0` | `2 / 26 / 2` |
| **Long `>= 22K`** | **92** | `0.7303 →` **`0.7314`** | **`+0.0011`** `[-0.041, +0.046]` | 0.96 | `0.802 → 0.797` | `0.704 → 0.712` | **`53.3% → 55.4%`** | `15 → 15` | **`9 / 74 / 9`** |
| **Ultra-Long `>= 90K`** | **48** | `0.6688 → 0.6656` | **`-0.0032`** `[-0.085, +0.080]` | 0.94 | `0.792 → 0.778` | `0.628 → 0.638` | **`39.6% → 41.7%`** | `7 → 7` | `6 / 34 / 8` |

All 240 runs finished with `0` errors and `0` parse failures on completed (`finish=stop`) outputs for either config. Across all 6 length tiers, `ΔF1` fluctuates around zero with no downward trend:

| Tier | Input Tokens | All N | All `none → hp` F1 (`ΔF1`, `p`) | `BOTH stop` N | `BOTH stop` `none → hp` F1 (`ΔF1`, `p`) | `BOTH stop` EM | `BOTH stop` W/T/L |
|---|---:|---:|---|---:|---|---|---|
| `T0_1k` | `1.35K` | 12 | `1.0000 → 1.0000` (`+0.0000`, `1.00`) | 12 | `1.0000 → 1.0000` (`+0.0000`, `1.00`) | `100.0% → 100.0%` | `0 / 12 / 0` |
| `T3_11k` | `11.2K` | 16 | `0.8960 → 0.7848` (`-0.1111`, `0.44`) | 13 | `0.9489 → 0.9660` (**`+0.0171`**, `0.50`) | `69.2% → 76.9%` | `2 / 10 / 1` |
| `T4_22k` | `22.5K` | 20 | `0.7944 → 0.7944` (`+0.0000`, `1.00`) | 16 | `0.9931 → 0.9931` (`+0.0000`, `1.00`) | `93.8% → 93.8%` | `0 / 16 / 0` |
| `T5_45k` | `44.9K` | 24 | `0.8000 → 0.8106` (**`+0.0107`**, `0.50`) | 20 | `0.9600 → 0.9728` (**`+0.0128`**, `0.50`) | `75.0% → 80.0%` | `3 / 16 / 1` |
| `T6_90k` | `89.9K` | 24 | `0.6692 → 0.7291` (**`+0.0599`**, `0.51`) | 19 | `0.8453 → 0.8683` (**`+0.0230`**, `1.00`) | `52.6% → 52.6%` | `1 / 15 / 3` |
| `T7_180k` | `180.1K` | 24 | `0.6684 → 0.6020` (`-0.0664`, `0.30`) | 21 | `0.7163 → 0.6881` (`-0.0282`, `0.60`) | **`38.1% → 42.9%`** | **`4 / 13 / 4`** |

On **`T7_180k / parents`** alone (14 problems retrieving exact parent IDs from ~8,716 random edges): `none F1 = 0.5982` vs. `hp F1 = 0.6017` (`+0.0035, p = 0.97`), Recall `0.4976 → 0.5174`, EM `14.3% → 21.4%`, W/T/L `4 / 7 / 3`, zero truncations.

### 3.2 Diagnosis of the 23 Non-Tie Problems & Speculative `AL` Check

Out of 120 questions, **97 (80.8%) tied exactly**. Breaking down all 23 non-ties (`hp`: 11W / 12L) accounts for every apparent gap:

- **4 one-sided truncations (`hp`: 1W / 3L) — 100% on `gold = 0` empty-set problems**: `idx=164` (`T3 parents`), `idx=509` (`T3 bfs`, `none` spent `23,686` tok), and `idx=728` (`T7 bfs`, `none` spent `20,467` tok) hit `24,576` on `hp`; symmetrically, `idx=656` (`T6 bfs`) hit `24,576` on `none` while `hp` finished at `22,753` (`1.0`). On empty-set questions, exhaustive re-scanning pushes `<think>` near `20K–25K` tokens where crossing `24,576` flips the score by `±1.0` — `idx=164/509` alone account for `-0.125` in `T3_11k`, without which `T3_11k` flips to `+0.0171`.
- **1 completed empty-set problem (`hp`: 1W)**: `idx=671` (`T6 bfs`), where `none` hallucinated 5 nodes (`0.0`) and `hp` returned `[]` (`1.0`).
- **18 completed non-empty problems (`hp`: exact 9W / 9L)**: Largest losses are `idx=730` (`T7 bfs`, `gold=1`, both recovered the true node `R=1.0` while `hp` over-included 78 frontier nodes, `0.667→0.025`) and `idx=364` (`T7 parents`, `0.500→0.000`); largest wins are `idx=361` (`T7 parents`, `0.667→1.000`) and `idx=299` (`T5 parents`, `0.800→1.000`) — symmetric `T = 0.6` sampling variance.
- **Speculative accept length `AL` (1.83M drafted tokens)**: `none` achieved **`2.493`** (`443,637 / 891,486`) vs. `hybrid_pareto` **`2.491`** (`465,210 / 935,997`, **`-0.08%`**; Pilot `2.494 vs. 2.489`), corroborating minimal next-token distribution shift.

### 3.3 Long-Context Performance

**Pilot uncontended BS=1 (`N = 8`)**:

| Tier | Task | Input Tokens | TTFT (`none` / `hp`) | BS=1 Decode TPS (`none` → `hp`) | Gain |
|---|---|---:|---|---|---:|
| `T0_1k` | `parents` / `bfs` | `1,342` / `1,377` | `0.43s/0.42s` · `0.43s/0.48s` | `75.2 → 87.3` · `74.8 → 85.9` | **`+16.1%` / `+14.8%`** |
| `T4_22k` | `parents` / `bfs` | `22,446` / `22,526` | `3.59s/3.60s` · `3.61s/3.60s` | `72.5 → 83.1` · `72.9 → 85.2` | **`+14.7%` / `+16.8%`** |
| `T6_90k` | `parents` / `bfs` | `89,698` / `89,812` | `17.62s/17.60s` · `17.60s/17.64s` | `71.5 → 80.5` · `68.5 → 77.9` | **`+12.5%` / `+13.7%`** |
| `T7_180k` | `parents` / `bfs` | `179,913` / `179,959` | `45.80s/46.09s` · `45.97s/46.02s` | `63.1 → 69.0` · `61.3 → 67.7` | **`+9.5%` / `+10.5%`** |

TTFT stays flat (FP8 prefill). Decode speedup tapers smoothly from `+16%` to `+10%` at `180K` because 35 KDA layers hold a constant `72.46 MiB/slot` state while the 8 MLA layers grow to `~0.90 GiB` of paged FP8 KV cache (`5,376 B/tok`), increasing per-step KV traffic; even at `180K`, BS=1 decode sustains **`68–69 tok/s`**.

**Stage 1 concurrent run (`N = 120`, `<=90K` `conc=4` / `180K` `conc=2`)**:

| Config | Total Output Tokens | Wall Time | Aggregate Throughput | Mean Per-Stream TPS | Mean TTFT |
|---|---:|---:|---:|---:|---:|
| `none` | `740,909` | `7,921.4 s` (`132.0 m`) | `93.53 tok/s` | `31.01 tok/s` | `15.69 s` |
| `hybrid_pareto` | `777,750` (`+5.0%`) | **`7,797.0 s`** (`-124.4 s`) | **`99.75 tok/s` (`+6.6%`)** | **`32.93 tok/s` (`+6.2%`)** | `15.68 s` |

---

## 4. Conclusion

Two choices keep `hybrid_pareto` lossless up to `180K` tokens and 20K+ token chains: **uncompressed FP8 prefill (`M > 32`)**, so KV cache and KDA recurrent state are ingested bit-identically to the baseline; and **selective decode precision (`M <= 32`)**, restricting 4-bit to non-residual layers while protecting residual-stream writers (`kda.o`, `mla.dense`, `shared_experts`) and Target `lm_head` at 6-bit so errors do not compound across 42 layers and long generations.

Combined with `e2e-logits`, Level 1 invariants, and GSM8K, this 120-problem GraphWalks study (`1.3K → 180K`) confirms **no measurable accuracy degradation across short or ultra-long contexts alongside a `+10%–17%` BS=1 decode speedup throughout `1.3K–180K`**, validating `hybrid_pareto` as the default serving recipe.
