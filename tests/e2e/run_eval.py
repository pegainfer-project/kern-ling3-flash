#!/usr/bin/env python3
"""Level 2 end-to-end serving & GSM8K acceptance runner for Ling-3.0-flash-fp4.

Loads local GSM8K parquet files completely offline (`HF_DATASETS_OFFLINE=1`),
sends Model Card thinking + sampling parameters (`enable_thinking=True`,
`temperature=0.6`, `top_p=0.95`, `top_k=20`, `max_gen_toks=8192`) to a live
`kern-serve` OpenAI `/v1/chat/completions` endpoint, strips `<think>...</think>`
via `think_end_token=</think>` prior to numeric extraction, and writes a clean
summary JSON under `results/`.

Usage:
  1. Start `kern-serve`:
       kern-serve --manifest artifacts/manifests/sm_121a/serve.json \
                  --kernels artifacts/kernels/sm_121a \
                  --weights /path/to/Ling-3.0-flash-fp4 \
                  --max-seqs 8 --port 8000
  2. Run GSM8K acceptance against local parquet files:
       .venv/bin/python tests/e2e/run_eval.py \
         --url http://127.0.0.1:8000/v1/chat/completions \
         --model ling-3.0-flash-fp4 \
         --dataset-dir /path/to/gsm8k/main \
         --limit 200 \
         --out results/gsm8k-limit200-sm121a.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def _find_lm_eval_cmd() -> list[str]:
    # Prefer the sibling venv binary next to sys.executable (without resolving symlinks).
    venv_bin = Path(sys.executable).parent / "lm_eval"
    if venv_bin.is_file():
        return [str(venv_bin)]
    found = shutil.which("lm_eval")
    if found:
        return [found]
    return [sys.executable, "-m", "lm_eval"]


def _build_local_gsm8k_yaml(
    *,
    train_parquet: Path,
    test_parquet: Path,
    num_fewshot: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_gen_toks: int,
    enable_thinking: bool,
) -> str:
    do_sample = "true" if temperature > 0 else "false"
    thinking_str = "true" if enable_thinking else "false"
    if num_fewshot == 0:
        doc_to_text = (
            "Question: {{question}}\\n"
            "Please solve step by step and conclude your final answer with #### <number>."
        )
    else:
        doc_to_text = "Question: {{question}}\\nAnswer:"
    return f"""task: gsm8k_local
dataset_path: parquet
dataset_kwargs:
  data_files:
    train: {train_parquet}
    test: {test_parquet}
output_type: generate_until
training_split: train
fewshot_split: train
test_split: test
doc_to_text: "{doc_to_text}"
doc_to_target: "{{{{answer}}}}"
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
    ignore_case: true
    ignore_punctuation: false
    regexes_to_ignore:
      - ","
      - "\\\\$"
      - "(?s).*#### "
      - "\\\\.$"
generation_kwargs:
  until:
    - "<|role_end|>"
  do_sample: {do_sample}
  temperature: {temperature}
  top_p: {top_p}
  top_k: {top_k}
  max_gen_toks: {max_gen_toks}
  chat_template_kwargs:
    enable_thinking: {thinking_str}
repeats: 1
num_fewshot: {num_fewshot}
filter_list:
  - name: "strict-match"
    filter:
      - function: "regex"
        regex_pattern: "#### \\\\$?(\\\\-?[0-9\\\\.\\\\,]+)"
      - function: "take_first"
  - name: "flexible-extract"
    filter:
      - function: "regex"
        group_select: -1
        regex_pattern: "(-?[$0-9.,]{{2,}})|(-?[0-9]+)"
      - function: "take_first"
metadata:
  version: 3.0
"""


def _locate_latest_results_json(out_dir: Path) -> Path:
    candidates = sorted(out_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No lm_eval results_*.json produced under {out_dir}")
    return candidates[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="ling-3.0-flash-fp4")
    ap.add_argument(
        "--dataset-dir",
        default=os.environ.get("GSM8K_DATASET_DIR", ""),
        help="Directory containing local GSM8K train/test parquet files (or set GSM8K_DATASET_DIR)",
    )
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = full 1319 test split")
    ap.add_argument("--concurrent", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-gen-toks", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--think-end-token", default="</think>")
    ap.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--log-samples", action="store_true")
    ap.add_argument("--raw-out-dir", default="")
    ap.add_argument("--out", default="results/gsm8k.json")
    args = ap.parse_args()

    if not args.dataset_dir:
        raise SystemExit("Pass --dataset-dir /path/to/gsm8k/main or set GSM8K_DATASET_DIR")
    lm_eval_cmd = _find_lm_eval_cmd()
    ds_dir = Path(args.dataset_dir).resolve()
    train_pq = ds_dir / "train-00000-of-00001.parquet"
    test_pq = ds_dir / "test-00000-of-00001.parquet"
    for p in (train_pq, test_pq):
        if not p.is_file():
            raise SystemExit(f"Missing local GSM8K parquet file: {p}")

    url = args.url.rstrip("/")
    if url.endswith("/v1"):
        url += "/chat/completions"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kern_gsm8k_eval_") as tmp:
        tmp_path = Path(tmp)
        tasks_dir = tmp_path / "tasks"
        tasks_dir.mkdir()
        task_yaml = _build_local_gsm8k_yaml(
            train_parquet=train_pq,
            test_parquet=test_pq,
            num_fewshot=args.num_fewshot,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_gen_toks=args.max_gen_toks,
            enable_thinking=args.enable_thinking,
        )
        (tasks_dir / "gsm8k_local.yaml").write_text(task_yaml, encoding="utf-8")

        raw_dir = Path(args.raw_out_dir) if args.raw_out_dir else (tmp_path / "raw_out")
        raw_dir.mkdir(parents=True, exist_ok=True)

        model_args_parts = [
            f"model={args.model}",
            f"base_url={url}",
            f"num_concurrent={args.concurrent}",
            "tokenized_requests=False",
            f"max_gen_toks={args.max_gen_toks}",
            f"timeout={args.timeout}",
            f"seed={args.seed}",
        ]
        if args.think_end_token:
            model_args_parts.append(f"think_end_token={args.think_end_token}")

        cmd = [
            *lm_eval_cmd,
            "--model",
            "local-chat-completions",
            "--model_args",
            ",".join(model_args_parts),
            "--include_path",
            str(tasks_dir),
            "--tasks",
            "gsm8k_local",
            "--num_fewshot",
            str(args.num_fewshot),
            "--apply_chat_template",
            "--seed",
            str(args.seed),
            "--output_path",
            str(raw_dir),
        ]
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        if args.log_samples:
            cmd.append("--log_samples")

        env = os.environ.copy()
        env["HF_DATASETS_OFFLINE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        print("running:", " ".join(cmd), file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, env=env, check=True)
        elapsed_s = time.perf_counter() - t0

        raw_json = _locate_latest_results_json(raw_dir)
        raw_data = json.loads(raw_json.read_text(encoding="utf-8"))

        task_res = raw_data.get("results", {}).get("gsm8k_local", {})
        n_samples = raw_data.get("n-samples", {}).get("gsm8k_local", {})

        summary = {
            "benchmark": "gsm8k",
            "task": "gsm8k_local",
            "model": args.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(elapsed_s, 2),
            "config": {
                "dataset_source": "local_parquet",
                "num_fewshot": args.num_fewshot,
                "limit": args.limit if args.limit > 0 else "full",
                "concurrent": args.concurrent,
                "enable_thinking": args.enable_thinking,
                "think_end_token": args.think_end_token,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_gen_toks": args.max_gen_toks,
                "seed": args.seed,
            },
            "n_samples": n_samples,
            "metrics": {
                "exact_match_strict": task_res.get("exact_match,strict-match"),
                "exact_match_strict_stderr": task_res.get("exact_match_stderr,strict-match"),
                "exact_match_flexible": task_res.get("exact_match,flexible-extract"),
                "exact_match_flexible_stderr": task_res.get("exact_match_stderr,flexible-extract"),
            },
            "raw_task_results": task_res,
        }
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote summary to {out_path}:", file=sys.stderr)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
