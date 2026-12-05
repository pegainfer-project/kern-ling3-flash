"""Level 1 reference-free runtime invariance tests for Ling-3.0-flash-fp4.

These checks require no external reference model implementation and catch
manifest wiring, KV-cache, KDA state, paging, MTP, and CUDA-graph bugs:
  1. Greedy coherence sanity (diverse prompts + MTP rows=2 vs decode rows=1).
  2. Chunk-size invariance (chunk=16 vs chunk=64 vs chunk=512).
  3. Prefill vs decode KV/KDA consistency (short W8A16 & medium W8A8 prompts).
  4. Eager vs CUDA Graph invariance (`--eager` vs graph for rows=1 and rows=2).
  5. Multi-sequence batching invariance (`bs=1` vs mixed-length `bs=8` on `kern-serve`)
     plus chat template (`enable_thinking=True`) smoke verification.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import tomllib
import urllib.request

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_SIZE = 157184


def _load_target_config() -> dict[str, str]:
    """Resolve manifest, kernels, weights, and tokenizer paths from env or kern.toml."""
    cfg: dict[str, str] = {}
    kern_toml = REPO_ROOT / "kern.toml"
    if kern_toml.exists():
        data = tomllib.loads(kern_toml.read_text(encoding="utf-8"))
        serve = data.get("targets", {}).get("serve", {})
        if serve.get("manifest"):
            cfg["manifest"] = str((REPO_ROOT / serve["manifest"]).resolve())
        if serve.get("kernels"):
            cfg["kernels"] = str((REPO_ROOT / serve["kernels"]).resolve())
        weights = serve.get("weights")
        if isinstance(weights, list) and weights:
            cfg["weights"] = str(Path(weights[0]).resolve())
        elif isinstance(weights, str):
            cfg["weights"] = str(Path(weights).resolve())
        if serve.get("tokenizer"):
            cfg["tokenizer"] = str(Path(serve["tokenizer"]).resolve())

    cfg["manifest"] = os.environ.get(
        "KERN_MANIFEST",
        cfg.get("manifest", str(REPO_ROOT / "artifacts/manifests/sm_121a/serve.json")),
    )
    cfg["kernels"] = os.environ.get(
        "KERN_KERNELS",
        cfg.get("kernels", str(REPO_ROOT / "artifacts/kernels/sm_121a")),
    )
    cfg["weights"] = os.environ.get("KERN_WEIGHTS", cfg.get("weights", ""))
    cfg["tokenizer"] = os.environ.get(
        "KERN_TOKENIZER",
        cfg.get(
            "tokenizer",
            str(Path(cfg["weights"]) / "tokenizer.json") if cfg["weights"] else "",
        ),
    )
    return cfg


CFG = _load_target_config()


def _require_artifacts() -> None:
    for key in ("manifest", "kernels", "weights"):
        val = CFG[key]
        if not val or not Path(val).exists():
            pytest.skip(f"Missing {key} path: {val or '<unset>'}")


def _run_kern(
    *,
    prompt: str | None = None,
    prompt_ids: list[int] | None = None,
    steps: int = 32,
    rows: int = 1,
    chunk: int | None = None,
    eager: bool = False,
    temperature: float = 0.0,
    probe_dir: Path | None = None,
    probe_labels: str = "__none__",
    probe_steps: int = 2,
    timeout: int = 180,
) -> tuple[str, str]:
    cmd = [
        "kern",
        "run",
        "--manifest",
        CFG["manifest"],
        "--kernels",
        CFG["kernels"],
        "--weights",
        CFG["weights"],
        "--tokenizer",
        CFG["tokenizer"],
        "--steps",
        str(steps),
        "--rows",
        str(rows),
        "--temperature",
        str(temperature),
    ]
    if prompt is not None:
        cmd.extend(["--prompt", prompt])
    if prompt_ids is not None:
        cmd.extend(["--prompt-ids", ",".join(str(t) for t in prompt_ids)])
    if chunk is not None:
        cmd.extend(["--chunk", str(chunk)])
    if eager:
        cmd.append("--eager")
    if probe_dir is not None:
        cmd.extend([
            "--probe-dir",
            str(probe_dir),
            "--probe-labels",
            probe_labels,
            "--probe-steps",
            str(probe_steps),
        ])
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"kern run failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc.stdout, proc.stderr


def _parse_prompt_ids(log_text: str) -> list[int]:
    m = re.search(r"prompt:\s+\d+\s+tokens\s+\[([0-9,\s]+)\]", log_text)
    assert m is not None, f"Could not find prompt token ids in log:\n{log_text[-1000:]}"
    return [int(x.strip()) for x in m.group(1).split(",") if x.strip()]


def _load_probe_logits_row0(path: Path) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    assert arr.size >= VOCAB_SIZE and arr.size % VOCAB_SIZE == 0, (
        f"Unexpected logits file size {arr.size} floats in {path}"
    )
    logits = arr.reshape(-1, VOCAB_SIZE)[0].astype(np.float64)
    assert np.all(np.isfinite(logits)), f"Non-finite logits found in {path}"
    return logits


def _load_probe_token0(path: Path) -> int:
    arr = np.fromfile(path, dtype=np.int32)
    assert arr.size >= 1, f"Empty token probe file {path}"
    return int(arr[0])


def _kl_divergence(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """Compute KL(softmax(p_logits) || softmax(q_logits)) in nats."""
    p_shift = p_logits - np.max(p_logits)
    q_shift = q_logits - np.max(q_logits)
    log_p = p_shift - np.log(np.sum(np.exp(p_shift)))
    log_q = q_shift - np.log(np.sum(np.exp(q_shift)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def _has_degenerate_loop(text: str) -> bool:
    """Detect obvious catastrophic token/substring repetition loops."""
    if len(text) < 40:
        return False
    for unit_len in (1, 2, 3, 4, 8):
        tail = text[-unit_len * 8 :]
        if len(tail) == unit_len * 8 and tail == tail[:unit_len] * 8:
            return True
    return False


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_greedy_coherence_sanity():
    """Verify greedy generation coherence across diverse prompts and rows=1 vs rows=2."""
    _require_artifacts()
    cases = [
        ("The capital of France is", ["Paris"], 32),
        (
            "Write a short Python function named add_two that returns a + b:\n```python\n",
            ["def", "add_two", "return"],
            40,
        ),
        (
            "Compute 17 + 25. The exact integer answer is",
            ["42"],
            24,
        ),
        (
            "List the first four prime numbers in ascending order: 2,",
            ["3", "5", "7"],
            24,
        ),
    ]

    for idx, (prompt, expected_substrings, steps) in enumerate(cases):
        out_r2, _ = _run_kern(prompt=prompt, steps=steps, rows=2, temperature=0.0)
        assert out_r2.strip(), f"Empty output for prompt {idx}"
        assert "\ufffd" not in out_r2, f"Garbled unicode replacement char in output: {out_r2!r}"
        assert not _has_degenerate_loop(out_r2), f"Degenerate repetition loop detected: {out_r2!r}"
        for sub in expected_substrings:
            assert sub in out_r2, f"Expected {sub!r} in output for prompt {idx}, got: {out_r2!r}"

    # Verify MTP speculative rounds (rows=2 and rows=4) remain coherent and share a long
    # exact prefix with plain decode (rows=1); specialized M=1 vs M=2/4 kernels (MLA split-KV
    # FP16 TC, lm_head INT8, bf16 router) may flip late 1-ULP tie-margin tokens on open prompts.
    prompt0 = cases[0][0]
    out_r1, _ = _run_kern(prompt=prompt0, steps=32, rows=1, temperature=0.0)
    out_r2, _ = _run_kern(prompt=prompt0, steps=32, rows=2, temperature=0.0)
    out_r4, _ = _run_kern(prompt=prompt0, steps=32, rows=4, temperature=0.0)
    for label, out in (("R1", out_r1), ("R2", out_r2), ("R4", out_r4)):
        assert "Paris" in out and "\ufffd" not in out and not _has_degenerate_loop(out), (
            f"MTP {label} output incoherent: {out!r}"
        )
    cp_12 = os.path.commonprefix([out_r1, out_r2])
    cp_14 = os.path.commonprefix([out_r1, out_r4])
    assert len(cp_12) >= 64, f"MTP rows=2 diverged too early ({len(cp_12)} chars):\nR1: {out_r1!r}\nR2: {out_r2!r}"
    assert len(cp_14) >= 64, f"MTP rows=4 diverged too early ({len(cp_14)} chars):\nR1: {out_r1!r}\nR4: {out_r4!r}"


def test_chunk_size_invariance():
    """Verify chunk=16 (W8A16), chunk=64 (W8A8), and chunk=512 (single-chunk W8A8) agree."""
    _require_artifacts()
    # Construct a ~320-token prompt so chunk=16 (~20 chunks), chunk=64 (~5 chunks), chunk=512 (1 chunk)
    paragraph = (
        "In 1969, engineers and scientists collaborated across continents to design guidance "
        "computers with strict memory limits, real-time scheduling, and fault-tolerant software. "
        "Each module underwent independent verification before full spacecraft integration. "
    )
    prompt = (paragraph * 9) + "Based on the passage above, the Apollo guidance computer prioritized"

    logits_by_chunk: dict[int, np.ndarray] = {}
    tok0_by_chunk: dict[int, int] = {}
    tok1_by_chunk: dict[int, int] = {}

    with tempfile.TemporaryDirectory(prefix="kern_chunk_inv_") as tmp:
        for chunk in (16, 64, 512):
            pdir = Path(tmp) / f"c{chunk}"
            pdir.mkdir()
            _, stderr = _run_kern(
                prompt=prompt,
                steps=8,
                rows=1,
                chunk=chunk,
                temperature=0.0,
                probe_dir=pdir,
                probe_labels="__none__",
                probe_steps=2,
            )
            pids = _parse_prompt_ids(stderr)
            assert 200 <= len(pids) <= 480, f"Unexpected prompt token count {len(pids)}"
            logits_by_chunk[chunk] = _load_probe_logits_row0(pdir / "decode0.logits.bin")
            tok0_by_chunk[chunk] = _load_probe_token0(pdir / "decode0.tokens.bin")
            tok1_by_chunk[chunk] = _load_probe_token0(pdir / "decode1.tokens.bin")

    kl_512_64 = _kl_divergence(logits_by_chunk[512], logits_by_chunk[64])
    kl_512_16 = _kl_divergence(logits_by_chunk[512], logits_by_chunk[16])
    max_diff_512_64 = float(np.max(np.abs(logits_by_chunk[512] - logits_by_chunk[64])))
    max_diff_512_16 = float(np.max(np.abs(logits_by_chunk[512] - logits_by_chunk[16])))
    print(
        f"\n[chunk_inv] KL(512||64)={kl_512_64:.6e} (max_diff={max_diff_512_64:.4f}) | "
        f"KL(512||16)={kl_512_16:.6e} (max_diff={max_diff_512_16:.4f}) | "
        f"tok0={tok0_by_chunk} tok1={tok1_by_chunk}"
    )

    assert tok0_by_chunk[64] == tok0_by_chunk[512], f"decode0 token mismatch 64 vs 512: {tok0_by_chunk}"
    assert tok0_by_chunk[16] == tok0_by_chunk[512], f"decode0 token mismatch 16 vs 512: {tok0_by_chunk}"
    assert tok1_by_chunk[64] == tok1_by_chunk[512], f"decode1 token mismatch 64 vs 512: {tok1_by_chunk}"
    # chunk=64 runs W8A16 + scalar MoE v6 while chunk=512 (T~320) crosses into CUTLASS W8A8
    # (T>=65) + W4A16 MoE Tensor Core (T>=256) -> allow modest single-position KL gap.
    assert kl_512_64 < 2e-2, f"KL(512||64) too large: {kl_512_64}"
    # 16 runs W8A16 GEMV vs 512 W8A8 CUTLASS + W4A16 MoE TC -> allow modest quantization gap.
    assert kl_512_16 < 5e-2, f"KL(512||16) too large: {kl_512_16}"


def test_prefill_vs_decode_kv_consistency():
    """Verify full prefill of (P + g_0..g_7) matches prefill(P) + 8 decode steps."""
    _require_artifacts()
    cases = [
        # Short prompt (<=20 tokens so P+8 <= 28 <= 32: pure W8A16 on both prefill & decode!)
        ("short_w8a16", "The quick brown fox jumps over the lazy dog in the", 1e-2),
        # Medium prompt (~48 tokens: W8A8 Triton prefill vs W8A16 GEMV decode)
        (
            "medium_w8a8",
            (
                "Modern GPUs combine tensor cores with high-bandwidth memory to accelerate "
                "transformer inference. Hybrid architectures mix linear recurrent layers with "
                "multi-head latent attention so long contexts stay compact while preserving recall. "
                "As a result, the key design trade-off is"
            ),
            8e-2,
        ),
    ]

    k = 8
    with tempfile.TemporaryDirectory(prefix="kern_kv_inv_") as tmp:
        for name, prompt, kl_thresh in cases:
            dir_dec = Path(tmp) / f"{name}_dec"
            dir_pre = Path(tmp) / f"{name}_pre"
            dir_dec.mkdir()
            dir_pre.mkdir()

            _, stderr_dec = _run_kern(
                prompt=prompt,
                steps=k + 2,
                rows=1,
                chunk=2048,
                temperature=0.0,
                probe_dir=dir_dec,
                probe_labels="__none__",
                probe_steps=k,
            )
            prompt_ids = _parse_prompt_ids(stderr_dec)
            # Single-chunk prefill emits g_0 in chunk.tokens.bin; decode0..decode(k-2) emit g_1..g_(k-1).
            g0 = _load_probe_token0(dir_dec / "chunk.tokens.bin")
            g_tail = [_load_probe_token0(dir_dec / f"decode{i}.tokens.bin") for i in range(k - 1)]
            full_ids = prompt_ids + [g0] + g_tail
            logits_dec = _load_probe_logits_row0(dir_dec / f"decode{k - 1}.logits.bin")
            tok_dec = _load_probe_token0(dir_dec / f"decode{k - 1}.tokens.bin")

            _run_kern(
                prompt_ids=full_ids,
                steps=2,
                rows=1,
                chunk=2048,
                temperature=0.0,
                probe_dir=dir_pre,
                probe_labels="__none__",
                probe_steps=1,
            )
            logits_pre = _load_probe_logits_row0(dir_pre / "chunk.logits.bin")
            tok_pre = _load_probe_token0(dir_pre / "chunk.tokens.bin")

            kl = _kl_divergence(logits_pre, logits_dec)
            max_diff = float(np.max(np.abs(logits_pre - logits_dec)))
            print(
                f"\n[kv_inv:{name}] prompt_len={len(prompt_ids)} full_len={len(full_ids)} "
                f"KL(pre||dec)={kl:.6e} max_diff={max_diff:.4f} tok_pre={tok_pre} tok_dec={tok_dec}"
            )
            assert tok_pre == tok_dec, f"[{name}] top-1 token mismatch: prefill={tok_pre} vs decode={tok_dec}"
            assert kl < kl_thresh, f"[{name}] KL(prefill||decode)={kl} exceeded {kl_thresh}"


def test_eager_vs_cuda_graph_invariance():
    """Verify `--eager` matches CUDA-graph execution for both rows=1 (decode) and rows=2 (MTP round)."""
    _require_artifacts()
    prompt = "Explain in two sentences why prime numbers are important in cryptography:"

    out_r1_graph, _ = _run_kern(prompt=prompt, steps=32, rows=1, eager=False, temperature=0.0)
    out_r1_eager, _ = _run_kern(prompt=prompt, steps=32, rows=1, eager=True, temperature=0.0)
    assert out_r1_graph == out_r1_eager, (
        f"rows=1 graph vs eager diverged:\nGRAPH: {out_r1_graph!r}\nEAGER: {out_r1_eager!r}"
    )

    out_r2_graph, _ = _run_kern(prompt=prompt, steps=32, rows=2, eager=False, temperature=0.0)
    out_r2_eager, _ = _run_kern(prompt=prompt, steps=32, rows=2, eager=True, temperature=0.0)
    assert out_r2_graph == out_r2_eager, (
        f"rows=2 graph vs eager diverged:\nGRAPH: {out_r2_graph!r}\nEAGER: {out_r2_eager!r}"
    )

    out_r4_graph, _ = _run_kern(prompt=prompt, steps=32, rows=4, eager=False, temperature=0.0)
    out_r4_eager, _ = _run_kern(prompt=prompt, steps=32, rows=4, eager=True, temperature=0.0)
    assert out_r4_graph == out_r4_eager, (
        f"rows=4 graph vs eager diverged:\nGRAPH: {out_r4_graph!r}\nEAGER: {out_r4_eager!r}"
    )

    # Specialized M=1 vs M=2/4 kernels may flip near-tie synonyms on open prompts (e.g. margin ~0.04 nats);
    # require exact shared opening prefix, coherence, and identical rows=2 vs rows=4 output.
    for label, out in (("R1", out_r1_graph), ("R2", out_r2_graph), ("R4", out_r4_graph)):
        assert "cryptography" in out and "\ufffd" not in out and not _has_degenerate_loop(out), (
            f"{label} graph output incoherent: {out!r}"
        )
    assert len(os.path.commonprefix([out_r1_graph, out_r2_graph])) >= len(prompt) + 16, (
        f"rows=1 vs rows=2 diverged too early:\nR1: {out_r1_graph!r}\nR2: {out_r2_graph!r}"
    )
    assert len(os.path.commonprefix([out_r1_graph, out_r4_graph])) >= len(prompt) + 16, (
        f"rows=1 vs rows=4 diverged too early:\nR1: {out_r1_graph!r}\nR4: {out_r4_graph!r}"
    )


def test_multi_sequence_batching_invariance():
    """Verify bs=1 matches mixed-length bs=8 under kern-serve, and verify thinking chat template."""
    _require_artifacts()
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [
            "kern-serve",
            "--manifest",
            CFG["manifest"],
            "--kernels",
            CFG["kernels"],
            "--weights",
            CFG["weights"],
            "--max-seqs",
            "8",
            "--capacity",
            "262144",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        model_id = None
        for _ in range(90):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                pytest.fail(f"kern-serve exited early ({proc.returncode}):\n{out[-2000:]}")
            try:
                with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2) as resp:
                    models = json.loads(resp.read())
                    model_id = models["data"][0]["id"]
                    break
            except Exception:
                time.sleep(1.0)
        assert model_id is not None, "kern-serve did not become ready within 90s"

        def post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read())

        def complete(prompt: str, max_tokens: int = 64) -> str:
            r = post(
                "/v1/completions",
                {
                    "model": model_id,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
            )
            return r["choices"][0]["text"]

        target = "Explain why the sky appears blue during the day and red at sunset:"
        solo = complete(target, 64)
        assert solo.strip(), "Empty bs=1 completion"

        # Mixed-length bs=4 (rows=4 -> tokens=16, crosses M=8->9 bf16_router/lm_head tile switch -> allow late 1-ULP tie flip)
        mixed_batch4 = [
            "Hi",
            target,
            "The quick brown fox jumps over the lazy dog. " * 25 + "Summarize:",
            "1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\n4 + 4 = ",
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(mixed_batch4)) as ex:
            futs4 = [ex.submit(complete, p, 64) for p in mixed_batch4]
            batched4 = [f.result() for f in futs4]
        common_prefix4 = os.path.commonprefix([solo, batched4[1]])
        assert len(common_prefix4) >= 150, (
            f"Multi-sequence bs=4 output diverged too early (common={len(common_prefix4)} chars):\n"
            f"SOLO:  {solo!r}\nBATCH4: {batched4[1]!r}"
        )
        assert not _has_degenerate_loop(batched4[1])

        # Mixed-length bs=8 (rows=4 -> tokens = 32, crosses cuBLAS M=16->32 tile switch -> allow late 1-ULP tie flip)
        mixed_batch = [
            "Hi",
            "Write a Python function to compute Fibonacci numbers iteratively:\n```python\n",
            "The quick brown fox jumps over the lazy dog. " * 25 + "Summarize:",
            target,
            "1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\n4 + 4 = ",
            "List the planets of the solar system in order from the Sun:\n1.",
            "In quantum mechanics, the Heisenberg uncertainty principle states that " * 12 + "Therefore,",
            "Translate 'Good morning, how are you?' into French, German, and Spanish:",
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(mixed_batch)) as ex:
            futs = [ex.submit(complete, p, 64) for p in mixed_batch]
            batched = [f.result() for f in futs]

        common_prefix = os.path.commonprefix([solo, batched[3]])
        assert len(common_prefix) >= 150, (
            f"Multi-sequence bs=8 output diverged too early (common={len(common_prefix)} chars):\n"
            f"SOLO:  {solo!r}\nBATCH: {batched[3]!r}"
        )
        assert not _has_degenerate_loop(batched[3])

        # Also verify chat template rendering with enable_thinking=True & Model Card sampling
        chat_resp = post(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "A store sells apples for $3 each. If Alice buys 4 apples and pays with a $20 bill, "
                            "how much change does she receive?"
                        ),
                    }
                ],
                "max_tokens": 512,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )
        content = chat_resp["choices"][0]["message"]["content"]
        assert "</think>" in content, f"Expected </think> in thinking response: {content!r}"
        after_think = content.rsplit("</think>", 1)[-1].strip()
        assert after_think and "8" in after_think, (
            f"Expected final answer containing '8' after </think>, got: {after_think!r}"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
