"""Level 0 operator mathematical unit tests for all Ling-3.0-flash-fp4 cubins.

Directly loads the compiled standalone `.cubin` artifacts via CUDA Driver API
(`libcuda.so`) and verifies every kernel against pure FP32/FP64 PyTorch math.
Also suitable for running under `compute-sanitizer --tool memcheck`.
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ARCH = "sm_121a"
BUILD_INDEX = ROOT / "build" / ARCH / "build_index.json"

_CUDA = None
_MOD_CACHE: dict[str, ctypes.c_void_p] = {}
_FUNC_CACHE: dict[tuple[str, str], ctypes.c_void_p] = {}


def _cuda():
    global _CUDA
    if _CUDA is None:
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")  # ensure primary context active
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cuFuncSetAttribute.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuTensorMapEncodeTiled.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.cuTensorMapEncodeTiled.restype = ctypes.c_int
        _CUDA = lib
    return _CUDA


def _encode_tma_tiled(
    tensor: torch.Tensor,
    dtype: str,
    dims: list[int],
    strides: list[int],
    box: list[int],
    swizzle: int = 0,
    l2_promotion: int = 128,
) -> ctypes.Array:
    dt_map = {"u8": 0, "u32": 2, "u64": 4, "bf16": 9}
    sw_map = {0: 0, 32: 1, 64: 2, 128: 3}
    l2_map = {0: 0, 64: 1, 128: 2, 256: 3}
    rank = len(dims)
    tmap = (ctypes.c_uint64 * 16)()
    c_dims = (ctypes.c_uint64 * rank)(*dims)
    c_strides = (ctypes.c_uint64 * max(1, rank - 1))(*strides) if rank > 1 else (ctypes.c_uint64 * 1)(0)
    c_box = (ctypes.c_uint32 * rank)(*box)
    c_elem = (ctypes.c_uint32 * rank)(*([1] * rank))
    rc = _cuda().cuTensorMapEncodeTiled(
        ctypes.byref(tmap),
        dt_map[dtype],
        rank,
        ctypes.c_void_p(tensor.data_ptr()),
        c_dims,
        c_strides,
        c_box,
        c_elem,
        0,  # INTERLEAVE_NONE
        sw_map[swizzle],
        l2_map[l2_promotion],
        0,  # OOB_FILL_NONE
    )
    assert rc == 0, f"cuTensorMapEncodeTiled failed: {rc}"
    return tmap


def _get_func(mod_name: str, entry: str) -> tuple[ctypes.c_void_p, dict]:
    idx = json.loads(BUILD_INDEX.read_text())["modules"]
    rec = idx[mod_name]
    key = (mod_name, entry)
    if key not in _FUNC_CACHE:
        lib = _cuda()
        if mod_name not in _MOD_CACHE:
            data = (ROOT / rec["artifact"]).read_bytes()
            mod = ctypes.c_void_p()
            rc = lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data))
            assert rc == 0, f"cuModuleLoadData({mod_name}) failed: {rc}"
            _MOD_CACHE[mod_name] = mod
        fn = ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(ctypes.byref(fn), _MOD_CACHE[mod_name], entry.encode())
        assert rc == 0, f"cuModuleGetFunction({mod_name}:{entry}) failed: {rc}"
        _FUNC_CACHE[key] = fn
    return _FUNC_CACHE[key], rec


def launch(mod_name: str, entry: str, grid: tuple[int, int, int], block: tuple[int, int, int],
           args: list, smem: int = 0) -> None:
    fn, rec = _get_func(mod_name, entry)
    c_args = []
    for a in args:
        if isinstance(a, torch.Tensor):
            c_args.append(ctypes.c_uint64(a.data_ptr()))
        elif isinstance(a, tuple) and len(a) == 2:
            ty, val = a
            if ty == "i32":
                c_args.append(ctypes.c_int32(val))
            elif ty == "u32":
                c_args.append(ctypes.c_uint32(val))
            elif ty == "i64":
                c_args.append(ctypes.c_int64(val))
            elif ty == "f32":
                c_args.append(ctypes.c_float(val))
            elif ty == "bytes":
                c_args.append(val)
            else:
                raise ValueError(f"unknown scalar type {ty}")
        else:
            raise TypeError(f"unsupported arg {a!r}")
    if rec.get("kind") == "triton_aot":
        # Triton 3.9 appends 2 trailing scratch pointers (i64 = 0)
        c_args.append(ctypes.c_int64(0))
        c_args.append(ctypes.c_int64(0))
        if smem == 0:
            smem = int(rec.get("shared_mem", 0))
    if smem > 49152:
        rc_attr = _cuda().cuFuncSetAttribute(fn, 8, smem)  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        assert rc_attr == 0, f"cuFuncSetAttribute({mod_name}:{entry}, smem={smem}) failed: {rc_attr}"
    ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in c_args])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = _cuda().cuLaunchKernel(
        fn,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        smem, stream, ptrs, None,
    )
    assert rc == 0, f"cuLaunchKernel({mod_name}:{entry}) failed: {rc}"
    torch.cuda.synchronize()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# ============================================================================
# 1. ops_basic.cu
# ============================================================================

def test_ops_basic_all():
    torch.manual_seed(0)
    rows, H = 7, 2560
    # embed_bf16
    w_emb = torch.randn(1024, H, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 1024, (rows,), device="cuda", dtype=torch.int64)
    out = torch.empty(rows, H, device="cuda", dtype=torch.bfloat16)
    launch("ops_basic", "embed_bf16", (rows, 1, 1), (256, 1, 1), [ids, w_emb, out, ("i32", rows), ("i32", H)])
    assert torch.equal(out, w_emb[ids])

    # rms_norm_bf16 & add_rms_norm_bf16
    x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    eps = 1e-6
    launch("ops_basic", "rms_norm_bf16", (rows, 1, 1), (256, 1, 1),
           [x, w, out, ("i32", rows), ("i32", H), ("f32", eps)])
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    res = x.clone()
    launch("ops_basic", "add_rms_norm_bf16", (rows, 1, 1), (256, 1, 1),
           [res, delta, w, out, ("i32", rows), ("i32", H), ("f32", eps)])
    res_ref = (x.float() + delta.float()).to(torch.bfloat16)
    rf = res_ref.float()
    norm_ref = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)
    assert torch.equal(res, res_ref)
    torch.testing.assert_close(out, norm_ref, atol=2e-2, rtol=2e-2)

    # silu_mul_bf16 (unclamped & Bailing clamped)
    inter = 768
    gu = torch.randn(rows, 2 * inter, device="cuda", dtype=torch.bfloat16) * 5.0
    act_out = torch.empty(rows, inter, device="cuda", dtype=torch.bfloat16)
    for limit in (0.0, 4.0, 5.0, 7.0):
        launch("ops_basic", "silu_mul_bf16", (rows, _cdiv(inter, 256), 1), (256, 1, 1),
               [gu, act_out, ("i32", rows), ("i32", inter), ("f32", limit)])
        g = F.silu(gu[:, :inter].float())
        u = gu[:, inter:].float()
        if limit > 0:
            g = g.clamp(max=limit)
            u = u.clamp(min=-limit, max=limit)
        ref_act = (g * u).to(torch.bfloat16)
        torch.testing.assert_close(act_out, ref_act, atol=3e-2, rtol=2e-2)

    # eh_cat_norm_bf16
    emb = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
    hid = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
    ew = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    hw = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    eh_out = torch.empty(rows, 2 * H, device="cuda", dtype=torch.bfloat16)
    launch("ops_basic", "eh_cat_norm_bf16", (rows, 2, 1), (256, 1, 1),
           [emb, hid, ew, hw, eh_out, ("i32", rows), ("i32", H), ("f32", eps)])
    ef = emb.float()
    hf = hid.float()
    ref_eh = torch.cat([
        (ef * torch.rsqrt(ef.pow(2).mean(-1, keepdim=True) + eps) * ew.float()),
        (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps) * hw.float()),
    ], dim=-1).to(torch.bfloat16)
    torch.testing.assert_close(eh_out, ref_eh, atol=2e-2, rtol=2e-2)

    # kda_o_norm_bf16 (with sliced g from fused qkvfg)
    o = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
    qkvfg = torch.randn(rows, 20480, device="cuda", dtype=torch.bfloat16)
    ow = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    o_out = torch.empty_like(o)
    launch("ops_basic", "kda_o_norm_bf16", (rows, 32, 1), (128, 1, 1),
           [o, qkvfg, ow, o_out, ("i32", rows), ("i32", 32), ("i32", 20480), ("i32", 16384), ("f32", eps)])
    of = o.float()
    gf = qkvfg[:, 16384:].view(rows, 32, 128).float()
    ref_o = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps) * ow.float() * torch.sigmoid(gf)).to(torch.bfloat16)
    torch.testing.assert_close(o_out, ref_o, atol=2e-2, rtol=2e-2)


# ============================================================================
# 2. fp8_gemv.cu & fp8_gemm.py (Triton AOT)
# ============================================================================

@pytest.mark.parametrize("M,N,K", [(1, 768, 2560), (5, 2560, 768), (16, 4096, 2560), (67, 2560, 4096), (130, 1536, 2560)])
def test_fp8_block128_gemv_and_gemm(M: int, N: int, K: int):
    torch.manual_seed(42 + M)
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    W_fp8 = (torch.randn(N, K, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    S_u8 = torch.randint(115, 124, (N // 128, K // 128), device="cuda", dtype=torch.uint8)

    # Exact FP32 reference
    S_f32 = (2.0 ** (S_u8.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    W_ref = W_fp8.float() * S_f32
    ref = (A.float() @ W_ref.T).to(torch.bfloat16)

    # Test CUDA W8A16 GEMV
    C_gemv = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    launch("fp8_gemv", "fp8_block128_gemv_bf16",
           (_cdiv(N, 8), _cdiv(M, 8), 1), (256, 1, 1),
           [A, W_fp8, S_u8, C_gemv, ("i32", M), ("i32", N), ("i32", K)])
    cos_gemv = F.cosine_similarity(C_gemv.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos_gemv > 0.9999, f"fp8_gemv cosine too low: {cos_gemv}"
    torch.testing.assert_close(C_gemv.float(), ref.float(), atol=5e-2, rtol=2e-2)

    # Test Triton AOT W8A8 GEMM
    AQ = torch.empty(M, K, device="cuda", dtype=torch.float8_e4m3fn)
    SA = torch.empty(M, K // 128, device="cuda", dtype=torch.float32)
    C_gemm = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    launch("fp8_act_quant_128", "fp8_act_quant_128",
           (_cdiv(M, 16), K // 128, 1), (128, 1, 1),
           [A, AQ, SA, ("i32", M), ("i32", K)])
    launch("fp8_w8a8_block128_gemm", "fp8_w8a8_block128_gemm",
           (_cdiv(M, 64), _cdiv(N, 64), 1), (256, 1, 1),
           [AQ, SA, W_fp8, S_u8, C_gemm, ("i32", M), ("i32", N), ("i32", K)])
    cos_gemm = F.cosine_similarity(C_gemm.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos_gemm > 0.998, f"fp8_w8a8_gemm cosine too low: {cos_gemm}"


# ============================================================================
# 3. kda_ops.cu: Conv1d + Safe-Gate KDA (Prefill vs Decode vs Verify + Commit)
# ============================================================================

def _ref_kda_sequence(qkvfg, b_raw, conv_w, A_log, dt_bias):
    """Pure FP64/FP32 reference for Ling-3.0-flash KDA (conv1d W=4 silu + safe_gate -5)."""
    T = qkvfg.shape[0]
    H, D = 32, 128
    # Causal depthwise conv1d W=4 + silu
    x_qkv = qkvfg[:, :12288].float()
    w = conv_w.float()  # [12288, 4]
    pad = torch.zeros(3, 12288, device=qkvfg.device, dtype=torch.float32)
    xp = torch.cat([pad, x_qkv], dim=0)
    y_qkv = torch.zeros_like(x_qkv)
    for t in range(T):
        acc = w[:, 0] * xp[t] + w[:, 1] * xp[t + 1] + w[:, 2] * xp[t + 2] + w[:, 3] * xp[t + 3]
        y_qkv[t] = F.silu(acc)
    y_qkv_bf = y_qkv.to(torch.bfloat16).float()

    q = y_qkv_bf[:, :4096].view(T, H, D)
    k = y_qkv_bf[:, 4096:8192].view(T, H, D)
    v = y_qkv_bf[:, 8192:12288].view(T, H, D)
    f = qkvfg[:, 12288:16384].float().view(T, H, D)
    beta = torch.sigmoid(b_raw.float())  # [T, H]

    S = torch.zeros(H, D, D, device=qkvfg.device, dtype=torch.float32)  # [H, V, K]
    outs = []
    scale = D ** -0.5
    for t in range(T):
        qt = q[t] * torch.rsqrt((q[t] ** 2).sum(-1, keepdim=True) + 1e-6) * scale
        kt = k[t] * torch.rsqrt((k[t] ** 2).sum(-1, keepdim=True) + 1e-6)
        vt = v[t]
        gt = -5.0 * torch.sigmoid(torch.exp(A_log[:, None]) * (f[t] + dt_bias.view(H, D)))
        S = S * torch.exp(gt)[:, None, :]
        pred = (S * kt[:, None, :]).sum(-1)  # [H, V]
        delta = beta[t, :, None] * (vt - pred)
        S = S + delta[:, :, None] * kt[:, None, :]
        ot = (S * qt[:, None, :]).sum(-1)
        outs.append(ot.to(torch.bfloat16))
    return torch.stack(outs, dim=0), S


def test_kda_prefill_decode_verify_commit():
    torch.manual_seed(123)
    T = 19
    max_seqs = 4
    line_bytes = 2170880

    qkvfg = torch.randn(T, 20480, device="cuda", dtype=torch.bfloat16) * 0.4
    b_raw = torch.randn(T, 32, device="cuda", dtype=torch.bfloat16) * 0.4
    conv_w = torch.randn(12288, 4, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.randn(32, device="cuda", dtype=torch.float32) * 0.2
    dt_bias = torch.randn(4096, device="cuda", dtype=torch.float32) * 0.5

    ref_o, ref_S = _ref_kda_sequence(qkvfg, b_raw, conv_w, A_log, dt_bias)

    # Path A: single-chunk prefill (0..18) with garbage initial state (must reset on pos==0!)
    state_a = torch.full((4 * line_bytes,), 0x3F, device="cuda", dtype=torch.uint8)
    lines = torch.zeros(35, max_seqs, device="cuda", dtype=torch.int32)
    lines[0, 0] = 1
    lines[0, 1] = 2
    pos_all = torch.arange(T, device="cuda", dtype=torch.int64)
    qkv_a = torch.empty(T, 12288, device="cuda", dtype=torch.bfloat16)
    out_a = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)

    launch("kda_ops", "kda_conv1d_prefill", (48, 1, 1), (256, 1, 1),
           [qkvfg, conv_w, state_a, lines, pos_all, qkv_a, ("i32", T), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_recurrent_prefill", (32, 16, 1), (128, 1, 1),
           [qkv_a, qkvfg, b_raw, A_log, dt_bias, state_a, lines, pos_all, out_a,
            ("i32", T), ("i32", 0), ("i32", max_seqs)])
    torch.testing.assert_close(out_a.view(T, 32, 128).float(), ref_o.float(), atol=1e-2, rtol=1e-2)

    # Path B: prefill(0..14) + decode(15) + verify(rows=2, reject nacc=1) + verify(rows=2, accept nacc=2)!
    state_b = torch.zeros(4 * line_bytes, device="cuda", dtype=torch.uint8)
    conv_raw = torch.empty(35, max_seqs, 4, 12288, device="cuda", dtype=torch.bfloat16)
    s_steps = torch.empty(35, max_seqs, 3, 32, 128, 128, device="cuda", dtype=torch.float32)

    # Prefill 0..14 (15 tokens)
    T0 = 15
    qkv_b = torch.empty(T0, 12288, device="cuda", dtype=torch.bfloat16)
    out_b0 = torch.empty(T0, 4096, device="cuda", dtype=torch.bfloat16)
    launch("kda_ops", "kda_conv1d_prefill", (48, 1, 1), (256, 1, 1),
           [qkvfg[:T0].contiguous(), conv_w, state_b, lines, pos_all[:T0].contiguous(), qkv_b,
            ("i32", T0), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_recurrent_prefill", (32, 16, 1), (128, 1, 1),
           [qkv_b, qkvfg[:T0].contiguous(), b_raw[:T0].contiguous(), A_log, dt_bias, state_b, lines,
            pos_all[:T0].contiguous(), out_b0, ("i32", T0), ("i32", 0), ("i32", max_seqs)])

    # Decode token 15
    qkv_d = torch.empty(1, 12288, device="cuda", dtype=torch.bfloat16)
    out_d = torch.empty(1, 4096, device="cuda", dtype=torch.bfloat16)
    launch("kda_ops", "kda_conv1d_decode", (48, 1, 1), (256, 1, 1),
           [qkvfg[15:16].contiguous(), conv_w, state_b, lines, qkv_d, ("i32", 1), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_decode_step", (32, 1, 1), (128, 1, 1),
           [qkv_d, qkvfg[15:16].contiguous(), b_raw[15:16].contiguous(), A_log, dt_bias,
            state_b, lines, out_d, ("i32", 1), ("i32", 0), ("i32", max_seqs)])
    torch.testing.assert_close(out_d[0].float(), out_a[15].float(), atol=1e-4, rtol=1e-4)

    # Verify token 16 + WRONG draft token (garbage!) -> commit nacc=1 (must roll back draft cleanly!)
    v_in = torch.cat([qkvfg[16:17], torch.randn_like(qkvfg[16:17]) * 3.0], dim=0).contiguous()
    b_in = torch.cat([b_raw[16:17], torch.randn_like(b_raw[16:17]) * 3.0], dim=0).contiguous()
    qkv_v = torch.empty(2, 12288, device="cuda", dtype=torch.bfloat16)
    out_v = torch.empty(2, 4096, device="cuda", dtype=torch.bfloat16)
    nacc = torch.tensor([1], device="cuda", dtype=torch.int32)
    launch("kda_ops", "kda_conv1d_verify", (48, 1, 1), (256, 1, 1),
           [v_in, conv_w, state_b, lines, qkv_v, conv_raw, ("i32", 1), ("i32", 2), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_verify_step", (32, 1, 1), (128, 1, 1),
           [qkv_v, v_in, b_in, A_log, dt_bias, state_b, lines, s_steps, out_v,
            ("i32", 1), ("i32", 2), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_conv1d_commit", (48, 1, 1), (256, 1, 1),
           [conv_raw, state_b, lines, nacc, ("i32", 1), ("i32", 2), ("i32", max_seqs)])
    launch("kda_ops", "kda_state_commit", (32, 1, 1), (256, 1, 1),
           [s_steps, state_b, lines, nacc, ("i32", 1), ("i32", 2), ("i32", max_seqs)])
    torch.testing.assert_close(out_v[0].float(), out_a[16].float(), atol=1e-4, rtol=1e-4)

    # Now verify tokens 17, 18 with accept (nacc=2) -> must match out_a[17] and out_a[18] AND final state!
    v_in2 = qkvfg[17:19].contiguous()
    b_in2 = b_raw[17:19].contiguous()
    nacc2 = torch.tensor([2], device="cuda", dtype=torch.int32)
    launch("kda_ops", "kda_conv1d_verify", (48, 1, 1), (256, 1, 1),
           [v_in2, conv_w, state_b, lines, qkv_v, conv_raw, ("i32", 1), ("i32", 2), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_verify_step", (32, 1, 1), (128, 1, 1),
           [qkv_v, v_in2, b_in2, A_log, dt_bias, state_b, lines, s_steps, out_v,
            ("i32", 1), ("i32", 2), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_conv1d_commit", (48, 1, 1), (256, 1, 1),
           [conv_raw, state_b, lines, nacc2, ("i32", 1), ("i32", 2), ("i32", max_seqs)])
    launch("kda_ops", "kda_state_commit", (32, 1, 1), (256, 1, 1),
           [s_steps, state_b, lines, nacc2, ("i32", 1), ("i32", 2), ("i32", max_seqs)])
    torch.testing.assert_close(out_v[0].float(), out_a[17].float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_v[1].float(), out_a[18].float(), atol=1e-4, rtol=1e-4)
    # Final KDA FP32 state must match Path A bit-close!
    sa_f = state_a[line_bytes:line_bytes + 2097152].view(torch.float32)
    sb_f = state_b[line_bytes:line_bytes + 2097152].view(torch.float32)
    torch.testing.assert_close(sb_f, sa_f, atol=1e-5, rtol=1e-5)

    # Path C: rows=4 (MTP k=3) verify & commit covering nacc=3 (with trailing garbage) + nacc=4!
    # Prefill 0..11 (12 tokens) -> verify [12, 13, 14, GARBAGE] with nacc=3 -> verify [15, 16, 17, 18] with nacc=4!
    state_c = torch.zeros(4 * line_bytes, device="cuda", dtype=torch.uint8)
    T1 = 12
    qkv_c0 = torch.empty(T1, 12288, device="cuda", dtype=torch.bfloat16)
    out_c0 = torch.empty(T1, 4096, device="cuda", dtype=torch.bfloat16)
    launch("kda_ops", "kda_conv1d_prefill", (48, 1, 1), (256, 1, 1),
           [qkvfg[:T1].contiguous(), conv_w, state_c, lines, pos_all[:T1].contiguous(), qkv_c0,
            ("i32", T1), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_recurrent_prefill", (32, 16, 1), (128, 1, 1),
           [qkv_c0, qkvfg[:T1].contiguous(), b_raw[:T1].contiguous(), A_log, dt_bias, state_c, lines,
            pos_all[:T1].contiguous(), out_c0, ("i32", T1), ("i32", 0), ("i32", max_seqs)])

    qkv_v4 = torch.empty(4, 12288, device="cuda", dtype=torch.bfloat16)
    out_v4 = torch.empty(4, 4096, device="cuda", dtype=torch.bfloat16)
    v4_in1 = torch.cat([qkvfg[12:15], torch.randn_like(qkvfg[15:16]) * 4.0], dim=0).contiguous()
    b4_in1 = torch.cat([b_raw[12:15], torch.randn_like(b_raw[15:16]) * 4.0], dim=0).contiguous()
    nacc3 = torch.tensor([3], device="cuda", dtype=torch.int32)
    launch("kda_ops", "kda_conv1d_verify", (48, 1, 1), (256, 1, 1),
           [v4_in1, conv_w, state_c, lines, qkv_v4, conv_raw, ("i32", 1), ("i32", 4), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_verify_step", (32, 1, 1), (128, 1, 1),
           [qkv_v4, v4_in1, b4_in1, A_log, dt_bias, state_c, lines, s_steps, out_v4,
            ("i32", 1), ("i32", 4), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_conv1d_commit", (48, 1, 1), (256, 1, 1),
           [conv_raw, state_c, lines, nacc3, ("i32", 1), ("i32", 4), ("i32", max_seqs)])
    launch("kda_ops", "kda_state_commit", (32, 1, 1), (256, 1, 1),
           [s_steps, state_c, lines, nacc3, ("i32", 1), ("i32", 4), ("i32", max_seqs)])
    torch.testing.assert_close(out_v4[:3].float(), out_a[12:15].float(), atol=1e-4, rtol=1e-4)

    v4_in2 = qkvfg[15:19].contiguous()
    b4_in2 = b_raw[15:19].contiguous()
    nacc4 = torch.tensor([4], device="cuda", dtype=torch.int32)
    launch("kda_ops", "kda_conv1d_verify", (48, 1, 1), (256, 1, 1),
           [v4_in2, conv_w, state_c, lines, qkv_v4, conv_raw, ("i32", 1), ("i32", 4), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_verify_step", (32, 1, 1), (128, 1, 1),
           [qkv_v4, v4_in2, b4_in2, A_log, dt_bias, state_c, lines, s_steps, out_v4,
            ("i32", 1), ("i32", 4), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_conv1d_commit", (48, 1, 1), (256, 1, 1),
           [conv_raw, state_c, lines, nacc4, ("i32", 1), ("i32", 4), ("i32", max_seqs)])
    launch("kda_ops", "kda_state_commit", (32, 1, 1), (256, 1, 1),
           [s_steps, state_c, lines, nacc4, ("i32", 1), ("i32", 4), ("i32", max_seqs)])
    torch.testing.assert_close(out_v4.float(), out_a[15:19].float(), atol=1e-4, rtol=1e-4)
    sc_f = state_c[line_bytes:line_bytes + 2097152].view(torch.float32)
    torch.testing.assert_close(sc_f, sa_f, atol=1e-5, rtol=1e-5)


def test_kda_v2_bit_exact():
    torch.manual_seed(2027)
    max_seqs = 4
    line_bytes = 2170880
    eps = 1e-6

    conv_w = torch.randn(12288, 4, device="cuda", dtype=torch.bfloat16) * 0.25
    A_log = torch.randn(32, device="cuda", dtype=torch.float32) * 0.2
    dt_bias = torch.randn(4096, device="cuda", dtype=torch.float32) * 0.5
    o_norm_w = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    def _rand_kda_state():
        st = torch.empty(max_seqs * line_bytes, device="cuda", dtype=torch.uint8)
        for s in range(max_seqs):
            base = s * line_bytes
            st[base:base + 2097152].view(torch.float32).copy_(
                torch.randn(32 * 128 * 128, device="cuda", dtype=torch.float32) * 0.1
            )
            st[base + 2097152:base + line_bytes].view(torch.bfloat16).copy_(
                torch.randn(3 * 12288, device="cuda", dtype=torch.bfloat16) * 0.4
            )
        return st

    # 1) Prefill v2 (conv1d_prefill_vec + save_hist + recurrent_prefill_qw8_fused) vs baseline + kda_o_norm_bf16
    # Test T=1 (edge), T=2 (edge), T=73 (crosses BT=16 & 64-tok tiles), both reset=True and reset=False!
    lines = torch.zeros(35, max_seqs, device="cuda", dtype=torch.int32)
    for s in range(max_seqs):
        lines[0, s] = s
    for start_pos, T in [(0, 1), (1, 2), (0, 73), (50, 35)]:
        qkvfg = torch.randn(T, 20480, device="cuda", dtype=torch.bfloat16) * 0.4
        b_raw = torch.randn(T, 32, device="cuda", dtype=torch.bfloat16) * 0.6
        positions = torch.arange(start_pos, start_pos + T, device="cuda", dtype=torch.int64)

        state_base = _rand_kda_state()
        state_v2 = state_base.clone()

        qkv_base = torch.empty(T, 12288, device="cuda", dtype=torch.bfloat16)
        o_raw_base = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)
        o_norm_base = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)
        launch("kda_ops", "kda_conv1d_prefill", (48, 1, 1), (256, 1, 1),
               [qkvfg, conv_w, state_base, lines, positions, qkv_base, ("i32", T), ("i32", 0), ("i32", max_seqs)])
        launch("kda_ops", "kda_recurrent_prefill", (32, 16, 1), (128, 1, 1),
               [qkv_base, qkvfg, b_raw, A_log, dt_bias, state_base, lines, positions, o_raw_base,
                ("i32", T), ("i32", 0), ("i32", max_seqs)])
        launch("ops_basic", "kda_o_norm_bf16", (T, 32, 1), (128, 1, 1),
               [o_raw_base, qkvfg, o_norm_w, o_norm_base,
                ("i32", T), ("i32", 32), ("i32", 20480), ("i32", 16384), ("f32", eps)])

        qkv_v2 = torch.empty(T, 12288, device="cuda", dtype=torch.bfloat16)
        o_norm_v2 = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)
        launch("kda_ops", "kda_conv1d_prefill_vec", (12, _cdiv(T, 64), 1), (128, 1, 1),
               [qkvfg, conv_w, state_v2, lines, positions, qkv_v2, ("i32", T), ("i32", 0), ("i32", max_seqs)])
        launch("kda_ops", "kda_conv1d_prefill_save_hist", (12, 1, 1), (128, 1, 1),
               [qkvfg, state_v2, lines, positions, ("i32", T), ("i32", 0), ("i32", max_seqs)])
        launch("kda_ops", "kda_recurrent_prefill_qw8_fused", (32, 1, 1), (512, 1, 1),
               [qkv_v2, qkvfg, b_raw, A_log, dt_bias, o_norm_w, state_v2, lines, positions, o_norm_v2,
                ("i32", T), ("i32", 0), ("i32", max_seqs), ("f32", eps)])

        qkv_diffs = (qkv_base.view(torch.int16) != qkv_v2.view(torch.int16)).sum().item()
        out_diffs = (o_norm_base.view(torch.int16) != o_norm_v2.view(torch.int16)).sum().item()
        st_diffs = (state_base != state_v2).sum().item()
        assert qkv_diffs == 0 and out_diffs == 0 and st_diffs == 0, (
            f"prefill start={start_pos} T={T}: qkv_diffs={qkv_diffs}, out_diffs={out_diffs}, st_diffs={st_diffs}"
        )

    # 2) Decode v2 (kda_decode_fused) vs baseline conv1d_decode + decode_step + o_norm (multi-seq!)
    nseqs = 3
    qkvfg_d = torch.randn(nseqs, 20480, device="cuda", dtype=torch.bfloat16) * 0.4
    b_d = torch.randn(nseqs, 32, device="cuda", dtype=torch.bfloat16) * 0.6
    state_d_base = _rand_kda_state()
    state_d_v2 = state_d_base.clone()

    qkv_db = torch.empty(nseqs, 12288, device="cuda", dtype=torch.bfloat16)
    o_raw_db = torch.empty(nseqs, 4096, device="cuda", dtype=torch.bfloat16)
    o_norm_db = torch.empty(nseqs, 4096, device="cuda", dtype=torch.bfloat16)
    launch("kda_ops", "kda_conv1d_decode", (48, nseqs, 1), (256, 1, 1),
           [qkvfg_d, conv_w, state_d_base, lines, qkv_db, ("i32", nseqs), ("i32", 0), ("i32", max_seqs)])
    launch("kda_ops", "kda_decode_step", (32, nseqs, 1), (128, 1, 1),
           [qkv_db, qkvfg_d, b_d, A_log, dt_bias, state_d_base, lines, o_raw_db,
            ("i32", nseqs), ("i32", 0), ("i32", max_seqs)])
    launch("ops_basic", "kda_o_norm_bf16", (nseqs, 32, 1), (128, 1, 1),
           [o_raw_db, qkvfg_d, o_norm_w, o_norm_db,
            ("i32", nseqs), ("i32", 32), ("i32", 20480), ("i32", 16384), ("f32", eps)])

    o_norm_dv = torch.empty(nseqs, 4096, device="cuda", dtype=torch.bfloat16)
    launch("kda_ops", "kda_decode_fused", (32, nseqs, 1), (256, 1, 1),
           [qkvfg_d, conv_w, b_d, A_log, dt_bias, o_norm_w, state_d_v2, lines, o_norm_dv,
            ("i32", nseqs), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
    assert (o_norm_db.view(torch.int16) != o_norm_dv.view(torch.int16)).sum().item() == 0
    assert (state_d_base != state_d_v2).sum().item() == 0

    # 3) Verify + Commit v2 (kda_verify_fused + kda_conv1d_commit_vec + kda_state_commit_replay)
    # Test both rows=2 (nacc=[1,2,1]) and rows=4 (nacc=[1,2,3,4]) across all 4 sequences!
    for rows, nacc_vals in [(2, [1, 2, 1, 2]), (4, [1, 2, 3, 4])]:
        nseqs_v = len(nacc_vals)
        qkvfg_v = torch.randn(nseqs_v * rows, 20480, device="cuda", dtype=torch.bfloat16) * 0.4
        b_v = torch.randn(nseqs_v * rows, 32, device="cuda", dtype=torch.bfloat16) * 0.6
        nacc = torch.tensor(nacc_vals, device="cuda", dtype=torch.int32)

        # Test layer lk=0 with lines[lk, s] = s (only layer 0 committed via grid z=1 or use 1 layer?
        # Wait: commit kernels launch grid z=35! Map all 35 layers to valid line indices [0..3],
        # and only verify layer 0 -> set lines[:, s] = s and allocate 4 lines, OR test lk=0 with grid z=1!)
        state_vb = _rand_kda_state()
        state_vv = state_vb.clone()
        conv_raw_b = torch.empty(1, max_seqs, rows, 12288, device="cuda", dtype=torch.bfloat16)
        conv_raw_v = torch.empty_like(conv_raw_b)
        s_steps = torch.empty(1, max_seqs, rows - 1, 32, 128, 128, device="cuda", dtype=torch.float32)
        replay = torch.empty(1, max_seqs, rows - 1, 32, 388, device="cuda", dtype=torch.float32)

        qkv_vb = torch.empty(nseqs_v * rows, 12288, device="cuda", dtype=torch.bfloat16)
        o_raw_vb = torch.empty(nseqs_v * rows, 4096, device="cuda", dtype=torch.bfloat16)
        o_norm_vb = torch.empty(nseqs_v * rows, 4096, device="cuda", dtype=torch.bfloat16)
        launch("kda_ops", "kda_conv1d_verify", (48, nseqs_v, 1), (256, 1, 1),
               [qkvfg_v, conv_w, state_vb, lines, qkv_vb, conv_raw_b,
                ("i32", nseqs_v), ("i32", rows), ("i32", 0), ("i32", max_seqs)])
        launch("kda_ops", "kda_verify_step", (32, nseqs_v, 1), (128, 1, 1),
               [qkv_vb, qkvfg_v, b_v, A_log, dt_bias, state_vb, lines, s_steps, o_raw_vb,
                ("i32", nseqs_v), ("i32", rows), ("i32", 0), ("i32", max_seqs)])
        launch("ops_basic", "kda_o_norm_bf16", (nseqs_v * rows, 32, 1), (128, 1, 1),
               [o_raw_vb, qkvfg_v, o_norm_w, o_norm_vb,
                ("i32", nseqs_v * rows), ("i32", 32), ("i32", 20480), ("i32", 16384), ("f32", eps)])
        launch("kda_ops", "kda_conv1d_commit", (48, nseqs_v, 1), (256, 1, 1),
               [conv_raw_b, state_vb, lines, nacc, ("i32", nseqs_v), ("i32", rows), ("i32", max_seqs)])
        launch("kda_ops", "kda_state_commit", (32, nseqs_v, 1), (256, 1, 1),
               [s_steps, state_vb, lines, nacc, ("i32", nseqs_v), ("i32", rows), ("i32", max_seqs)])

        o_norm_vv = torch.empty(nseqs_v * rows, 4096, device="cuda", dtype=torch.bfloat16)
        launch("kda_ops", "kda_verify_fused", (32, nseqs_v, 1), (256, 1, 1),
               [qkvfg_v, conv_w, b_v, A_log, dt_bias, o_norm_w, state_vv, lines, conv_raw_v, replay, o_norm_vv,
                ("i32", nseqs_v), ("i32", rows), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
        launch("kda_ops", "kda_conv1d_commit_vec", (12, nseqs_v, 1), (128, 1, 1),
               [conv_raw_v, state_vv, lines, nacc, ("i32", nseqs_v), ("i32", rows), ("i32", max_seqs)])
        launch("kda_ops", "kda_state_commit_replay", (32, nseqs_v, 1), (256, 1, 1),
               [replay, state_vv, lines, nacc, ("i32", nseqs_v), ("i32", rows), ("i32", max_seqs)])

        out_diffs = (o_norm_vb.view(torch.int16) != o_norm_vv.view(torch.int16)).sum().item()
        st_diffs = (state_vb != state_vv).sum().item()
        assert out_diffs == 0 and st_diffs == 0, f"verify rows={rows}: out_diffs={out_diffs}, st_diffs={st_diffs}"


# ============================================================================
# 4. mla_ops.cu: Interleaved RoPE + FP8 Paged KV + Absorbed Prefill/Split-KV + V-up Gate
# ============================================================================

def _ref_mla(q_proj, kv_a, kv_norm_w, kv_b_w, g_raw, positions):
    """Pure FP32 unabsorbed BailingMoeV3MultiLatentAttention reference."""
    T = q_proj.shape[0]
    H, d_nope, d_rope, d_v, lat = 32, 128, 64, 128, 512
    q = q_proj.float().view(T, H, 192)
    q_nope, q_rope = q[..., :d_nope], q[..., d_nope:]
    c_raw, k_rope = kv_a.float()[..., :lat], kv_a.float()[..., lat:]
    c_kv = c_raw * torch.rsqrt(c_raw.pow(2).mean(-1, keepdim=True) + 1e-6) * kv_norm_w.float()

    # Expand k_nope & v via kv_b_w [32, 256, 512]
    wb = kv_b_w.float().view(H, 256, lat)
    w_uk = wb[:, :d_nope, :]  # [H, 128, 512]
    w_uv = wb[:, d_nope:, :]  # [H, 128, 512]
    k_nope = torch.einsum("tl,hdl->thd", c_kv, w_uk)
    v = torch.einsum("tl,hdl->thd", c_kv, w_uv)

    # Interleaved RoPE (modeling_bailing_moe_v3.py lines 568-576)
    freqs = 1.0 / (6000000.0 ** (torch.arange(0, d_rope, 2, device=q.device, dtype=torch.float64) / d_rope))
    angles = positions.double()[:, None] * freqs[None, :]
    cos = torch.cos(angles).float()
    sin = torch.sin(angles).float()

    def rope_interleave(x):
        even = x[..., 0::2]
        odd = x[..., 1::2]
        c = cos[:, None, :] if x.ndim == 3 else cos
        s = sin[:, None, :] if x.ndim == 3 else sin
        return torch.cat([even * c - odd * s, odd * c + even * s], dim=-1)

    qr = rope_interleave(q_rope)
    kr = rope_interleave(k_rope)[:, None, :].expand(T, H, d_rope)
    Q = torch.cat([q_nope, qr], dim=-1).transpose(0, 1)  # [H, T, 192]
    K = torch.cat([k_nope, kr], dim=-1).transpose(0, 1)  # [H, T, 192]
    V = v.transpose(0, 1)                                # [H, T, 128]

    scores = torch.matmul(Q, K.transpose(-1, -2)) * (192.0 ** -0.5)
    mask = torch.triu(torch.full((T, T), float("-inf"), device=q.device), diagonal=1)
    probs = torch.softmax(scores + mask[None, :, :], dim=-1)
    out = torch.matmul(probs, V).transpose(0, 1)  # [T, H, 128]
    gate = torch.sigmoid(g_raw.float())[:, :, None]
    return (out * gate).to(torch.bfloat16)


def test_mla_prefill_and_split_decode():
    torch.manual_seed(77)
    T = 37  # non-multiple of page size 16!
    mla_idx = 3
    max_blocks = 8
    kv_cache = torch.zeros(16 * 16 * 5376, device="cuda", dtype=torch.uint8)
    # Non-trivial page table permutation!
    pages = [5, 2, 9]
    block_table = torch.zeros(1, max_blocks, device="cuda", dtype=torch.int32)
    for i, p in enumerate(pages):
        block_table[0, i] = p
    positions = torch.arange(T, device="cuda", dtype=torch.int64)
    slots = torch.tensor([pages[i // 16] * 16 + (i % 16) for i in range(T)], device="cuda", dtype=torch.int64)

    q_proj = torch.randn(T, 32 * 192, device="cuda", dtype=torch.bfloat16) * 0.5
    kv_a = torch.randn(T, 576, device="cuda", dtype=torch.bfloat16) * 0.5
    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    kv_b_w = torch.randn(32 * 256, 512, device="cuda", dtype=torch.bfloat16) * 0.08
    g_raw = torch.randn(T, 32, device="cuda", dtype=torch.bfloat16)

    ref = _ref_mla(q_proj, kv_a, kv_norm_w, kv_b_w, g_raw, positions)

    # Write FP8 paged KV cache
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8", (T, 1, 1), (256, 1, 1),
           [kv_a, kv_norm_w, positions, slots, kv_cache, ("i32", T), ("i32", mla_idx), ("f32", 1e-6)])
    # Q absorb + Q RoPE
    q_abs = torch.empty(T, 32, 576, device="cuda", dtype=torch.bfloat16)
    launch("mla_ops", "mla_q_absorb_bf16", (32, 16, _cdiv(T, 8)), (256, 1, 1),
           [q_proj, kv_b_w, q_abs, ("i32", T)])
    launch("mla_ops", "mla_q_rope_bf16", (T, 32, 1), (32, 1, 1),
           [q_proj, positions, q_abs, ("i32", T)])

    # Prefill attention
    o_lat = torch.empty(T, 32, 512, device="cuda", dtype=torch.bfloat16)
    launch("mla_ops", "mla_attn_fp8_prefill", (T, 2, 1), (256, 1, 1),
           [q_abs, kv_cache, block_table, positions, o_lat, ("i32", T), ("i32", mla_idx), ("i32", max_blocks)])
    out_pre = torch.empty(T, 32, 128, device="cuda", dtype=torch.bfloat16)
    launch("mla_ops", "mla_v_up_gate_bf16", (32, 16, _cdiv(T, 8)), (256, 1, 1),
           [o_lat, kv_b_w, g_raw, out_pre, ("i32", T)])

    cos = F.cosine_similarity(out_pre.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.998, f"MLA FP8 prefill vs FP32 unabsorbed ref cosine too low: {cos}"

    # Split-KV verify (last 2 rows: rows_per_seq=2, num_splits=8) must match prefill rows [T-2, T-1] almost identically!
    num_splits = 8
    po = torch.empty(2, 32, num_splits, 512, device="cuda", dtype=torch.float32)
    pm = torch.empty(2, 32, num_splits, device="cuda", dtype=torch.float32)
    pl = torch.empty(2, 32, num_splits, device="cuda", dtype=torch.float32)
    o_lat_sp = torch.empty(2, 32, 512, device="cuda", dtype=torch.bfloat16)
    launch("mla_ops", "mla_attn_fp8_split", (2, 2, num_splits), (256, 1, 1),
           [q_abs[T - 2:].contiguous(), kv_cache, block_table, positions[T - 2:].contiguous(),
            po, pm, pl, ("i32", 1), ("i32", 2), ("i32", mla_idx), ("i32", max_blocks), ("i32", num_splits)])
    launch("mla_ops", "mla_attn_fp8_reduce", (2, 32, 1), (256, 1, 1),
           [po, pm, pl, o_lat_sp, ("i32", 2), ("i32", num_splits)])
    torch.testing.assert_close(o_lat_sp.float(), o_lat[T - 2:].float(), atol=5e-3, rtol=5e-3)


def test_mla_v2_bit_exact():
    torch.manual_seed(2026)
    mla_idx = 2
    max_blocks = 32
    max_pages = 64
    kv_cache = torch.zeros(max_pages * 16 * 5376, device="cuda", dtype=torch.uint8)
    # Fill 4 sequences of various lengths crossing page=16 and split boundaries (e.g. 125..147)
    seq_lens = [131, 129, 146, 37]
    num_seqs = len(seq_lens)
    block_table = torch.zeros(num_seqs, max_blocks, device="cuda", dtype=torch.int32)
    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    next_page = 0
    for s, sl in enumerate(seq_lens):
        npages = _cdiv(sl, 16)
        # Non-contiguous reversed page assignment to stress page table indexing
        pages = [max_pages - 1 - (next_page + i) for i in range(npages)]
        next_page += npages
        for i, p in enumerate(pages):
            block_table[s, i] = p
        kv_a = torch.randn(sl, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        slots = torch.tensor([pages[i // 16] * 16 + (i % 16) for i in range(sl)], device="cuda", dtype=torch.int64)
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8", (sl, 1, 1), (256, 1, 1),
               [kv_a, kv_norm_w, pos, slots, kv_cache, ("i32", sl), ("i32", mla_idx), ("f32", 1e-6)])

    # 1) mla_attn_fp8_prefill_v2 vs baseline mla_attn_fp8_prefill (full & chunked non-zero start pos)
    for start_pos, T in [(0, 131), (97, 34), (0, 1)]:
        q_abs = torch.randn(T, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.3
        positions = torch.arange(start_pos, start_pos + T, device="cuda", dtype=torch.int64)
        o_base = torch.empty(T, 32, 512, device="cuda", dtype=torch.bfloat16)
        o_v2 = torch.empty(T, 32, 512, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_prefill", (T, 2, 1), (256, 1, 1),
               [q_abs, kv_cache, block_table[:1].contiguous(), positions, o_base,
                ("i32", T), ("i32", mla_idx), ("i32", max_blocks)])
        launch("mla_ops", "mla_attn_fp8_prefill_v2", (T, 1, 1), (256, 1, 1),
               [q_abs, kv_cache, block_table[:1].contiguous(), positions, o_v2,
                ("i32", T), ("i32", mla_idx), ("i32", max_blocks)], smem=73728)
        diffs = (o_base.view(torch.uint16) != o_v2.view(torch.uint16)).sum().item()
        assert diffs == 0, f"mla_attn_fp8_prefill_v2 bit_diffs={diffs} at start={start_pos}, T={T}"

    # 2) All 6 mla_attn_fp8_split_v2_* variants + mla_attn_fp8_reduce_pdl vs baseline
    split_cases = [
        ("mla_attn_fp8_split_v2_r1_h8",  1, 1, 8,  128, 16),
        ("mla_attn_fp8_split_v2_r1_h16", 2, 1, 16, 256, 16),
        ("mla_attn_fp8_split_v2_r1_h32", 4, 1, 32, 512, 16),
        ("mla_attn_fp8_split_v2_r2_h8",  1, 2, 8,  256, 16),
        ("mla_attn_fp8_split_v2_r2_h16", 4, 2, 16, 512, 16),
        ("mla_attn_fp8_split_v2_r4_h8",  4, 4, 8,  512, 8),
    ]
    for entry, nseqs, rps, h_tile, blk, num_splits in split_cases:
        total_rows = nseqs * rps
        q_abs = torch.randn(total_rows, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.3
        # Stress split boundaries across pages/splits (e.g. rows spanning 125..130, 142..145)
        pos_list = []
        for s in range(nseqs):
            base_p = seq_lens[s] - rps
            for r in range(rps):
                pos_list.append(base_p + r)
        positions = torch.tensor(pos_list, device="cuda", dtype=torch.int64)
        bt = block_table[:nseqs].contiguous()

        po_b = torch.full((total_rows, 32, num_splits, 512), -7.0, device="cuda", dtype=torch.float32)
        pm_b = torch.full((total_rows, 32, num_splits), -7.0, device="cuda", dtype=torch.float32)
        pl_b = torch.full((total_rows, 32, num_splits), -7.0, device="cuda", dtype=torch.float32)
        po_v = torch.full_like(po_b, -9.0)
        pm_v = torch.full_like(pm_b, -9.0)
        pl_v = torch.full_like(pl_b, -9.0)

        launch("mla_ops", "mla_attn_fp8_split", (total_rows, 2, num_splits), (256, 1, 1),
               [q_abs, kv_cache, bt, positions, po_b, pm_b, pl_b,
                ("i32", nseqs), ("i32", rps), ("i32", mla_idx), ("i32", max_blocks), ("i32", num_splits)])
        launch("mla_ops", entry, (32 // h_tile, nseqs, num_splits), (blk, 1, 1),
               [q_abs, kv_cache, bt, positions, po_v, pm_v, pl_v,
                ("i32", nseqs), ("i32", rps), ("i32", mla_idx), ("i32", max_blocks), ("i32", num_splits)])

        # Check pm, pl, and active-split po bit-exactness, then reduce bit-exactness
        pm_diffs = (pm_b.view(torch.int32) != pm_v.view(torch.int32)).sum().item()
        pl_diffs = (pl_b.view(torch.int32) != pl_v.view(torch.int32)).sum().item()
        assert pm_diffs == 0 and pl_diffs == 0, f"{entry}: pm_diffs={pm_diffs}, pl_diffs={pl_diffs}"
        active = pl_b > 0.0
        po_diffs = (po_b.view(torch.int32)[active] != po_v.view(torch.int32)[active]).sum().item()
        assert po_diffs == 0, f"{entry}: active po_diffs={po_diffs}"

        o_b = torch.empty(total_rows, 32, 512, device="cuda", dtype=torch.bfloat16)
        o_v = torch.empty(total_rows, 32, 512, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_reduce", (total_rows, 32, 1), (256, 1, 1),
               [po_b, pm_b, pl_b, o_b, ("i32", total_rows), ("i32", num_splits)])
        launch("mla_ops", "mla_attn_fp8_reduce_pdl", (total_rows, 32, 1), (256, 1, 1),
               [po_v, pm_v, pl_v, o_v, ("i32", total_rows), ("i32", num_splits)])
        red_diffs = (o_b.view(torch.int16) != o_v.view(torch.int16)).sum().item()
        assert red_diffs == 0, f"{entry}+reduce_pdl: bit_diffs={red_diffs}"


def test_mla_v3_bit_exact():
    torch.manual_seed(2030)
    mla_idx = 5
    max_blocks = 40
    max_pages = 128
    kv_cache = torch.zeros(max_pages * 16 * 5376, device="cuda", dtype=torch.uint8)
    # Mix long multi-page sequences (>16 pages so every split executes fast_page + prefetch) and short edge cases
    seq_lens = [529, 257, 146, 37]
    num_seqs = len(seq_lens)
    block_table = torch.zeros(num_seqs, max_blocks, device="cuda", dtype=torch.int32)
    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    next_page = 0
    for s, sl in enumerate(seq_lens):
        npages = _cdiv(sl, 16)
        pages = [max_pages - 1 - (next_page + i) for i in range(npages)]
        next_page += npages
        for i, p in enumerate(pages):
            block_table[s, i] = p
        kv_a = torch.randn(sl, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        pos = torch.arange(sl, device="cuda", dtype=torch.int64)
        slots = torch.tensor([pages[i // 16] * 16 + (i % 16) for i in range(sl)], device="cuda", dtype=torch.int64)
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8", (sl, 1, 1), (256, 1, 1),
               [kv_a, kv_norm_w, pos, slots, kv_cache, ("i32", sl), ("i32", mla_idx), ("f32", 1e-6)])

    # 1) mla_attn_fp8_prefill_v3 vs baseline mla_attn_fp8_prefill
    for start_pos, T in [(0, 1), (0, 16), (0, 17), (97, 34), (0, 273), (256, 273)]:
        q_abs = torch.randn(T, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.3
        positions = torch.arange(start_pos, start_pos + T, device="cuda", dtype=torch.int64)
        o_base = torch.empty(T, 32, 512, device="cuda", dtype=torch.bfloat16)
        o_v3 = torch.empty(T, 32, 512, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_prefill", (T, 2, 1), (256, 1, 1),
               [q_abs, kv_cache, block_table[:1].contiguous(), positions, o_base,
                ("i32", T), ("i32", mla_idx), ("i32", max_blocks)])
        launch("mla_ops", "mla_attn_fp8_prefill_v3", (T, 1, 1), (256, 1, 1),
               [q_abs, kv_cache, block_table[:1].contiguous(), positions, o_v3,
                ("i32", T), ("i32", mla_idx), ("i32", max_blocks)], smem=73728)
        diffs = (o_base.view(torch.uint16) != o_v3.view(torch.uint16)).sum().item()
        assert diffs == 0, f"mla_attn_fp8_prefill_v3 bit_diffs={diffs} at start={start_pos}, T={T}"

        # Phase 2 Tensor Core prefill attention (FP32 accum + BF16 TC MMA)
        o_tc = torch.full_like(o_base, float("nan"))
        launch("mla_ops", "mla_attn_fp8_prefill_tc", (T, 1, 1), (128, 1, 1),
               [q_abs, kv_cache, block_table[:1].contiguous(), positions, o_tc,
                ("i32", T), ("i32", mla_idx), ("i32", max_blocks)], smem=47232)
        assert torch.isnan(o_tc).sum().item() == 0, f"mla_attn_fp8_prefill_tc NaN at start={start_pos}, T={T}"
        cos_tc = F.cosine_similarity(o_tc.float().flatten(), o_base.float().flatten(), dim=0).item()
        max_abs_tc = (o_tc.float() - o_base.float()).abs().max().item()
        assert cos_tc > 0.9999 and max_abs_tc < 0.05, (
            f"mla_attn_fp8_prefill_tc mismatch at start={start_pos}, T={T}: cos={cos_tc}, max_abs={max_abs_tc}"
        )

    # 2) All 3 mla_attn_fp8_split_v3_* variants + mla_attn_fp8_reduce_pdl vs baseline
    split_cases = [
        ("mla_attn_fp8_split_v3_r1_h32", 2, 1, 32, 16),
        ("mla_attn_fp8_split_v3_r1_h32", 4, 1, 32, 4),
        ("mla_attn_fp8_split_v3_r2_h16", 1, 2, 16, 16),
        ("mla_attn_fp8_split_v3_r2_h16", 4, 2, 16, 4),
        ("mla_attn_fp8_split_v3_r4_h8",  1, 4, 8,  16),
        ("mla_attn_fp8_split_v3_r4_h8",  4, 4, 8,  8),
    ]
    for entry, nseqs, rps, h_tile, num_splits in split_cases:
        total_rows = nseqs * rps
        q_abs = torch.randn(total_rows, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.3
        pos_list = []
        for s in range(nseqs):
            base_p = seq_lens[s] - rps
            for r in range(rps):
                pos_list.append(base_p + r)
        positions = torch.tensor(pos_list, device="cuda", dtype=torch.int64)
        bt = block_table[:nseqs].contiguous()

        po_b = torch.full((total_rows, 32, num_splits, 512), -7.0, device="cuda", dtype=torch.float32)
        pm_b = torch.full((total_rows, 32, num_splits), -7.0, device="cuda", dtype=torch.float32)
        pl_b = torch.full((total_rows, 32, num_splits), -7.0, device="cuda", dtype=torch.float32)
        po_v = torch.full_like(po_b, -9.0)
        pm_v = torch.full_like(pm_b, -9.0)
        pl_v = torch.full_like(pl_b, -9.0)

        launch("mla_ops", "mla_attn_fp8_split", (total_rows, 2, num_splits), (256, 1, 1),
               [q_abs, kv_cache, bt, positions, po_b, pm_b, pl_b,
                ("i32", nseqs), ("i32", rps), ("i32", mla_idx), ("i32", max_blocks), ("i32", num_splits)])
        launch("mla_ops", entry, (32 // h_tile, nseqs, num_splits), (256, 1, 1),
               [q_abs, kv_cache, bt, positions, po_v, pm_v, pl_v,
                ("i32", nseqs), ("i32", rps), ("i32", mla_idx), ("i32", max_blocks), ("i32", num_splits)],
               smem=73760)

        pm_diffs = (pm_b.view(torch.int32) != pm_v.view(torch.int32)).sum().item()
        pl_diffs = (pl_b.view(torch.int32) != pl_v.view(torch.int32)).sum().item()
        assert pm_diffs == 0 and pl_diffs == 0, f"{entry}: pm_diffs={pm_diffs}, pl_diffs={pl_diffs}"
        active = pl_b > 0.0
        po_diffs = (po_b.view(torch.int32)[active] != po_v.view(torch.int32)[active]).sum().item()
        assert po_diffs == 0, f"{entry}: active po_diffs={po_diffs}"

        o_b = torch.empty(total_rows, 32, 512, device="cuda", dtype=torch.bfloat16)
        o_v = torch.empty(total_rows, 32, 512, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_reduce", (total_rows, 32, 1), (256, 1, 1),
               [po_b, pm_b, pl_b, o_b, ("i32", total_rows), ("i32", num_splits)])
        launch("mla_ops", "mla_attn_fp8_reduce_pdl", (total_rows, 32, 1), (256, 1, 1),
               [po_v, pm_v, pl_v, o_v, ("i32", total_rows), ("i32", num_splits)])
        red_diffs = (o_b.view(torch.int16) != o_v.view(torch.int16)).sum().item()
        assert red_diffs == 0, f"{entry}+reduce_pdl: bit_diffs={red_diffs}"


def test_ops_basic_v2_bit_exact():
    torch.manual_seed(2028)
    H = 2560
    eps = 1e-6
    for rows in (1, 2, 4, 17, 65):
        x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.7
        d = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        w2 = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

        # rms_norm_bf16_v2
        yb = torch.empty_like(x)
        yv = torch.empty_like(x)
        launch("ops_basic", "rms_norm_bf16", (rows, 1, 1), (256, 1, 1), [x, w, yb, ("i32", rows), ("i32", H), ("f32", eps)])
        launch("ops_basic", "rms_norm_bf16_v2", (rows, 1, 1), (256, 1, 1), [x, w, yv, ("i32", rows), ("i32", H), ("f32", eps)])
        assert (yb.view(torch.int16) != yv.view(torch.int16)).sum().item() == 0, f"rms_norm_v2 rows={rows}"

        # add_rms_norm_bf16_v2
        rb, rv = x.clone(), x.clone()
        nb, nv = torch.empty_like(x), torch.empty_like(x)
        launch("ops_basic", "add_rms_norm_bf16", (rows, 1, 1), (256, 1, 1), [rb, d, w, nb, ("i32", rows), ("i32", H), ("f32", eps)])
        launch("ops_basic", "add_rms_norm_bf16_v2", (rows, 1, 1), (256, 1, 1), [rv, d, w, nv, ("i32", rows), ("i32", H), ("f32", eps)])
        assert (rb.view(torch.int16) != rv.view(torch.int16)).sum().item() == 0, f"add_rms_norm_v2 res rows={rows}"
        assert (nb.view(torch.int16) != nv.view(torch.int16)).sum().item() == 0, f"add_rms_norm_v2 norm rows={rows}"

        # eh_cat_norm_bf16_v2
        eb = torch.empty(rows, 2 * H, device="cuda", dtype=torch.bfloat16)
        ev = torch.empty_like(eb)
        launch("ops_basic", "eh_cat_norm_bf16", (rows, 2, 1), (256, 1, 1), [x, d, w, w2, eb, ("i32", rows), ("i32", H), ("f32", eps)])
        launch("ops_basic", "eh_cat_norm_bf16_v2", (rows, 2, 1), (256, 1, 1), [x, d, w, w2, ev, ("i32", rows), ("i32", H), ("f32", eps)])
        assert (eb.view(torch.int16) != ev.view(torch.int16)).sum().item() == 0, f"eh_cat_norm_v2 rows={rows}"

        # add_bf16_v2
        ab, av = x.clone(), x.clone()
        launch("ops_basic", "add_bf16", (_cdiv(rows * H, 256), 1, 1), (256, 1, 1), [ab, d, ("i32", rows), ("i32", H)])
        launch("ops_basic", "add_bf16_v2", (_cdiv((rows * H) // 8, 256), 1, 1), (256, 1, 1), [av, d, ("i32", rows), ("i32", H)])
        assert (ab.view(torch.int16) != av.view(torch.int16)).sum().item() == 0, f"add_bf16_v2 rows={rows}"

        # copy_last_row_bf16_v2
        lb = torch.empty(1, H, device="cuda", dtype=torch.bfloat16)
        lv = torch.empty_like(lb)
        launch("ops_basic", "copy_last_row_bf16", (1, 1, 1), (256, 1, 1), [x, lb, ("i32", rows), ("i32", H)])
        launch("ops_basic", "copy_last_row_bf16_v2", (1, 1, 1), (256, 1, 1), [x, lv, ("i32", rows), ("i32", H)])
        assert (lb.view(torch.int16) != lv.view(torch.int16)).sum().item() == 0, f"copy_last_row_v2 rows={rows}"

        # silu_mul_bf16_v2 (shared 768 clamped + dense 6144 unclamped)
        for inter, lim in ((768, 4.0), (6144, 0.0)):
            gu = torch.randn(rows, 2 * inter, device="cuda", dtype=torch.bfloat16) * 2.0
            sb = torch.empty(rows, inter, device="cuda", dtype=torch.bfloat16)
            sv = torch.empty_like(sb)
            launch("ops_basic", "silu_mul_bf16", (rows, _cdiv(inter, 256), 1), (256, 1, 1), [gu, sb, ("i32", rows), ("i32", inter), ("f32", lim)])
            launch("ops_basic", "silu_mul_bf16_v2", (rows, _cdiv(inter // 8, 128), 1), (128, 1, 1), [gu, sv, ("i32", rows), ("i32", inter), ("f32", lim)])
            assert (sb.view(torch.int16) != sv.view(torch.int16)).sum().item() == 0, f"silu_mul_v2 rows={rows} inter={inter}"


def test_mla_proj_v2_bit_exact():
    torch.manual_seed(2029)
    kv_b_w = torch.randn(32 * 256, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    # Stress all small branches (1, 2, 3, 4, 7, 13, 16) + tiled/prefill branches (17, 32, 73)
    for rows in (1, 2, 3, 4, 7, 13, 16, 17, 32, 73):
        q_proj = torch.randn(rows, 32 * 192, device="cuda", dtype=torch.bfloat16) * 0.4
        o_lat = torch.randn(rows, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.4
        g_raw = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16) * 0.8
        kv_a = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16) * 0.5
        positions = torch.randint(0, 12000, (rows,), device="cuda", dtype=torch.int64)
        slots = torch.arange(rows, device="cuda", dtype=torch.int64)
        if rows >= 4:
            slots[rows - 1] = -1  # test negative slot guard

        # 1) mla_kv_norm_rope_cache_fp8_v2
        kv_b = torch.zeros(16 * 16 * 5376, device="cuda", dtype=torch.uint8)
        kv_v = torch.zeros_like(kv_b)
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8", (rows, 1, 1), (256, 1, 1),
               [kv_a, kv_norm_w, positions, slots, kv_b, ("i32", rows), ("i32", 3), ("f32", 1e-6)])
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (rows, 1, 1), (256, 1, 1),
               [kv_a, kv_norm_w, positions, slots, kv_v, ("i32", rows), ("i32", 3), ("f32", 1e-6)])
        assert (kv_b != kv_v).sum().item() == 0, f"mla_kv_cache_v2 rows={rows}"

        # 2) mla_q_absorb (small vs tiled) + mla_q_rope_bf16_v2
        qa_b = torch.empty(rows, 32, 576, device="cuda", dtype=torch.bfloat16)
        qa_v = torch.empty_like(qa_b)
        launch("mla_ops", "mla_q_absorb_bf16", (32, 16, _cdiv(rows, 8)), (256, 1, 1), [q_proj, kv_b_w, qa_b, ("i32", rows)])
        launch("mla_ops", "mla_q_rope_bf16", (rows, 32, 1), (32, 1, 1), [q_proj, positions, qa_b, ("i32", rows)])
        if rows <= 16:
            launch("mla_ops", "mla_q_absorb_small_v2", (32, 4, 1), (64, 1, 1), [q_proj, kv_b_w, qa_v, ("i32", rows)])
        else:
            launch("mla_ops", "mla_q_absorb_tiled_v2", (32, 8, _cdiv(rows, 64)), (128, 1, 1), [q_proj, kv_b_w, qa_v, ("i32", rows)])
        launch("mla_ops", "mla_q_rope_bf16_v2", (rows, 1, 1), (256, 1, 1), [q_proj, positions, qa_v, ("i32", rows)])
        assert (qa_b.view(torch.int16) != qa_v.view(torch.int16)).sum().item() == 0, f"mla_q_absorb+rope_v2 rows={rows}"

        # 3) mla_v_up_gate (small vs prefill)
        vb = torch.empty(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        vv = torch.empty_like(vb)
        launch("mla_ops", "mla_v_up_gate_bf16", (32, 16, _cdiv(rows, 8)), (256, 1, 1), [o_lat, kv_b_w, g_raw, vb, ("i32", rows)])
        if rows <= 16:
            launch("mla_ops", "mla_v_up_gate_small_v2", (32, 16, 1), (256, 1, 1), [o_lat, kv_b_w, g_raw, vv, ("i32", rows)])
        else:
            launch("mla_ops", "mla_v_up_gate_prefill_v2", (32, 2, _cdiv(rows, 32)), (256, 1, 1), [o_lat, kv_b_w, g_raw, vv, ("i32", rows)])
        assert (vb.view(torch.int16) != vv.view(torch.int16)).sum().item() == 0, f"mla_v_up_gate_v2 rows={rows}"


def _dequant_mla_paged_kv_f32(kv_cache: torch.Tensor, block_table_1d: torch.Tensor, mla_idx: int, ctx: int):
    """Exact FP32 dequantization of paged FP8 MLA KV cache for seq 0, tokens [0..ctx)."""
    raw = kv_cache.view(-1, 8, 16, 672)
    pages = block_table_1d[: _cdiv(ctx, 16)].long()
    # [npages, 16, 672] -> [ctx, 672]
    slots = raw[pages, mla_idx, :, :].reshape(-1, 672)[:ctx].contiguous()
    c_fp8 = slots[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(ctx, 4, 128)
    scales = slots[:, 640:656].contiguous().view(torch.float32).view(ctx, 4, 1)
    c_kv_f32 = (c_fp8 * scales).reshape(ctx, 512)
    k_rope_bf16 = slots[:, 512:640].contiguous().view(torch.bfloat16).view(ctx, 64)
    return c_kv_f32, k_rope_bf16


def _ref_mla_absorbed_from_kv_f32(
    q_proj: torch.Tensor,
    c_kv_f32: torch.Tensor,
    k_rope_f32: torch.Tensor,
    kv_b_w: torch.Tensor,
    g_raw: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 absorbed MLA reference from dequantized FP8 KV cache."""
    T = q_proj.shape[0]
    ctx = c_kv_f32.shape[0]
    H, d_nope, d_rope, d_v, lat = 32, 128, 64, 128, 512
    q = q_proj.float().view(T, H, 192)
    q_nope, q_rope = q[..., :d_nope], q[..., d_nope:]

    freqs = 1.0 / (6000000.0 ** (torch.arange(0, d_rope, 2, device=q.device, dtype=torch.float64) / d_rope))
    angles = positions.double()[:, None] * freqs[None, :]
    cos = torch.cos(angles).float()[:, None, :]
    sin = torch.sin(angles).float()[:, None, :]
    qr = torch.cat(
        [q_rope[..., 0::2] * cos - q_rope[..., 1::2] * sin,
         q_rope[..., 1::2] * cos + q_rope[..., 0::2] * sin],
        dim=-1,
    )  # [T, H, 64]

    wb = kv_b_w.float().view(H, 256, lat)
    w_uk = wb[:, :d_nope, :]  # [H, 128, 512]
    w_uv = wb[:, d_nope:, :]  # [H, 128, 512]
    # Absorbed query: q_abs_nope [H, T, 512] = q_nope @ w_uk
    q_abs_nope = torch.einsum("thd,hdl->htl", q_nope, w_uk)
    qr_h = qr.transpose(0, 1).contiguous()  # [H, T, 64]

    j_idx = torch.arange(ctx, device=q.device, dtype=torch.int64)[None, :]  # [1, ctx]
    causal_invalid = j_idx > positions[:, None]  # [T, ctx]
    scale = 192.0 ** -0.5

    out_h = torch.empty(H, T, d_v, device=q.device, dtype=torch.float32)
    for h0 in range(0, H, 8):
        h1 = h0 + 8
        scores = (
            torch.matmul(q_abs_nope[h0:h1], c_kv_f32.T) +
            torch.matmul(qr_h[h0:h1], k_rope_f32.T)
        ) * scale
        scores = scores.masked_fill(causal_invalid[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_lat = torch.matmul(probs, c_kv_f32)  # [8, T, 512]
        out_h[h0:h1] = torch.einsum("htl,hdl->htd", o_lat, w_uv[h0:h1])

    out = out_h.transpose(0, 1) * torch.sigmoid(g_raw.float())[:, :, None]
    return out


def test_mla_unabs_rope_and_gather_bit_exact():
    torch.manual_seed(2031)
    # 1) mla_q_rope_unabs_bf16 bit-exact with mla_q_rope_bf16_v2 and preserves q_nope
    for rows in (1, 17, 256, 300):
        q_orig = torch.randn(rows, 32, 192, device="cuda", dtype=torch.bfloat16) * 0.5
        q_mut = q_orig.clone()
        positions = torch.randint(0, 120000, (rows,), device="cuda", dtype=torch.int64)
        q_abs = torch.zeros(rows, 32, 576, device="cuda", dtype=torch.bfloat16)

        launch("mla_ops", "mla_q_rope_bf16_v2", (rows, 1, 1), (256, 1, 1),
               [q_orig, positions, q_abs, ("i32", rows)])
        launch("mla_ops", "mla_q_rope_unabs_bf16", (rows, 1, 1), (256, 1, 1),
               [q_mut, positions, ("i32", rows)])

        assert (q_mut[:, :, :128].view(torch.int16) != q_orig[:, :, :128].view(torch.int16)).sum().item() == 0
        assert (q_mut[:, :, 128:].view(torch.int16) != q_abs[:, :, 512:].view(torch.int16)).sum().item() == 0

    # 2) mla_kv_gather_dequant across non-contiguous pages and non-multiple-of-4/16 slices
    mla_idx = 4
    ctx = 600
    max_pages = 64
    max_blocks = 64
    kv_cache = torch.zeros(max_pages * 16 * 5376, device="cuda", dtype=torch.uint8)
    npages = _cdiv(ctx, 16)
    perm = torch.randperm(max_pages, dtype=torch.int32)[:npages]
    block_table = torch.zeros(1, max_blocks, device="cuda", dtype=torch.int32)
    block_table[0, :npages] = perm.cuda()
    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    kv_a_in = torch.randn(ctx, 576, device="cuda", dtype=torch.bfloat16) * 0.6
    pos_all = torch.arange(ctx, device="cuda", dtype=torch.int64)
    pages_list = perm.tolist()
    slots = torch.tensor([pages_list[i // 16] * 16 + (i % 16) for i in range(ctx)], device="cuda", dtype=torch.int64)
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (ctx, 1, 1), (256, 1, 1),
           [kv_a_in, kv_norm_w, pos_all, slots, kv_cache, ("i32", ctx), ("i32", mla_idx), ("f32", 1e-6)])

    ref_c_f32, ref_kr_bf16 = _dequant_mla_paged_kv_f32(kv_cache, block_table[0], mla_idx, ctx)
    ref_c_bf16 = ref_c_f32.to(torch.bfloat16)
    for kv_start, kv_len in [(0, 37), (19, 131), (256, 300), (512, 88)]:
        out_c = torch.full((kv_len, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
        out_kr = torch.full((kv_len, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_kv_gather_dequant", (_cdiv(kv_len, 4), 1, 1), (128, 1, 1),
               [kv_cache, block_table, out_c, out_kr,
                ("i32", kv_start), ("i32", kv_len), ("i32", mla_idx), ("i32", max_blocks)])
        assert (out_kr.view(torch.int16) != ref_kr_bf16[kv_start:kv_start + kv_len].view(torch.int16)).sum().item() == 0
        assert (out_c.view(torch.int16) != ref_c_bf16[kv_start:kv_start + kv_len].view(torch.int16)).sum().item() == 0


@pytest.mark.parametrize(
    "tokens,kv_prefix,kv_chunk",
    [
        (300, 0, 8192),       # single chunk, kv_prefix=0, non-multiple of 128 & 64
        (300, 0, 128),        # multi-chunk (3 chunks: 128, 128, 44) straddling with kv_prefix=0
        (300, 8500, 8192),    # non-multiple-of-64/16 prefix straddling 8K chunk (8192 + 608)
        (300, 16384, 8192),   # large prefix, 3 chunks (8192 + 8192 + 300)
        (300, 16384, 24576),  # large prefix, 1 chunk at production KV_CHUNK=24576
        (300, 24500, 24576),  # query window straddles production 24K boundary (rows <24576 finalize early!)
    ],
)
def test_mla_unabs_chunked_prefill_exact(tokens: int, kv_prefix: int, kv_chunk: int):
    torch.manual_seed(2040 + tokens + kv_prefix + kv_chunk)
    ctx = kv_prefix + tokens
    mla_idx = 2
    npages = _cdiv(ctx, 16)
    max_pages = npages + 16
    max_blocks = max(npages, 16)

    # Populate paged FP8 KV cache with shuffled non-contiguous pages
    kv_cache = torch.zeros(max_pages * 16 * 5376, device="cuda", dtype=torch.uint8)
    perm = torch.randperm(max_pages, dtype=torch.int32)[:npages]
    block_table = torch.zeros(1, max_blocks, device="cuda", dtype=torch.int32)
    block_table[0, :npages] = perm.cuda()
    pages_list = perm.tolist()

    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    kv_b_w = torch.randn(32 * 256, 512, device="cuda", dtype=torch.bfloat16) * (512.0 ** -0.5)
    kv_a_all = torch.randn(ctx, 576, device="cuda", dtype=torch.bfloat16) * 0.5
    pos_all = torch.arange(ctx, device="cuda", dtype=torch.int64)
    slots_all = torch.tensor([pages_list[i // 16] * 16 + (i % 16) for i in range(ctx)], device="cuda", dtype=torch.int64)

    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (ctx, 1, 1), (256, 1, 1),
           [kv_a_all, kv_norm_w, pos_all, slots_all, kv_cache, ("i32", ctx), ("i32", mla_idx), ("f32", 1e-6)])

    q_proj = torch.randn(tokens, 32 * 192, device="cuda", dtype=torch.bfloat16) * 0.4
    g_raw = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16) * 0.8
    positions = torch.arange(kv_prefix, ctx, device="cuda", dtype=torch.int64)

    # Exact FP32 absorbed reference from dequantized paged FP8 KV cache
    c_kv_f32, k_rope_bf16 = _dequant_mla_paged_kv_f32(kv_cache, block_table[0], mla_idx, ctx)
    ref_f32 = _ref_mla_absorbed_from_kv_f32(q_proj, c_kv_f32, k_rope_bf16.float(), kv_b_w, g_raw, positions)

    # Run full unabsorbed chunked-KV pipeline (with NaN-filled scratch/output to catch uninit accesses)
    q_rot = q_proj.clone()
    launch("mla_ops", "mla_q_rope_unabs_bf16", (tokens, 1, 1), (256, 1, 1),
           [q_rot, positions, ("i32", tokens)])

    kv_a_buf = torch.full((kv_chunk, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
    k_rope_buf = torch.full((kv_chunk, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
    o_acc = torch.full((32, tokens, 128), float("nan"), device="cuda", dtype=torch.float32)
    ml_acc = torch.full((32, tokens, 2), float("nan"), device="cuda", dtype=torch.float32)
    out = torch.full((tokens, 32, 128), float("nan"), device="cuda", dtype=torch.bfloat16)

    num_chunks = _cdiv(ctx, kv_chunk)
    for c in range(num_chunks):
        kv_start = c * kv_chunk
        kv_len_c = min(kv_chunk, ctx - kv_start)
        launch("mla_ops", "mla_kv_gather_dequant", (_cdiv(kv_len_c, 4), 1, 1), (128, 1, 1),
               [kv_cache, block_table, kv_a_buf, k_rope_buf,
                ("i32", kv_start), ("i32", kv_len_c), ("i32", mla_idx), ("i32", max_blocks)])
        # BF16 kv_b_proj decompression matching extern:cublaslt_bf16_tn
        kv_decomp = torch.matmul(kv_a_buf[:kv_len_c], kv_b_w.T).contiguous()
        launch("mla_ops", "mla_mha_prefill_bf16_chunk", (_cdiv(tokens, 64), 1, 32), (128, 1, 1),
               [q_rot, kv_decomp, k_rope_buf, positions, g_raw, o_acc, ml_acc, out,
                ("i32", tokens), ("i32", kv_start), ("i32", kv_len_c), ("i32", ctx)],
               smem=40960)

    assert torch.isnan(out).sum().item() == 0, f"NaN in output for tokens={tokens}, kv_prefix={kv_prefix}, chunk={kv_chunk}"
    out_f32 = out.float()
    diff = (out_f32 - ref_f32).abs()
    max_abs = diff.max().item()
    rel_l2 = (diff.pow(2).sum().sqrt() / ref_f32.pow(2).sum().sqrt().clamp_min(1e-12)).item()
    cos = F.cosine_similarity(out_f32.flatten(), ref_f32.flatten(), dim=0).item()
    # Pure BF16 quantization of (c_kv -> kv_decomp -> P -> out) has an irreducible
    # rel_l2 floor of ~0.0030 at kv_prefix=0 (single-token causal rows don't average out V
    # rounding) and ~0.0017-0.0022 at long prefixes (vs ref_f32.to(bf16) floor ~0.0017).
    rel_lim = 3.5e-3 if kv_prefix == 0 else 2.5e-3
    assert max_abs < 2e-2 and rel_l2 < rel_lim and cos > 0.99999, (
        f"unabs mismatch (T={tokens}, kv_prefix={kv_prefix}, chunk={kv_chunk}): "
        f"max_abs={max_abs:.5f}, rel_l2={rel_l2:.6f}, cos={cos:.6f}"
    )

    if kv_prefix == 0 and kv_chunk == 8192:
        # Also verify against pure unquantized FP32 _ref_mla
        ref_unquant = _ref_mla(q_proj, kv_a_all, kv_norm_w, kv_b_w, g_raw, positions)
        cos_uq = F.cosine_similarity(out_f32.flatten(), ref_unquant.float().flatten(), dim=0).item()
        assert cos_uq > 0.998, f"unabs vs pure FP32 _ref_mla cosine too low: {cos_uq}"


@pytest.mark.parametrize(
    "tokens,kv_prefix,kv_chunk",
    [
        (300, 0, 8192),       # single chunk, odd kv_tiles=5, partial Q tile
        (300, 8500, 8192),    # 2 chunks (8192 + 608), o_acc/ml_acc save & reload
        (1024, 16384, 24576), # production c1024-kv16384 single-chunk shape
        (1025, 50, 24576),    # irregular tokens & odd kv_tiles=17
        (1025, 24500, 24576), # irregular tokens straddling production 24K chunk boundary
    ],
)
def test_mla_unabs_int8_chunked_prefill(tokens: int, kv_prefix: int, kv_chunk: int):
    torch.manual_seed(3040 + tokens + kv_prefix + kv_chunk)
    ctx = kv_prefix + tokens
    mla_idx = 2
    npages = _cdiv(ctx, 16)
    max_pages = npages + 16
    max_blocks = max(npages, 16)

    kv_cache = torch.zeros(max_pages * 16 * 5376, device="cuda", dtype=torch.uint8)
    perm = torch.randperm(max_pages, dtype=torch.int32)[:npages]
    block_table = torch.zeros(1, max_blocks, device="cuda", dtype=torch.int32)
    block_table[0, :npages] = perm.cuda()
    pages_list = perm.tolist()

    kv_norm_w = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    kv_b_w = torch.randn(32 * 256, 512, device="cuda", dtype=torch.bfloat16) * (512.0 ** -0.5)
    kv_a_all = torch.randn(ctx, 576, device="cuda", dtype=torch.bfloat16) * 0.5
    pos_all = torch.arange(ctx, device="cuda", dtype=torch.int64)
    slots_all = torch.tensor([pages_list[i // 16] * 16 + (i % 16) for i in range(ctx)], device="cuda", dtype=torch.int64)

    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (ctx, 1, 1), (256, 1, 1),
           [kv_a_all, kv_norm_w, pos_all, slots_all, kv_cache, ("i32", ctx), ("i32", mla_idx), ("f32", 1e-6)])

    q_proj = torch.randn(tokens, 32 * 192, device="cuda", dtype=torch.bfloat16) * 0.4
    g_raw = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16) * 0.8
    positions = torch.arange(kv_prefix, ctx, device="cuda", dtype=torch.int64)

    c_kv_f32, k_rope_bf16 = _dequant_mla_paged_kv_f32(kv_cache, block_table[0], mla_idx, ctx)
    ref_f32 = _ref_mla_absorbed_from_kv_f32(q_proj, c_kv_f32, k_rope_bf16.float(), kv_b_w, g_raw, positions)

    q_rot = q_proj.clone()
    launch("mla_ops", "mla_q_rope_unabs_bf16", (tokens, 1, 1), (256, 1, 1),
           [q_rot, positions, ("i32", tokens)])

    kv_a_buf = torch.full((kv_chunk, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
    k_rope_buf = torch.full((kv_chunk, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
    kv_packed = torch.empty(32, kv_chunk // 64, 17408, device="cuda", dtype=torch.uint8)
    kr_packed = torch.empty(kv_chunk // 64, 4352, device="cuda", dtype=torch.uint8)
    o_acc = torch.full((32, tokens, 128), float("nan"), device="cuda", dtype=torch.float32)
    ml_acc = torch.full((32, tokens, 2), float("nan"), device="cuda", dtype=torch.float32)
    out = torch.full((tokens, 32, 128), float("nan"), device="cuda", dtype=torch.bfloat16)

    for c in range(_cdiv(ctx, kv_chunk)):
        kv_start = c * kv_chunk
        kv_len_c = min(kv_chunk, ctx - kv_start)
        launch("mla_ops", "mla_kv_gather_dequant", (_cdiv(kv_len_c, 4), 1, 1), (128, 1, 1),
               [kv_cache, block_table, kv_a_buf, k_rope_buf,
                ("i32", kv_start), ("i32", kv_len_c), ("i32", mla_idx), ("i32", max_blocks)])
        launch("mla_ops", "mla_kv_b_quant_int8", (64, _cdiv(kv_len_c, 128), 1), (256, 1, 1),
               [kv_a_buf, kv_b_w, k_rope_buf, kv_packed, kr_packed, ("i32", kv_len_c)],
               smem=49152)
        launch("mla_ops", "mla_mha_prefill_int8_chunk", (_cdiv(tokens, 64), 1, 32), (128, 1, 1),
               [q_rot, kv_packed, kr_packed, positions, g_raw, o_acc, ml_acc, out,
                ("i32", tokens), ("i32", kv_start), ("i32", kv_len_c), ("i32", ctx)],
               smem=43520)

    assert torch.isnan(out).sum().item() == 0, f"NaN in INT8 output for T={tokens}, kv_prefix={kv_prefix}"
    out_f32 = out.float()
    diff = (out_f32 - ref_f32).abs()
    max_abs = diff.max().item()
    rel_l2 = (diff.pow(2).sum().sqrt() / ref_f32.pow(2).sum().sqrt().clamp_min(1e-12)).item()
    cos = F.cosine_similarity(out_f32.flatten(), ref_f32.flatten(), dim=0).item()
    assert rel_l2 < 1.0e-2 and cos > 0.99995, (
        f"unabs int8 mismatch (T={tokens}, kv_prefix={kv_prefix}, chunk={kv_chunk}): "
        f"max_abs={max_abs:.5f}, rel_l2={rel_l2:.6f}, cos={cos:.6f}"
    )


# ============================================================================
# 5. moe_mxfp4.cu: Route + Bucket + MXFP4 Gate/Up Clamped SwiGLU + Down + Combine
# ============================================================================

def _dequant_mxfp4_ref(w_i8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    u8 = w_i8.view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=w_i8.device)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*w_i8.shape[:-1], w_i8.shape[-1] * 2)
    scales = (2.0 ** (s_u8.float() - 127.0)).repeat_interleave(32, dim=-1)
    return vals * scales


@pytest.mark.parametrize("T,limit", [(1, 0.0), (5, 4.0), (16, 4.0)])
def test_moe_mxfp4_full(T: int, limit: float):
    torch.manual_seed(99 + T)
    E, H, I, K_top = 512, 2560, 768, 8

    # Router test
    logits = torch.randn(T, E, device="cuda", dtype=torch.float32)
    bias = torch.randn(E, device="cuda", dtype=torch.float32) * 0.1
    topk_ids = torch.empty(T, K_top, device="cuda", dtype=torch.int32)
    topk_wts = torch.empty(T, K_top, device="cuda", dtype=torch.float32)
    launch("moe_mxfp4", "moe_route_noaux_tc", (T, 1, 1), (256, 1, 1),
           [logits, bias, topk_ids, topk_wts, ("i32", T)])

    # Reference noaux_tc
    scores = torch.sigmoid(logits)
    biased = scores + bias[None, :]
    g_scores = biased.view(T, 8, 64).topk(2, dim=-1)[0].sum(-1)
    g_idx = g_scores.topk(4, dim=-1)[1]
    g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_idx, True)
    masked = biased.masked_fill(~g_mask.unsqueeze(-1).expand(T, 8, 64).reshape(T, E), float("-inf"))
    ref_ids = masked.topk(K_top, dim=-1)[1].to(torch.int32)
    ref_s = scores.gather(1, ref_ids.long())
    ref_w = ref_s / (ref_s.sum(-1, keepdim=True) + 1e-20) * 2.5
    assert torch.equal(topk_ids, ref_ids)
    torch.testing.assert_close(topk_wts, ref_w, atol=1e-5, rtol=1e-5)

    # Bucket scan & scatter
    offsets = torch.empty(E + 1, device="cuda", dtype=torch.int32)
    write_pos = torch.empty(E, device="cuda", dtype=torch.int32)
    active_exp = torch.empty(E, device="cuda", dtype=torch.int32)
    sorted_tok = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    sorted_orig = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    launch("moe_mxfp4", "moe_bucket_scan", (1, 1, 1), (512, 1, 1),
           [topk_ids, offsets, write_pos, active_exp, ("i32", T)])
    launch("moe_mxfp4", "moe_bucket_scatter", (_cdiv(T * K_top, 256), 1, 1), (256, 1, 1),
           [topk_ids, write_pos, sorted_tok, sorted_orig, ("i32", T)])
    assert offsets[-1].item() == T * K_top

    # Only populate weights for active experts (fast test allocation: use full E=512 random u8/i8 ~1.6GB)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w13 = torch.randint(-128, 128, (E, 2 * I, H // 2), device="cuda", dtype=torch.int8)
    s13 = torch.randint(119, 124, (E, 2 * I, H // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(-128, 128, (E, H, I // 2), device="cuda", dtype=torch.int8)
    s2 = torch.randint(119, 124, (E, H, I // 32), device="cuda", dtype=torch.uint8)
    inter = torch.empty(T * K_top, I, device="cuda", dtype=torch.bfloat16)
    expert_out = torch.empty(T * K_top, H, device="cuda", dtype=torch.bfloat16)
    shared_out = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.2
    residual = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.2
    res_orig = residual.clone()

    grid_y = min(E, T * K_top)
    launch("moe_mxfp4", "moe_mxfp4_gate_up_swiglu", (I // 8, grid_y, 1), (256, 1, 1),
           [x, w13, s13, active_exp, offsets, sorted_tok, inter, ("f32", limit)])
    launch("moe_mxfp4", "moe_mxfp4_down", (H // 8, grid_y, 1), (256, 1, 1),
           [inter, w2, s2, active_exp, offsets, sorted_orig, expert_out])
    launch("moe_mxfp4", "moe_combine_add_residual", (T, H // 256, 1), (256, 1, 1),
           [residual, expert_out, topk_wts, shared_out, ("i32", T)])

    # Reference over active (t, k) pairs
    ref_out = res_orig.float() + shared_out.float()
    for t in range(T):
        for k in range(K_top):
            e = topk_ids[t, k].item()
            w13_f = _dequant_mxfp4_ref(w13[e], s13[e])
            w2_f = _dequant_mxfp4_ref(w2[e], s2[e])
            gu = x[t].float() @ w13_f.T
            g = F.silu(gu[:I])
            u = gu[I:]
            if limit > 0:
                g = g.clamp(max=limit)
                u = u.clamp(min=-limit, max=limit)
            h_mid = (g * u).to(torch.bfloat16).float()
            eo = (h_mid @ w2_f.T).to(torch.bfloat16).float()
            ref_out[t] += topk_wts[t, k].item() * eo
    cos = F.cosine_similarity(residual.float().flatten(), ref_out.flatten(), dim=0).item()
    assert cos > 0.9999, f"MXFP4 MoE cosine too low: {cos}"
    torch.testing.assert_close(residual.float(), ref_out, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("T,limit", [(17, 0.0), (65, 4.0)])
def test_moe_mxfp4_tc_kernels(T: int, limit: float):
    torch.manual_seed(142 + T)
    E, H, I, K_top = 512, 2560, 768, 8

    # Skewed routing so experts span cnt=1, partial tiles, and multi-tile (>64)
    logits = torch.randn(T, E, device="cuda", dtype=torch.float32) * 0.7
    ranks = torch.arange(E, device="cuda", dtype=torch.float32)
    bias = 1.6 * torch.exp(-ranks / 30.0) - 0.3
    topk_ids = torch.empty(T, K_top, device="cuda", dtype=torch.int32)
    topk_wts = torch.empty(T, K_top, device="cuda", dtype=torch.float32)
    offsets = torch.empty(E + 1, device="cuda", dtype=torch.int32)
    write_pos = torch.empty(E, device="cuda", dtype=torch.int32)
    active_exp = torch.empty(E, device="cuda", dtype=torch.int32)
    sorted_tok = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    sorted_orig = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    launch("moe_mxfp4", "moe_route_noaux_tc_v2", (T, 1, 1), (256, 1, 1),
           [logits, bias, topk_ids, topk_wts, ("i32", T)])
    launch("moe_mxfp4", "moe_bucket_scan_v2", (1, 1, 1), (512, 1, 1),
           [topk_ids, offsets, write_pos, active_exp, ("i32", T)])
    launch("moe_mxfp4", "moe_bucket_scatter_v2", (_cdiv(T * K_top, 256), 1, 1), (256, 1, 1),
           [topk_ids, write_pos, sorted_tok, sorted_orig, ("i32", T)])

    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w13 = torch.randint(-128, 128, (E, 2 * I, H // 2), device="cuda", dtype=torch.int8)
    s13 = torch.randint(119, 124, (E, 2 * I, H // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(-128, 128, (E, H, I // 2), device="cuda", dtype=torch.int8)
    s2 = torch.randint(119, 124, (E, H, I // 32), device="cuda", dtype=torch.uint8)

    inter_ref = torch.empty(T * K_top, I, device="cuda", dtype=torch.bfloat16)
    eo_ref = torch.empty(T * K_top, H, device="cuda", dtype=torch.bfloat16)
    grid_y = min(E, T * K_top)
    launch("moe_mxfp4", "moe_mxfp4_gate_up_swiglu", (I // 8, grid_y, 1), (256, 1, 1),
           [x, w13, s13, active_exp, offsets, sorted_tok, inter_ref, ("f32", limit)])
    launch("moe_mxfp4", "moe_mxfp4_down", (H // 8, grid_y, 1), (256, 1, 1),
           [inter_ref, w2, s2, active_exp, offsets, sorted_orig, eo_ref])

    for entry, grid_x in (("moe_tc_gu_bn64_bm32", 192), ("moe_tc_gu_bn64_bm64", 384)):
        inter_tc = torch.full_like(inter_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, (grid_x, 1, 1), (256, 1, 1),
               [x, w13, s13, active_exp, offsets, sorted_tok, inter_tc, ("f32", limit)])
        assert torch.isnan(inter_tc).sum().item() == 0, f"{entry}: NaNs found"
        cos = F.cosine_similarity(inter_tc.float().flatten(), inter_ref.float().flatten(), dim=0).item()
        assert cos > 0.99995, f"{entry} cosine too low: {cos}"
        torch.testing.assert_close(inter_tc.float(), inter_ref.float(), atol=1.5e-1, rtol=2e-2)

    for entry, grid_x in (("moe_tc_dn_bn128_bm32", 192), ("moe_tc_dn_bn128_bm64", 384)):
        eo_tc = torch.full_like(eo_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, (grid_x, 1, 1), (256, 1, 1),
               [inter_ref, w2, s2, active_exp, offsets, sorted_orig, eo_tc])
        assert torch.isnan(eo_tc).sum().item() == 0, f"{entry}: NaNs found"
        cos = F.cosine_similarity(eo_tc.float().flatten(), eo_ref.float().flatten(), dim=0).item()
        assert cos > 0.99995, f"{entry} cosine too low: {cos}"
        torch.testing.assert_close(eo_tc.float(), eo_ref.float(), atol=1.5e-1, rtol=2e-2)


@pytest.mark.parametrize(
    "T,limit",
    [
        (1, 0.0),
        (2, 4.0),
        (4, 0.0),
        (8, 4.0),
        (16, 0.0),
        (32, 4.0),
        (64, 0.0),
        (300, 4.0),
        (1024, 4.0),
    ],
)
def test_moe_mxfp4_repacked_all(T: int, limit: float):
    torch.manual_seed(307 + T)
    E, H, I, K_top = 512, 2560, 768, 8

    # Skewed routing so experts span cnt=1, partial tiles, and multi-tile (>64)
    logits = torch.randn(T, E, device="cuda", dtype=torch.float32) * 0.7
    ranks = torch.arange(E, device="cuda", dtype=torch.float32)
    bias = 1.6 * torch.exp(-ranks / 30.0) - 0.3
    topk_ids = torch.empty(T, K_top, device="cuda", dtype=torch.int32)
    topk_wts = torch.empty(T, K_top, device="cuda", dtype=torch.float32)
    offsets = torch.empty(E + 1, device="cuda", dtype=torch.int32)
    write_pos = torch.empty(E, device="cuda", dtype=torch.int32)
    active_exp = torch.empty(E, device="cuda", dtype=torch.int32)
    sorted_tok = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    sorted_orig = torch.empty(T * K_top, device="cuda", dtype=torch.int32)
    moe_meta = torch.full((4,), -1, device="cuda", dtype=torch.int32)

    if T == 1:
        launch("moe_mxfp4", "moe_route_bucket_m1_meta", (1, 1, 1), (256, 1, 1),
               [logits, bias, topk_ids, topk_wts, offsets, active_exp, sorted_tok, sorted_orig, moe_meta, ("i32", T)])
    elif T == 2:
        launch("moe_mxfp4", "moe_route_bucket_fused_w8_meta", (1, 1, 1), (512, 1, 1),
               [logits, bias, topk_ids, topk_wts, offsets, active_exp, sorted_tok, sorted_orig, moe_meta, ("i32", T)])
    elif T <= 64:
        launch("moe_mxfp4", "moe_route_noaux_tc_v2", (T, 1, 1), (256, 1, 1),
               [logits, bias, topk_ids, topk_wts, ("i32", T)])
        launch("moe_mxfp4", "moe_bucket_scan_scatter_fused_meta", (1, 1, 1), (512, 1, 1),
               [topk_ids, offsets, active_exp, sorted_tok, sorted_orig, moe_meta, ("i32", T)])
    else:
        launch("moe_mxfp4", "moe_route_noaux_tc_v2", (T, 1, 1), (256, 1, 1),
               [logits, bias, topk_ids, topk_wts, ("i32", T)])
        launch("moe_mxfp4", "moe_bucket_scan_v2_meta", (1, 1, 1), (512, 1, 1),
               [topk_ids, offsets, write_pos, active_exp, moe_meta, ("i32", T)])
        launch("moe_mxfp4", "moe_bucket_scatter_v2", (_cdiv(T * K_top, 256), 1, 1), (256, 1, 1),
               [topk_ids, write_pos, sorted_tok, sorted_orig, ("i32", T)])

    expected_act = int((active_exp >= 0).sum().item())
    assert moe_meta[0].item() == expected_act
    assert moe_meta[1].item() == 0 and moe_meta[2].item() == 0

    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w13 = torch.randint(-128, 128, (E, 2 * I, H // 2), device="cuda", dtype=torch.int8)
    s13 = torch.randint(119, 124, (E, 2 * I, H // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(-128, 128, (E, H, I // 2), device="cuda", dtype=torch.int8)
    s2 = torch.randint(119, 124, (E, H, I // 32), device="cuda", dtype=torch.uint8)

    # Derive repack kernels (slab-contiguous [E, N/256, K/16, 8, 64] u32 & [E, N/256, K/32, 256] u8)
    w13_rep = torch.empty(E, (2 * I) // 256, H // 16, 8, 64, device="cuda", dtype=torch.int32)
    s13_rep = torch.empty(E, (2 * I) // 256, H // 32, 256, device="cuda", dtype=torch.uint8)
    w2_rep = torch.empty(E, H // 256, I // 16, 8, 64, device="cuda", dtype=torch.int32)
    s2_rep = torch.empty(E, H // 256, I // 32, 256, device="cuda", dtype=torch.uint8)
    launch("moe_mxfp4_tc", "moe_repack_w13_mxfp4", (48, E, 1), (256, 1, 1), [w13, w13_rep])
    launch("moe_mxfp4_tc", "moe_repack_s13_mxfp4", (48, E, 1), (256, 1, 1), [s13, s13_rep])
    launch("moe_mxfp4_tc", "moe_repack_w2_mxfp4", (80, E, 1), (256, 1, 1), [w2, w2_rep])
    launch("moe_mxfp4_tc", "moe_repack_s2_mxfp4", (80, E, 1), (256, 1, 1), [s2, s2_rep])

    # Reference outputs (legacy CUDA kernel, plus exact FP32 math on T <= 16)
    inter_ref = torch.empty(T * K_top, I, device="cuda", dtype=torch.bfloat16)
    eo_ref = torch.empty(T * K_top, H, device="cuda", dtype=torch.bfloat16)
    grid_y = min(E, T * K_top)
    launch("moe_mxfp4", "moe_mxfp4_gate_up_swiglu", (I // 8, grid_y, 1), (256, 1, 1),
           [x, w13, s13, active_exp, offsets, sorted_tok, inter_ref, ("f32", limit)])
    launch("moe_mxfp4", "moe_mxfp4_down", (H // 8, grid_y, 1), (256, 1, 1),
           [inter_ref, w2, s2, active_exp, offsets, sorted_orig, eo_ref])

    if T <= 16:
        inter_fp32 = torch.empty(T * K_top, I, device="cuda", dtype=torch.float32)
        eo_fp32 = torch.empty(T * K_top, H, device="cuda", dtype=torch.float32)
        off_cpu = offsets.cpu().tolist()
        st_cpu = sorted_tok.cpu().tolist()
        so_cpu = sorted_orig.cpu().tolist()
        for e in range(E):
            s0, s1 = off_cpu[e], off_cpu[e + 1]
            if s0 == s1:
                continue
            w13_f = _dequant_mxfp4_ref(w13[e], s13[e])
            w2_f = _dequant_mxfp4_ref(w2[e], s2[e])
            toks = st_cpu[s0:s1]
            gu = x[toks].float() @ w13_f.T
            g = F.silu(gu[:, :I])
            u = gu[:, I:]
            if limit > 0:
                g = g.clamp(max=limit)
                u = u.clamp(min=-limit, max=limit)
            h_mid = g * u
            inter_fp32[s0:s1] = h_mid
            eo_e = inter_ref[s0:s1].float() @ w2_f.T
            for idx_r, orig in enumerate(so_cpu[s0:s1]):
                eo_fp32[orig] = eo_e[idx_r]
        ref_inter_cmp = inter_fp32
        ref_eo_cmp = eo_fp32
    else:
        ref_inter_cmp = inter_ref.float()
        ref_eo_cmp = eo_ref.float()

    def _check(name: str, got: torch.Tensor, ref: torch.Tensor):
        assert torch.isnan(got).sum().item() == 0, f"{name} T={T}: NaNs found"
        g_f = got.float()
        rel_l2 = (g_f - ref).norm().item() / (ref.norm().item() + 1e-12)
        assert rel_l2 < 2e-3, f"{name} T={T} limit={limit}: rel_l2={rel_l2:.6e} >= 2e-3"

    def _reset_meta():
        moe_meta[1] = 0
        moe_meta[2] = 0

    # Test all shipped small/mid-M repacked kernels
    gu_non_tma = [
        ("moe_rep_gu_k4_m2", (48, grid_y, 1), (128, 1, 1)),
        ("moe_rep_gu_sm_bm8_bn128", (192, 1, 1), (128, 1, 1)),
        ("moe_rep_gu_sm_bm16_bn128", (144, 1, 1), (128, 1, 1)),
        ("moe_rep_gu_sm_bm32_bn128", (144, 1, 1), (128, 1, 1)),
    ]
    dn_non_tma = [
        ("moe_rep_dn_k8_allreg_direct", (80, grid_y, 1), (256, 1, 1)),
        ("moe_rep_dn_k8_allreg_persist", (192, 1, 1), (256, 1, 1)),
        ("moe_rep_dn_sm_bm16_bn128", (144, 1, 1), (128, 1, 1)),
        ("moe_rep_dn_sm_bm32_bn128", (144, 1, 1), (128, 1, 1)),
    ]
    if T == 1:
        gu_non_tma.insert(0, ("moe_rep_gu_k5_m1", (48, grid_y, 1), (160, 1, 1)))
        dn_non_tma.insert(0, ("moe_rep_dn_k8_m1", (80, grid_y, 1), (256, 1, 1)))
    if T > 64:
        gu_non_tma = [k for k in gu_non_tma if "_m2" not in k[0]]
        dn_non_tma = [k for k in dn_non_tma if "direct" not in k[0]]
    if T == 1024:
        gu_non_tma = []
        dn_non_tma = []

    for entry, grid, blk in gu_non_tma:
        _reset_meta()
        out = torch.full_like(inter_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, grid, blk,
               [x, w13_rep, s13_rep, active_exp, offsets, sorted_tok, out, ("f32", limit), moe_meta])
        _check(entry, out, ref_inter_cmp)

    for entry, grid, blk in dn_non_tma:
        _reset_meta()
        out = torch.full_like(eo_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, grid, blk,
               [inter_ref, w2_rep, s2_rep, active_exp, offsets, sorted_orig, out, moe_meta])
        _check(entry, out, ref_eo_cmp)

    # Test TMA prefill kernels (slab-contiguous 3D TMA: ONE 8 KB contiguous burst per BK=64!)
    desc_w13 = _encode_tma_tiled(
        w13_rep, "u64",
        dims=[256, H // 16, E * ((2 * I) // 256)],
        strides=[2048, (H // 16) * 2048],
        box=[256, 4, 1],
        swizzle=0, l2_promotion=256,
    )
    desc_s13 = _encode_tma_tiled(
        s13_rep, "u8",
        dims=[256, H // 32, E * ((2 * I) // 256)],
        strides=[256, (H // 32) * 256],
        box=[256, 2, 1],
        swizzle=0, l2_promotion=128,
    )
    desc_w2 = _encode_tma_tiled(
        w2_rep, "u64",
        dims=[256, I // 16, E * (H // 256)],
        strides=[2048, (I // 16) * 2048],
        box=[256, 4, 1],
        swizzle=0, l2_promotion=256,
    )
    desc_s2 = _encode_tma_tiled(
        s2_rep, "u8",
        dims=[256, I // 32, E * (H // 256)],
        strides=[256, (I // 32) * 256],
        box=[256, 2, 1],
        swizzle=0, l2_promotion=128,
    )
    desc_a32 = _encode_tma_tiled(
        inter_ref, "bf16",
        dims=[I, T * K_top],
        strides=[I * 2],
        box=[64, 32],
        swizzle=128, l2_promotion=128,
    )

    for entry, grid_x, smem in (
        ("moe_rep_gu_tma_bm32_bn256_s4", 96, 48640),
        ("moe_rep_gu_tma_bm32_bn256_s4_ev", 96, 48640),
    ):
        _reset_meta()
        out = torch.full_like(inter_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, (grid_x, 1, 1), (256, 1, 1),
               [x, ("bytes", desc_w13), ("bytes", desc_s13), offsets, sorted_tok, out, ("f32", limit), moe_meta],
               smem=smem)
        _check(entry, out, ref_inter_cmp)

    for entry, desc_a, grid_x, smem in (
        ("moe_rep_dn_tma_bm32_bn256_ev", desc_a32, 96, 43008),
    ):
        _reset_meta()
        out = torch.full_like(eo_ref, float("nan"))
        launch("moe_mxfp4_tc", entry, (grid_x, 1, 1), (256, 1, 1),
               [("bytes", desc_a), ("bytes", desc_w2), ("bytes", desc_s2), offsets, sorted_orig, out, moe_meta],
               smem=smem)
        _check(entry, out, ref_eo_cmp)


@pytest.mark.parametrize("T", [1, 4, 32, 512, 1024])
def test_moe_combine_rms_norm_bitexact(T: int):
    torch.manual_seed(503 + T)
    H, K_top = 2560, 8
    eps = 1e-6
    res_init = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.5
    expert_out = torch.randn(T, K_top, H, device="cuda", dtype=torch.bfloat16) * 0.3
    topk_w = torch.softmax(torch.randn(T, K_top, device="cuda", dtype=torch.float32), dim=-1) * 2.5
    shared_out = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.3
    norm_w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    # Reference: separate moe_combine_add_residual_v2 -> rms_norm_bf16_v2 / rms_norm_bf16_fp8_v2
    res_ref = res_init.clone()
    launch("moe_mxfp4", "moe_combine_add_residual_v2", (T, 1, 1), (320, 1, 1),
           [res_ref, expert_out, topk_w, shared_out, ("i32", T)])
    norm_ref = torch.empty(T, H, device="cuda", dtype=torch.bfloat16)
    aq_ref = torch.empty(T, H, device="cuda", dtype=torch.uint8)
    sa_ref = torch.empty(H // 128, T, device="cuda", dtype=torch.float32)
    launch("ops_basic", "rms_norm_bf16_v2", (T, 1, 1), (256, 1, 1),
           [res_ref, norm_w, norm_ref, ("i32", T), ("i32", H), ("f32", eps)])
    norm_ref_fp8 = torch.empty(T, H, device="cuda", dtype=torch.bfloat16)
    launch("ops_basic", "rms_norm_bf16_fp8_v2", (T, 1, 1), (256, 1, 1),
           [res_ref, norm_w, norm_ref_fp8, aq_ref, sa_ref, ("i32", T), ("i32", H), ("f32", eps)])

    # Fused BF16-only (320 threads = 10 warps = 20 half-warps, single-pass parallel!)
    res_bf16 = res_init.clone()
    norm_bf16 = torch.empty_like(norm_ref)
    launch("moe_mxfp4", "moe_combine_rms_norm_bf16", (T, 1, 1), (320, 1, 1),
           [res_bf16, expert_out, topk_w, shared_out, norm_w, norm_bf16, ("i32", T), ("f32", eps)])
    assert torch.equal(res_bf16, res_ref), f"bf16 residual not bit-exact at T={T}"
    assert torch.equal(norm_bf16, norm_ref), f"bf16 norm_out not bit-exact at T={T}"

    # Fused dual BF16 + SM120 FP8
    res_fp8 = res_init.clone()
    norm_fp8 = torch.empty_like(norm_ref_fp8)
    aq_got = torch.empty_like(aq_ref)
    sa_got = torch.empty_like(sa_ref)
    launch("moe_mxfp4", "moe_combine_rms_norm_bf16_fp8", (T, 1, 1), (320, 1, 1),
           [res_fp8, expert_out, topk_w, shared_out, norm_w, norm_fp8, aq_got, sa_got, ("i32", T), ("f32", eps)])
    assert torch.equal(res_fp8, res_ref), f"fp8 residual not bit-exact at T={T}"
    assert torch.equal(norm_fp8, norm_ref_fp8), f"fp8 norm_out not bit-exact at T={T}"
    assert torch.equal(aq_got, aq_ref), f"fp8 aq not bit-exact at T={T}"
    assert torch.equal(sa_got, sa_ref), f"fp8 sa not bit-exact at T={T}"


# ============================================================================
# 6. sampling.cu: Greedy + top_k=20 + top_p=0.95 + general top_p + min_p
# ============================================================================

def test_sampling_exact():
    torch.manual_seed(7)
    V = 157184
    rows = 4
    logits = torch.randn(rows, V, device="cuda", dtype=torch.float32)
    # Plant clear top peaks
    logits[0, 12345] = 25.0
    logits[1, 54321] = 20.0
    logits[1, 54322] = 19.5
    logits[2, 100] = 30.0  # dominant peak -> top_p=0.95 should always pick 100
    logits[3, 777] = 15.0
    logits[3, 778] = 14.9

    # Greedy argmax_f32
    out_ag = torch.empty(rows, device="cuda", dtype=torch.int64)
    launch("sampling", "argmax_f32", (rows, 1, 1), (512, 1, 1),
           [logits, out_ag, ("i32", rows), ("i32", V)])
    assert torch.equal(out_ag, logits.argmax(dim=-1))

    # sample_f32: row 0 greedy (temp=0), row 1 top_k=20/top_p=0.95/temp=0.6, row 2 top_p=0.95 (no top_k), row 3 min_p=0.5/temp=0.6
    temp = torch.tensor([0.0, 0.6, 0.6, 0.6], device="cuda", dtype=torch.float32)
    top_k = torch.tensor([0, 20, 0, 0], device="cuda", dtype=torch.int32)
    top_p = torch.tensor([1.0, 0.95, 0.95, 1.0], device="cuda", dtype=torch.float32)
    min_p = torch.tensor([0.0, 0.0, 0.0, 0.5], device="cuda", dtype=torch.float32)
    seed = torch.tensor([42, 42, 42, 42], device="cuda", dtype=torch.int64)
    seq_lens = torch.tensor([10, 10, 10, 10], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, device="cuda", dtype=torch.int64)
    out2 = torch.empty(rows, device="cuda", dtype=torch.int64)

    launch("sampling", "sample_f32", (rows, 1, 1), (512, 1, 1),
           [logits, temp, top_k, top_p, min_p, seed, seq_lens, out, ("i32", rows), ("i32", V)])
    launch("sampling", "sample_f32", (rows, 1, 1), (512, 1, 1),
           [logits, temp, top_k, top_p, min_p, seed, seq_lens, out2, ("i32", rows), ("i32", V)])
    # Deterministic with same seed & seq_len
    assert torch.equal(out, out2)
    assert out[0].item() == 12345
    assert out[1].item() in (54321, 54322)
    assert out[2].item() == 100
    assert out[3].item() in (777, 778)


# ============================================================================
# 7. spec_mtp.cu: Prefill chunk boundary + Round draft/splice/count/commit
# ============================================================================

def test_spec_mtp_glue():
    torch.manual_seed(11)
    H = 2560
    max_seqs = 4
    max_blocks = 8
    mtp_carry = torch.zeros(4 * H * 2, device="cuda", dtype=torch.uint8)
    mtp_lines = torch.tensor([[1, 2, 3, 0]], device="cuda", dtype=torch.int32)
    bt = torch.tensor([[5, 7, 0, 0, 0, 0, 0, 0], [3, 4, 0, 0, 0, 0, 0, 0]], device="cuda", dtype=torch.int32)

    # Chunk 1: positions 0..3 (T=4)
    T1 = 4
    tok1 = torch.tensor([10, 20, 30, 40], device="cuda", dtype=torch.int64)
    pos1 = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int64)
    slot1 = torch.tensor([80, 81, 82, 83], device="cuda", dtype=torch.int64)
    h1 = torch.randn(T1, H, device="cuda", dtype=torch.bfloat16)
    mtok = torch.empty(T1, device="cuda", dtype=torch.int64)
    mpos = torch.empty(T1, device="cuda", dtype=torch.int64)
    mslot = torch.empty(T1, device="cuda", dtype=torch.int64)
    mh = torch.empty(T1, H, device="cuda", dtype=torch.bfloat16)

    launch("spec_mtp", "mtp_prefill_build_inputs", (T1, 1, 1), (256, 1, 1),
           [tok1, pos1, slot1, bt, h1, mtp_carry, mtp_lines, mtok, mpos, mslot, mh, ("i32", T1)])
    launch("spec_mtp", "mtp_prefill_save_carry", (1, 1, 1), (256, 1, 1),
           [h1, mtp_carry, mtp_lines, ("i32", T1)])
    assert mtok[:3].tolist() == [20, 30, 40]
    assert mpos[:3].tolist() == [0, 1, 2]
    assert mslot.tolist() == [80, 81, 82, -1]
    assert torch.equal(mh[:3], h1[:3])

    # Chunk 2: positions 4..6 (T=3) -> row 0 must pair tok=50 with carry=h1[3] at pos=3, slot=5*16+3=83!
    T2 = 3
    tok2 = torch.tensor([50, 60, 70], device="cuda", dtype=torch.int64)
    pos2 = torch.tensor([4, 5, 6], device="cuda", dtype=torch.int64)
    slot2 = torch.tensor([84, 85, 86], device="cuda", dtype=torch.int64)
    h2 = torch.randn(T2, H, device="cuda", dtype=torch.bfloat16)
    mtok2 = torch.empty(T2, device="cuda", dtype=torch.int64)
    mpos2 = torch.empty(T2, device="cuda", dtype=torch.int64)
    mslot2 = torch.empty(T2, device="cuda", dtype=torch.int64)
    mh2 = torch.empty(T2, H, device="cuda", dtype=torch.bfloat16)

    launch("spec_mtp", "mtp_prefill_build_inputs", (T2, 1, 1), (256, 1, 1),
           [tok2, pos2, slot2, bt, h2, mtp_carry, mtp_lines, mtok2, mpos2, mslot2, mh2, ("i32", T2)])
    launch("spec_mtp", "mtp_prefill_save_carry", (1, 1, 1), (256, 1, 1),
           [h2, mtp_carry, mtp_lines, ("i32", T2)])
    assert mtok2.tolist() == [50, 60, 70]
    assert mpos2.tolist() == [3, 4, 5]
    assert mslot2.tolist() == [83, 84, 85]
    assert torch.equal(mh2[0], h1[3])
    assert torch.equal(mh2[1], h2[0])
    assert torch.equal(mh2[2], h2[1])

    # Round draft prep & spec_count_and_commit for rows=2 (seqs=2: seq0 accepts, seq1 rejects)
    seqs = 2
    r_tok = torch.tensor([80, 0, 90, 0], device="cuda", dtype=torch.int64)
    r_pos = torch.tensor([7, 8, 16, 17], device="cuda", dtype=torch.int64)
    r_slot = torch.tensor([87, 88, 64, 65], device="cuda", dtype=torch.int64)
    d_tok = torch.empty(seqs, device="cuda", dtype=torch.int64)
    d_pos = torch.empty(seqs, device="cuda", dtype=torch.int64)
    d_slot = torch.empty(seqs, device="cuda", dtype=torch.int64)
    d_h = torch.empty(seqs, H, device="cuda", dtype=torch.bfloat16)
    launch("spec_mtp", "mtp_round_draft_prep", (seqs, 1, 1), (256, 1, 1),
           [r_tok, r_pos, bt, mtp_carry, mtp_lines, d_tok, d_pos, d_slot, d_h,
            ("i32", seqs), ("i32", 2), ("i32", max_blocks)])
    assert d_tok.tolist() == [80, 90]
    assert d_pos.tolist() == [6, 15]
    assert d_slot.tolist() == [5 * 16 + 6, 3 * 16 + 15]
    assert torch.equal(d_h[0], h2[2])

    draft_pred = torch.tensor([101, 202], device="cuda", dtype=torch.int64)
    draft_toks = torch.zeros(seqs, 1, device="cuda", dtype=torch.int64)
    verify_ids = torch.empty(seqs * 2, device="cuda", dtype=torch.int64)
    launch("spec_mtp", "mtp_splice_verify", (seqs, 1, 1), (32, 1, 1),
           [r_tok, draft_pred, draft_toks, verify_ids, ("i32", seqs), ("i32", 2)])
    assert verify_ids.tolist() == [80, 101, 90, 202]
    assert draft_toks.flatten().tolist() == [101, 202]

    verified = torch.tensor([101, 102, 999, 203], device="cuda", dtype=torch.int64)
    h_ver = torch.randn(seqs * 2, H, device="cuda", dtype=torch.bfloat16)
    nacc = torch.empty(seqs, device="cuda", dtype=torch.int32)
    c_tok = torch.empty(seqs, device="cuda", dtype=torch.int64)
    c_pos = torch.empty(seqs, device="cuda", dtype=torch.int64)
    c_slot = torch.empty(seqs, device="cuda", dtype=torch.int64)
    c_h = torch.empty(seqs, H, device="cuda", dtype=torch.bfloat16)
    launch("spec_mtp", "mtp_spec_count_and_commit", (seqs, 1, 1), (256, 1, 1),
           [draft_toks, verified, r_pos, r_slot, h_ver, mtp_carry, mtp_lines,
            nacc, c_tok, c_pos, c_slot, c_h, ("i32", seqs), ("i32", 2), ("i32", 1)])
    assert nacc.tolist() == [2, 1]
    assert c_tok.tolist() == [101, 0]
    assert c_pos.tolist() == [7, 0]
    assert c_slot.tolist() == [87, -1]
    assert torch.equal(c_h[0], h_ver[0])
    # Verify updated mtp_carry: seq0 (nacc=2) -> h_ver[1], seq1 (nacc=1) -> h_ver[2]
    carry_bf = mtp_carry.view(torch.bfloat16).view(4, H)
    assert torch.equal(carry_bf[1], h_ver[1])
    assert torch.equal(carry_bf[2], h_ver[2])

    # Round k=3 (rows=4) draft_prep -> draft_next(1,2) -> splice -> count_and_commit (seq0 nacc=4, seq1 nacc=2)
    r4_tok = torch.tensor([80, 0, 0, 0, 90, 0, 0, 0], device="cuda", dtype=torch.int64)
    r4_pos = torch.tensor([7, 8, 9, 10, 16, 17, 18, 19], device="cuda", dtype=torch.int64)
    r4_slot = torch.tensor([87, 88, 89, 90, 64, 65, 66, 67], device="cuda", dtype=torch.int64)
    draft_toks4 = torch.zeros(seqs, 3, device="cuda", dtype=torch.int64)
    launch("spec_mtp", "mtp_round_draft_prep", (seqs, 1, 1), (256, 1, 1),
           [r4_tok, r4_pos, bt, mtp_carry, mtp_lines, d_tok, d_pos, d_slot, d_h,
            ("i32", seqs), ("i32", 4), ("i32", max_blocks)])
    assert d_tok.tolist() == [80, 90]
    assert d_pos.tolist() == [6, 15]
    # Draft step 0 -> draft_0 = [11, 21]
    h_mtp0 = torch.randn(seqs, H, device="cuda", dtype=torch.bfloat16)
    d0 = torch.tensor([11, 21], device="cuda", dtype=torch.int64)
    launch("spec_mtp", "mtp_round_draft_next", (seqs, 1, 1), (256, 1, 1),
           [d0, h_mtp0, r4_pos, r4_slot, draft_toks4, d_tok, d_pos, d_slot, d_h,
            ("i32", seqs), ("i32", 4), ("i32", 1)])
    assert d_tok.tolist() == [11, 21]
    assert d_pos.tolist() == [7, 16]
    assert d_slot.tolist() == [87, 64]
    assert torch.equal(d_h, h_mtp0)
    # Draft step 1 -> draft_1 = [12, 22]
    h_mtp1 = torch.randn(seqs, H, device="cuda", dtype=torch.bfloat16)
    d1 = torch.tensor([12, 22], device="cuda", dtype=torch.int64)
    launch("spec_mtp", "mtp_round_draft_next", (seqs, 1, 1), (256, 1, 1),
           [d1, h_mtp1, r4_pos, r4_slot, draft_toks4, d_tok, d_pos, d_slot, d_h,
            ("i32", seqs), ("i32", 4), ("i32", 2)])
    assert d_tok.tolist() == [12, 22]
    assert d_pos.tolist() == [8, 17]
    assert d_slot.tolist() == [88, 65]
    assert torch.equal(d_h, h_mtp1)
    # Draft step 2 -> draft_2 = [13, 23], splice
    d2 = torch.tensor([13, 23], device="cuda", dtype=torch.int64)
    ver_ids4 = torch.empty(seqs * 4, device="cuda", dtype=torch.int64)
    launch("spec_mtp", "mtp_splice_verify", (seqs, 1, 1), (32, 1, 1),
           [r4_tok, d2, draft_toks4, ver_ids4, ("i32", seqs), ("i32", 4)])
    assert ver_ids4.tolist() == [80, 11, 12, 13, 90, 21, 22, 23]
    assert draft_toks4.tolist() == [[11, 12, 13], [21, 22, 23]]

    # Verify: seq0 matches all 3 drafts (nacc=4), seq1 matches 1 draft (nacc=2)
    ver4 = torch.tensor([11, 12, 13, 14, 21, 999, 23, 24], device="cuda", dtype=torch.int64)
    h_ver4 = torch.randn(seqs * 4, H, device="cuda", dtype=torch.bfloat16)
    c4_tok = torch.empty(seqs * 4, device="cuda", dtype=torch.int64)
    c4_pos = torch.empty(seqs * 4, device="cuda", dtype=torch.int64)
    c4_slot = torch.empty(seqs * 4, device="cuda", dtype=torch.int64)
    c4_h = torch.empty(seqs * 4, H, device="cuda", dtype=torch.bfloat16)
    launch("spec_mtp", "mtp_spec_count_and_commit", (seqs, 1, 1), (256, 1, 1),
           [draft_toks4, ver4, r4_pos, r4_slot, h_ver4, mtp_carry, mtp_lines,
            nacc, c4_tok, c4_pos, c4_slot, c4_h, ("i32", seqs), ("i32", 4), ("i32", 4)])
    assert nacc.tolist() == [4, 2]
    # seq0 (a=3): catchup slots [87, 88, 89, -1]; seq1 (a=1): catchup slots [64, -1, -1, -1]
    assert c4_slot.tolist() == [87, 88, 89, -1, 64, -1, -1, -1]
    assert c4_tok.tolist() == [11, 12, 13, 0, 21, 0, 0, 0]
    assert torch.equal(carry_bf[1], h_ver4[3])
    assert torch.equal(carry_bf[2], h_ver4[5])
    assert torch.equal(c4_h[0], h_ver4[0]) and torch.equal(c4_h[2], h_ver4[2])
    assert torch.equal(c4_h[4], h_ver4[4])


def _decode_tree4_topo(topo_u32: int) -> tuple[list[int], list[int], list[int]]:
    parents = [(topo_u32 >> (2 * i)) & 3 for i in range(4)]
    masks = [(topo_u32 >> (8 + 4 * i)) & 0xF for i in range(4)]
    depths = [(topo_u32 >> (24 + 2 * i)) & 3 for i in range(4)]
    return parents, masks, depths


def test_mtp_tree4_builder():
    torch.manual_seed(202609)
    H = 2560
    # Mixed seqs = 8 batch covering all 6 tree topologies + Branch A/B tie-breaking:
    #   seq 0: Branch A -> Deep chain       (0->1->2->3),        p=[0,0,1,2], m=[1,3,7,F], d=[0,1,2,3]
    #   seq 1: Branch A -> Mid-fork         (0->1->{2,3}),       p=[0,0,1,1], m=[1,3,7,B], d=[0,1,2,2]
    #   seq 2: Branch A -> Root-fork 2+1    (0->1->2, 0->3),     p=[0,0,1,0], m=[1,3,7,9], d=[0,1,2,1]
    #   seq 3: Branch B -> Main-ext 2+1     (0->1->3, 0->2),     p=[0,0,0,1], m=[1,3,5,B], d=[0,1,1,2]
    #   seq 4: Branch B -> Alt-ext 2+1      (0->1, 0->2->3),     p=[0,0,0,2], m=[1,3,5,D], d=[0,1,1,2]
    #   seq 5: Branch B -> 3-way fan        (0->{1,2,3}),        p=[0,0,0,0], m=[1,3,5,9], d=[0,1,1,1]
    #   seq 6: Tie-break A (p0_0*p1_0 == p0_1 -> Branch A; deep == mid == root -> deepest p3=2)
    #   seq 7: Tie-break B (p0_1 > p0_0*p1_0 -> Branch B; main == alt == fan -> main p3=1)
    seqs = 8
    anchors = [1000 + s for s in range(seqs)]
    base_pos = [10 + s * 17 for s in range(seqs)]
    base_slot = [100 + s * 20 for s in range(seqs)]

    token_ids = torch.zeros(seqs * 4, device="cuda", dtype=torch.int64)
    positions = torch.zeros(seqs * 4, device="cuda", dtype=torch.int64)
    slots = torch.zeros(seqs * 4, device="cuda", dtype=torch.int64)
    for s in range(seqs):
        token_ids[s * 4] = anchors[s]
        for j in range(4):
            positions[s * 4 + j] = base_pos[s] + j
            slots[s * 4 + j] = base_slot[s] + j

    # Stage 0 candidates (c0_0, c0_1, c0_2, c0_3) and probs
    s0_ids = torch.tensor(
        [[100 + s * 10 + k for k in range(4)] for s in range(seqs)],
        device="cuda", dtype=torch.int64,
    )
    s0_probs = torch.tensor([
        [0.80, 0.12, 0.05, 0.01],  # seq 0: Branch A, deep chain
        [0.80, 0.12, 0.05, 0.01],  # seq 1: Branch A, mid-fork
        [0.60, 0.30, 0.05, 0.01],  # seq 2: Branch A, root-fork (0.6*0.6=0.36 >= 0.30)
        [0.45, 0.40, 0.10, 0.02],  # seq 3: Branch B, main-ext  (0.40 > 0.45*0.80=0.36)
        [0.45, 0.40, 0.10, 0.02],  # seq 4: Branch B, alt-ext   (0.40 > 0.45*0.50=0.225)
        [0.35, 0.33, 0.30, 0.01],  # seq 5: Branch B, 3-way fan (0.33 > 0.35*0.50=0.175)
        [0.50, 0.25, 0.10, 0.05],  # seq 6: tie Stage 1 (0.5*0.5 == 0.25 -> Branch A)
        [0.40, 0.30, 0.20, 0.05],  # seq 7: Branch B (0.30 > 0.40*0.50=0.20), Stage 2 tie all=0.20
    ], device="cuda", dtype=torch.float32)

    # Stage 1 candidates (c1_0, c1_1, c1_2, c1_3) and probs
    s1_ids = torch.tensor(
        [[200 + s * 10 + k for k in range(4)] for s in range(seqs)],
        device="cuda", dtype=torch.int64,
    )
    s1_probs = torch.tensor([
        [0.75, 0.15, 0.05, 0.01],  # seq 0: deep=0.60 >= 0.12 -> A; mid=0.12
        [0.50, 0.45, 0.03, 0.01],  # seq 1: deep=0.40 >= 0.12 -> A; mid=0.36
        [0.60, 0.20, 0.10, 0.05],  # seq 2: deep=0.36 >= 0.30 -> A; mid=0.12
        [0.80, 0.10, 0.05, 0.01],  # seq 3: deep=0.36 <  0.40 -> B; main=0.36
        [0.50, 0.20, 0.10, 0.05],  # seq 4: deep=0.225 < 0.40 -> B; main=0.225
        [0.50, 0.20, 0.10, 0.05],  # seq 5: deep=0.175 < 0.33 -> B; main=0.175
        [0.50, 0.50, 0.00, 0.00],  # seq 6: deep=0.25 == 0.25 -> A; mid=0.25 == root=0.25
        [0.50, 0.20, 0.10, 0.05],  # seq 7: deep=0.20 <  0.30 -> B; main=0.20 == fan=0.20
    ], device="cuda", dtype=torch.float32)

    # Stage 2 candidates (c2_0, ...) and probs
    s2_ids = torch.tensor(
        [[300 + s * 10 + k for k in range(4)] for s in range(seqs)],
        device="cuda", dtype=torch.int64,
    )
    s2_probs = torch.tensor([
        [0.70, 0.10, 0.05, 0.01],  # seq 0: deep3=0.42 > mid=0.12, root=0.12 -> deep chain
        [0.50, 0.20, 0.10, 0.05],  # seq 1: deep3=0.20 < mid=0.36 > root=0.12 -> mid-fork
        [0.50, 0.20, 0.10, 0.05],  # seq 2: deep3=0.18, mid=0.12 < root=0.30 -> root-fork
        [0.70, 0.10, 0.05, 0.01],  # seq 3: alt=0.28 < main=0.36 > fan=0.10 -> main-ext
        [0.80, 0.10, 0.05, 0.01],  # seq 4: alt=0.32 > main=0.225, fan=0.10 -> alt-ext
        [0.50, 0.20, 0.10, 0.05],  # seq 5: alt=0.165, main=0.175 < fan=0.30 -> 3-way fan
        [1.00, 0.00, 0.00, 0.00],  # seq 6: deep3=0.25 == mid=0.25 == root=0.25 -> deepest (p3=2)
        [2.0 / 3.0, 0.10, 0.05, 0.01],  # seq 7: alt=0.30*(2/3)=0.20 == main=0.20 == fan=0.20 -> main (p3=1)
    ], device="cuda", dtype=torch.float32)
    # Ensure exact float equality for seq 7's 3-way tie (0.30 * (0.20 / 0.30) may differ by 1 ULP):
    s0_probs[7] = torch.tensor([0.50, 0.25, 0.125, 0.05], device="cuda", dtype=torch.float32)
    s1_probs[7] = torch.tensor([0.25, 0.20, 0.10, 0.05], device="cuda", dtype=torch.float32)   # main = 0.125 < 0.25 -> B
    s2_probs[7] = torch.tensor([0.50, 0.20, 0.10, 0.05], device="cuda", dtype=torch.float32)   # alt = 0.25 * 0.50 = 0.125 == main == fan!

    h_s0 = torch.randn(seqs, H, device="cuda", dtype=torch.bfloat16)
    h_s1 = torch.randn(seqs, H, device="cuda", dtype=torch.bfloat16)
    mtp_h_stage0 = torch.empty(seqs, H, device="cuda", dtype=torch.bfloat16)
    tree_cand_ids = torch.full((seqs, 5), -1, device="cuda", dtype=torch.int64)
    tree_cand_probs = torch.full((seqs, 5), -1.0, device="cuda", dtype=torch.float32)
    tree_branch = torch.full((seqs,), -1, device="cuda", dtype=torch.int32)
    mtp_tok = torch.empty(seqs, device="cuda", dtype=torch.int64)
    mtp_pos = torch.empty(seqs, device="cuda", dtype=torch.int64)
    mtp_slot = torch.empty(seqs, device="cuda", dtype=torch.int64)
    mtp_h = torch.empty(seqs, H, device="cuda", dtype=torch.bfloat16)
    verify_ids = torch.full((seqs * 4,), -1, device="cuda", dtype=torch.int64)
    tree_positions = torch.full((seqs * 4,), -1, device="cuda", dtype=torch.int64)
    tree_topo = torch.zeros(seqs, device="cuda", dtype=torch.int32)

    # --- Stage 0 -> Stage 1 ---
    launch("spec_mtp", "mtp_tree4_stage0_next", (seqs, 1, 1), (256, 1, 1),
           [s0_ids, s0_probs, h_s0, positions, slots,
            mtp_h_stage0, tree_cand_ids, tree_cand_probs,
            mtp_tok, mtp_pos, mtp_slot, mtp_h, ("i32", seqs)])
    assert torch.equal(mtp_h_stage0, h_s0)
    assert torch.equal(mtp_h, h_s0)
    assert mtp_tok.tolist() == [100 + s * 10 for s in range(seqs)]
    assert mtp_pos.tolist() == base_pos
    assert mtp_slot.tolist() == base_slot

    # --- Stage 1 -> Stage 2 ---
    launch("spec_mtp", "mtp_tree4_stage1_next", (seqs, 1, 1), (256, 1, 1),
           [s1_ids, s1_probs, h_s1, mtp_h_stage0, positions, slots,
            tree_cand_ids, tree_cand_probs, tree_branch,
            mtp_tok, mtp_pos, mtp_slot, mtp_h, ("i32", seqs)])
    expected_branch = [0, 0, 0, 1, 1, 1, 0, 1]
    assert tree_branch.tolist() == expected_branch
    for s, br in enumerate(expected_branch):
        if br == 0:
            # Branch A: expand [2] = c1_0 with h_s1 at pos P+1, slot(P+1)
            assert mtp_tok[s].item() == 200 + s * 10
            assert mtp_pos[s].item() == base_pos[s] + 1
            assert mtp_slot[s].item() == base_slot[s] + 1
            assert torch.equal(mtp_h[s], h_s1[s])
        else:
            # Branch B: expand [2] = c0_1 with h_s0 backup at pos P, slot(P) (NEVER -1!)
            assert mtp_tok[s].item() == 100 + s * 10 + 1
            assert mtp_pos[s].item() == base_pos[s]
            assert mtp_slot[s].item() == base_slot[s]
            assert torch.equal(mtp_h[s], h_s0[s])

    # --- Stage 2 -> Verify Finalize ---
    launch("spec_mtp", "mtp_tree4_stage2_finalize", (seqs, 1, 1), (32, 1, 1),
           [token_ids, positions, s2_ids, s2_probs,
            tree_cand_ids, tree_cand_probs, tree_branch,
            verify_ids, tree_positions, tree_topo, ("i32", seqs)])

    expected = [
        # (verify_ids_4, parents, masks, depths)
        ([anchors[0], 100, 200, 300], [0, 0, 1, 2], [0x1, 0x3, 0x7, 0xF], [0, 1, 2, 3]),  # 0: deep chain
        ([anchors[1], 110, 210, 211], [0, 0, 1, 1], [0x1, 0x3, 0x7, 0xB], [0, 1, 2, 2]),  # 1: mid-fork
        ([anchors[2], 120, 220, 121], [0, 0, 1, 0], [0x1, 0x3, 0x7, 0x9], [0, 1, 2, 1]),  # 2: Branch-A root-fork
        ([anchors[3], 130, 131, 230], [0, 0, 0, 1], [0x1, 0x3, 0x5, 0xB], [0, 1, 1, 2]),  # 3: Branch-B main-ext
        ([anchors[4], 140, 141, 340], [0, 0, 0, 2], [0x1, 0x3, 0x5, 0xD], [0, 1, 1, 2]),  # 4: Branch-B alt-ext
        ([anchors[5], 150, 151, 152], [0, 0, 0, 0], [0x1, 0x3, 0x5, 0x9], [0, 1, 1, 1]),  # 5: 3-way fan
        ([anchors[6], 160, 260, 360], [0, 0, 1, 2], [0x1, 0x3, 0x7, 0xF], [0, 1, 2, 3]),  # 6: Branch-A 3-way tie -> deep
        ([anchors[7], 170, 171, 270], [0, 0, 0, 1], [0x1, 0x3, 0x5, 0xB], [0, 1, 1, 2]),  # 7: Branch-B 3-way tie -> main
    ]
    v_cpu = verify_ids.view(seqs, 4).tolist()
    tp_cpu = tree_positions.view(seqs, 4).tolist()
    topo_cpu = [int(x) & 0xFFFFFFFF for x in tree_topo.tolist()]
    for s, (exp_vid, exp_p, exp_m, exp_d) in enumerate(expected):
        assert v_cpu[s] == exp_vid, f"seq {s} verify_ids mismatch: {v_cpu[s]} vs {exp_vid}"
        got_p, got_m, got_d = _decode_tree4_topo(topo_cpu[s])
        assert got_p == exp_p, f"seq {s} parents mismatch: {got_p} vs {exp_p}"
        assert got_m == exp_m, f"seq {s} masks mismatch: {got_m} vs {exp_m}"
        assert got_d == exp_d, f"seq {s} depths mismatch: {got_d} vs {exp_d}"
        assert tp_cpu[s] == [base_pos[s] + d for d in exp_d], f"seq {s} tree_positions mismatch"

    # Secondary tie-break check: mid == root (> deep3) -> mid (p3=1); alt == fan (> main) -> alt (p3=2)
    s0_t = torch.tensor([[0.50, 0.25, 0.05, 0.01], [0.40, 0.30, 0.15, 0.05]], device="cuda", dtype=torch.float32)
    s1_t = torch.tensor([[0.50, 0.50, 0.00, 0.00], [0.25, 0.10, 0.05, 0.01]], device="cuda", dtype=torch.float32)
    s2_t = torch.tensor([[0.50, 0.10, 0.05, 0.01], [0.50, 0.10, 0.05, 0.01]], device="cuda", dtype=torch.float32)
    # seq 0: Branch A (0.25 >= 0.25); deep3=0.125, mid=0.25, root=0.25 -> tie mid==root -> mid (p3=1)
    # seq 1: Branch B (0.30 > 0.10);  main=0.10,   alt=0.15, fan=0.15  -> tie alt==fan  -> alt (p3=2)
    launch("spec_mtp", "mtp_tree4_stage0_next", (2, 1, 1), (256, 1, 1),
           [s0_ids[:2], s0_t, h_s0[:2], positions[:8], slots[:8],
            mtp_h_stage0[:2], tree_cand_ids[:2], tree_cand_probs[:2],
            mtp_tok[:2], mtp_pos[:2], mtp_slot[:2], mtp_h[:2], ("i32", 2)])
    launch("spec_mtp", "mtp_tree4_stage1_next", (2, 1, 1), (256, 1, 1),
           [s1_ids[:2], s1_t, h_s1[:2], mtp_h_stage0[:2], positions[:8], slots[:8],
            tree_cand_ids[:2], tree_cand_probs[:2], tree_branch[:2],
            mtp_tok[:2], mtp_pos[:2], mtp_slot[:2], mtp_h[:2], ("i32", 2)])
    launch("spec_mtp", "mtp_tree4_stage2_finalize", (2, 1, 1), (32, 1, 1),
           [token_ids[:8], positions[:8], s2_ids[:2], s2_t,
            tree_cand_ids[:2], tree_cand_probs[:2], tree_branch[:2],
            verify_ids[:8], tree_positions[:8], tree_topo[:2], ("i32", 2)])
    p0, _, d0 = _decode_tree4_topo(int(tree_topo[0].item()) & 0xFFFFFFFF)
    p1, _, d1 = _decode_tree4_topo(int(tree_topo[1].item()) & 0xFFFFFFFF)
    assert p0 == [0, 0, 1, 1] and d0 == [0, 1, 2, 2]
    assert p1 == [0, 0, 0, 2] and d1 == [0, 1, 1, 2]


# ============================================================================
# 8. lm_head_int8.cu: Per-row INT8 derive + SM121 W8A16 GEMV/MMA -> FP32
# ============================================================================

def test_lm_head_int8_all():
    torch.manual_seed(314)
    K = 2560
    # Test both production-aligned N and non-multiple-of-16 tail N (plus fallback K)
    for N in (1024, 275):
        W_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
        W_bf16[0].zero_()  # test zero-amax row edge case
        W_i8 = torch.empty(N, K, device="cuda", dtype=torch.int8)
        S_f32 = torch.empty(N, device="cuda", dtype=torch.float32)

        launch("lm_head_int8", "lm_head_quant_int8_per_row", (min(_cdiv(N, 8), 1024), 1, 1), (256, 1, 1),
               [W_bf16, W_i8, S_f32, ("i32", N), ("i32", K)])

        # Verify derive quantization against FP32 reference
        W_f = W_bf16.float()
        amax = W_f.abs().amax(dim=-1)
        ref_scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        inv_scale = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
        ref_i8 = torch.round(W_f * inv_scale[:, None]).clamp(-127, 127).to(torch.int8)
        torch.testing.assert_close(S_f32, ref_scale, atol=1e-7, rtol=1e-6)
        assert (W_i8.int() - ref_i8.int()).abs().max().item() <= 1
        W_deq_cpu = (W_i8.float() * S_f32[:, None]).cpu()
        W_f_cpu = W_f.cpu()

        # Test all 5 matmul entrypoints across exact and boundary M values
        cases = [
            ("lm_head_int8_m1_f32", 192, [1]),
            ("lm_head_int8_m8_f32", 192, [2, 5, 8]),
            ("lm_head_int8_m16_f32", 144, [9, 13, 16]),
            ("lm_head_int8_m32_f32", 96, [17, 25, 32]),
            ("lm_head_int8_m64_f32", 96, [33, 49, 64, 70]),
        ]
        for entry, grid_x, m_list in cases:
            for M in m_list:
                A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
                C = torch.full((M, N), -999.0, device="cuda", dtype=torch.float32)
                launch("lm_head_int8", entry, (grid_x, 1, 1), (256, 1, 1),
                       [A, W_i8, S_f32, C, ("i32", M), ("i32", N), ("i32", K)])
                A_cpu = A.float().cpu()
                ref_exact = A_cpu @ W_deq_cpu.T
                torch.testing.assert_close(C.cpu(), ref_exact, atol=2e-2, rtol=2e-3)
                # Also verify quantization error vs original BF16 weight is tiny (cos > 0.9999)
                ref_bf16 = A_cpu @ W_f_cpu.T
                cos = F.cosine_similarity(C.cpu().flatten(), ref_bf16.flatten(), dim=0).item()
                assert cos > 0.9999, f"{entry} M={M} N={N} cos={cos}"

    # Exercise fallback path (K not multiple of 64)
    M_fb, N_fb, K_fb = 3, 67, 192 + 16
    A_fb = torch.randn(M_fb, K_fb, device="cuda", dtype=torch.bfloat16) * 0.5
    W_fb = torch.randint(-127, 128, (N_fb, K_fb), device="cuda", dtype=torch.int8)
    S_fb = torch.rand(N_fb, device="cuda", dtype=torch.float32) * 0.05
    C_fb = torch.empty(M_fb, N_fb, device="cuda", dtype=torch.float32)
    ref_fb = A_fb.float().cpu() @ (W_fb.float() * S_fb[:, None]).cpu().T
    for entry in ("lm_head_int8_m1_f32", "lm_head_int8_m8_f32", "lm_head_int8_m64_f32"):
        launch("lm_head_int8", entry, (8, 1, 1), (256, 1, 1),
               [A_fb, W_fb, S_fb, C_fb, ("i32", M_fb), ("i32", N_fb), ("i32", K_fb)])
        torch.testing.assert_close(C_fb.cpu(), ref_fb, atol=2e-2, rtol=2e-3)


def test_mla_split_and_proj_tc():
    """Verify Phase 2 Tensor Core MLA split-KV (r1/r2/r4), reduce_vec_pdl, and projections."""
    torch.manual_seed(123)
    kv_cache = torch.zeros(64, 8, 16, 672, device="cuda", dtype=torch.uint8)
    c_fp8 = (torch.randn(64, 16, 512, device="cuda") * 20.0).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    k_rope = (torch.randn(64, 16, 64, device="cuda", dtype=torch.bfloat16) * 0.5).view(torch.uint8)
    scales = (torch.rand(64, 16, 4, device="cuda", dtype=torch.float32) * 0.05 + 0.01).view(torch.uint8)
    kv_cache[:, 2, :, :512] = c_fp8
    kv_cache[:, 2, :, 512:640] = k_rope
    kv_cache[:, 2, :, 640:656] = scales

    partial_o = torch.empty(64, 32, 8, 512, device="cuda", dtype=torch.float32)
    partial_m = torch.empty(64, 32, 8, device="cuda", dtype=torch.float32)
    partial_l = torch.empty(64, 32, 8, device="cuda", dtype=torch.float32)
    max_blocks = 32

    for seqs, rps, kv_lens, sp in [
        (1, 1, [1], 48),
        (1, 1, [33], 48),
        (2, 1, [16, 177], 24),
        (1, 2, [17], 48),
        (2, 2, [31, 145], 24),
        (1, 4, [19], 24),
        (2, 4, [34, 193], 12),
    ]:
        rows = seqs * rps
        q_abs = torch.randn(rows, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.4
        bt = torch.arange(max_blocks, device="cuda", dtype=torch.int32).unsqueeze(0).repeat(seqs, 1)
        for s in range(seqs):
            bt[s] = (bt[s] + s * 17) % 64
        pos = torch.empty(rows, device="cuda", dtype=torch.int64)
        for s in range(seqs):
            for r in range(rps):
                pos[s * rps + r] = max(0, kv_lens[s] - rps + r)
        o_ref = torch.empty(rows, 32, 512, device="cuda", dtype=torch.bfloat16)
        o_tc = torch.empty(rows, 32, 512, device="cuda", dtype=torch.bfloat16)

        if rps == 1:
            launch("mla_ops", "mla_attn_fp8_split_v3_r1_h32", (1, seqs, 8), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, partial_o, partial_m, partial_l,
                    ("i32", seqs), ("i32", 1), ("i32", 2), ("i32", max_blocks), ("i32", 8)], smem=73760)
        elif rps == 2:
            launch("mla_ops", "mla_attn_fp8_split_v3_r2_h16", (2, seqs, 8), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, partial_o, partial_m, partial_l,
                    ("i32", seqs), ("i32", 2), ("i32", 2), ("i32", max_blocks), ("i32", 8)], smem=73760)
        else:
            launch("mla_ops", "mla_attn_fp8_split_v3_r4_h8", (4, seqs, 8), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, partial_o, partial_m, partial_l,
                    ("i32", seqs), ("i32", 4), ("i32", 2), ("i32", max_blocks), ("i32", 8)], smem=73760)
        launch("mla_ops", "mla_attn_fp8_reduce_pdl", (rows, 32, 1), (256, 1, 1),
               [partial_o, partial_m, partial_l, o_ref, ("i32", rows), ("i32", 8)])

        if rps == 1:
            launch("mla_ops", "mla_attn_fp8_split_tc_r1", (seqs, 1, sp), (128, 1, 1),
                   [q_abs, kv_cache, bt, pos, partial_o, partial_m, partial_l,
                    ("i32", seqs), ("i32", 1), ("i32", 2), ("i32", max_blocks), ("i32", sp)], smem=47232)
        else:
            launch("mla_ops", "mla_attn_fp8_split_tc_m64", (rps // 2, seqs, sp), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, partial_o, partial_m, partial_l,
                    ("i32", seqs), ("i32", rps), ("i32", 2), ("i32", max_blocks), ("i32", sp)], smem=94464)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
               [partial_o, partial_m, partial_l, o_tc, ("i32", rows), ("i32", sp)])

        assert not torch.isnan(o_tc).any()
        diff = (o_tc.float() - o_ref.float()).abs()
        assert diff.max().item() < 2e-2, f"split_tc ({seqs},{rps},{kv_lens}) max_abs={diff.max().item()}"
        assert diff.pow(2).mean().sqrt().item() < 2e-3

    # TC MLA projections (T=9, 17, 73 non-multiple of 64)
    kv_b_w = torch.randn(32, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    for T in (9, 17, 73):
        q_proj = torch.randn(T, 32, 192, device="cuda", dtype=torch.bfloat16) * 0.5
        q_ref = torch.zeros(T, 32, 576, device="cuda", dtype=torch.bfloat16)
        q_tc = torch.zeros(T, 32, 576, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_q_absorb_tiled_v2", (32, 8, _cdiv(T, 64)), (128, 1, 1),
               [q_proj, kv_b_w, q_ref, ("i32", T)])
        launch("mla_ops", "mla_q_absorb_tc", (4, _cdiv(T, 64), 32), (256, 1, 1),
               [q_proj, kv_b_w, q_tc, ("i32", T)])
        assert not torch.isnan(q_tc).any()
        assert (q_tc[:, :, :512].float() - q_ref[:, :, :512].float()).abs().max().item() < 2e-2

        o_lat = torch.randn(T, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.5
        g_raw = torch.randn(T, 32, device="cuda", dtype=torch.bfloat16)
        v_ref = torch.empty(T, 32, 128, device="cuda", dtype=torch.bfloat16)
        v_tc = torch.empty(T, 32, 128, device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_v_up_gate_prefill_v2", (32, 2, _cdiv(T, 32)), (256, 1, 1),
               [o_lat, kv_b_w, g_raw, v_ref, ("i32", T)])
        launch("mla_ops", "mla_v_up_gate_tc", (2, _cdiv(T, 64), 32), (256, 1, 1),
               [o_lat, kv_b_w, g_raw, v_tc, ("i32", T)])
        assert not torch.isnan(v_tc).any()
        assert (v_tc.float() - v_ref.float()).abs().max().item() < 2e-2


def test_mla_round2_decode_verify_exact():
    """Verify Round-2 fused Q-absorb+RoPE, V-up-gate v2, and pipelined split-KV v2 kernels."""
    torch.manual_seed(2049)
    kv_b_w = torch.randn(32, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.1

    # 1) mla_q_absorb_rope_tc (bit-exact vs mla_q_absorb_tc + mla_q_rope_bf16_v2) & mla_v_up_gate_tc_v2
    for T in (1, 2, 4, 8, 16, 32, 64, 73):
        q_proj = torch.randn(T, 32, 192, device="cuda", dtype=torch.bfloat16) * 0.5
        positions = torch.randint(0, 65536, (T,), device="cuda", dtype=torch.int64)
        q_ref = torch.full((T, 32, 576), float("nan"), device="cuda", dtype=torch.bfloat16)
        q_new = torch.full((T, 32, 576), float("nan"), device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_q_absorb_tc", (4, _cdiv(T, 64), 32), (256, 1, 1),
               [q_proj, kv_b_w, q_ref, ("i32", T)])
        launch("mla_ops", "mla_q_rope_bf16_v2", (T, 1, 1), (256, 1, 1),
               [q_proj, positions, q_ref, ("i32", T)])
        launch("mla_ops", "mla_q_absorb_rope_tc", (4, _cdiv(T, 64), 32), (256, 1, 1),
               [q_proj, kv_b_w, positions, q_new, ("i32", T)])
        assert not torch.isnan(q_new).any(), f"mla_q_absorb_rope_tc NaN at T={T}"
        assert (q_new.view(torch.int16) != q_ref.view(torch.int16)).sum().item() == 0, (
            f"mla_q_absorb_rope_tc bit mismatch at T={T}"
        )

        o_lat = torch.randn(T, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.5
        g_raw = torch.randn(T, 32, device="cuda", dtype=torch.bfloat16)
        v_ref = torch.full((T, 32, 128), float("nan"), device="cuda", dtype=torch.bfloat16)
        v_new = torch.full((T, 32, 128), float("nan"), device="cuda", dtype=torch.bfloat16)
        launch("mla_ops", "mla_v_up_gate_tc", (2, _cdiv(T, 64), 32), (256, 1, 1),
               [o_lat, kv_b_w, g_raw, v_ref, ("i32", T)])
        launch("mla_ops", "mla_v_up_gate_tc_v2", (4, _cdiv(T, 64), 32), (256, 1, 1),
               [o_lat, kv_b_w, g_raw, v_new, ("i32", T)])
        assert not torch.isnan(v_new).any(), f"mla_v_up_gate_tc_v2 NaN at T={T}"
        assert (v_new.float() - v_ref.float()).abs().max().item() < 2e-2, f"mla_v_up_gate_tc_v2 T={T}"

    # 2) mla_attn_fp8_split_tc_r1_v2 and m64_v2 (balanced splits, cp.async.ca + preloaded page_id + exact FP32 dequant)
    kv_cache = torch.zeros(64, 8, 16, 672, device="cuda", dtype=torch.uint8)
    c_fp8 = (torch.randn(64, 16, 512, device="cuda") * 20.0).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    k_rope = (torch.randn(64, 16, 64, device="cuda", dtype=torch.bfloat16) * 0.5).view(torch.uint8)
    scales = (torch.rand(64, 16, 4, device="cuda", dtype=torch.float32) * 0.05 + 0.01).view(torch.uint8)
    kv_cache[:, 3, :, :512] = c_fp8
    kv_cache[:, 3, :, 512:640] = k_rope
    kv_cache[:, 3, :, 640:656] = scales

    max_blocks = 32
    for seqs, rps, kv_lens, sp in [
        (1, 1, [1], 32),
        (1, 1, [33], 32),
        (2, 1, [16, 177], 16),
        (4, 1, [17, 65, 193, 300], 8),
        (8, 1, [17, 32, 65, 128, 193, 255, 300, 412], 4),
        (1, 2, [17], 32),
        (2, 2, [31, 145], 16),
        (1, 4, [19], 24),
        (2, 4, [34, 193], 12),
        (4, 4, [45, 97, 160, 225], 6),
        (8, 4, [19, 33, 64, 97, 128, 160, 200, 225], 3),
    ]:
        rows = seqs * rps
        q_abs = torch.randn(rows, 32, 576, device="cuda", dtype=torch.bfloat16) * 0.4
        bt = torch.arange(max_blocks, device="cuda", dtype=torch.int32).unsqueeze(0).repeat(seqs, 1)
        for s in range(seqs):
            bt[s] = (bt[s] + s * 11) % 64
        pos = torch.empty(rows, device="cuda", dtype=torch.int64)
        for s in range(seqs):
            for r in range(rps):
                pos[s * rps + r] = max(0, kv_lens[s] - rps + r)

        po = torch.full((rows, 32, sp, 512), float("nan"), device="cuda", dtype=torch.float32)
        pm = torch.full((rows, 32, sp), float("nan"), device="cuda", dtype=torch.float32)
        pl = torch.full((rows, 32, sp), float("nan"), device="cuda", dtype=torch.float32)
        o_ref = torch.full((rows, 32, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
        o_new = torch.full((rows, 32, 512), float("nan"), device="cuda", dtype=torch.bfloat16)

        if rps == 1:
            launch("mla_ops", "mla_attn_fp8_split_tc_r1", (seqs, 1, sp), (128, 1, 1),
                   [q_abs, kv_cache, bt, pos, po, pm, pl,
                    ("i32", seqs), ("i32", 1), ("i32", 3), ("i32", max_blocks), ("i32", sp)], smem=47232)
        else:
            launch("mla_ops", "mla_attn_fp8_split_tc_m64", (rps // 2, seqs, sp), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, po, pm, pl,
                    ("i32", seqs), ("i32", rps), ("i32", 3), ("i32", max_blocks), ("i32", sp)], smem=94464)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
               [po, pm, pl, o_ref, ("i32", rows), ("i32", sp)])

        po.fill_(float("nan")); pm.fill_(float("nan")); pl.fill_(float("nan"))
        if rps == 1:
            launch("mla_ops", "mla_attn_fp8_split_tc_r1_v2", (seqs, 1, sp), (128, 1, 1),
                   [q_abs, kv_cache, bt, pos, po, pm, pl,
                    ("i32", seqs), ("i32", 1), ("i32", 3), ("i32", max_blocks), ("i32", sp)], smem=47232)
        else:
            launch("mla_ops", "mla_attn_fp8_split_tc_m64_v2", (rps // 2, seqs, sp), (256, 1, 1),
                   [q_abs, kv_cache, bt, pos, po, pm, pl,
                    ("i32", seqs), ("i32", rps), ("i32", 3), ("i32", max_blocks), ("i32", sp)], smem=94976)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
               [po, pm, pl, o_new, ("i32", rows), ("i32", sp)])

        assert not torch.isnan(o_new).any(), f"split_v2 NaN ({seqs},{rps},{kv_lens})"
        diff = (o_new.float() - o_ref.float()).abs()
        assert diff.max().item() < 1e-2, f"split_v2 ({seqs},{rps},{kv_lens}) max_abs={diff.max().item()}"
        assert diff.pow(2).mean().sqrt().item() < 1e-3


def test_lm_head_int4_all():
    torch.manual_seed(202605)
    V, H = 517, 2560
    W_bf16 = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.05
    W_i4 = torch.empty((V, H // 2), device="cuda", dtype=torch.uint8)
    S_bf16 = torch.empty((V, H // 32), device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g32", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_bf16, W_i4, S_bf16, ("i32", V), ("i32", H)])

    # Reference dequantization of group-32 symmetric INT4
    W_cpu = W_bf16.float().cpu().view(V, H // 32, 32)
    amax = W_cpu.abs().amax(dim=-1, keepdim=True)
    s_ref = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax)).to(torch.bfloat16)
    torch.testing.assert_close(S_bf16.cpu(), s_ref.squeeze(-1), atol=0, rtol=0)
    s_f = s_ref.float()
    q_ref = torch.where(amax > 0, (W_cpu / s_f).round().clamp(-7, 7), torch.zeros_like(W_cpu))
    W_deq_f32 = (q_ref * s_f).view(V, H)
    W_deq_bf16 = (q_ref * s_f).to(torch.bfloat16).float().view(V, H)

    # Verify M=1 (GEMV, FP32 scale), M=2,4,7,8 (MMA m8, BF16 scale), M=9,13,16 (MMA m16, BF16 scale)
    for entry, m_list, w_ref in [
        ("lm_head_int4_m1_f32", [1], W_deq_f32),
        ("lm_head_int4_m8_f32", [2, 4, 7, 8], W_deq_bf16),
        ("lm_head_int4_m16_f32", [9, 13, 16], W_deq_bf16),
    ]:
        for M in m_list:
            A = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
            C = torch.full((M, V), -99.0, device="cuda", dtype=torch.float32)
            launch("lm_head_int8", entry, (64, 1, 1), (256, 1, 1),
                   [A, W_i4, S_bf16, C, ("i32", M), ("i32", V), ("i32", H)])
            ref = A.float().cpu() @ w_ref.T
            torch.testing.assert_close(C.cpu(), ref, atol=5e-3, rtol=2e-3)

    # Verify fallback path (K=96, not multiple of 512 / 64)
    V_fb, H_fb = 35, 96
    W_fb_bf16 = torch.randn(V_fb, H_fb, device="cuda", dtype=torch.bfloat16) * 0.05
    W_fb_i4 = torch.empty((V_fb, H_fb // 2), device="cuda", dtype=torch.uint8)
    S_fb_bf16 = torch.empty((V_fb, H_fb // 32), device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g32", (_cdiv(V_fb, 8), 1, 1), (256, 1, 1),
           [W_fb_bf16, W_fb_i4, S_fb_bf16, ("i32", V_fb), ("i32", H_fb)])
    W_fb_cpu = W_fb_bf16.float().cpu().view(V_fb, H_fb // 32, 32)
    amax_fb = W_fb_cpu.abs().amax(dim=-1, keepdim=True)
    s_fb = torch.where(amax_fb > 0, amax_fb / 7.0, torch.ones_like(amax_fb)).to(torch.bfloat16).float()
    W_fb_deq = (torch.where(amax_fb > 0, (W_fb_cpu / s_fb).round().clamp(-7, 7), torch.zeros_like(W_fb_cpu)) * s_fb).view(V_fb, H_fb)
    for entry, M_fb in [("lm_head_int4_m1_f32", 1), ("lm_head_int4_m8_f32", 3), ("lm_head_int4_m16_f32", 11)]:
        A_fb = torch.randn(M_fb, H_fb, device="cuda", dtype=torch.bfloat16) * 0.5
        C_fb = torch.full((M_fb, V_fb), -99.0, device="cuda", dtype=torch.float32)
        launch("lm_head_int8", entry, (8, 1, 1), (256, 1, 1),
               [A_fb, W_fb_i4, S_fb_bf16, C_fb, ("i32", M_fb), ("i32", V_fb), ("i32", H_fb)])
        ref_fb = A_fb.float().cpu() @ W_fb_deq.T
        torch.testing.assert_close(C_fb.cpu(), ref_fb, atol=2e-2, rtol=3e-3)


# ============================================================================
# 9. fp8_gemv.cu W8A16 MMA & fp8_gemm_sm120.cu CUTLASS SM120 TMA
# ============================================================================

def test_fp8_mma_and_cutlass_sm120():
    torch.manual_seed(202603)
    # 1) W8A16 MMA m32 (n8 + n16, aligned + tail M)
    for M, entry, grid_fn, blk in [
        (17, "fp8_block128_mma_m32_n8_bf16", lambda n: _cdiv(n, 8), 128),
        (32, "fp8_block128_mma_m32_n8_bf16", lambda n: _cdiv(n, 8), 128),
        (32, "fp8_block128_mma_m32_bf16", lambda n: _cdiv(n, 16), 128),
    ]:
        N, K = 512, 768
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        W = (torch.randn(N, K, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        S = torch.randint(116, 123, (N // 128, K // 128), device="cuda", dtype=torch.uint8)
        C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
        launch("fp8_gemv", entry, (grid_fn(N), 1, 1), (blk, 1, 1),
               [A, W, S, C, ("i32", M), ("i32", N), ("i32", K)])
        S_f32 = (2.0 ** (S.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        ref = (A.float().cpu() @ (W.float() * S_f32).cpu().T).to(torch.bfloat16)
        cos = F.cosine_similarity(C.float().cpu().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9998, f"{entry} M={M} cos={cos}"
        torch.testing.assert_close(C.float().cpu(), ref.float(), atol=6e-2, rtol=2e-2)

    # 2) CUTLASS SM120 TMA KernelPing64 & KernelCoop128 + fp8_quant_and_prep_sm120
    idx = json.loads(BUILD_INDEX.read_text())["modules"]["fp8_gemm_sm120"]
    entries = list(idx["entries"].keys())
    coop_entry = next(e for e in entries if "KernelCoop128" in e)
    ping_entry = next(e for e in entries if "KernelPing64" in e)
    lib = _cuda()
    lib.cuTensorMapEncodeTiled.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.cuTensorMapEncodeTiled.restype = ctypes.c_int

    def _tma(ptr, fmt, dims, strides, box, swizzle, l2):
        buf = (ctypes.c_uint8 * 128)()
        rk = len(dims)
        rc = lib.cuTensorMapEncodeTiled(
            ctypes.byref(buf), fmt, rk, ctypes.c_void_p(ptr),
            (ctypes.c_uint64 * rk)(*dims), (ctypes.c_uint64 * (rk - 1))(*strides),
            (ctypes.c_uint32 * rk)(*box), (ctypes.c_uint32 * rk)(*([1] * rk)),
            0, swizzle, l2, 0,
        )
        assert rc == 0, f"cuTensorMapEncodeTiled rc={rc}"
        return bytes(buf)

    for M, N, K in [(67, 256, 512), (256, 512, 768)]:
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        W = (torch.randn(N, K, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        S = torch.randint(116, 123, (N // 128, K // 128), device="cuda", dtype=torch.uint8)
        AQ = torch.empty(M, K, device="cuda", dtype=torch.float8_e4m3fn)
        SA = torch.empty(M, K // 128, device="cuda", dtype=torch.float32)
        S_f32 = (2.0 ** (S.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        ref = (A.float().cpu() @ (W.float() * S_f32).cpu().T).to(torch.bfloat16)

        for vkey, ventry in [("ping64", ping_entry), ("coop128", coop_entry)]:
            v = idx["abi"][vkey]
            sz = v["sizeof"]
            ws = {
                "sw_f32": torch.empty((N // 128) * (K // 128), device="cuda", dtype=torch.float32),
                "problem_sizes": torch.empty(sz["problem_shape"], device="cuda", dtype=torch.uint8),
                "A_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "B_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "SFA_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "SFB_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "D_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "stride_A": torch.empty(sz["stride_a"], device="cuda", dtype=torch.uint8),
                "stride_B": torch.empty(sz["stride_b"], device="cuda", dtype=torch.uint8),
                "stride_D": torch.empty(sz["stride_d"], device="cuda", dtype=torch.uint8),
                "layout_SFA": torch.empty(sz["layout_sfa"], device="cuda", dtype=torch.uint8),
                "layout_SFB": torch.empty(sz["layout_sfb"], device="cuda", dtype=torch.uint8),
                "epi_ws": torch.empty(v["epi_ws_bytes"], device="cuda", dtype=torch.uint8),
                "main_ws": torch.empty(v["main_ws_bytes"], device="cuda", dtype=torch.uint8),
            }
            C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
            launch("fp8_gemm_sm120", "fp8_quant_and_prep_sm120", (_cdiv(M, 8), K // 128, 1), (128, 1, 1),
                   [A, W, S, C, AQ, SA, ws["sw_f32"], ws["problem_sizes"],
                    ws["A_ptr"], ws["B_ptr"], ws["SFA_ptr"], ws["SFB_ptr"], ws["D_ptr"],
                    ws["stride_A"], ws["stride_B"], ws["stride_D"], ws["layout_SFA"], ws["layout_SFB"],
                    ("i32", M), ("i32", N), ("i32", K)])
            abi = v["abi"]
            off = abi["offsets"]
            tm = int(v["tile_m"])
            buf = bytearray(abi["bytes"])
            for fk, wk in [
                ("problem_shapes", "problem_sizes"), ("scheduler_problem_shapes", "problem_sizes"),
                ("ptr_A", "A_ptr"), ("dA", "stride_A"), ("ptr_B", "B_ptr"), ("dB", "stride_B"),
                ("ptr_SFA", "SFA_ptr"), ("layout_SFA", "layout_SFA"),
                ("ptr_SFB", "SFB_ptr"), ("layout_SFB", "layout_SFB"),
                ("ptr_D", "D_ptr"), ("dD", "stride_D"),
                ("mainloop_tensormaps", "main_ws"), ("epilogue_tensormaps", "epi_ws"),
            ]:
                o = off[fk]
                buf[o:o + 8] = int(ws[wk].data_ptr()).to_bytes(8, "little")
            o_sm = off["hw_info_sm_count"]
            buf[o_sm:o_sm + 4] = int(v["sm_count"]).to_bytes(4, "little", signed=True)
            o_blk = off["scheduler_blocks_across_problem"]
            buf[o_blk:o_blk + 8] = int(v["sm_count"]).to_bytes(8, "little")
            buf[off["tma_load_a"]:off["tma_load_a"] + 128] = _tma(W.data_ptr(), 0, [128, 128], [128], [128, tm], 3, 2)
            buf[off["tma_load_b"]:off["tma_load_b"] + 128] = _tma(W.data_ptr(), 0, [128, 128], [128], [128, 128], 3, 2)
            buf[off["tma_store_d"]:off["tma_store_d"] + 128] = _tma(W.data_ptr(), 9, [128, tm], [256], [32, 64], 2, 2)
            c_param = (ctypes.c_uint8 * len(buf))(*buf)
            fn, _ = _get_func("fp8_gemm_sm120", ventry)
            smem = int(v["shared_mem"])
            if smem > 49152:
                assert lib.cuFuncSetAttribute(fn, 8, smem) == 0
            ptrs = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(c_param), ctypes.c_void_p))
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            rc = lib.cuLaunchKernel(fn, int(v["sm_count"]), 1, 1, int(v["max_threads"]), 1, 1, smem, stream, ptrs, None)
            assert rc == 0, f"cuLaunchKernel({vkey}) rc={rc}"
            torch.cuda.synchronize()
            cos = F.cosine_similarity(C.float().cpu().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.998, f"CUTLASS {vkey} M={M} N={N} K={K} cos={cos}"


def test_bf16_hmma_n8_bitexact():
    torch.manual_seed(202606)
    N, K = 32, 2560
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
    for entry, gx, blk, smem, m_list in [
        ("bf16_hmma_n8_m2", N // 8, 256, 51360, [2]),
        ("bf16_hmma_n8_m4", N // 8, 256, 61632, [3, 4]),
        ("bf16_hmma_n8_m8", N // 8, 256, 82176, [5, 8]),
        ("bf16_hmma_n8_m16", N // 8, 256, 82560, [9, 13, 16]),
        ("bf16_hmma_n1_m2", N, 128, 15408, [2]),
        ("bf16_hmma_n2_m4", N // 2, 128, 30816, [3, 4]),
        ("bf16_hmma_n2_m8", N // 2, 128, 51360, [5, 8]),
        ("bf16_hmma_n2_m16", N // 2, 128, 92448, [9, 16]),
    ]:
        for M in m_list:
            A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
            C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
            launch("bf16_gemm", entry, (gx, 1, 1), (blk, 1, 1),
                   [A, W, C, ("i32", M), ("i32", N), ("i32", K)], smem=smem)
            ref = torch.matmul(A, W.T)
            bit_diffs = int((C.view(torch.uint16) != ref.view(torch.uint16)).sum().item())
            assert bit_diffs == 0, f"{entry} M={M} bit_diffs={bit_diffs}"
    # Fallback paths (K=768 != 2560)
    W_fb = torch.randn(N, 768, device="cuda", dtype=torch.bfloat16) * 0.1
    A_fb = torch.randn(4, 768, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_fb = torch.matmul(A_fb, W_fb.T)
    for entry, gx, blk, smem in [
        ("bf16_hmma_n8_m4", N // 8, 256, 61632),
        ("bf16_hmma_n1_m2", N, 128, 15408),
        ("bf16_hmma_n2_m4", N // 2, 128, 30816),
    ]:
        C_fb = torch.full((4, N), -99.0, device="cuda", dtype=torch.bfloat16)
        launch("bf16_gemm", entry, (gx, 1, 1), (blk, 1, 1),
               [A_fb, W_fb, C_fb, ("i32", 4), ("i32", N), ("i32", 768)], smem=smem)
        assert int((C_fb.view(torch.uint16) != ref_fb.view(torch.uint16)).sum().item()) == 0


def test_lm_head_int4_g128_argmax_all():
    torch.manual_seed(202607)
    V, H = 1027, 2560
    W_bf16 = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.03
    W_i4 = torch.empty(V, H // 2, device="cuda", dtype=torch.uint8)
    S_bf16 = torch.empty(V, H // 128, device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g128", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_bf16, W_i4, S_bf16, ("i32", V), ("i32", H)])

    Wf = W_bf16.float().cpu().view(V, H // 128, 128)
    s_ref = (Wf.abs().amax(dim=2) / 15.0).to(torch.bfloat16)
    torch.testing.assert_close(S_bf16.float().cpu(), s_ref.float(), atol=1e-6, rtol=1e-4)
    # Unpack exact GPU-packed W_i4 nibbles so reference matches exact quantized weights
    w_u32 = W_i4.cpu().view(torch.int32).view(V, H // 8)
    qs = []
    for p in range(4):
        q_e = (w_u32 >> (p * 4)) & 0xF
        q_o = (w_u32 >> (16 + p * 4)) & 0xF
        qs.append(q_e)
        qs.append(q_o)
    q_unpacked = torch.stack(qs, dim=-1).view(V, H // 128, 128).float()
    s_f = S_bf16.float().cpu()[:, :, None]
    W_deq = ((2.0 * q_unpacked - 15.0) * s_f).view(V, H)
    assert F.cosine_similarity(W_deq.flatten(), W_bf16.float().cpu().flatten(), dim=0).item() > 0.99

    for M, entry, gx in [
        (1, "lm_head_int4_g128_m1_argmax_part", 144),
        (2, "lm_head_int4_g128_m8_argmax_part", 144),
        (5, "lm_head_int4_g128_m8_argmax_part", 144),
        (8, "lm_head_int4_g128_m8_argmax_part", 144),
        (9, "lm_head_int4_g128_m16_argmax_part", 144),
        (16, "lm_head_int4_g128_m16_argmax_part", 144),
    ]:
        A = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 1.5
        pv = torch.full((M, gx), -1e30, device="cuda", dtype=torch.float32)
        pi = torch.full((M, gx), -1, device="cuda", dtype=torch.int32)
        out = torch.full((M,), -1, device="cuda", dtype=torch.int64)
        launch("lm_head_int8", entry, (gx, 1, 1), (256, 1, 1),
               [A, W_i4, S_bf16, pv, pi, ("i32", M), ("i32", V), ("i32", H)])
        launch("lm_head_int8", "lm_head_argmax_finalize", (M, 1, 1), (256, 1, 1),
               [pv, pi, out, ("i32", M), ("i32", gx)])
        ref_logits = A.float().cpu() @ W_deq.T
        assert torch.equal(out.cpu(), ref_logits.argmax(dim=1))
        torch.testing.assert_close(pv.max(dim=1).values.cpu(), ref_logits.max(dim=1).values, atol=2e-3, rtol=1e-3)

    # Fallback path (M=3 passed to m1 entry -> triggers fallback_w4a16_g128_argmax_part)
    A_fb = torch.randn(3, H, device="cuda", dtype=torch.bfloat16) * 1.5
    pv_fb = torch.full((3, 16), -1e30, device="cuda", dtype=torch.float32)
    pi_fb = torch.full((3, 16), -1, device="cuda", dtype=torch.int32)
    out_fb = torch.full((3,), -1, device="cuda", dtype=torch.int64)
    launch("lm_head_int8", "lm_head_int4_g128_m1_argmax_part", (16, 1, 1), (256, 1, 1),
           [A_fb, W_i4, S_bf16, pv_fb, pi_fb, ("i32", 3), ("i32", V), ("i32", H)])
    launch("lm_head_int8", "lm_head_argmax_finalize", (3, 1, 1), (256, 1, 1),
           [pv_fb, pi_fb, out_fb, ("i32", 3), ("i32", 16)])
    assert torch.equal(out_fb.cpu(), (A_fb.float().cpu() @ W_deq.T).argmax(dim=1))


def _unpack_g128_int4_ref(W_i4: torch.Tensor, S_bf16: torch.Tensor, V: int, H: int) -> torch.Tensor:
    w_u32 = W_i4.cpu().view(torch.int32).view(V, H // 8)
    qs = []
    for p in range(4):
        qs.append((w_u32 >> (p * 4)) & 0xF)
        qs.append((w_u32 >> (16 + p * 4)) & 0xF)
    q_unpacked = torch.stack(qs, dim=-1).view(V, H // 128, 128).float()
    return ((2.0 * q_unpacked - 15.0) * S_bf16.float().cpu()[:, :, None]).view(V, H)


def _run_top4(entry: str, A: torch.Tensor, W_i4: torch.Tensor, S_bf16: torch.Tensor, gx: int):
    M, H = A.shape
    V = W_i4.shape[0]
    pv = torch.full((M, gx, 4), -1e30, device="cuda", dtype=torch.float32)
    pi = torch.full((M, gx, 4), -1, device="cuda", dtype=torch.int32)
    pm = torch.full((M, gx), -1e30, device="cuda", dtype=torch.float32)
    ps = torch.full((M, gx), -1.0, device="cuda", dtype=torch.float32)
    out_ids = torch.full((M, 4), -1, device="cuda", dtype=torch.int64)
    out_probs = torch.full((M, 4), -1.0, device="cuda", dtype=torch.float32)
    launch("lm_head_int8", entry, (gx, 1, 1), (256, 1, 1),
           [A, W_i4, S_bf16, pv, pi, pm, ps, ("i32", M), ("i32", V), ("i32", H)])
    launch("lm_head_int8", "lm_head_top4_finalize", (M, 1, 1), (256, 1, 1),
           [pv, pi, pm, ps, out_ids, out_probs, ("i32", M), ("i32", gx)])
    return out_ids.cpu(), out_probs.cpu()


def _ref_top4_softmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Top-4 (ties broken by smallest index) + exact FP64 softmax probs."""
    M, V = logits.shape
    k = min(4, V)
    probs = torch.softmax(logits.double(), dim=-1).float()
    ids_list, probs_list = [], []
    for m in range(M):
        row = logits[m].tolist()
        order = sorted(range(V), key=lambda idx: (-row[idx], idx))[:k]
        r_ids = order + [0] * (4 - k)
        r_probs = [probs[m, idx].item() for idx in order] + [0.0] * (4 - k)
        ids_list.append(r_ids)
        probs_list.append(r_probs)
    return torch.tensor(ids_list, dtype=torch.int64), torch.tensor(probs_list, dtype=torch.float32)


def test_lm_head_int4_g128_top4_all():
    torch.manual_seed(202610)
    V, H = 1027, 2560
    W_bf16 = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.03
    W_i4 = torch.empty(V, H // 2, device="cuda", dtype=torch.uint8)
    S_bf16 = torch.empty(V, H // 128, device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g128", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_bf16, W_i4, S_bf16, ("i32", V), ("i32", H)])
    W_deq = _unpack_g128_int4_ref(W_i4, S_bf16, V, H)

    # 1. Standard shapes across m1, m8, m16
    for M, entry, gx in [
        (1, "lm_head_int4_g128_m1_top4_part", 144),
        (2, "lm_head_int4_g128_m8_top4_part", 144),
        (4, "lm_head_int4_g128_m8_top4_part", 144),
        (8, "lm_head_int4_g128_m8_top4_part", 144),
        (9, "lm_head_int4_g128_m16_top4_part", 144),
        (16, "lm_head_int4_g128_m16_top4_part", 144),
    ]:
        A = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 1.5
        got_ids, got_probs = _run_top4(entry, A, W_i4, S_bf16, gx)
        ref_logits = A.float().cpu() @ W_deq.T
        ref_ids, ref_probs = _ref_top4_softmax(ref_logits)
        assert torch.equal(got_ids, ref_ids), f"{entry} M={M} ids mismatch"
        assert torch.isfinite(got_probs).all()
        torch.testing.assert_close(got_probs, ref_probs, atol=2e-4, rtol=2e-3)

    # 2. Extreme logit scales (±60 and ±96) across m1 and m8:
    # (a) All-negative logits (~ -64) with 4 distinct leaders (~ -53..-60), plus flipped A for +60/+96
    W_neg_bf16 = torch.full((V, H), -0.025, device="cuda", dtype=torch.bfloat16)
    W_neg_bf16[17] = -0.021
    W_neg_bf16[513] = -0.022
    W_neg_bf16[901] = -0.023
    W_neg_bf16[42] = -0.0235
    W_neg_i4 = torch.empty(V, H // 2, device="cuda", dtype=torch.uint8)
    S_neg = torch.empty(V, H // 128, device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g128", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_neg_bf16, W_neg_i4, S_neg, ("i32", V), ("i32", H)])
    W_neg_deq = _unpack_g128_int4_ref(W_neg_i4, S_neg, V, H)

    # (b) Non-tied large positive logits (~ +60..+66) with 4 distinct leaders
    W_pos_bf16 = torch.full((V, H), 0.023, device="cuda", dtype=torch.bfloat16)
    W_pos_bf16[77] = 0.026
    W_pos_bf16[888] = 0.0255
    W_pos_bf16[333] = 0.025
    W_pos_bf16[12] = 0.0245
    W_pos_i4 = torch.empty(V, H // 2, device="cuda", dtype=torch.uint8)
    S_pos = torch.empty(V, H // 128, device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g128", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_pos_bf16, W_pos_i4, S_pos, ("i32", V), ("i32", H)])
    W_pos_deq = _unpack_g128_int4_ref(W_pos_i4, S_pos, V, H)

    for M, entry in [(1, "lm_head_int4_g128_m1_top4_part"), (4, "lm_head_int4_g128_m8_top4_part")]:
        A_neg = torch.ones(M, H, device="cuda", dtype=torch.bfloat16)
        if M > 1:
            A_neg[1] = -1.0  # all logits around +60!
            A_neg[2] = 1.5   # all logits around -96 (would underflow naive expf to 0/0=NaN!)
            A_neg[3] = -1.5  # all logits around +96 (would overflow naive expf to inf/inf=NaN!)
        got_ids, got_probs = _run_top4(entry, A_neg, W_neg_i4, S_neg, 144)
        ref_logits = A_neg.float().cpu() @ W_neg_deq.T
        assert ref_logits[0].max().item() < -50.0
        if M > 1:
            assert ref_logits[1].min().item() > 50.0
            assert ref_logits[2].max().item() < -75.0
            assert ref_logits[3].min().item() > 75.0
        ref_ids, ref_probs = _ref_top4_softmax(ref_logits)
        assert torch.isfinite(got_probs).all()
        assert torch.equal(got_ids, ref_ids)
        torch.testing.assert_close(got_probs, ref_probs, atol=2e-4, rtol=2e-3)

        A_pos = torch.ones(M, H, device="cuda", dtype=torch.bfloat16)
        got_ids_p, got_probs_p = _run_top4(entry, A_pos, W_pos_i4, S_pos, 144)
        ref_logits_p = A_pos.float().cpu() @ W_pos_deq.T
        assert ref_logits_p.min().item() > 55.0 and ref_logits_p.max().item() > 64.0
        ref_ids_p, ref_probs_p = _ref_top4_softmax(ref_logits_p)
        assert torch.isfinite(got_probs_p).all()
        assert torch.equal(got_ids_p, ref_ids_p)
        torch.testing.assert_close(got_probs_p, ref_probs_p, atol=2e-4, rtol=2e-3)

    # 3. Exact ties:
    # (a) A = 0 -> all V rows tie at 0.0 -> must return [0, 1, 2, 3] with prob 1/V
    for M, entry in [
        (1, "lm_head_int4_g128_m1_top4_part"),
        (4, "lm_head_int4_g128_m8_top4_part"),
        (9, "lm_head_int4_g128_m16_top4_part"),
    ]:
        A_zero = torch.zeros(M, H, device="cuda", dtype=torch.bfloat16)
        got_ids, got_probs = _run_top4(entry, A_zero, W_i4, S_bf16, 144)
        assert torch.equal(got_ids, torch.tensor([[0, 1, 2, 3]] * M, dtype=torch.int64))
        torch.testing.assert_close(got_probs, torch.full((M, 4), 1.0 / V), atol=1e-6, rtol=1e-5)

    # (b) 6-way exact tie at scattered rows across multiple CTAs/lanes -> smallest 4 indices win!
    W_tie_bf16 = torch.zeros(V, H, device="cuda", dtype=torch.bfloat16)
    tie_rows = [900, 100, 700, 200, 500, 300]
    for r in tie_rows:
        W_tie_bf16[r] = 0.01
    W_tie_i4 = torch.empty(V, H // 2, device="cuda", dtype=torch.uint8)
    S_tie = torch.empty(V, H // 128, device="cuda", dtype=torch.bfloat16)
    launch("lm_head_int8", "lm_head_quant_int4_g128", (min(_cdiv(V, 8), 1024), 1, 1), (256, 1, 1),
           [W_tie_bf16, W_tie_i4, S_tie, ("i32", V), ("i32", H)])
    W_tie_deq = _unpack_g128_int4_ref(W_tie_i4, S_tie, V, H)
    for M, entry in [(1, "lm_head_int4_g128_m1_top4_part"), (2, "lm_head_int4_g128_m8_top4_part")]:
        A_one = torch.ones(M, H, device="cuda", dtype=torch.bfloat16)
        got_ids, got_probs = _run_top4(entry, A_one, W_tie_i4, S_tie, 144)
        ref_ids, ref_probs = _ref_top4_softmax(A_one.float().cpu() @ W_tie_deq.T)
        assert torch.equal(got_ids, torch.tensor([[100, 200, 300, 500]] * M, dtype=torch.int64))
        assert torch.equal(got_ids, ref_ids)
        torch.testing.assert_close(got_probs, ref_probs, atol=2e-4, rtol=2e-3)

    # 4. Small V < 4 (sentinel handling: missing slots become id=0, prob=0.0f)
    for V_small in (1, 2, 3):
        for M_sm, entry_sm in [(1, "lm_head_int4_g128_m1_top4_part"), (2, "lm_head_int4_g128_m8_top4_part")]:
            A_sm = torch.randn(M_sm, H, device="cuda", dtype=torch.bfloat16)
            got_ids, got_probs = _run_top4(entry_sm, A_sm, W_i4[:V_small].contiguous(), S_bf16[:V_small].contiguous(), 16)
            ref_ids, ref_probs = _ref_top4_softmax(A_sm.float().cpu() @ W_deq[:V_small].T)
            assert torch.equal(got_ids, ref_ids)
            torch.testing.assert_close(got_probs, ref_probs, atol=2e-4, rtol=2e-3)
            for m_i in range(M_sm):
                assert got_probs[m_i, V_small:].tolist() == [0.0] * (4 - V_small)

    # 5. Fallback path (M=3 passed to m1 entry -> triggers fallback_w4a16_g128_top4_part)
    A_fb = torch.randn(3, H, device="cuda", dtype=torch.bfloat16) * 1.5
    got_ids_fb, got_probs_fb = _run_top4("lm_head_int4_g128_m1_top4_part", A_fb, W_i4, S_bf16, 16)
    ref_ids_fb, ref_probs_fb = _ref_top4_softmax(A_fb.float().cpu() @ W_deq.T)
    assert torch.equal(got_ids_fb, ref_ids_fb)
    torch.testing.assert_close(got_probs_fb, ref_probs_fb, atol=2e-4, rtol=2e-3)


def test_bf16_router_f32():
    torch.manual_seed(202608)
    N, K = 256, 2560
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
    for entry, m_list in [
        ("bf16_router_f32_n1_m1", [1]),
        ("bf16_router_f32_n1_m2", [2]),
        ("bf16_router_f32_n1_m4", [3, 4]),
        ("bf16_router_f32_n1_m8", [5, 7, 8]),
    ]:
        for M in m_list:
            A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
            C = torch.full((M, N), -99.0, device="cuda", dtype=torch.float32)
            launch("bf16_gemm", entry, (N, 1, 1), (160, 1, 1),
                   [A, W, C, ("i32", M), ("i32", N), ("i32", K)])
            ref = A.float().cpu() @ W.float().cpu().T
            torch.testing.assert_close(C.cpu(), ref, atol=2e-5, rtol=2e-5)
    # Fallback path (K=768 != 2560)
    W_fb = torch.randn(N, 768, device="cuda", dtype=torch.bfloat16) * 0.1
    A_fb = torch.randn(4, 768, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_fb = A_fb.float().cpu() @ W_fb.float().cpu().T
    for entry in ("bf16_router_f32_n1_m1", "bf16_router_f32_n1_m4"):
        C_fb = torch.full((4, N), -99.0, device="cuda", dtype=torch.float32)
        launch("bf16_gemm", entry, (N, 1, 1), (160, 1, 1),
               [A_fb, W_fb, C_fb, ("i32", 4), ("i32", N), ("i32", 768)])
        torch.testing.assert_close(C_fb.cpu(), ref_fb, atol=2e-5, rtol=2e-5)


def test_kda_wy_prefill_tc():
    """Verify single-kernel zero-workspace fused Chunkwise WY TF32 TC KDA prefill."""
    torch.manual_seed(202607)
    H, D, QKV = 32, 128, 12288
    STATE_BYTES = H * D * D * 4
    LINE_BYTES = STATE_BYTES + 3 * QKV * 2
    SMEM = 101248
    dev = torch.device("cuda")

    conv_w = torch.randn(QKV, 4, device=dev, dtype=torch.bfloat16) * 0.3
    A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(H * D, device=dev, dtype=torch.float32) * 0.3
    o_norm_w = torch.randn(D, device=dev, dtype=torch.bfloat16)
    kda_lines = torch.zeros(35, 16, device=dev, dtype=torch.int32)

    for T, start_pos, a_shift, dt_shift in [
        (1, 0, 0.0, 0.0),
        (9, 0, 0.0, 0.0),
        (16, 0, 0.0, 0.0),
        (33, 0, 0.0, 0.0),
        (73, 19, 0.0, 0.0),
        (128, 64, 0.0, 0.0),
        (128, 32, 1.5, 2.0),  # strong decay (g -> -5, would underflow in FP16)
    ]:
        qkvfg = torch.randn(T, 20480, device=dev, dtype=torch.bfloat16) * 0.3
        b_raw = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
        positions = torch.arange(start_pos, start_pos + T, device=dev, dtype=torch.int64)
        a_l = A_log + a_shift
        dt_b = dt_bias + dt_shift

        st_init = torch.zeros(LINE_BYTES, device=dev, dtype=torch.uint8)
        if start_pos > 0:
            st_init[:STATE_BYTES].view(torch.float32).copy_(torch.randn(H * D * D, device=dev) * 0.1)
            st_init[STATE_BYTES:].view(torch.bfloat16).copy_(torch.randn(3 * QKV, device=dev, dtype=torch.bfloat16) * 0.3)

        st_ref = st_init.clone()
        qkv_conv = torch.empty(T, QKV, device=dev, dtype=torch.bfloat16)
        o_ref = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
        launch("kda_ops", "kda_conv1d_prefill_vec", (12, _cdiv(T, 64), 1), (128, 1, 1),
               [qkvfg, conv_w, st_ref, kda_lines, positions, qkv_conv, ("i32", T), ("i32", 0), ("i32", 16)])
        launch("kda_ops", "kda_conv1d_prefill_save_hist", (12, 1, 1), (128, 1, 1),
               [qkvfg, st_ref, kda_lines, positions, ("i32", T), ("i32", 0), ("i32", 16)])
        launch("kda_ops", "kda_recurrent_prefill_qw8_fused", (32, 1, 1), (512, 1, 1),
               [qkv_conv, qkvfg, b_raw, a_l, dt_b, o_norm_w, st_ref, kda_lines, positions, o_ref,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)])
        S_ref = st_ref[:STATE_BYTES].view(torch.float32)
        H_ref = st_ref[STATE_BYTES:].view(torch.bfloat16)

        st_c = st_init.clone()
        o_c = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
        launch("kda_ops", "kda_wy_prefill_tc_tf32", (32, 1, 1), (512, 1, 1),
               [qkvfg, conv_w, b_raw, a_l, dt_b, o_norm_w, st_c, kda_lines, positions, o_c,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)],
               smem=SMEM)
        S_c = st_c[:STATE_BYTES].view(torch.float32)
        H_c = st_c[STATE_BYTES:].view(torch.bfloat16)
        assert (H_ref.view(torch.int16) != H_c.view(torch.int16)).sum().item() == 0, f"hist mismatch T={T}"
        rel_o = (o_ref.float() - o_c.float()).norm().item() / (o_ref.float().norm().item() + 1e-12)
        rel_s = (S_ref - S_c).norm().item() / (S_ref.norm().item() + 1e-12)
        max_s = (S_ref - S_c).abs().max().item()
        assert rel_o < 4e-4, f"T={T} pos={start_pos} rel_o={rel_o}"
        assert rel_s < 5e-6, f"T={T} pos={start_pos} rel_s={rel_s}"
        assert max_s < 5e-6, f"T={T} pos={start_pos} max_s={max_s}"


# ============================================================================
# 10. Optimized FP8 SM120 Scheduler/Fusion, MMA m16, Fused sh_gu SwiGLU, BF16 K-par
# ============================================================================

def test_fp8_sm120_scheduler_and_fused_norm_silu_quant():
    """Verify CUTLASS SM120 AlongN/AlongM + swizzle=4/8, row quant, prep_only, and fused norm/silu FP8 quant."""
    torch.manual_seed(202610)
    idx = json.loads(BUILD_INDEX.read_text())["modules"]["fp8_gemm_sm120"]
    entries = list(idx["entries"].keys())
    coop_entry = next(e for e in entries if "KernelCoop128" in e)
    ping_entry = next(e for e in entries if "KernelPing64" in e)
    lib = _cuda()
    lib.cuTensorMapEncodeTiled.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.cuTensorMapEncodeTiled.restype = ctypes.c_int

    def _tma(ptr, fmt, dims, strides, box, swizzle, l2):
        buf = (ctypes.c_uint8 * 128)()
        rk = len(dims)
        rc = lib.cuTensorMapEncodeTiled(
            ctypes.byref(buf), fmt, rk, ctypes.c_void_p(ptr),
            (ctypes.c_uint64 * rk)(*dims), (ctypes.c_uint64 * (rk - 1))(*strides),
            (ctypes.c_uint32 * rk)(*box), (ctypes.c_uint32 * rk)(*([1] * rk)),
            0, swizzle, l2, 0,
        )
        assert rc == 0, f"cuTensorMapEncodeTiled rc={rc}"
        return bytes(buf)

    # 1) Dual-output rms_norm_bf16_fp8_v2, add_rms_norm_bf16_fp8_v2, silu_mul_fp8_sm120_v2 (0 bit diffs)
    eps = 1e-6
    v0 = idx["abi"]["ping64"]
    sz = v0["sizeof"]
    dummy_ws = {
        "sw_f32": torch.empty(160 * 48, device="cuda", dtype=torch.float32),
        "problem_sizes": torch.empty(sz["problem_shape"], device="cuda", dtype=torch.uint8),
        "A_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
        "B_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
        "SFA_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
        "SFB_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
        "D_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
        "stride_A": torch.empty(sz["stride_a"], device="cuda", dtype=torch.uint8),
        "stride_B": torch.empty(sz["stride_b"], device="cuda", dtype=torch.uint8),
        "stride_D": torch.empty(sz["stride_d"], device="cuda", dtype=torch.uint8),
        "layout_SFA": torch.empty(sz["layout_sfa"], device="cuda", dtype=torch.uint8),
        "layout_SFB": torch.empty(sz["layout_sfb"], device="cuda", dtype=torch.uint8),
    }
    W_dum = torch.zeros(128, 6144, device="cuda", dtype=torch.uint8)
    S_dum = torch.full((1, 48), 127, device="cuda", dtype=torch.uint8)
    C_dum = torch.empty(67, 128, device="cuda", dtype=torch.bfloat16)

    for rows, H in ((17, 2560), (67, 2560), (19, 512)):
        x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.7
        d = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        y_ref, y_fus = torch.empty_like(x), torch.empty_like(x)
        aq_ref = torch.empty(rows, H, device="cuda", dtype=torch.uint8)
        sa_ref = torch.empty(H // 128, rows, device="cuda", dtype=torch.float32)
        aq_row, sa_row = torch.empty_like(aq_ref), torch.empty_like(sa_ref)
        aq_fus, sa_fus = torch.empty_like(aq_ref), torch.empty_like(sa_ref)

        launch("ops_basic", "rms_norm_bf16_v2", (rows, 1, 1), (256, 1, 1),
               [x, w, y_ref, ("i32", rows), ("i32", H), ("f32", eps)])
        launch("fp8_gemm_sm120", "fp8_quant_and_prep_sm120", (_cdiv(rows, 16), H // 128, 1), (256, 1, 1),
               [y_ref, W_dum, S_dum, C_dum, aq_ref, sa_ref, dummy_ws["sw_f32"], dummy_ws["problem_sizes"],
                dummy_ws["A_ptr"], dummy_ws["B_ptr"], dummy_ws["SFA_ptr"], dummy_ws["SFB_ptr"], dummy_ws["D_ptr"],
                dummy_ws["stride_A"], dummy_ws["stride_B"], dummy_ws["stride_D"], dummy_ws["layout_SFA"], dummy_ws["layout_SFB"],
                ("i32", rows), ("i32", 128), ("i32", H)])
        launch("fp8_gemm_sm120", "fp8_quant_and_prep_row_sm120", (rows, 1, 1), (256, 1, 1),
               [y_ref, W_dum, S_dum, C_dum, aq_row, sa_row, dummy_ws["sw_f32"], dummy_ws["problem_sizes"],
                dummy_ws["A_ptr"], dummy_ws["B_ptr"], dummy_ws["SFA_ptr"], dummy_ws["SFB_ptr"], dummy_ws["D_ptr"],
                dummy_ws["stride_A"], dummy_ws["stride_B"], dummy_ws["stride_D"], dummy_ws["layout_SFA"], dummy_ws["layout_SFB"],
                ("i32", rows), ("i32", 128), ("i32", H)])
        launch("ops_basic", "rms_norm_bf16_fp8_v2", (rows, 1, 1), (256, 1, 1),
               [x, w, y_fus, aq_fus, sa_fus, ("i32", rows), ("i32", H), ("f32", eps)])
        assert torch.equal(y_ref.view(torch.int16), y_fus.view(torch.int16))
        assert torch.equal(aq_ref, aq_row) and torch.equal(sa_ref, sa_row)
        assert torch.equal(aq_ref, aq_fus) and torch.equal(sa_ref, sa_fus)

        # add_rms_norm_bf16_fp8_v2
        r_ref, r_fus = x.clone(), x.clone()
        n_ref, n_fus = torch.empty_like(x), torch.empty_like(x)
        launch("ops_basic", "add_rms_norm_bf16_v2", (rows, 1, 1), (256, 1, 1),
               [r_ref, d, w, n_ref, ("i32", rows), ("i32", H), ("f32", eps)])
        launch("fp8_gemm_sm120", "fp8_quant_and_prep_row_sm120", (rows, 1, 1), (256, 1, 1),
               [n_ref, W_dum, S_dum, C_dum, aq_ref, sa_ref, dummy_ws["sw_f32"], dummy_ws["problem_sizes"],
                dummy_ws["A_ptr"], dummy_ws["B_ptr"], dummy_ws["SFA_ptr"], dummy_ws["SFB_ptr"], dummy_ws["D_ptr"],
                dummy_ws["stride_A"], dummy_ws["stride_B"], dummy_ws["stride_D"], dummy_ws["layout_SFA"], dummy_ws["layout_SFB"],
                ("i32", rows), ("i32", 128), ("i32", H)])
        launch("ops_basic", "add_rms_norm_bf16_fp8_v2", (rows, 1, 1), (256, 1, 1),
               [r_fus, d, w, n_fus, aq_fus, sa_fus, ("i32", rows), ("i32", H), ("f32", eps)])
        assert torch.equal(r_ref.view(torch.int16), r_fus.view(torch.int16))
        assert torch.equal(n_ref.view(torch.int16), n_fus.view(torch.int16))
        assert torch.equal(aq_ref, aq_fus) and torch.equal(sa_ref, sa_fus)

    # silu_mul_fp8_sm120_v2 (shared inter=768 clamped + dense inter=6144 unclamped)
    for inter, blk, gy, lim in ((768, 96, 1, 5.0), (6144, 128, 6, 0.0)):
        rows = 37
        gu = torch.randn(rows, 2 * inter, device="cuda", dtype=torch.bfloat16) * 2.5
        act = torch.empty(rows, inter, device="cuda", dtype=torch.bfloat16)
        aq_ref = torch.empty(rows, inter, device="cuda", dtype=torch.uint8)
        sa_ref = torch.empty(inter // 128, rows, device="cuda", dtype=torch.float32)
        aq_fus, sa_fus = torch.empty_like(aq_ref), torch.empty_like(sa_ref)
        launch("ops_basic", "silu_mul_bf16_v2", (rows, _cdiv(inter // 8, 128), 1), (128, 1, 1),
               [gu, act, ("i32", rows), ("i32", inter), ("f32", lim)])
        launch("fp8_gemm_sm120", "fp8_quant_and_prep_row_sm120", (rows, 1, 1), (256, 1, 1),
               [act, W_dum, S_dum, C_dum, aq_ref, sa_ref, dummy_ws["sw_f32"], dummy_ws["problem_sizes"],
                dummy_ws["A_ptr"], dummy_ws["B_ptr"], dummy_ws["SFA_ptr"], dummy_ws["SFB_ptr"], dummy_ws["D_ptr"],
                dummy_ws["stride_A"], dummy_ws["stride_B"], dummy_ws["stride_D"], dummy_ws["layout_SFA"], dummy_ws["layout_SFB"],
                ("i32", rows), ("i32", 128), ("i32", inter)])
        launch("ops_basic", "silu_mul_fp8_sm120_v2", (rows, gy, 1), (blk, 1, 1),
               [gu, aq_fus, sa_fus, ("i32", rows), ("i32", inter), ("f32", lim)])
        assert torch.equal(aq_ref, aq_fus) and torch.equal(sa_ref, sa_fus)

    # 2) CUTLASS SM120 AlongM & AlongN + swizzle=4,8 + fp8_prep_only_sm120 (including non-multiple-of-128 M & swizzle-padded N)
    for M, N, K in ((67, 512, 512), (256, 1536, 768)):
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        W = (torch.randn(N, K, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        S = torch.randint(116, 123, (N // 128, K // 128), device="cuda", dtype=torch.uint8)
        AQ = torch.empty(M, K, device="cuda", dtype=torch.float8_e4m3fn)
        SA = torch.empty(K // 128, M, device="cuda", dtype=torch.float32)
        S_f32 = (2.0 ** (S.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        ref = (A.float().cpu() @ (W.float() * S_f32).cpu().T).to(torch.bfloat16)

        for vkey, ventry, rast, swiz in [
            ("coop128", coop_entry, "M", 4),
            ("coop128", coop_entry, "M", 8),
            ("coop128", coop_entry, "N", 4),
            ("ping64", ping_entry, "N", 4),
            ("ping64", ping_entry, "N", 8),
        ]:
            v = idx["abi"][vkey]
            ws = {
                "sw_f32": torch.empty((N // 128) * (K // 128), device="cuda", dtype=torch.float32),
                "problem_sizes": torch.empty(sz["problem_shape"], device="cuda", dtype=torch.uint8),
                "A_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "B_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "SFA_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "SFB_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "D_ptr": torch.empty(1, device="cuda", dtype=torch.int64),
                "stride_A": torch.empty(sz["stride_a"], device="cuda", dtype=torch.uint8),
                "stride_B": torch.empty(sz["stride_b"], device="cuda", dtype=torch.uint8),
                "stride_D": torch.empty(sz["stride_d"], device="cuda", dtype=torch.uint8),
                "layout_SFA": torch.empty(sz["layout_sfa"], device="cuda", dtype=torch.uint8),
                "layout_SFB": torch.empty(sz["layout_sfb"], device="cuda", dtype=torch.uint8),
                "epi_ws": torch.empty(v["epi_ws_bytes"], device="cuda", dtype=torch.uint8),
                "main_ws": torch.empty(v["main_ws_bytes"], device="cuda", dtype=torch.uint8),
            }
            C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
            launch("fp8_gemm_sm120", "fp8_quant_and_prep_row_sm120", (M, 1, 1), (256, 1, 1),
                   [A, W, S, C, AQ, SA, ws["sw_f32"], ws["problem_sizes"],
                    ws["A_ptr"], ws["B_ptr"], ws["SFA_ptr"], ws["SFB_ptr"], ws["D_ptr"],
                    ws["stride_A"], ws["stride_B"], ws["stride_D"], ws["layout_SFA"], ws["layout_SFB"],
                    ("i32", M), ("i32", N), ("i32", K)])
            # Exercise fp8_prep_only_sm120 overwriting descriptors cleanly
            ws["sw_f32"].zero_()
            launch("fp8_gemm_sm120", "fp8_prep_only_sm120", (1, 1, 1), (128, 1, 1),
                   [W, S, C, AQ, SA, ws["sw_f32"], ws["problem_sizes"],
                    ws["A_ptr"], ws["B_ptr"], ws["SFA_ptr"], ws["SFB_ptr"], ws["D_ptr"],
                    ws["stride_A"], ws["stride_B"], ws["stride_D"], ws["layout_SFA"], ws["layout_SFB"],
                    ("i32", M), ("i32", N), ("i32", K)])
            abi = v["abi"]
            off = abi["offsets"]
            tm = int(v["tile_m"])
            sm_cnt = int(v["sm_count"])
            rast_val = int(abi["raster_along_n"] if rast == "N" else abi["raster_along_m"])
            buf = bytearray(abi["bytes"])
            for fk, wk in [
                ("problem_shapes", "problem_sizes"), ("scheduler_problem_shapes", "problem_sizes"),
                ("ptr_A", "A_ptr"), ("dA", "stride_A"), ("ptr_B", "B_ptr"), ("dB", "stride_B"),
                ("ptr_SFA", "SFA_ptr"), ("layout_SFA", "layout_SFA"),
                ("ptr_SFB", "SFB_ptr"), ("layout_SFB", "layout_SFB"),
                ("ptr_D", "D_ptr"), ("dD", "stride_D"),
                ("mainloop_tensormaps", "main_ws"), ("epilogue_tensormaps", "epi_ws"),
            ]:
                o = off[fk]
                buf[o:o + 8] = int(ws[wk].data_ptr()).to_bytes(8, "little")
            buf[off["hw_info_sm_count"]:off["hw_info_sm_count"] + 4] = sm_cnt.to_bytes(4, "little", signed=True)
            buf[off["scheduler_blocks_across_problem"]:off["scheduler_blocks_across_problem"] + 8] = sm_cnt.to_bytes(8, "little")
            buf[off["scheduler_max_swizzle_size"]:off["scheduler_max_swizzle_size"] + 4] = int(swiz).to_bytes(4, "little", signed=True)
            buf[off["scheduler_raster_order"]:off["scheduler_raster_order"] + 4] = rast_val.to_bytes(4, "little", signed=True)
            buf[off["tma_load_a"]:off["tma_load_a"] + 128] = _tma(W.data_ptr(), 0, [128, 128], [128], [128, tm], 3, 2)
            buf[off["tma_load_b"]:off["tma_load_b"] + 128] = _tma(W.data_ptr(), 0, [128, 128], [128], [128, 128], 3, 2)
            buf[off["tma_store_d"]:off["tma_store_d"] + 128] = _tma(W.data_ptr(), 9, [128, tm], [256], [32, 64], 2, 2)
            c_param = (ctypes.c_uint8 * len(buf))(*buf)
            fn, _ = _get_func("fp8_gemm_sm120", ventry)
            smem = int(v["shared_mem"])
            if smem > 49152:
                assert lib.cuFuncSetAttribute(fn, 8, smem) == 0
            ptrs = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(c_param), ctypes.c_void_p))
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            gx, gy = (1, sm_cnt) if rast == "N" else (sm_cnt, 1)
            rc = lib.cuLaunchKernel(fn, gx, gy, 1, int(v["max_threads"]), 1, 1, smem, stream, ptrs, None)
            assert rc == 0, f"cuLaunchKernel({vkey} {rast} sw{swiz}) rc={rc}"
            torch.cuda.synchronize()
            cos = F.cosine_similarity(C.float().cpu().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.998, f"CUTLASS {vkey} {rast} sw{swiz} {M}x{N}x{K} cos={cos}"


def test_fp8_mma_m16_and_sh_gu_swiglu():
    """Verify fp8_block128_mma_m16_{n8,n16} and fused fp8_sh_gu_swiglu (M=1..32 + limits + fallback)."""
    torch.manual_seed(202611)
    # 1) W8A16 MMA m16_n8 & m16_n16
    N, K = 512, 768
    W = (torch.randn(N, K, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    S = torch.randint(116, 123, (N // 128, K // 128), device="cuda", dtype=torch.uint8)
    S_f32 = (2.0 ** (S.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    W_ref = (W.float() * S_f32).cpu()
    for M, entry, gx in [
        (8, "fp8_block128_mma_m16_n8_bf16", _cdiv(N, 8)),
        (13, "fp8_block128_mma_m16_n8_bf16", _cdiv(N, 8)),
        (16, "fp8_block128_mma_m16_n8_bf16", _cdiv(N, 8)),
        (11, "fp8_block128_mma_m16_n16_bf16", _cdiv(N, 16)),
        (16, "fp8_block128_mma_m16_n16_bf16", _cdiv(N, 16)),
    ]:
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
        launch("fp8_gemv", entry, (gx, 1, 1), (128, 1, 1),
               [A, W, S, C, ("i32", M), ("i32", N), ("i32", K)])
        ref = (A.float().cpu() @ W_ref.T).to(torch.bfloat16)
        cos = F.cosine_similarity(C.float().cpu().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9998, f"{entry} M={M} cos={cos}"
        torch.testing.assert_close(C.float().cpu(), ref.float(), atol=6e-2, rtol=2e-2)

    # 2) Fused fp8_sh_gu_swiglu across M=1..32 (bit-exact for M<=8, high-cos for MMA M=9..32) + limits 0/5/7
    inter, K_sh = 768, 2560
    N_sh = 2 * inter
    W_sh = (torch.randn(N_sh, K_sh, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    S_sh = torch.randint(116, 123, (N_sh // 128, K_sh // 128), device="cuda", dtype=torch.uint8)
    for M, entry, gx, is_mma in [
        (1, "fp8_sh_gu_swiglu_m1_bf16", inter // 4, False),
        (2, "fp8_sh_gu_swiglu_m2_bf16", inter // 4, False),
        (3, "fp8_sh_gu_swiglu_var8_bf16", inter // 4, False),
        (4, "fp8_sh_gu_swiglu_m4_bf16", inter // 4, False),
        (7, "fp8_sh_gu_swiglu_var8_bf16", inter // 4, False),
        (8, "fp8_sh_gu_swiglu_m8_bf16", inter // 4, False),
        (9, "fp8_sh_gu_swiglu_mma_m16_bf16", inter // 8, True),
        (16, "fp8_sh_gu_swiglu_mma_m16_bf16", inter // 8, True),
        (17, "fp8_sh_gu_swiglu_mma_m32_bf16", inter // 8, True),
        (32, "fp8_sh_gu_swiglu_mma_m32_bf16", inter // 8, True),
    ]:
        A = torch.randn(M, K_sh, device="cuda", dtype=torch.bfloat16) * 0.5
        GU_ref = torch.empty(M, N_sh, device="cuda", dtype=torch.bfloat16)
        launch("fp8_gemv", "fp8_block128_gemv_bf16", (_cdiv(N_sh, 8), _cdiv(M, 8), 1), (256, 1, 1),
               [A, W_sh, S_sh, GU_ref, ("i32", M), ("i32", N_sh), ("i32", K_sh)])
        for lim in (0.0, 5.0, 7.0):
            C_ref = torch.empty(M, inter, device="cuda", dtype=torch.bfloat16)
            launch("ops_basic", "silu_mul_bf16_v2", (M, _cdiv(inter // 8, 128), 1), (128, 1, 1),
                   [GU_ref, C_ref, ("i32", M), ("i32", inter), ("f32", lim)])
            C_fus = torch.full((M, inter), -99.0, device="cuda", dtype=torch.bfloat16)
            launch("fp8_gemv", entry, (gx, 1, 1), (128, 1, 1),
                   [A, W_sh, S_sh, C_fus, ("i32", M), ("i32", inter), ("i32", K_sh), ("f32", lim)])
            if not is_mma:
                diffs = int((C_ref.view(torch.uint16) != C_fus.view(torch.uint16)).sum().item())
                assert diffs == 0, f"{entry} M={M} lim={lim} bit_diffs={diffs}"
            else:
                cos = F.cosine_similarity(C_fus.float().cpu().flatten(), C_ref.float().cpu().flatten(), dim=0).item()
                assert cos > 0.9998, f"{entry} M={M} lim={lim} cos={cos}"

    # Fallback path (non-multiple-of-128 inter=192, K=320)
    inter_fb, K_fb = 192, 320
    A_fb = torch.randn(4, K_fb, device="cuda", dtype=torch.bfloat16) * 0.5
    W_fb = (torch.randn(2 * inter_fb, K_fb, device="cuda") * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    S_fb = torch.randint(116, 123, (_cdiv(2 * inter_fb, 128), _cdiv(K_fb, 128)), device="cuda", dtype=torch.uint8)
    C_fb_ref = torch.empty(4, inter_fb, device="cuda", dtype=torch.bfloat16)
    GU_fb = torch.empty(4, 2 * inter_fb, device="cuda", dtype=torch.bfloat16)
    S_fb_f = (2.0 ** (S_fb.float() - 127.0)).repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:2 * inter_fb, :K_fb]
    gu_cpu = (A_fb.float().cpu() @ (W_fb.float() * S_fb_f).cpu().T).to(torch.bfloat16)
    GU_fb.copy_(gu_cpu)
    launch("ops_basic", "silu_mul_bf16_v2", (4, _cdiv(inter_fb // 8, 128), 1), (128, 1, 1),
           [GU_fb, C_fb_ref, ("i32", 4), ("i32", inter_fb), ("f32", 5.0)])
    for entry, gx in [("fp8_sh_gu_swiglu_m4_bf16", _cdiv(inter_fb, 4)), ("fp8_sh_gu_swiglu_mma_m16_bf16", _cdiv(inter_fb, 8))]:
        C_fb = torch.full((4, inter_fb), -99.0, device="cuda", dtype=torch.bfloat16)
        launch("fp8_gemv", entry, (gx, 1, 1), (128, 1, 1),
               [A_fb, W_fb, S_fb, C_fb, ("i32", 4), ("i32", inter_fb), ("i32", K_fb), ("f32", 5.0)])
        cos = F.cosine_similarity(C_fb.float().cpu().flatten(), C_fb_ref.float().cpu().flatten(), dim=0).item()
        assert cos > 0.9998, f"fallback {entry} cos={cos}"


def test_bf16_smalln_kpar_and_mma():
    """Verify K-parallel zero-SMEM BF16 32x2560 scalar and direct-register MMA kernels."""
    torch.manual_seed(202612)
    N, K = 32, 2560
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.1
    for entry, gx, blk, m_list in [
        ("bf16_smalln_bf16_n1_m1", N, 160, [1]),
        ("bf16_smalln_bf16_n1_m2", N, 160, [2]),
        ("bf16_smalln_bf16_n1_m4", N, 160, [3, 4]),
        ("bf16_smalln_bf16_n1_m8", N, 160, [5, 8]),
        ("bf16_smalln_bf16_n1_m16", N, 160, [9, 16]),
        ("bf16_smalln_bf16_n1_m32", N, 160, [17, 32]),
        ("bf16_kpar_mma_n1_m8", N, 256, [4, 5, 8]),
        ("bf16_kpar_mma_n1_m16", N, 256, [9, 13, 16]),
        ("bf16_kpar_mma_n2_m16", N // 2, 256, [9, 13, 16]),
        ("bf16_kpar_mma_n4_m32", N // 4, 256, [17, 32]),
    ]:
        for M in m_list:
            A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
            C = torch.full((M, N), -99.0, device="cuda", dtype=torch.bfloat16)
            launch("bf16_gemm", entry, (gx, 1, 1), (blk, 1, 1),
                   [A, W, C, ("i32", M), ("i32", N), ("i32", K)])
            ref = (A.float().cpu() @ W.float().cpu().T).to(torch.bfloat16)
            torch.testing.assert_close(C.float().cpu(), ref.float(), atol=2e-2, rtol=2e-2)

    # Fallback paths (K=768 != 2560)
    W_fb = torch.randn(N, 768, device="cuda", dtype=torch.bfloat16) * 0.1
    A_fb = torch.randn(5, 768, device="cuda", dtype=torch.bfloat16) * 0.5
    ref_fb = (A_fb.float().cpu() @ W_fb.float().cpu().T).to(torch.bfloat16)
    for entry, gx, blk in [
        ("bf16_smalln_bf16_n1_m4", N, 160),
        ("bf16_kpar_mma_n1_m8", N, 256),
        ("bf16_kpar_mma_n2_m16", N // 2, 256),
    ]:
        C_fb = torch.full((5, N), -99.0, device="cuda", dtype=torch.bfloat16)
        launch("bf16_gemm", entry, (gx, 1, 1), (blk, 1, 1),
               [A_fb, W_fb, C_fb, ("i32", 5), ("i32", N), ("i32", 768)])
        torch.testing.assert_close(C_fb.float().cpu(), ref_fb.float(), atol=2e-2, rtol=2e-2)


def test_kda_fused_b_decode_verify():
    """Verify fused kda.b inside kda_decode_fused_b and kda_verify_fused_b (seqs=1,2,4,8; rows=2,4)."""
    torch.manual_seed(202612)
    max_seqs = 8
    H_in = 2560
    line_bytes = 2170880
    eps = 1e-6
    dev = torch.device("cuda")

    conv_w = torch.randn(12288, 4, device=dev, dtype=torch.bfloat16) * 0.25
    b_w = torch.randn(32, H_in, device=dev, dtype=torch.bfloat16) * 0.08
    A_log = torch.randn(32, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(4096, device=dev, dtype=torch.float32) * 0.5
    o_norm_w = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
    lines = torch.zeros(35, max_seqs, device=dev, dtype=torch.int32)
    for s in range(max_seqs):
        lines[0, s] = (s * 3 + 1) % max_seqs  # non-trivial line mapping

    def _rand_state():
        st = torch.empty(max_seqs * line_bytes, device=dev, dtype=torch.uint8)
        for s in range(max_seqs):
            base = s * line_bytes
            st[base:base + 2097152].view(torch.float32).copy_(
                torch.randn(32 * 128 * 128, device=dev, dtype=torch.float32) * 0.1
            )
            st[base + 2097152:base + line_bytes].view(torch.bfloat16).copy_(
                torch.randn(3 * 12288, device=dev, dtype=torch.bfloat16) * 0.4
            )
        return st

    # 1) Decode fused_b for seqs in (1, 2, 4, 8)
    for seqs in (1, 2, 4, 8):
        h_norm = torch.randn(seqs, H_in, device=dev, dtype=torch.bfloat16) * 0.5
        qkvfg = torch.randn(seqs, 20480, device=dev, dtype=torch.bfloat16) * 0.4
        b_ref = (h_norm.float() @ b_w.float().T).to(torch.bfloat16)

        st_ref = _rand_state()
        st_new = st_ref.clone()
        o_ref = torch.empty(seqs, 4096, device=dev, dtype=torch.bfloat16)
        o_new = torch.empty(seqs, 4096, device=dev, dtype=torch.bfloat16)

        launch("kda_ops", "kda_decode_fused", (32, seqs, 1), (256, 1, 1),
               [qkvfg, conv_w, b_ref, A_log, dt_bias, o_norm_w, st_ref, lines, o_ref,
                ("i32", seqs), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
        launch("kda_ops", "kda_decode_fused_b", (32, seqs, 1), (256, 1, 1),
               [qkvfg, conv_w, h_norm, b_w, A_log, dt_bias, o_norm_w, st_new, lines, o_new,
                ("i32", seqs), ("i32", 0), ("i32", max_seqs), ("f32", eps)])

        max_o = (o_ref.float() - o_new.float()).abs().max().item()
        max_s = max(
            (st_ref[s * line_bytes:s * line_bytes + 2097152].view(torch.float32) -
             st_new[s * line_bytes:s * line_bytes + 2097152].view(torch.float32)).abs().max().item()
            for s in range(max_seqs)
        )
        assert max_o < 1e-3, f"decode_fused_b seqs={seqs} max_o={max_o}"
        assert max_s < 1e-4, f"decode_fused_b seqs={seqs} max_s={max_s}"
        # Conv1d history must be bit-identical
        for s in range(max_seqs):
            h_diff = (st_ref[s * line_bytes + 2097152:(s + 1) * line_bytes] !=
                      st_new[s * line_bytes + 2097152:(s + 1) * line_bytes]).sum().item()
            assert h_diff == 0, f"decode_fused_b seqs={seqs} s={s} hist_diff={h_diff}"

    # 2) Verify fused_b + commit for seqs in (1, 2, 4, 8) and rows in (2, 4)
    for rows in (2, 4):
        for seqs in (1, 2, 4, 8):
            h_norm = torch.randn(seqs * rows, H_in, device=dev, dtype=torch.bfloat16) * 0.5
            qkvfg = torch.randn(seqs * rows, 20480, device=dev, dtype=torch.bfloat16) * 0.4
            b_ref = (h_norm.float() @ b_w.float().T).to(torch.bfloat16)
            nacc = torch.tensor([(s % rows) + 1 for s in range(seqs)], device=dev, dtype=torch.int32)

            st_ref = _rand_state()
            st_new = st_ref.clone()
            conv_raw_ref = torch.empty(1, max_seqs, rows, 12288, device=dev, dtype=torch.bfloat16)
            conv_raw_new = torch.empty_like(conv_raw_ref)
            rep_ref = torch.empty(1, max_seqs, rows - 1, 32, 388, device=dev, dtype=torch.float32)
            rep_new = torch.empty_like(rep_ref)
            o_ref = torch.empty(seqs * rows, 4096, device=dev, dtype=torch.bfloat16)
            o_new = torch.empty(seqs * rows, 4096, device=dev, dtype=torch.bfloat16)

            launch("kda_ops", "kda_verify_fused", (32, seqs, 1), (256, 1, 1),
                   [qkvfg, conv_w, b_ref, A_log, dt_bias, o_norm_w, st_ref, lines, conv_raw_ref, rep_ref, o_ref,
                    ("i32", seqs), ("i32", rows), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
            launch("kda_ops", "kda_conv1d_commit_vec", (12, seqs, 1), (128, 1, 1),
                   [conv_raw_ref, st_ref, lines, nacc, ("i32", seqs), ("i32", rows), ("i32", max_seqs)])
            launch("kda_ops", "kda_state_commit_replay", (32, seqs, 1), (256, 1, 1),
                   [rep_ref, st_ref, lines, nacc, ("i32", seqs), ("i32", rows), ("i32", max_seqs)])

            launch("kda_ops", "kda_verify_fused_b", (32, seqs, 1), (256, 1, 1),
                   [qkvfg, conv_w, h_norm, b_w, A_log, dt_bias, o_norm_w, st_new, lines, conv_raw_new, rep_new, o_new,
                    ("i32", seqs), ("i32", rows), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
            launch("kda_ops", "kda_conv1d_commit_vec", (12, seqs, 1), (128, 1, 1),
                   [conv_raw_new, st_new, lines, nacc, ("i32", seqs), ("i32", rows), ("i32", max_seqs)])
            launch("kda_ops", "kda_state_commit_replay", (32, seqs, 1), (256, 1, 1),
                   [rep_new, st_new, lines, nacc, ("i32", seqs), ("i32", rows), ("i32", max_seqs)])

            max_o = (o_ref.float() - o_new.float()).abs().max().item()
            max_s = max(
                (st_ref[s * line_bytes:s * line_bytes + 2097152].view(torch.float32) -
                 st_new[s * line_bytes:s * line_bytes + 2097152].view(torch.float32)).abs().max().item()
                for s in range(max_seqs)
            )
            assert max_o < 1e-3, f"verify_fused_b rows={rows} seqs={seqs} max_o={max_o}"
            assert max_s < 1e-4, f"verify_fused_b rows={rows} seqs={seqs} max_s={max_s}"
            assert (conv_raw_ref[:, :seqs].view(torch.int16) != conv_raw_new[:, :seqs].view(torch.int16)).sum().item() == 0
            for s in range(max_seqs):
                h_diff = (st_ref[s * line_bytes + 2097152:(s + 1) * line_bytes] !=
                          st_new[s * line_bytes + 2097152:(s + 1) * line_bytes]).sum().item()
                assert h_diff == 0, f"verify_fused_b rows={rows} seqs={seqs} s={s} hist_diff={h_diff}"


def test_kda_wy_prefill_bf16_tc():
    """Verify BF16 TC chunkwise WY prefill across T=1..4096, pos_offset>=0, and strong decay (g->-5)."""
    torch.manual_seed(202608)
    dev = torch.device("cuda")
    H, D, QKV = 32, 128, 12288
    STATE_BYTES = H * D * D * 4
    LINE_BYTES = STATE_BYTES + 3 * QKV * 2
    SMEM = 99200

    conv_w = torch.randn(QKV, 4, device=dev, dtype=torch.bfloat16) * 0.3
    A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(H * D, device=dev, dtype=torch.float32) * 0.3
    o_norm_w = torch.randn(D, device=dev, dtype=torch.bfloat16)
    kda_lines = torch.zeros(35, 16, device=dev, dtype=torch.int32)

    for T, start_pos, a_shift, dt_shift in [
        (1, 0, 0.0, 0.0),
        (33, 0, 0.0, 0.0),
        (34, 19, 0.0, 0.0),
        (512, 0, 0.0, 0.0),
        (1024, 64, 1.5, 2.0),  # strong decay (g -> -5, tests 8-bit BF16 exponent stability)
        (2048, 0, 0.0, 0.0),
        (4096, 0, 0.0, 0.0),
    ]:
        qkvfg = torch.randn(T, 20480, device=dev, dtype=torch.bfloat16) * 0.3
        b_raw = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
        positions = torch.arange(start_pos, start_pos + T, device=dev, dtype=torch.int64)
        a_l = A_log + a_shift
        dt_b = dt_bias + dt_shift

        st_init = torch.zeros(LINE_BYTES, device=dev, dtype=torch.uint8)
        if start_pos > 0:
            st_init[:STATE_BYTES].view(torch.float32).copy_(torch.randn(H * D * D, device=dev) * 0.1)
            st_init[STATE_BYTES:].view(torch.bfloat16).copy_(torch.randn(3 * QKV, device=dev, dtype=torch.bfloat16) * 0.3)

        st_ref = st_init.clone()
        qkv_conv = torch.empty(T, QKV, device=dev, dtype=torch.bfloat16)
        o_ref = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
        launch("kda_ops", "kda_conv1d_prefill_vec", (12, _cdiv(T, 64), 1), (128, 1, 1),
               [qkvfg, conv_w, st_ref, kda_lines, positions, qkv_conv, ("i32", T), ("i32", 0), ("i32", 16)])
        launch("kda_ops", "kda_conv1d_prefill_save_hist", (12, 1, 1), (128, 1, 1),
               [qkvfg, st_ref, kda_lines, positions, ("i32", T), ("i32", 0), ("i32", 16)])
        launch("kda_ops", "kda_recurrent_prefill_qw8_fused", (32, 1, 1), (512, 1, 1),
               [qkv_conv, qkvfg, b_raw, a_l, dt_b, o_norm_w, st_ref, kda_lines, positions, o_ref,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)])
        S_ref = st_ref[:STATE_BYTES].view(torch.float32)
        H_ref = st_ref[STATE_BYTES:].view(torch.bfloat16)

        st_c = st_init.clone()
        o_c = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
        launch("kda_ops", "kda_wy_prefill_bf16_tc", (32, 1, 1), (512, 1, 1),
               [qkvfg, conv_w, b_raw, a_l, dt_b, o_norm_w, st_c, kda_lines, positions, o_c,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)],
               smem=SMEM)
        S_c = st_c[:STATE_BYTES].view(torch.float32)
        H_c = st_c[STATE_BYTES:].view(torch.bfloat16)
        assert not torch.isnan(o_c).any() and not torch.isnan(S_c).any()
        assert (H_ref.view(torch.int16) != H_c.view(torch.int16)).sum().item() == 0, f"hist mismatch T={T}"
        rel_o = (o_ref.float() - o_c.float()).norm().item() / (o_ref.float().norm().item() + 1e-12)
        rel_s = (S_ref - S_c).norm().item() / (S_ref.norm().item() + 1e-12)
        max_s = (S_ref - S_c).abs().max().item()
        assert rel_o < 6e-3, f"T={T} pos={start_pos} rel_o={rel_o}"
        assert rel_s < 4e-3, f"T={T} pos={start_pos} rel_s={rel_s}"
        assert max_s < 1.5e-3, f"T={T} pos={start_pos} max_s={max_s}"


def test_kda_wy_prefill_bf16_tc_fp8():
    """Verify bit-exact (0 bit diffs) fused SM120 1x128 FP8 quant epilogue in kda_wy_prefill_bf16_tc_fp8."""
    torch.manual_seed(202614)
    dev = torch.device("cuda")
    H, D, QKV = 32, 128, 12288
    K = H * D  # 4096
    STATE_BYTES = H * D * D * 4
    LINE_BYTES = STATE_BYTES + 3 * QKV * 2
    SMEM = 99200

    idx = json.loads(BUILD_INDEX.read_text())["modules"]["fp8_gemm_sm120"]
    sz = idx["abi"]["ping64"]["sizeof"]
    dummy_ws = {
        "sw_f32": torch.empty(20 * 32, device=dev, dtype=torch.float32),
        "problem_sizes": torch.empty(sz["problem_shape"], device=dev, dtype=torch.uint8),
        "A_ptr": torch.empty(1, device=dev, dtype=torch.int64),
        "B_ptr": torch.empty(1, device=dev, dtype=torch.int64),
        "SFA_ptr": torch.empty(1, device=dev, dtype=torch.int64),
        "SFB_ptr": torch.empty(1, device=dev, dtype=torch.int64),
        "D_ptr": torch.empty(1, device=dev, dtype=torch.int64),
        "stride_A": torch.empty(sz["stride_a"], device=dev, dtype=torch.uint8),
        "stride_B": torch.empty(sz["stride_b"], device=dev, dtype=torch.uint8),
        "stride_D": torch.empty(sz["stride_d"], device=dev, dtype=torch.uint8),
        "layout_SFA": torch.empty(sz["layout_sfa"], device=dev, dtype=torch.uint8),
        "layout_SFB": torch.empty(sz["layout_sfb"], device=dev, dtype=torch.uint8),
    }
    W_dum = torch.zeros(128, K, device=dev, dtype=torch.uint8)
    S_dum = torch.full((1, H), 127, device=dev, dtype=torch.uint8)
    C_dum = torch.empty(4096, 128, device=dev, dtype=torch.bfloat16)

    conv_w = torch.randn(QKV, 4, device=dev, dtype=torch.bfloat16) * 0.3
    A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(K, device=dev, dtype=torch.float32) * 0.3
    o_norm_w = torch.randn(D, device=dev, dtype=torch.bfloat16)
    kda_lines = torch.zeros(35, 16, device=dev, dtype=torch.int32)

    for T, start_pos, a_shift, dt_shift, zero_ow in [
        (1, 0, 0.0, 0.0, False),
        (33, 0, 0.0, 0.0, True),   # all-zero output tests 1e-12 amax floor
        (34, 19, 0.0, 0.0, False),
        (512, 0, 0.0, 0.0, False),
        (1024, 64, 1.5, 2.0, False),
        (2048, 0, 0.0, 0.0, False),
        (4096, 0, 0.0, 0.0, False),
    ]:
        qkvfg = torch.randn(T, 20480, device=dev, dtype=torch.bfloat16) * 0.3
        b_raw = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
        positions = torch.arange(start_pos, start_pos + T, device=dev, dtype=torch.int64)
        a_l = A_log + a_shift
        dt_b = dt_bias + dt_shift
        ow = torch.zeros_like(o_norm_w) if zero_ow else o_norm_w

        st_init = torch.zeros(LINE_BYTES, device=dev, dtype=torch.uint8)
        if start_pos > 0:
            st_init[:STATE_BYTES].view(torch.float32).copy_(torch.randn(H * D * D, device=dev) * 0.1)
            st_init[STATE_BYTES:].view(torch.bfloat16).copy_(torch.randn(3 * QKV, device=dev, dtype=torch.bfloat16) * 0.3)

        # Reference: unfused kda_wy_prefill_bf16_tc -> fp8_quant_and_prep_row_sm120
        st_ref = st_init.clone()
        o_ref = torch.empty(T, K, device=dev, dtype=torch.bfloat16)
        aq_ref = torch.empty(T, K, device=dev, dtype=torch.uint8)
        sa_ref = torch.empty(H, T, device=dev, dtype=torch.float32)
        launch("kda_ops", "kda_wy_prefill_bf16_tc", (32, 1, 1), (512, 1, 1),
               [qkvfg, conv_w, b_raw, a_l, dt_b, ow, st_ref, kda_lines, positions, o_ref,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)], smem=SMEM)
        launch("fp8_gemm_sm120", "fp8_quant_and_prep_row_sm120", (T, 1, 1), (256, 1, 1),
               [o_ref, W_dum, S_dum, C_dum, aq_ref, sa_ref, dummy_ws["sw_f32"], dummy_ws["problem_sizes"],
                dummy_ws["A_ptr"], dummy_ws["B_ptr"], dummy_ws["SFA_ptr"], dummy_ws["SFB_ptr"], dummy_ws["D_ptr"],
                dummy_ws["stride_A"], dummy_ws["stride_B"], dummy_ws["stride_D"], dummy_ws["layout_SFA"], dummy_ws["layout_SFB"],
                ("i32", T), ("i32", 128), ("i32", K)])

        # Fused: kda_wy_prefill_bf16_tc_fp8
        st_fus = st_init.clone()
        aq_fus = torch.empty_like(aq_ref)
        sa_fus = torch.empty_like(sa_ref)
        launch("kda_ops", "kda_wy_prefill_bf16_tc_fp8", (32, 1, 1), (512, 1, 1),
               [qkvfg, conv_w, b_raw, a_l, dt_b, ow, st_fus, kda_lines, positions, aq_fus, sa_fus,
                ("i32", T), ("i32", 0), ("i32", 16), ("f32", 1e-6)], smem=SMEM)

        assert torch.equal(aq_ref, aq_fus), f"aq bit mismatch T={T} zero_ow={zero_ow}"
        assert torch.equal(sa_ref.view(torch.int32), sa_fus.view(torch.int32)), f"sa bit mismatch T={T} zero_ow={zero_ow}"
        assert torch.equal(st_ref, st_fus), f"state/hist bit mismatch T={T} zero_ow={zero_ow}"


# ============================================================================
# Low-Bit Weight Compression Kernels (lowbit_gemv.cu)
# ============================================================================


def _lowbit_ref_fp6_e2m3_table() -> torch.Tensor:
    vals = []
    for c in range(64):
        s = (c >> 5) & 1
        e = (c >> 3) & 3
        m = c & 7
        v = (m / 8.0) if e == 0 else ((2.0 ** (e - 1)) * (1.0 + m / 8.0))
        vals.append(-v if s else v)
    return torch.tensor(vals, dtype=torch.float32)


def _lowbit_ref_fp6_e3m2_table() -> torch.Tensor:
    vals = []
    for c in range(64):
        s = (c >> 5) & 1
        e = (c >> 2) & 7
        m = c & 3
        v = (m / 16.0) if e == 0 else ((2.0 ** (e - 3)) * (1.0 + m / 4.0))
        vals.append(-v if s else v)
    return torch.tensor(vals, dtype=torch.float32)


def _lowbit_make_fp8_block128_weights(N: int, K: int, seed: int = 0, device: str = "cuda"):
    """Create realistic FP8 E4M3 + UE8M0 block-128 weights and their exact FP32 value."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f32 = torch.randn((N, K), generator=gen, dtype=torch.float32) * 0.35
    nb = (N + 127) // 128
    kb = (K + 127) // 128
    s_exp = torch.randint(115, 130, (nb, kb), generator=gen, dtype=torch.uint8)
    s_f32 = torch.pow(2.0, s_exp.to(torch.float32) - 127.0)
    w_fp8_f32 = torch.empty((N, K), dtype=torch.float32)
    w_fp8_u8 = torch.empty((N, K), dtype=torch.uint8)
    for bi in range(nb):
        r0, r1 = bi * 128, min((bi + 1) * 128, N)
        for bj in range(kb):
            c0, c1 = bj * 128, min((bj + 1) * 128, K)
            blk = (w_f32[r0:r1, c0:c1] / s_f32[bi, bj]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            w_fp8_u8[r0:r1, c0:c1] = blk.view(torch.uint8)
            w_fp8_f32[r0:r1, c0:c1] = blk.to(torch.float32) * s_f32[bi, bj]
    return w_fp8_u8.to(device), s_exp.to(device), w_fp8_f32.to(device)


def _lowbit_unpack_w4_interleaved_cpu(w_u8: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Unpack [N, K/2] uint8 interleaved nibbles -> [N, K] int32 in 0..15."""
    words = w_u8.cpu().view(N, K // 8, 4).numpy().view("<u4").reshape(N, K // 8)
    t = torch.from_numpy(words.astype("int64"))
    out = torch.empty((N, K), dtype=torch.int64)
    for p in range(4):
        out[:, 2 * p :: 8] = (t >> (4 * p)) & 0xF
        out[:, 2 * p + 1 :: 8] = (t >> (16 + 4 * p)) & 0xF
    return out.to(torch.int32)


def _lowbit_unpack_w6_planar_cpu(w_u8: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Unpack Row-Level Split Bit-Planar [N, K*3/4] uint8 -> [N, K] int32 in 0..63."""
    w_mat = w_u8.cpu().view(N, (K * 3) // 4)
    lo4 = _lowbit_unpack_w4_interleaved_cpu(w_mat[:, : K // 2].contiguous(), N, K)
    hi_bytes = w_mat[:, K // 2 :].contiguous()
    words = hi_bytes.view(N, K // 16, 4).numpy().view("<u4").reshape(N, K // 16)
    t = torch.from_numpy(words.astype("int64"))
    hi2 = torch.empty((N, K), dtype=torch.int64)
    for p in range(8):
        hi2[:, 2 * p :: 16] = (t >> (2 * p)) & 0x3
        hi2[:, 2 * p + 1 :: 16] = (t >> (16 + 2 * p)) & 0x3
    return lo4 | (hi2.to(torch.int32) << 4)


def _lowbit_dequant_derived_cpu(mode: str, W: torch.Tensor, S: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Exact CPU dequantization of any derived lowbit tensor into FP64 [N, K]."""
    if mode in ("w4_g128s", "w4_g64s"):
        G = 128 if "128" in mode else 64
        q = _lowbit_unpack_w4_interleaved_cpu(W, N, K).to(torch.float64)
        s = S.cpu().to(torch.float64).repeat_interleave(G, dim=1)
        return (2.0 * q - 15.0) * s
    if mode in ("w4_g128a", "w4_g64a"):
        G = 128 if "128" in mode else 64
        q = _lowbit_unpack_w4_interleaved_cpu(W, N, K).to(torch.float64)
        sz = S.cpu().view(torch.bfloat16).view(N, K // G, 2).to(torch.float64)
        sc = sz[:, :, 0].repeat_interleave(G, dim=1)
        zp = sz[:, :, 1].repeat_interleave(G, dim=1)
        return q * sc + zp
    if mode == "w6_int6_g128":
        q = _lowbit_unpack_w6_planar_cpu(W, N, K).to(torch.float64)
        s = S.cpu().to(torch.float64).repeat_interleave(128, dim=1)
        return (2.0 * q - 63.0) * s
    if mode == "w6_fp6_e2m3_g128":
        q = _lowbit_unpack_w6_planar_cpu(W, N, K).long()
        tbl = _lowbit_ref_fp6_e2m3_table().to(torch.float64)
        s = S.cpu().to(torch.float64).repeat_interleave(128, dim=1)
        return tbl[q] * s
    if mode == "w6_fp6_e3m2_g128":
        q = _lowbit_unpack_w6_planar_cpu(W, N, K).long()
        tbl = _lowbit_ref_fp6_e3m2_table().to(torch.float64)
        s = S.cpu().to(torch.float64).repeat_interleave(128, dim=1)
        return tbl[q] * s
    raise ValueError(mode)


def _lowbit_ref_bailing_swiglu_bf16(gate_f64: torch.Tensor, up_f64: torch.Tensor, limit: float) -> torch.Tensor:
    g = gate_f64.to(torch.bfloat16).to(torch.float32)
    u = up_f64.to(torch.bfloat16).to(torch.float32)
    g = g * torch.sigmoid(g)
    if limit > 0.0:
        g = torch.minimum(g, torch.tensor(limit))
        u = torch.clamp(u, -limit, limit)
    return (g * u).to(torch.bfloat16)


def _lowbit_derive_tensor(mode: str, W_fp8: torch.Tensor, S_fp8: torch.Tensor, N: int, K: int, clip_mse: int = 0):
    derive_map = {
        "w4_g128s": ("fp8_to_int4_g128_sym", K // 2, (N, K // 128), torch.bfloat16),
        "w4_g64s": ("fp8_to_int4_g64_sym", K // 2, (N, K // 64), torch.bfloat16),
        "w4_g128a": ("fp8_to_int4_g128_asym", K // 2, (N, K // 128), torch.int32),
        "w4_g64a": ("fp8_to_int4_g64_asym", K // 2, (N, K // 64), torch.int32),
        "w6_int6_g128": ("fp8_to_int6_g128_sym", (K * 3) // 4, (N, K // 128), torch.bfloat16),
        "w6_fp6_e2m3_g128": ("fp8_to_fp6_e2m3_g128", (K * 3) // 4, (N, K // 128), torch.bfloat16),
        "w6_fp6_e3m2_g128": ("fp8_to_fp6_e3m2_g128", (K * 3) // 4, (N, K // 128), torch.bfloat16),
    }
    entry, row_b, s_shape, s_dtype = derive_map[mode]
    out_W = torch.empty((N, row_b), dtype=torch.uint8, device="cuda")
    out_S = torch.empty(s_shape, dtype=s_dtype, device="cuda")
    gx = min(_cdiv(N, 8), 1024)
    launch("lowbit_gemv", entry, (gx, 1, 1), (256, 1, 1),
           [W_fp8, S_fp8, out_W, out_S, ("i32", N), ("i32", K), ("i32", clip_mse)])
    return out_W, out_S


def _lowbit_assert_close(got: torch.Tensor, ref: torch.Tensor, rel_tol: float = 1.5e-2, abs_tol: float = 5e-2, msg: str = ""):
    g = got.cpu().to(torch.float64)
    r = ref.cpu().to(torch.float64)
    max_abs = (g - r).abs().max().item()
    rel_l2 = ((g - r).norm() / (r.norm() + 1e-12)).item()
    assert rel_l2 < rel_tol or max_abs < abs_tol, f"{msg} max_abs={max_abs:.5g} rel_l2={rel_l2:.5g}"


def test_lowbit_fp6_lut_bit_exact():
    for entry, ref_fn in [
        ("debug_decode_fp6_e2m3_lut", _lowbit_ref_fp6_e2m3_table),
        ("debug_decode_fp6_e3m2_lut", _lowbit_ref_fp6_e3m2_table),
    ]:
        out = torch.empty(64, dtype=torch.bfloat16, device="cuda")
        launch("lowbit_gemv", entry, (1, 1, 1), (32, 1, 1), [out])
        got = out.cpu().to(torch.float32)
        ref = ref_fn()
        assert torch.equal(got, ref), f"{entry} mismatch: max_diff={(got - ref).abs().max()}"


@pytest.mark.parametrize("mode", [
    "w4_g128s", "w4_g64s", "w4_g128a", "w4_g64a",
    "w6_int6_g128", "w6_fp6_e2m3_g128", "w6_fp6_e3m2_g128",
])
@pytest.mark.parametrize("clip_mse", [0, 1])
def test_lowbit_gemv_and_mma_all_modes(mode: str, clip_mse: int):
    for N, K in [(256, 768), (512, 2560), (13, 256)]:
        W_fp8, S_fp8, W_fp32 = _lowbit_make_fp8_block128_weights(N, K, seed=101 + clip_mse)
        W_q, S_q = _lowbit_derive_tensor(mode, W_fp8, S_fp8, N, K, clip_mse=clip_mse)
        W_deq = _lowbit_dequant_derived_cpu(mode, W_q, S_q, N, K)

        snr = 10.0 * math.log10(
            (W_fp32.cpu().double().pow(2).sum().item() + 1e-12)
            / ((W_deq - W_fp32.cpu().double()).pow(2).sum().item() + 1e-12)
        )
        min_snr = 17.0 if mode.startswith("w4") else (24.0 if "e3m2" in mode else 29.0)
        assert snr > min_snr, f"{mode} clip={clip_mse} ({N},{K}) low SNR={snr:.2f} dB"

        for M in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 32):
            A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
            C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            if M in (1, 2, 4):
                entry = f"{mode}_gemv_m{M}_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 8), 1, 1), (256, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M == 8:
                entry = f"{mode}_gemv_m8_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M < 8:
                entry = f"{mode}_gemv_var8_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 8), 1, 1), (256, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M <= 16:
                entry = f"{mode}_mma_m16_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            else:
                entry = f"{mode}_mma_m32_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            ref = (A.cpu().double() @ W_deq.T).to(torch.bfloat16)
            _lowbit_assert_close(C, ref, rel_tol=1.5e-2, msg=f"{entry} clip={clip_mse} M={M} ({N},{K})")
            if M in (16, 32):
                entry_n8 = f"{mode}_mma_m{M}_n8_bf16"
                C_n8 = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
                launch("lowbit_gemv", entry_n8, (_cdiv(N, 8), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C_n8, ("i32", M), ("i32", N), ("i32", K)])
                _lowbit_assert_close(C_n8, ref, rel_tol=1.5e-2, msg=f"{entry_n8} clip={clip_mse} M={M} ({N},{K})")


@pytest.mark.parametrize("mode", ["w6_fp6_e2m3_g128", "w6_int6_g128"])
def test_lowbit_w6_model_shapes(mode: str):
    """Verify exact model K dimensions (768, 2560, 4096, 6144) across all small-M W6 buckets."""
    for N, K in [(256, 768), (256, 2560), (256, 4096), (256, 6144)]:
        W_fp8, S_fp8, _ = _lowbit_make_fp8_block128_weights(N, K, seed=701 + K)
        W_q, S_q = _lowbit_derive_tensor(mode, W_fp8, S_fp8, N, K, clip_mse=0)
        W_deq = _lowbit_dequant_derived_cpu(mode, W_q, S_q, N, K)
        for M in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 32):
            A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
            C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            if M in (1, 2, 4):
                entry = f"{mode}_gemv_m{M}_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 8), 1, 1), (256, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M == 8:
                entry = f"{mode}_gemv_m8_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M < 8:
                entry = f"{mode}_gemv_var8_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 8), 1, 1), (256, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            elif M <= 16:
                entry = f"{mode}_mma_m16_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            else:
                entry = f"{mode}_mma_m32_bf16"
                launch("lowbit_gemv", entry, (_cdiv(N, 16), 1, 1), (128, 1, 1),
                       [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            ref = (A.cpu().double() @ W_deq.T).to(torch.bfloat16)
            _lowbit_assert_close(C, ref, rel_tol=1.5e-2, msg=f"{entry} M={M} ({N},{K})")


def test_lowbit_v8_and_soa3_variants():
    N, K = 512, 2560
    W_fp8, S_fp8, _ = _lowbit_make_fp8_block128_weights(N, K, seed=77)
    for mode in ("w4_g128s", "w6_int6_g128"):
        W_q, S_q = _lowbit_derive_tensor(mode, W_fp8, S_fp8, N, K, clip_mse=0)
        W_deq = _lowbit_dequant_derived_cpu(mode, W_q, S_q, N, K)
        for M in (1, 4, 8):
            A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
            C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            launch("lowbit_gemv", f"{mode}_v8_gemv_m{M}_bf16", (_cdiv(N, 8), 1, 1), (64, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", N), ("i32", K)])
            ref = (A.cpu().double() @ W_deq.T).to(torch.bfloat16)
            _lowbit_assert_close(C, ref, msg=f"{mode}_v8 M={M}")
    W_p, S_p = _lowbit_derive_tensor("w6_int6_g128", W_fp8, S_fp8, N, K, clip_mse=0)
    W_soa = torch.empty((N, (K * 3) // 4), dtype=torch.uint8, device="cuda")
    S_soa = torch.empty((N, K // 128), dtype=torch.bfloat16, device="cuda")
    launch("lowbit_gemv", "fp8_to_int6_g128_soa3", (_cdiv(N, 8), 1, 1), (256, 1, 1),
           [W_fp8, S_fp8, W_soa, S_soa, ("i32", N), ("i32", K), ("i32", 0)])
    W_deq = _lowbit_dequant_derived_cpu("w6_int6_g128", W_p, S_p, N, K)
    for M in (1, 4, 8):
        A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
        C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        launch("lowbit_gemv", f"w6_int6_g128_soa3_gemv_m{M}_bf16", (_cdiv(N, 8), 1, 1), (256, 1, 1),
               [A, W_soa, S_soa, C, ("i32", M), ("i32", N), ("i32", K)])
        ref = (A.cpu().double() @ W_deq.T).to(torch.bfloat16)
        _lowbit_assert_close(C, ref, msg=f"soa3 M={M}")


@pytest.mark.parametrize("mode", [
    "w4_g128s", "w4_g64s", "w4_g128a", "w4_g64a",
    "w6_int6_g128", "w6_fp6_e2m3_g128", "w6_fp6_e3m2_g128",
])
@pytest.mark.parametrize("limit", [0.0, 4.0])
def test_lowbit_sh_gu_swiglu(mode: str, limit: float):
    inter, K = 768, 2560
    W_fp8, S_fp8, _ = _lowbit_make_fp8_block128_weights(2 * inter, K, seed=303)
    W_q, S_q = _lowbit_derive_tensor(mode, W_fp8, S_fp8, 2 * inter, K, clip_mse=0)
    W_deq = _lowbit_dequant_derived_cpu(mode, W_q, S_q, 2 * inter, K)
    Wg, Wu = W_deq[:inter], W_deq[inter:]

    for M in (1, 2, 3, 4, 7, 8, 9, 16, 17, 32):
        A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
        C = torch.empty((M, inter), dtype=torch.bfloat16, device="cuda")
        if M in (1, 2, 4):
            entry = f"{mode}_sh_gu_swiglu_m{M}_bf16"
            launch("lowbit_gemv", entry, (_cdiv(inter, 4), 1, 1), (128, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", inter), ("i32", K), ("f32", float(limit))])
        elif M == 8:
            entry = f"{mode}_sh_gu_swiglu_m8_bf16"
            launch("lowbit_gemv", entry, (_cdiv(inter, 8), 1, 1), (256, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", inter), ("i32", K), ("f32", float(limit))])
        elif M < 8:
            entry = f"{mode}_sh_gu_swiglu_var8_bf16"
            launch("lowbit_gemv", entry, (_cdiv(inter, 4), 1, 1), (128, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", inter), ("i32", K), ("f32", float(limit))])
        elif M <= 16:
            entry = f"{mode}_sh_gu_swiglu_mma_m16_bf16"
            launch("lowbit_gemv", entry, (_cdiv(inter, 8), 1, 1), (256, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", inter), ("i32", K), ("f32", float(limit))])
        else:
            entry = f"{mode}_sh_gu_swiglu_mma_m32_bf16"
            launch("lowbit_gemv", entry, (_cdiv(inter, 8), 1, 1), (256, 1, 1),
                   [A, W_q, S_q, C, ("i32", M), ("i32", inter), ("i32", K), ("f32", float(limit))])
        ref = _lowbit_ref_bailing_swiglu_bf16(A.cpu().double() @ Wg.T, A.cpu().double() @ Wu.T, limit)
        _lowbit_assert_close(C, ref, rel_tol=2.0e-2, msg=f"{entry} limit={limit} M={M}")


@pytest.mark.parametrize("suite,w4_mode,w6_fmt,w4_name,w6_name", [
    ("mixed_qkvfg_i4s_i6",         0, 0, "w4_g128s", "w6_int6_g128"),
    ("mixed_qkvfg_i4s_fp6e2m3",    0, 1, "w4_g128s", "w6_fp6_e2m3_g128"),
    ("mixed_qkvfg_i4g64s_fp6e2m3", 1, 1, "w4_g64s",  "w6_fp6_e2m3_g128"),
    ("mixed_qkvfg_i4g64a_i6",      3, 0, "w4_g64a",  "w6_int6_g128"),
    ("mixed_qkvfg_i4g64a_fp6e2m3", 3, 1, "w4_g64a",  "w6_fp6_e2m3_g128"),
    ("mixed_qkvfg_i4a_i6",         2, 0, "w4_g128a", "w6_int6_g128"),
    ("mixed_qkvfg_i4a_fp6e2m3",    2, 1, "w4_g128a", "w6_fp6_e2m3_g128"),
])
@pytest.mark.parametrize("bitmask", [0x00, 0x1F, 0x14, 0x17])
def test_lowbit_mixed_qkvfg(suite: str, w4_mode: int, w6_fmt: int, w4_name: str, w6_name: str, bitmask: int):
    block_rows, K = 512, 2560
    N_total = 5 * block_rows
    W_fp8, S_fp8, _ = _lowbit_make_fp8_block128_weights(N_total, K, seed=505 + bitmask)

    n4 = bin(bitmask).count("1")
    n6 = 5 - n4
    w4_g = 64 if w4_mode in (1, 3) else 128
    w4_s_dtype = torch.int32 if w4_mode in (2, 3) else torch.bfloat16
    W4 = torch.empty((max(1, n4 * block_rows), K // 2), dtype=torch.uint8, device="cuda")
    S4 = torch.empty((max(1, n4 * block_rows), K // w4_g), dtype=w4_s_dtype, device="cuda")
    W6 = torch.empty((max(1, n6 * block_rows), (K * 3) // 4), dtype=torch.uint8, device="cuda")
    S6 = torch.empty((max(1, n6 * block_rows), K // 128), dtype=torch.bfloat16, device="cuda")

    gx_d = min(_cdiv(N_total, 8), 1024)
    launch(
        "lowbit_gemv", "fp8_to_mixed_qkvfg", (gx_d, 1, 1), (256, 1, 1),
        [W_fp8, S_fp8, W4, S4, W6, S6, ("i32", block_rows), ("i32", K),
         ("u32", bitmask), ("i32", w4_mode), ("i32", w6_fmt), ("i32", 1)],
    )

    W4_deq = _lowbit_dequant_derived_cpu(w4_name, W4, S4, n4 * block_rows, K) if n4 > 0 else None
    W6_deq = _lowbit_dequant_derived_cpu(w6_name, W6, S6, n6 * block_rows, K) if n6 > 0 else None
    W_ref = torch.empty((N_total, K), dtype=torch.float64)
    c4 = c6 = 0
    for sub in range(5):
        r0, r1 = sub * block_rows, (sub + 1) * block_rows
        if (bitmask >> sub) & 1:
            W_ref[r0:r1] = W4_deq[c4 * block_rows : (c4 + 1) * block_rows]
            c4 += 1
        else:
            W_ref[r0:r1] = W6_deq[c6 * block_rows : (c6 + 1) * block_rows]
            c6 += 1

    for M in (1, 2, 3, 4, 8, 16, 32):
        A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
        C = torch.empty((M, N_total), dtype=torch.bfloat16, device="cuda")
        if M in (1, 2, 4):
            entry = f"{suite}_m{M}_bf16"
            launch("lowbit_gemv", entry, (N_total // 8, 1, 1), (256, 1, 1),
                   [A, W4, S4, W6, S6, C, ("i32", M), ("i32", block_rows), ("i32", K), ("u32", bitmask)])
        elif M == 8:
            entry = f"{suite}_m8_bf16"
            launch("lowbit_gemv", entry, (N_total // 16, 1, 1), (128, 1, 1),
                   [A, W4, S4, W6, S6, C, ("i32", M), ("i32", block_rows), ("i32", K), ("u32", bitmask)])
        elif M < 8:
            entry = f"{suite}_var8_bf16"
            launch("lowbit_gemv", entry, (N_total // 8, 1, 1), (256, 1, 1),
                   [A, W4, S4, W6, S6, C, ("i32", M), ("i32", block_rows), ("i32", K), ("u32", bitmask)])
        elif M <= 16:
            entry = f"{suite}_mma_m16_bf16"
            launch("lowbit_gemv", entry, (N_total // 16, 1, 1), (128, 1, 1),
                   [A, W4, S4, W6, S6, C, ("i32", M), ("i32", block_rows), ("i32", K), ("u32", bitmask)])
        else:
            entry = f"{suite}_mma_m32_bf16"
            launch("lowbit_gemv", entry, (N_total // 16, 1, 1), (128, 1, 1),
                   [A, W4, S4, W6, S6, C, ("i32", M), ("i32", block_rows), ("i32", K), ("u32", bitmask)])
        ref = (A.cpu().double() @ W_ref.T).to(torch.bfloat16)
        _lowbit_assert_close(C, ref, rel_tol=1.5e-2, msg=f"{entry} mask=0x{bitmask:02x} M={M}")


def test_lowbit_lm_head_int6_g128():
    N, K = 4096, 2560
    W_bf16 = (torch.randn((N, K), dtype=torch.float32) * 0.25).to(torch.bfloat16).cuda()
    W6 = torch.empty((N, (K * 3) // 4), dtype=torch.uint8, device="cuda")
    S6 = torch.empty((N, K // 128), dtype=torch.bfloat16, device="cuda")
    launch("lowbit_gemv", "bf16_to_int6_g128_sym", (min(N // 8, 1024), 1, 1), (256, 1, 1),
           [W_bf16, W6, S6, ("i32", N), ("i32", K), ("i32", 0)])
    W_deq = _lowbit_dequant_derived_cpu("w6_int6_g128", W6, S6, N, K)

    cases = [
        (1, "lm_head_int6_g128_m1_f32", 144),
        (1, "lm_head_int6_g128_m8_f32", 96),
        (2, "lm_head_int6_g128_m8_f32", 96),
        (4, "lm_head_int6_g128_m8_f32", 96),
        (8, "lm_head_int6_g128_m8_f32", 96),
        (13, "lm_head_int6_g128_m16_f32", 96),
        (16, "lm_head_int6_g128_m16_f32", 96),
        (25, "lm_head_int6_g128_m32_f32", 96),
        (32, "lm_head_int6_g128_m32_f32", 96),
        (45, "lm_head_int6_g128_m64_f32", 96),
        (64, "lm_head_int6_g128_m64_f32", 96),
        (72, "lm_head_int6_g128_m64_f32", 96),
    ]
    for M, entry, gx in cases:
        A = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
        C = torch.empty((M, N), dtype=torch.float32, device="cuda")
        launch("lowbit_gemv", entry, (gx, 1, 1), (256, 1, 1),
               [A, W6, S6, C, ("i32", M), ("i32", N), ("i32", K)])
        ref = (A.cpu().double() @ W_deq.T).to(torch.float32)
        _lowbit_assert_close(C, ref, rel_tol=1e-3, abs_tol=1e-2, msg=f"{entry} M={M}")


# ============================================================================
# 10. M = 4 Dynamic Speculative Tree Kernels (MLA, KDA, MTP Sampling & Commit)
# ============================================================================

def _pack_tree4_topo(p1: int, p2: int, p3: int) -> int:
    assert p1 == 0 and p2 in (0, 1) and p3 in (0, 1, 2)
    p = [0, p1, p2, p3]
    d = [0, 0, 0, 0]
    m = [0x1, 0, 0, 0]
    for i in range(1, 4):
        d[i] = d[p[i]] + 1
        m[i] = m[p[i]] | (1 << i)
    parents = (p[0] & 3) | ((p[1] & 3) << 2) | ((p[2] & 3) << 4) | ((p[3] & 3) << 6)
    masks = (m[0] & 0xF) | ((m[1] & 0xF) << 4) | ((m[2] & 0xF) << 8) | ((m[3] & 0xF) << 12)
    depths = (d[0] & 3) | ((d[1] & 3) << 2) | ((d[2] & 3) << 4) | ((d[3] & 3) << 6)
    return parents | (masks << 8) | (depths << 24)


def _tree4_root_path(parents: list[int], node: int) -> list[int]:
    path = [node]
    cur = node
    while cur != 0:
        cur = parents[cur]
        path.append(cur)
    path.reverse()
    return path


def test_mla_tree4_verify_and_compact():
    """Verify M=4 tree MLA attention + KV compaction across all 6 topologies and 16-token page boundaries."""
    torch.manual_seed(202620)
    dev = torch.device("cuda")
    PAGE = 16
    LAYERS = 8
    SLOT_BYTES = 672
    PAGE_LAYER_BYTES = PAGE * SLOT_BYTES
    PAGE_TOTAL_BYTES = LAYERS * PAGE_LAYER_BYTES
    eps = 1e-6

    all_topos = [
        ("deep_chain", (0, 1, 2)),
        ("mid_fork",   (0, 1, 1)),
        ("root_fork",  (0, 1, 0)),
        ("main_ext",   (0, 0, 1)),
        ("alt_ext",    (0, 0, 2)),
        ("fan3",       (0, 0, 0)),
    ]

    kv_norm_w = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.3 + 1.0
    kv_b_w = torch.randn(32, 256, 512, device=dev, dtype=torch.bfloat16) * 0.08

    # Part A: End-to-end MLA tree verify (q_absorb_rope + kv_cache + split_tc_m64_tree4 + reduce)
    # against sequential rows=1 decode path along every node's true ancestor path,
    # including 16-token page boundary crossings P in {14, 15, 30, 31, 63} and mixed seqs=4 batches!
    batch_configs = [
        # (seqs, P_list, topo_indices, num_splits)
        (4, [14, 15, 30, 31], [0, 1, 2, 5], 6),
        (4, [63, 15, 30, 14], [3, 4, 0, 5], 6),
        (1, [31], [4], 24),
        (1, [14], [5], 24),
        (1, [0],  [2], 24),
    ]
    for seqs, P_list, topo_idxs, sp in batch_configs:
        max_p = max(P_list) + 4
        max_blocks = max(8, _cdiv(max_p, PAGE) + 2)
        total_pages = seqs * max_blocks
        kv_base = torch.zeros(total_pages * PAGE_TOTAL_BYTES, device=dev, dtype=torch.uint8)
        # Non-contiguous shuffled page mapping per seq
        perm = torch.randperm(total_pages, device=dev, dtype=torch.int32)
        bt = perm.view(seqs, max_blocks).contiguous()

        # Populate exact FP8 prefix KV [0 .. P-1] for each seq across layer mla_idx=3
        mla_idx = 3
        for s in range(seqs):
            P = P_list[s]
            if P > 0:
                kv_a_pre = torch.randn(P, 576, device=dev, dtype=torch.bfloat16) * 0.5
                pos_pre = torch.arange(P, device=dev, dtype=torch.int64)
                slots_pre = torch.tensor(
                    [int(bt[s, p // PAGE].item()) * PAGE + (p % PAGE) for p in range(P)],
                    device=dev, dtype=torch.int64,
                )
                launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (P, 1, 1), (256, 1, 1),
                       [kv_a_pre, kv_norm_w, pos_pre, slots_pre, kv_base, ("i32", P), ("i32", mla_idx), ("f32", eps)])

        # Tree verify inputs for [seqs * 4]
        rows = seqs * 4
        q_proj = torch.randn(rows, 32, 192, device=dev, dtype=torch.bfloat16) * 0.4
        kv_a = torch.randn(rows, 576, device=dev, dtype=torch.bfloat16) * 0.5

        orig_pos = torch.empty(rows, device=dev, dtype=torch.int64)
        tree_pos = torch.empty(rows, device=dev, dtype=torch.int64)
        slots = torch.empty(rows, device=dev, dtype=torch.int64)
        topo_vals = []
        for s in range(seqs):
            P = P_list[s]
            _, (p1, p2, p3) = all_topos[topo_idxs[s]]
            topo = _pack_tree4_topo(p1, p2, p3)
            topo_vals.append(topo)
            _, _, depths = _decode_tree4_topo(topo)
            for j in range(4):
                orig_pos[s * 4 + j] = P + j
                tree_pos[s * 4 + j] = P + depths[j]
                slots[s * 4 + j] = int(bt[s, (P + j) // PAGE].item()) * PAGE + ((P + j) % PAGE)
        tree_topo = torch.tensor(topo_vals, device=dev, dtype=torch.uint32)

        # Run tree4 verify pipeline
        kv_tree = kv_base.clone()
        q_abs = torch.empty(rows, 32, 576, device=dev, dtype=torch.bfloat16)
        launch("mla_ops", "mla_q_absorb_rope_tc", (4, _cdiv(rows, 64), 32), (256, 1, 1),
               [q_proj, kv_b_w, tree_pos, q_abs, ("i32", rows)])
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (rows, 1, 1), (256, 1, 1),
               [kv_a, kv_norm_w, tree_pos, slots, kv_tree, ("i32", rows), ("i32", mla_idx), ("f32", eps)])

        po = torch.full((rows, 32, sp, 512), float("nan"), device=dev, dtype=torch.float32)
        pm = torch.full((rows, 32, sp), float("nan"), device=dev, dtype=torch.float32)
        pl = torch.full((rows, 32, sp), float("nan"), device=dev, dtype=torch.float32)
        o_tree = torch.full((rows, 32, 512), float("nan"), device=dev, dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_split_tc_m64_tree4", (2, seqs, sp), (256, 1, 1),
               [q_abs, kv_tree, bt, orig_pos, tree_topo, po, pm, pl,
                ("i32", seqs), ("i32", 4), ("i32", mla_idx), ("i32", max_blocks), ("i32", sp)], smem=94976)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
               [po, pm, pl, o_tree, ("i32", rows), ("i32", sp)])
        assert not torch.isnan(o_tree).any()

        # On deep chain seqs, verify 100% BIT-EXACT against mla_attn_fp8_split_tc_m64_v2!
        if all(topo_idxs[s] == 0 for s in range(seqs)):
            po_v2 = torch.full_like(po, float("nan"))
            pm_v2 = torch.full_like(pm, float("nan"))
            pl_v2 = torch.full_like(pl, float("nan"))
            o_v2 = torch.full_like(o_tree, float("nan"))
            launch("mla_ops", "mla_attn_fp8_split_tc_m64_v2", (2, seqs, sp), (256, 1, 1),
                   [q_abs, kv_tree, bt, orig_pos, po_v2, pm_v2, pl_v2,
                    ("i32", seqs), ("i32", 4), ("i32", mla_idx), ("i32", max_blocks), ("i32", sp)], smem=94976)
            launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
                   [po_v2, pm_v2, pl_v2, o_v2, ("i32", rows), ("i32", sp)])
            assert torch.equal(o_tree.view(torch.int16), o_v2.view(torch.int16))

        # Reference: for every seq and every node j in 0..3, run sequential rows=1 decode
        # along node j's true root->j path on a fresh copy of kv_base!
        # Also run tree4 with sp=1 to verify exact single-split agreement alongside multi-split `sp`!
        po_s1 = torch.full((rows, 32, 1, 512), float("nan"), device=dev, dtype=torch.float32)
        pm_s1 = torch.full((rows, 32, 1), float("nan"), device=dev, dtype=torch.float32)
        pl_s1 = torch.full((rows, 32, 1), float("nan"), device=dev, dtype=torch.float32)
        o_tree_s1 = torch.full((rows, 32, 512), float("nan"), device=dev, dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_split_tc_m64_tree4", (2, seqs, 1), (256, 1, 1),
               [q_abs, kv_tree, bt, orig_pos, tree_topo, po_s1, pm_s1, pl_s1,
                ("i32", seqs), ("i32", 4), ("i32", mla_idx), ("i32", max_blocks), ("i32", 1)], smem=94976)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (rows, 32, 1), (128, 1, 1),
               [po_s1, pm_s1, pl_s1, o_tree_s1, ("i32", rows), ("i32", 1)])

        for s in range(seqs):
            P = P_list[s]
            parents, _, depths = _decode_tree4_topo(topo_vals[s])
            bt_s = bt[s:s + 1].contiguous()
            for j in range(4):
                path = _tree4_root_path(parents, j)
                kv_seq = kv_base.clone()
                o_ref_j = None
                for step_d, node in enumerate(path):
                    pos_d = torch.tensor([P + step_d], device=dev, dtype=torch.int64)
                    slot_d = torch.tensor(
                        [int(bt[s, (P + step_d) // PAGE].item()) * PAGE + ((P + step_d) % PAGE)],
                        device=dev, dtype=torch.int64,
                    )
                    q_in = q_proj[s * 4 + node:s * 4 + node + 1].contiguous()
                    kva_in = kv_a[s * 4 + node:s * 4 + node + 1].contiguous()
                    q_abs_1 = torch.empty(1, 32, 576, device=dev, dtype=torch.bfloat16)
                    launch("mla_ops", "mla_q_absorb_rope_tc", (4, 1, 32), (256, 1, 1),
                           [q_in, kv_b_w, pos_d, q_abs_1, ("i32", 1)])
                    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (1, 1, 1), (256, 1, 1),
                           [kva_in, kv_norm_w, pos_d, slot_d, kv_seq, ("i32", 1), ("i32", mla_idx), ("f32", eps)])
                    if step_d == len(path) - 1:
                        po1 = torch.full((1, 32, 1, 512), float("nan"), device=dev, dtype=torch.float32)
                        pm1 = torch.full((1, 32, 1), float("nan"), device=dev, dtype=torch.float32)
                        pl1 = torch.full((1, 32, 1), float("nan"), device=dev, dtype=torch.float32)
                        o_ref_j = torch.full((1, 32, 512), float("nan"), device=dev, dtype=torch.bfloat16)
                        launch("mla_ops", "mla_attn_fp8_split_tc_r1_v2", (1, 1, 1), (128, 1, 1),
                               [q_abs_1, kv_seq, bt_s, pos_d, po1, pm1, pl1,
                                ("i32", 1), ("i32", 1), ("i32", mla_idx), ("i32", max_blocks), ("i32", 1)], smem=47232)
                        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (1, 32, 1), (128, 1, 1),
                               [po1, pm1, pl1, o_ref_j, ("i32", 1), ("i32", 1)])
                ref_j = o_ref_j[0]
                # Single-split tree4 vs sequential rows=1 decode (bit-exact when same 32-tok tile; <=1 BF16 ULP across tile shift)
                diff_s1 = (o_tree_s1[s * 4 + j].float() - ref_j.float()).abs()
                rel_s1 = diff_s1.norm().item() / (ref_j.float().norm().item() + 1e-12)
                assert diff_s1.max().item() <= 5e-3 and rel_s1 < 5e-4, (
                    f"MLA tree4(sp=1) mismatch s={s} P={P} topo={all_topos[topo_idxs[s]][0]} node={j} "
                    f"max_abs={diff_s1.max().item()} rel_l2={rel_s1}"
                )
                # Multi-split tree4 (sp=6/24) vs sequential rows=1 decode (sp=1)
                diff = (o_tree[s * 4 + j].float() - ref_j.float()).abs()
                rel_l2 = diff.norm().item() / (ref_j.float().norm().item() + 1e-12)
                assert diff.max().item() <= 1e-2 and rel_l2 < 1e-3, (
                    f"MLA tree4(sp={sp}) mismatch s={s} P={P} topo={all_topos[topo_idxs[s]][0]} node={j} "
                    f"max_abs={diff.max().item()} rel_l2={rel_l2}"
                )

    # Also verify deep chain bit-exactness explicitly vs mla_attn_fp8_split_tc_m64_v2 across P=14,15,30,31,63!
    seqs = 5
    P_dc = [14, 15, 30, 31, 63]
    max_blocks = 8
    kv_dc = torch.zeros(seqs * max_blocks * PAGE_TOTAL_BYTES, device=dev, dtype=torch.uint8)
    bt_dc = torch.randperm(seqs * max_blocks, device=dev, dtype=torch.int32).view(seqs, max_blocks).contiguous()
    for s, P in enumerate(P_dc):
        kv_a_pre = torch.randn(P + 4, 576, device=dev, dtype=torch.bfloat16) * 0.5
        pos_all = torch.arange(P + 4, device=dev, dtype=torch.int64)
        slots_all = torch.tensor(
            [int(bt_dc[s, p // PAGE].item()) * PAGE + (p % PAGE) for p in range(P + 4)],
            device=dev, dtype=torch.int64,
        )
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (P + 4, 1, 1), (256, 1, 1),
               [kv_a_pre, kv_norm_w, pos_all, slots_all, kv_dc, ("i32", P + 4), ("i32", 0), ("f32", eps)])
    q_abs_dc = torch.randn(seqs * 4, 32, 576, device=dev, dtype=torch.bfloat16) * 0.4
    pos_dc = torch.tensor([P + j for P in P_dc for j in range(4)], device=dev, dtype=torch.int64)
    topo_dc = torch.full((seqs,), _pack_tree4_topo(0, 1, 2), device=dev, dtype=torch.uint32)
    for sp in (1, 3, 6):
        po_a = torch.full((seqs * 4, 32, sp, 512), float("nan"), device=dev, dtype=torch.float32)
        pm_a = torch.full((seqs * 4, 32, sp), float("nan"), device=dev, dtype=torch.float32)
        pl_a = torch.full((seqs * 4, 32, sp), float("nan"), device=dev, dtype=torch.float32)
        o_a = torch.empty(seqs * 4, 32, 512, device=dev, dtype=torch.bfloat16)
        launch("mla_ops", "mla_attn_fp8_split_tc_m64_v2", (2, seqs, sp), (256, 1, 1),
               [q_abs_dc, kv_dc, bt_dc, pos_dc, po_a, pm_a, pl_a,
                ("i32", seqs), ("i32", 4), ("i32", 0), ("i32", max_blocks), ("i32", sp)], smem=94976)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (seqs * 4, 32, 1), (128, 1, 1),
               [po_a, pm_a, pl_a, o_a, ("i32", seqs * 4), ("i32", sp)])

        po_b = torch.full_like(po_a, float("nan"))
        pm_b = torch.full_like(pm_a, float("nan"))
        pl_b = torch.full_like(pl_a, float("nan"))
        o_b = torch.empty_like(o_a)
        launch("mla_ops", "mla_attn_fp8_split_tc_m64_tree4", (2, seqs, sp), (256, 1, 1),
               [q_abs_dc, kv_dc, bt_dc, pos_dc, topo_dc, po_b, pm_b, pl_b,
                ("i32", seqs), ("i32", 4), ("i32", 0), ("i32", max_blocks), ("i32", sp)], smem=94976)
        launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (seqs * 4, 32, 1), (128, 1, 1),
               [po_b, pm_b, pl_b, o_b, ("i32", seqs * 4), ("i32", sp)])
        assert torch.equal(o_a.view(torch.int16), o_b.view(torch.int16)), f"deep chain bit diff sp={sp}"

    # Part B: mla_kv_compact_tree4 across 16-token page boundaries & all winning paths!
    compact_cases = [
        # (P, nacc, path)
        (14, 3, [0, 2, 3, 0]),  # crosses page 0 (14,15) -> page 1 (16,17); copies 16->15, 17->16!
        (15, 3, [0, 2, 3, 0]),  # crosses page 0 (15) -> page 1 (16,17,18); copies 17->16, 18->17!
        (14, 3, [0, 1, 3, 0]),  # skips 2, copies 17->16
        (15, 2, [0, 3, 0, 0]),  # copies 18->16
        (30, 2, [0, 2, 0, 0]),  # crosses page 1 (30,31) -> page 2 (32,33); copies 32->31!
        (31, 2, [0, 1, 0, 0]),  # contiguous nacc=2
        (63, 4, [0, 1, 2, 3]),  # contiguous nacc=4
        (14, 1, [0, 0, 0, 0]),  # nacc=1 (early return)
    ]
    seqs_c = len(compact_cases)
    max_blk_c = 6
    tot_pages_c = seqs_c * max_blk_c
    kv_c = torch.randint(0, 256, (tot_pages_c * PAGE_TOTAL_BYTES,), device=dev, dtype=torch.uint8)
    kv_orig = kv_c.clone()
    bt_c = torch.randperm(tot_pages_c, device=dev, dtype=torch.int32).view(seqs_c, max_blk_c).contiguous()

    slots_c = torch.empty(seqs_c * 4, device=dev, dtype=torch.int64)
    nacc_c = torch.empty(seqs_c, device=dev, dtype=torch.int32)
    wp_c = torch.empty(seqs_c, device=dev, dtype=torch.uint32)
    for s, (P, n, path) in enumerate(compact_cases):
        nacc_c[s] = n
        wp_c[s] = (path[0] & 3) | ((path[1] & 3) << 2) | ((path[2] & 3) << 4) | ((path[3] & 3) << 6)
        for j in range(4):
            slots_c[s * 4 + j] = int(bt_c[s, (P + j) // PAGE].item()) * PAGE + ((P + j) % PAGE)

    launch("mla_ops", "mla_kv_compact_tree4", (7, seqs_c, 1), (64, 1, 1),
           [kv_c, slots_c, nacc_c, wp_c, ("i32", seqs_c)])

    def _slot_slice(buf: torch.Tensor, slot: int, layer: int) -> torch.Tensor:
        pg = slot >> 4
        off = slot & 15
        base = pg * PAGE_TOTAL_BYTES + layer * PAGE_LAYER_BYTES + off * SLOT_BYTES
        return buf[base:base + SLOT_BYTES]

    for s, (P, n, path) in enumerate(compact_cases):
        s_slots = [int(slots_c[s * 4 + j].item()) for j in range(4)]
        # Target layers 0..6: compacted slots 0..n-1 must match original path[0..n-1] bit-for-bit!
        for layer in range(7):
            for d in range(n):
                got = _slot_slice(kv_c, s_slots[d], layer)
                exp = _slot_slice(kv_orig, s_slots[path[d]], layer)
                assert torch.equal(got, exp), f"compact mismatch s={s} P={P} n={n} path={path} layer={layer} d={d}"
        # Layer 7 (MTP KV) must remain 100% untouched!
        for j in range(4):
            assert torch.equal(_slot_slice(kv_c, s_slots[j], 7), _slot_slice(kv_orig, s_slots[j], 7)), (
                f"compact touched layer 7 s={s} j={j}"
            )

    # Part C: Subsequent rows=1 decode after tree4 KV write + mla_kv_compact_tree4 across page boundary
    # (P=14, alt_ext 0->2->3, nacc=3 -> next decode at P+3=17) must be 100% BIT-EXACT vs sequential decode!
    P_nxt = 14
    max_blk_n = 4
    kv_pre_n = torch.zeros(max_blk_n * PAGE_TOTAL_BYTES, device=dev, dtype=torch.uint8)
    bt_n = torch.tensor([[2, 0, 3, 1]], device=dev, dtype=torch.int32)
    kv_a_pre_n = torch.randn(P_nxt, 576, device=dev, dtype=torch.bfloat16) * 0.5
    pos_pre_n = torch.arange(P_nxt, device=dev, dtype=torch.int64)
    slots_pre_n = torch.tensor(
        [int(bt_n[0, p // PAGE].item()) * PAGE + (p % PAGE) for p in range(P_nxt)],
        device=dev, dtype=torch.int64,
    )
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (P_nxt, 1, 1), (256, 1, 1),
           [kv_a_pre_n, kv_norm_w, pos_pre_n, slots_pre_n, kv_pre_n, ("i32", P_nxt), ("i32", 2), ("f32", eps)])

    kv_a_tree = torch.randn(4, 576, device=dev, dtype=torch.bfloat16) * 0.5
    kv_a_next = torch.randn(1, 576, device=dev, dtype=torch.bfloat16) * 0.5
    q_abs_next = torch.randn(1, 32, 576, device=dev, dtype=torch.bfloat16) * 0.4

    # Path 1: tree4 write with tree_positions (alt_ext: d=[0,1,1,2]) -> compact win_path=[0,2,3] -> decode at pos=17
    kv_comp = kv_pre_n.clone()
    tree_pos_n = torch.tensor([14, 15, 15, 16], device=dev, dtype=torch.int64)
    slots_tree_n = torch.tensor(
        [int(bt_n[0, (P_nxt + j) // PAGE].item()) * PAGE + ((P_nxt + j) % PAGE) for j in range(4)],
        device=dev, dtype=torch.int64,
    )
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (4, 1, 1), (256, 1, 1),
           [kv_a_tree, kv_norm_w, tree_pos_n, slots_tree_n, kv_comp, ("i32", 4), ("i32", 2), ("f32", eps)])
    nacc_n = torch.tensor([3], device=dev, dtype=torch.int32)
    wp_n = torch.tensor([0 | (2 << 2) | (3 << 4)], device=dev, dtype=torch.uint32)
    launch("mla_ops", "mla_kv_compact_tree4", (7, 1, 1), (64, 1, 1),
           [kv_comp, slots_tree_n, nacc_n, wp_n, ("i32", 1)])

    pos_17 = torch.tensor([17], device=dev, dtype=torch.int64)
    slot_17 = torch.tensor([int(bt_n[0, 17 // PAGE].item()) * PAGE + (17 % PAGE)], device=dev, dtype=torch.int64)
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (1, 1, 1), (256, 1, 1),
           [kv_a_next, kv_norm_w, pos_17, slot_17, kv_comp, ("i32", 1), ("i32", 2), ("f32", eps)])
    po_c = torch.full((1, 32, 4, 512), float("nan"), device=dev, dtype=torch.float32)
    pm_c = torch.full((1, 32, 4), float("nan"), device=dev, dtype=torch.float32)
    pl_c = torch.full((1, 32, 4), float("nan"), device=dev, dtype=torch.float32)
    o_comp = torch.empty(1, 32, 512, device=dev, dtype=torch.bfloat16)
    launch("mla_ops", "mla_attn_fp8_split_tc_r1_v2", (1, 1, 4), (128, 1, 1),
           [q_abs_next, kv_comp, bt_n, pos_17, po_c, pm_c, pl_c,
            ("i32", 1), ("i32", 1), ("i32", 2), ("i32", max_blk_n), ("i32", 4)], smem=47232)
    launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (1, 32, 1), (128, 1, 1),
           [po_c, pm_c, pl_c, o_comp, ("i32", 1), ("i32", 4)])

    # Path 2: sequential writes for nodes [0, 2, 3] at pos 14, 15, 16 -> decode at pos=17
    kv_seq_n = kv_pre_n.clone()
    for step_d, node in enumerate([0, 2, 3]):
        pd = torch.tensor([P_nxt + step_d], device=dev, dtype=torch.int64)
        sd = torch.tensor(
            [int(bt_n[0, (P_nxt + step_d) // PAGE].item()) * PAGE + ((P_nxt + step_d) % PAGE)],
            device=dev, dtype=torch.int64,
        )
        launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (1, 1, 1), (256, 1, 1),
               [kv_a_tree[node:node + 1].contiguous(), kv_norm_w, pd, sd, kv_seq_n, ("i32", 1), ("i32", 2), ("f32", eps)])
    launch("mla_ops", "mla_kv_norm_rope_cache_fp8_v2", (1, 1, 1), (256, 1, 1),
           [kv_a_next, kv_norm_w, pos_17, slot_17, kv_seq_n, ("i32", 1), ("i32", 2), ("f32", eps)])
    po_r = torch.full_like(po_c, float("nan"))
    pm_r = torch.full_like(pm_c, float("nan"))
    pl_r = torch.full_like(pl_c, float("nan"))
    o_seq = torch.empty_like(o_comp)
    launch("mla_ops", "mla_attn_fp8_split_tc_r1_v2", (1, 1, 4), (128, 1, 1),
           [q_abs_next, kv_seq_n, bt_n, pos_17, po_r, pm_r, pl_r,
            ("i32", 1), ("i32", 1), ("i32", 2), ("i32", max_blk_n), ("i32", 4)], smem=47232)
    launch("mla_ops", "mla_attn_fp8_reduce_vec_pdl", (1, 32, 1), (128, 1, 1),
           [po_r, pm_r, pl_r, o_seq, ("i32", 1), ("i32", 4)])
    assert torch.equal(o_comp.view(torch.int16), o_seq.view(torch.int16))


def test_kda_tree4_verify_and_commit():
    """Verify 100% BIT-EXACT kda_verify_fused_b_tree4 + commit vs sequential kda_decode_fused_b across all 6 topologies."""
    torch.manual_seed(202621)
    dev = torch.device("cuda")
    max_seqs = 8
    H_in = 2560
    line_bytes = 2170880
    state_bytes = 2097152
    eps = 1e-6

    conv_w = torch.randn(12288, 4, device=dev, dtype=torch.bfloat16) * 0.25
    b_w = torch.randn(32, H_in, device=dev, dtype=torch.bfloat16) * 0.08
    A_log = torch.randn(32, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(4096, device=dev, dtype=torch.float32) * 0.5
    o_norm_w = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0

    num_kda_layers = 35
    lines = torch.zeros(num_kda_layers, max_seqs, device=dev, dtype=torch.int32)
    # Test on 2 distinct layers (lk=0 and lk=1) with non-trivial line mapping
    for lk in range(2):
        for s in range(max_seqs):
            lines[lk, s] = (lk * max_seqs + ((s * 3 + 1) % max_seqs))

    # All 6 canonical M = 4 topologies paired with every non-trivial winning path (nacc 1..4)
    cases = [
        # (name, (p1, p2, p3), win_paths_to_test)
        ("deep_chain", (0, 1, 2), [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]),
        ("mid_fork",   (0, 1, 1), [[0], [0, 1, 2], [0, 1, 3]]),
        ("root_fork",  (0, 1, 0), [[0, 1, 2], [0, 3]]),
        ("main_ext",   (0, 0, 1), [[0, 1, 3], [0, 2]]),
        ("alt_ext",    (0, 0, 2), [[0, 1], [0, 2], [0, 2, 3]]),
        ("fan3",       (0, 0, 0), [[0], [0, 1], [0, 2], [0, 3]]),
    ]

    # Build mixed seqs=4 batches covering every single (topology, winning_path) pair!
    flat_cases = [(name, ps, wp) for name, ps, wps in cases for wp in wps]
    for batch_start in range(0, len(flat_cases), 4):
        batch = flat_cases[batch_start:batch_start + 4]
        seqs = len(batch)
        rows = seqs * 4
        lk = (batch_start // 4) % 2

        st_init = torch.empty(2 * max_seqs * line_bytes, device=dev, dtype=torch.uint8)
        for idx_l in range(2 * max_seqs):
            base = idx_l * line_bytes
            st_init[base:base + state_bytes].view(torch.float32).copy_(
                torch.randn(32 * 128 * 128, device=dev, dtype=torch.float32) * 0.1
            )
            st_init[base + state_bytes:base + line_bytes].view(torch.bfloat16).copy_(
                torch.randn(3 * 12288, device=dev, dtype=torch.bfloat16) * 0.4
            )

        h_norm = torch.randn(rows, H_in, device=dev, dtype=torch.bfloat16) * 0.5
        qkvfg = torch.randn(rows, 20480, device=dev, dtype=torch.bfloat16) * 0.4
        topo_vals = [_pack_tree4_topo(*ps) for _, ps, _ in batch]
        tree_topo = torch.tensor(topo_vals, device=dev, dtype=torch.uint32)
        nacc = torch.tensor([len(wp) for _, _, wp in batch], device=dev, dtype=torch.int32)
        win_path = torch.tensor(
            [sum((wp[d] & 3) << (2 * d) for d in range(len(wp))) for _, _, wp in batch],
            device=dev, dtype=torch.uint32,
        )

        # Run tree4 verify + conv1d commit + state replay commit on layer `lk`
        st_tree = st_init.clone()
        conv_raw = torch.empty(2, max_seqs, 4, 12288, device=dev, dtype=torch.bfloat16)
        replay = torch.empty(2, max_seqs, 3, 32, 388, device=dev, dtype=torch.float32)
        o_tree = torch.empty(rows, 4096, device=dev, dtype=torch.bfloat16)

        launch("kda_ops", "kda_verify_fused_b_tree4", (32, seqs, 1), (256, 1, 1),
               [qkvfg, conv_w, h_norm, b_w, A_log, dt_bias, o_norm_w, st_tree, lines, tree_topo,
                conv_raw, replay, o_tree, ("i32", seqs), ("i32", lk), ("i32", max_seqs), ("f32", eps)])
        # Commit only layer `lk` (launch z=1 with layer offset, or z=2 when lk==0..1; pass lk via slice!)
        # Actually kda_conv1d_commit_tree4_vec uses lk = blockIdx.z; for unit testing all layers up to lk+1,
        # also run verify on layer 0 if lk == 1 so both layers have valid conv_raw/replay!
        if lk == 1:
            o_dummy = torch.empty_like(o_tree)
            launch("kda_ops", "kda_verify_fused_b_tree4", (32, seqs, 1), (256, 1, 1),
                   [qkvfg, conv_w, h_norm, b_w, A_log, dt_bias, o_norm_w, st_tree, lines, tree_topo,
                    conv_raw, replay, o_dummy, ("i32", seqs), ("i32", 0), ("i32", max_seqs), ("f32", eps)])
        launch("kda_ops", "kda_conv1d_commit_tree4_vec", (12, seqs, lk + 1), (128, 1, 1),
               [conv_raw, st_tree, lines, nacc, win_path, ("i32", seqs), ("i32", max_seqs)])
        launch("kda_ops", "kda_state_commit_replay_tree4", (32, seqs, lk + 1), (256, 1, 1),
               [replay, st_tree, lines, nacc, win_path, ("i32", seqs), ("i32", max_seqs)])

        # Reference: run kda_decode_fused_b sequentially along EVERY node's ancestor path AND winning path!
        lines_1 = torch.zeros(num_kda_layers, max_seqs, device=dev, dtype=torch.int32)
        for s, (name, ps, wp) in enumerate(batch):
            parents = [0, ps[0], ps[1], ps[2]]
            line_id = int(lines[lk, s].item())
            base = line_id * line_bytes
            lines_1[lk, 0] = 0

            # Verify every node j in 0..3 output is 100% BIT-EXACT vs sequential kda_decode_fused_b!
            for j in range(4):
                node_path = _tree4_root_path(parents, j)
                st_ref = st_init[base:base + line_bytes].clone()
                o_step = torch.empty(1, 4096, device=dev, dtype=torch.bfloat16)
                for node in node_path:
                    r_idx = s * 4 + node
                    launch("kda_ops", "kda_decode_fused_b", (32, 1, 1), (256, 1, 1),
                           [qkvfg[r_idx:r_idx + 1].contiguous(), conv_w,
                            h_norm[r_idx:r_idx + 1].contiguous(), b_w, A_log, dt_bias, o_norm_w,
                            st_ref, lines_1, o_step, ("i32", 1), ("i32", lk), ("i32", max_seqs), ("f32", eps)])
                assert torch.equal(o_tree[s * 4 + j].view(torch.int16), o_step[0].view(torch.int16)), (
                    f"KDA tree4 output bit diff name={name} wp={wp} node={j} "
                    f"max_abs={(o_tree[s * 4 + j].float() - o_step[0].float()).abs().max().item()}"
                )

            # Verify committed state S and conv_hist after winning path `wp` are 100% BIT-EXACT!
            st_win = st_init[base:base + line_bytes].clone()
            o_step = torch.empty(1, 4096, device=dev, dtype=torch.bfloat16)
            for node in wp:
                r_idx = s * 4 + node
                launch("kda_ops", "kda_decode_fused_b", (32, 1, 1), (256, 1, 1),
                       [qkvfg[r_idx:r_idx + 1].contiguous(), conv_w,
                        h_norm[r_idx:r_idx + 1].contiguous(), b_w, A_log, dt_bias, o_norm_w,
                        st_win, lines_1, o_step, ("i32", 1), ("i32", lk), ("i32", max_seqs), ("f32", eps)])
            got_line = st_tree[base:base + line_bytes]
            assert torch.equal(got_line[:state_bytes].view(torch.int32), st_win[:state_bytes].view(torch.int32)), (
                f"KDA tree4 state S bit diff name={name} wp={wp} "
                f"max_abs={(got_line[:state_bytes].view(torch.float32) - st_win[:state_bytes].view(torch.float32)).abs().max().item()}"
            )
            assert torch.equal(got_line[state_bytes:], st_win[state_bytes:]), (
                f"KDA tree4 conv_hist bit diff name={name} wp={wp}"
            )


def test_mtp_tree4_sampling_and_commit():
    """Verify mtp_expand_sampling_tree4 + mtp_tree4_count_and_commit across all topologies & nacc=1..4."""
    torch.manual_seed(202622)
    dev = torch.device("cuda")
    H = 2560
    seqs = 8

    # 8 sequences covering all 6 topologies and all nacc in {1, 2, 3, 4} & non-contiguous winning paths:
    #   seq 0: deep_chain (0->1->2->3), all 3 draft tokens accepted -> nacc=4, path=[0,1,2,3]
    #   seq 1: deep_chain (0->1->2->3), 0 draft tokens accepted     -> nacc=1, path=[0]
    #   seq 2: mid_fork   (0->1->{2,3}), branch 0->1->3 wins        -> nacc=3, path=[0,1,3]
    #   seq 3: root_fork  (0->1->2, 0->3), branch 0->3 wins         -> nacc=2, path=[0,3]
    #   seq 4: main_ext   (0->1->3, 0->2), branch 0->2 wins         -> nacc=2, path=[0,2]
    #   seq 5: alt_ext    (0->1, 0->2->3), branch 0->2->3 wins      -> nacc=3, path=[0,2,3]
    #   seq 6: fan3       (0->{1,2,3}), branch 0->3 wins            -> nacc=2, path=[0,3]
    #   seq 7: fan3       (0->{1,2,3}), none matches                -> nacc=1, path=[0]
    specs = [
        ((0, 1, 2), [10, 11, 12, 13], [11, 12, 13, 99], 4, [0, 1, 2, 3], [11, 12, 13, 99]),
        ((0, 1, 2), [20, 21, 22, 23], [88, 22, 23, 99], 1, [0, 0, 0, 0], [88, 0,  0,  0]),
        ((0, 1, 1), [30, 31, 32, 33], [31, 33, 77, 66], 3, [0, 1, 3, 0], [31, 33, 66, 0]),
        ((0, 1, 0), [40, 41, 42, 43], [43, 42, 77, 55], 2, [0, 3, 0, 0], [43, 55, 0,  0]),
        ((0, 0, 1), [50, 51, 52, 53], [52, 53, 44, 77], 2, [0, 2, 0, 0], [52, 44, 0,  0]),
        ((0, 0, 2), [60, 61, 62, 63], [62, 77, 63, 71], 3, [0, 2, 3, 0], [62, 63, 71, 0]),
        ((0, 0, 0), [70, 71, 72, 73], [73, 81, 82, 83], 2, [0, 3, 0, 0], [73, 83, 0,  0]),
        ((0, 0, 0), [80, 81, 82, 83], [91, 92, 93, 94], 1, [0, 0, 0, 0], [91, 0,  0,  0]),
    ]

    topos = torch.tensor([_pack_tree4_topo(*sp[0]) for sp in specs], device=dev, dtype=torch.uint32)
    verify_ids = torch.tensor([t for sp in specs for t in sp[1]], device=dev, dtype=torch.int64)
    sampled_toks = torch.tensor([t for sp in specs for t in sp[2]], device=dev, dtype=torch.int64)

    # 1) Test mtp_expand_sampling_tree4
    temp = torch.linspace(0.1, 0.8, seqs, device=dev, dtype=torch.float32)
    topk = torch.arange(10, 10 + seqs, device=dev, dtype=torch.int32)
    topp = torch.linspace(0.5, 0.99, seqs, device=dev, dtype=torch.float32)
    minp = torch.linspace(0.0, 0.1, seqs, device=dev, dtype=torch.float32)
    seed = torch.arange(100, 100 + seqs, device=dev, dtype=torch.int64)
    seq_lens = torch.tensor([20 + s * 7 for s in range(seqs)], device=dev, dtype=torch.int32)

    r_temp = torch.empty(seqs * 4, device=dev, dtype=torch.float32)
    r_topk = torch.empty(seqs * 4, device=dev, dtype=torch.int32)
    r_topp = torch.empty(seqs * 4, device=dev, dtype=torch.float32)
    r_minp = torch.empty(seqs * 4, device=dev, dtype=torch.float32)
    r_seed = torch.empty(seqs * 4, device=dev, dtype=torch.int64)
    r_slen = torch.empty(seqs * 4, device=dev, dtype=torch.int32)

    launch("spec_mtp", "mtp_expand_sampling_tree4", (seqs, 1, 1), (32, 1, 1),
           [temp, topk, topp, minp, seed, seq_lens, topos,
            r_temp, r_topk, r_topp, r_minp, r_seed, r_slen, ("i32", seqs), ("i32", 4)])

    for s in range(seqs):
        _, _, depths = _decode_tree4_topo(int(topos[s].item()))
        for j in range(4):
            row = s * 4 + j
            assert r_temp[row].item() == temp[s].item()
            assert r_topk[row].item() == topk[s].item()
            assert r_topp[row].item() == topp[s].item()
            assert r_minp[row].item() == minp[s].item()
            assert r_seed[row].item() == seed[s].item()
            assert r_slen[row].item() == seq_lens[s].item() - 3 + depths[j]

    # 2) Test mtp_tree4_count_and_commit
    positions = torch.tensor([14 + s * 17 + j for s in range(seqs) for j in range(4)], device=dev, dtype=torch.int64)
    slots = torch.tensor([100 + s * 20 + j for s in range(seqs) for j in range(4)], device=dev, dtype=torch.int64)
    h_verify = torch.randn(seqs * 4, H, device=dev, dtype=torch.bfloat16)
    mtp_carry = torch.zeros(seqs, H, device=dev, dtype=torch.bfloat16)
    mtp_lines = torch.tensor([[seqs - 1 - s for s in range(seqs)]], device=dev, dtype=torch.int32)

    out_tokens = torch.full((seqs * 4,), -1, device=dev, dtype=torch.int64)
    nacc = torch.full((seqs,), -1, device=dev, dtype=torch.int32)
    win_path = torch.full((seqs,), 0xFFFFFFFF, device=dev, dtype=torch.uint32)
    c_tok = torch.full((seqs * 4,), -9, device=dev, dtype=torch.int64)
    c_pos = torch.full((seqs * 4,), -9, device=dev, dtype=torch.int64)
    c_slot = torch.full((seqs * 4,), -9, device=dev, dtype=torch.int64)
    c_h = torch.full((seqs * 4, H), float("nan"), device=dev, dtype=torch.bfloat16)

    sampled_orig = sampled_toks.clone()
    launch("spec_mtp", "mtp_tree4_count_and_commit", (seqs, 1, 1), (256, 1, 1),
           [verify_ids, topos, sampled_toks, positions, slots, h_verify, mtp_carry, mtp_lines,
            out_tokens, nacc, win_path, c_tok, c_pos, c_slot, c_h, ("i32", seqs)])

    # sampled_toks must be untouched (no in-place aliasing)
    assert torch.equal(sampled_toks, sampled_orig)

    for s, (_, _, _, exp_acc, exp_path, exp_out) in enumerate(specs):
        assert nacc[s].item() == exp_acc, f"seq {s} nacc={nacc[s].item()} vs {exp_acc}"
        assert out_tokens[s * 4:(s + 1) * 4].tolist() == exp_out, f"seq {s} out_tokens mismatch"
        wp_got = int(win_path[s].item())
        path_got = [(wp_got >> (2 * d)) & 3 for d in range(4)]
        assert path_got == exp_path, f"seq {s} win_path={path_got} vs {exp_path}"

        line = int(mtp_lines[0, s].item())
        assert torch.equal(mtp_carry[line], h_verify[s * 4 + exp_path[exp_acc - 1]]), f"seq {s} carry mismatch"

        for r in range(4):
            row = s * 4 + r
            if r < exp_acc - 1:
                assert c_tok[row].item() == exp_out[r]
                assert c_pos[row].item() == positions[row].item()
                assert c_slot[row].item() == slots[row].item()
                assert torch.equal(c_h[row], h_verify[s * 4 + exp_path[r]])
            else:
                assert c_tok[row].item() == 0
                assert c_pos[row].item() == 0
                assert c_slot[row].item() == -1
                assert torch.equal(c_h[row], torch.zeros(H, device=dev, dtype=torch.bfloat16))
