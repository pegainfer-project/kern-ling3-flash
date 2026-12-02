# SPDX-License-Identifier: Apache-2.0
"""Triton AOT kernels for FP8 blockwise (128x128) GEMM with UE8M0 weight scales.

Adapted from kern-qwen38/source/fp8_gemm.py (Apache-2.0) to decode checkpoint
native F8_E8M0 weight_scale_inv bytes directly via (u32 << 23) bitcast to f32.

Bit-exact optimizations for SM121 (GB10):
- Explicit 16-byte pointer and (N, K) divisibility attrs unlock 128-bit vectorized
  loads/stores in `fp8_act_quant_128_bm32` and hardware `cp.async` (`LDGSTS.128`)
  in `fp8_w8a8_block128_gemm_64x128_{ev,lg}`.
- Preserves exact `BK = 128` `QMMA.16832` K-loop order and exact unfused
  `acc += tl.dot(...) * sa[:, None] * sw` rounding -> 0 bit diffs vs legacy
  `fp8_w8a8_block128_gemm` across all M >= 33 and all model (N, K) shapes.
- Legacy `fp8_act_quant_128` and `fp8_w8a8_block128_gemm` entries are preserved
  for `tests/unit/test_ops.py` backward compatibility.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def fp8_act_quant_128(A, AQ, SA, M, K, BM: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    kb = tl.program_id(1)
    k = kb * 128 + tl.arange(0, 128)
    mask = (m[:, None] < M) & (k[None, :] < K)
    a = tl.load(A + m[:, None] * K + k[None, :], mask=mask, other=0.0).to(tl.float32)
    sa = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-12) / 448.0
    aq = (a / sa[:, None]).to(tl.float8e4nv)
    tl.store(AQ + m[:, None] * K + k[None, :], aq, mask=mask)
    tl.store(SA + m * tl.cdiv(K, 128) + kb, sa, mask=m < M)


@triton.jit(do_not_specialize=["M"])
def fp8_act_quant_128_vec(A, AQ, SA, M, K, BM: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    kb = tl.program_id(1)
    k = kb * 128 + tl.arange(0, 128)
    m_mask = m < M
    a = tl.load(A + m[:, None] * K + k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    sa = tl.maximum(tl.max(tl.abs(a), axis=1), 1e-12) / 448.0
    aq = (a / sa[:, None]).to(tl.float8e4nv)
    tl.store(AQ + m[:, None] * K + k[None, :], aq, mask=m_mask[:, None])
    tl.store(SA + m * (K // 128) + kb, sa, mask=m_mask)


@triton.jit(do_not_specialize=["M"])
def fp8_w8a8_block128_gemm(
    AQ, SA, W, SW, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    k_blocks = tl.cdiv(K, 128)
    for tile in range(tl.cdiv(K, BK)):
        kk = tile * BK + k
        kb = (tile * BK) // 128
        aq = tl.load(
            AQ + m[:, None] * K + kk[None, :],
            mask=(m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            W + n[None, :] * K + kk[:, None],
            mask=(n[None, :] < N) & (kk[:, None] < K),
            other=0.0,
        )
        sa = tl.load(SA + m * k_blocks + kb, mask=m < M, other=0.0)
        sw_u8 = tl.load(SW + (n // 128) * k_blocks + kb, mask=n < N, other=127)
        sw = (sw_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        acc += tl.dot(aq, w) * sa[:, None] * sw[None, :]
    tl.store(
        C + m[:, None] * N + n[None, :],
        acc.to(tl.bfloat16),
        mask=(m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit(do_not_specialize=["M"])
def fp8_w8a8_block128_gemm_swizzled(
    AQ,
    SA,
    W,
    SW,
    C,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVICT_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k_blocks = K // 128

    a_ptrs = AQ + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for kb in range(0, k_blocks):
        aq = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        if EVICT_W:
            w_t = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            w_t = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        sa = tl.load(SA + offs_m * k_blocks + kb, mask=m_mask, other=0.0)
        nb = (pid_n * BN) // 128
        sw_u8 = tl.load(SW + nb * k_blocks + kb)
        sw = (sw_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        acc += tl.dot(aq, tl.trans(w_t)) * sa[:, None] * sw
        a_ptrs += BK
        w_ptrs += BK

    tl.store(
        C + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def triton_specs():
    quant_sig = {
        "A": "*bf16",
        "AQ": "*fp8e4nv",
        "SA": "*fp32",
        "M": "i32",
        "K": "i32",
    }
    quant_attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (2,): [["tt.divisibility", 16]],
        (4,): [["tt.divisibility", 16]],
    }
    gemm_sig = {
        "AQ": "*fp8e4nv",
        "SA": "*fp32",
        "W": "*fp8e4nv",
        "SW": "*u8",
        "C": "*bf16",
        "M": "i32",
        "N": "i32",
        "K": "i32",
    }
    gemm_attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (2,): [["tt.divisibility", 16]],
        (3,): [["tt.divisibility", 16]],
        (4,): [["tt.divisibility", 16]],
        (6,): [["tt.divisibility", 16]],
        (7,): [["tt.divisibility", 16]],
    }
    return [
        # Legacy entries preserved for tests/unit/test_ops.py compatibility.
        {
            "name": "fp8_act_quant_128",
            "kernel": fp8_act_quant_128,
            "signature": quant_sig,
            "constants": {"BM": 16},
            "options": {"num_warps": 4, "num_stages": 2},
            "num_warps": 4,
        },
        {
            "name": "fp8_w8a8_block128_gemm",
            "kernel": fp8_w8a8_block128_gemm,
            "signature": gemm_sig,
            "constants": {"BM": 64, "BN": 64, "BK": 128},
            "options": {"num_warps": 8, "num_stages": 2},
            "num_warps": 8,
        },
        # Optimized bit-exact entries for serving manifests (M >= 33).
        {
            "name": "fp8_act_quant_128_bm32",
            "kernel": fp8_act_quant_128_vec,
            "signature": quant_sig,
            "constants": {"BM": 32},
            "attrs": quant_attrs,
            "options": {"num_warps": 4, "num_stages": 2},
            "num_warps": 4,
        },
        {
            "name": "fp8_w8a8_block128_gemm_64x128_ev",
            "kernel": fp8_w8a8_block128_gemm_swizzled,
            "signature": gemm_sig,
            "constants": {"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 8, "EVICT_W": True},
            "attrs": gemm_attrs,
            "options": {"num_warps": 4, "num_stages": 3},
            "num_warps": 4,
        },
        {
            "name": "fp8_w8a8_block128_gemm_64x128_lg",
            "kernel": fp8_w8a8_block128_gemm_swizzled,
            "signature": gemm_sig,
            "constants": {"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 16, "EVICT_W": False},
            "attrs": gemm_attrs,
            "options": {"num_warps": 4, "num_stages": 3},
            "num_warps": 4,
        },
    ]
