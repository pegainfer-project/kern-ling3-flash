# SPDX-License-Identifier: Apache-2.0
"""Triton AOT kernels for FP8 blockwise (128x128) GEMM with UE8M0 weight scales.

Adapted from kern-qwen38/source/fp8_gemm.py (Apache-2.0) to decode checkpoint
native F8_E8M0 weight_scale_inv bytes directly via (u32 << 23) bitcast to f32.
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


def triton_specs():
    return [
        {
            "name": "fp8_act_quant_128",
            "kernel": fp8_act_quant_128,
            "signature": {
                "A": "*bf16",
                "AQ": "*fp8e4nv",
                "SA": "*fp32",
                "M": "i32",
                "K": "i32",
            },
            "constants": {"BM": 16},
            "options": {"num_warps": 4, "num_stages": 2},
            "num_warps": 4,
        },
        {
            "name": "fp8_w8a8_block128_gemm",
            "kernel": fp8_w8a8_block128_gemm,
            "signature": {
                "AQ": "*fp8e4nv",
                "SA": "*fp32",
                "W": "*fp8e4nv",
                "SW": "*u8",
                "C": "*bf16",
                "M": "i32",
                "N": "i32",
                "K": "i32",
            },
            "constants": {"BM": 64, "BN": 64, "BK": 128},
            "options": {"num_warps": 8, "num_stages": 2},
            "num_warps": 8,
        },
    ]
