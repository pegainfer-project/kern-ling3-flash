// SPDX-License-Identifier: Apache-2.0
// Small-M W8A16 GEMM/GEMV for FP8 E4M3 weights with 128x128 UE8M0 block scales.
// C[M, N] = A[M, K] @ (W[N, K] * 2^(S[N/128, K/128] - 127))^T
// Designed for decode & speculative round (M <= 32): each warp owns 1 output row
// and amortizes each 16-byte weight load across up to 8 batch rows in registers,
// keeping BF16 activations unquantized and accumulating in FP32.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

__device__ __forceinline__ float decode_ue8m0(uint8_t s) {
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// Grid: [ceil(N / 8), ceil(M / 8), 1], Block: [256, 1, 1]
// K must be a multiple of 128; N must be a multiple of 128 (or <= scale_n * 128).
extern "C" __global__ void fp8_block128_gemv_bf16(
    const bf16* __restrict__ A,
    const fp8* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M,
    int N,
    int K) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int m0 = blockIdx.y * 8;
  const int m_cnt = min(8, M - m0);
  if (m_cnt <= 0) return;

  const int k_blocks = K >> 7;
  const uint8_t* s_row = S + (long long)(n >> 7) * k_blocks;
  const fp8* w_row = W + (long long)n * K;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int col = lane * 16; col < K; col += 512) {
    const uint4 w_packed = __ldcs(reinterpret_cast<const uint4*>(w_row + col));
    const fp8* w_ptr = reinterpret_cast<const fp8*>(&w_packed);
    const float sc = decode_ue8m0(s_row[col >> 7]);

    float wf[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      wf[i] = float(w_ptr[i]) * sc;
    }

    for (int b = 0; b < m_cnt; ++b) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(A + (long long)(m0 + b) * K + col);
      const uint4 a1 = *reinterpret_cast<const uint4*>(A + (long long)(m0 + b) * K + col + 8);
      const bf16* ap0 = reinterpret_cast<const bf16*>(&a0);
      const bf16* ap1 = reinterpret_cast<const bf16*>(&a1);
      float dot = acc[b];
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = fmaf(wf[i], __bfloat162float(ap0[i]), dot);
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = fmaf(wf[8 + i], __bfloat162float(ap1[i]), dot);
      acc[b] = dot;
    }
  }

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < m_cnt) {
      float v = acc[b];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        C[(long long)(m0 + b) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
}
