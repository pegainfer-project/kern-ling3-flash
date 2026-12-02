// SPDX-License-Identifier: Apache-2.0
// Bit-exact SM120/SM121 (GB10) BF16 GEMV/GEMM kernels for Ling-3.0-flash-fp4.
//
// `bf16_gemv_m1_f32`:
//   C[1, N] (f32) = A[1, K] (bf16) @ W[N, K] (bf16)^T
//
// Guarantees 0 bit diffs vs cuBLASLt `extern:cublas_bf16_tn_f32` at M = 1,
// N = 157184, K = 2560 (`lm_head` and `mtp.draft*.lm_head`, cuBLAS id=13 cust=73):
// - Identical 8-lane-per-row even/odd `float2` accumulation (`col = lane8*2 + 16*t`)
//   with ascending `fmaf(w, a, acc)`, identical `__shfl_down_sync` (4, 2, 1)
//   reduction of `ax` and `ay`, and final `ax + ay`.
// - Full-warp (32-lane) 1024-byte contiguous `ld.global.nc.L1::no_allocate.v8.b32`
//   row streaming (4 rows/warp, 2 warps = 8 rows/CTA, bank-conflict-free padded
//   SMEM transpose, A[2560] resident in SMEM, coalesced `float4` stores, PDL)
//   lifts GB10 HBM utilization from ~177 GB/s (4.54 ms) to ~244 GB/s (3.30 ms).
#include <cuda_bf16.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

namespace {

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ void pdl_wait() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ u32x8 ld_w_v8_noalloc(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __noinline__ void fallback_bf16_gemv_t8k16_f32(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int tid = threadIdx.x;
  const int grp = tid >> 3;
  const int lane8 = tid & 7;
  const int groups = blockDim.x >> 3;
  const int n_cta = blockIdx.x * 8;

  for (int nr = n_cta + grp; nr < n_cta + 8; nr += groups) {
    if (nr >= N) break;
    const bf16* w_row = W + static_cast<int64_t>(nr) * K;
    for (int b = 0; b < M; ++b) {
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      float ax = 0.0f;
      float ay = 0.0f;
      for (int col = lane8 * 2; col < K; col += 16) {
        ax = fmaf(__bfloat162float(w_row[col]), __bfloat162float(a_row[col]), ax);
        if (col + 1 < K) {
          ay = fmaf(__bfloat162float(w_row[col + 1]), __bfloat162float(a_row[col + 1]), ay);
        }
      }
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        ax += __shfl_down_sync(0xffffffffu, ax, off, 8);
        ay += __shfl_down_sync(0xffffffffu, ay, off, 8);
      }
      if (lane8 == 0) {
        C[static_cast<int64_t>(b) * N + nr] = ax + ay;
      }
    }
  }
  pdl_launch_dependents();
}

}  // namespace

// Bit-exact M=1 BF16 -> FP32 GEMV for lm_head (K = 2560, 1024B full-warp bursts, PDL).
// Grid: [ceil(N / 8), 1, 1], Block: [64, 1, 1].
extern "C" __global__ __launch_bounds__(64, 6) void bf16_gemv_m1_f32(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok =
      (M == 1)
      && (K == 2560)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_bf16_gemv_t8k16_f32(A, W, C, M, N, K);
    return;
  }

  constexpr int WARPS = 2;
  constexpr int THREADS = WARPS * 32;
  constexpr int ROWS_CTA = WARPS * 4;
  constexpr int K_FIXED = 2560;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp4 = lane >> 3;   // 0..3 (row within warp)
  const int lane8 = lane & 7;   // 0..7 (exact t8 lane)
  const int n_cta = blockIdx.x * ROWS_CTA;
  const int n_warp = n_cta + warp * 4;

  if (n_cta >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  // Prefetch first 1024B contiguous burst (512 bf16) of immutable W before PDL wait.
  u32x8 w_cur[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int nr = n_warp + r;
    if (nr < N) {
      w_cur[r] = ld_w_v8_noalloc(W + static_cast<int64_t>(nr) * K_FIXED + lane * 16);
    } else {
      w_cur[r] = u32x8{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    }
  }

  pdl_wait();

  // Stage A[2560] (5120 B) into SMEM once per CTA.
  // Padded s_W[WARPS][4][264] stride=264 u32 -> bank (grp4*8 + lane8)%32 == lane (0 conflicts).
  __shared__ __align__(16) uint32_t s_A[K_FIXED / 2];
  __shared__ __align__(16) uint32_t s_W[WARPS][4][264];
  __shared__ __align__(16) float s_out[ROWS_CTA];

  const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
  uint4* sa_u4 = reinterpret_cast<uint4*>(s_A);
#pragma unroll
  for (int i = tid; i < (K_FIXED >> 3); i += THREADS) {
    sa_u4[i] = a_u4[i];
  }
  __syncthreads();

  float ax = 0.0f;
  float ay = 0.0f;

  if (n_warp < N) {
    for (int base = 0; base < K_FIXED; base += 512) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        *reinterpret_cast<uint4*>(&s_W[warp][r][lane * 8 + 0]) =
            make_uint4(w_cur[r].v[0], w_cur[r].v[1], w_cur[r].v[2], w_cur[r].v[3]);
        *reinterpret_cast<uint4*>(&s_W[warp][r][lane * 8 + 4]) =
            make_uint4(w_cur[r].v[4], w_cur[r].v[5], w_cur[r].v[6], w_cur[r].v[7]);
      }
      __syncwarp();

      const int next_base = base + 512;
      if (next_base < K_FIXED) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int nr = n_warp + r;
          if (nr < N) {
            w_cur[r] = ld_w_v8_noalloc(
                W + static_cast<int64_t>(nr) * K_FIXED + next_base + lane * 16);
          }
        }
      }

      const uint32_t* sw_row = &s_W[warp][grp4][lane8];
      const uint32_t* sa_ptr = &s_A[(base >> 1) + lane8];
#pragma unroll 8
      for (int t = 0; t < 32; ++t) {
        const uint32_t wp = sw_row[t * 8];
        const uint32_t ap = sa_ptr[t * 8];
        ax = fmaf(__uint_as_float(wp << 16), __uint_as_float(ap << 16), ax);
        ay = fmaf(__uint_as_float(wp & 0xFFFF0000u), __uint_as_float(ap & 0xFFFF0000u), ay);
      }
      __syncwarp();
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ax += __shfl_down_sync(0xffffffffu, ax, off, 8);
      ay += __shfl_down_sync(0xffffffffu, ay, off, 8);
    }
    if (lane8 == 0) {
      s_out[warp * 4 + grp4] = ax + ay;
    }
  }
  __syncthreads();

  const bool c_f4_ok =
      ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u) && (n_cta + ROWS_CTA <= N);
  if (c_f4_ok) {
    if (tid < (ROWS_CTA >> 2)) {
      *reinterpret_cast<float4*>(C + n_cta + tid * 4) =
          *reinterpret_cast<const float4*>(s_out + tid * 4);
    }
  } else if (tid < ROWS_CTA && n_cta + tid < N) {
    C[n_cta + tid] = s_out[tid];
  }

  pdl_launch_dependents();
}
