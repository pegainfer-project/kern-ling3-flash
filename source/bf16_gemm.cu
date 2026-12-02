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

namespace {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
               :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_16_pred(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_in_bytes = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int PENDING>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(PENDING) : "memory");
}

__device__ __noinline__ void fallback_bf16_hmma_n8(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 8;
  if (tid < 32 && n0 < N) {
    const int g = tid >> 2;
    const int t = tid & 3;
    for (int m0 = 0; m0 < M; m0 += 16) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      const int r0 = m0 + g;
      const int r1 = m0 + g + 8;
      const int nr = n0 + g;
      for (int k = 0; k < K; k += 16) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, b0 = 0u, b1 = 0u;
        if (r0 < M && k + 2 * t + 1 < K)
          a0 = *reinterpret_cast<const uint32_t*>(A + static_cast<int64_t>(r0) * K + k + 2 * t);
        if (r0 < M && k + 8 + 2 * t + 1 < K)
          a2 = *reinterpret_cast<const uint32_t*>(A + static_cast<int64_t>(r0) * K + k + 8 + 2 * t);
        if (r1 < M && k + 2 * t + 1 < K)
          a1 = *reinterpret_cast<const uint32_t*>(A + static_cast<int64_t>(r1) * K + k + 2 * t);
        if (r1 < M && k + 8 + 2 * t + 1 < K)
          a3 = *reinterpret_cast<const uint32_t*>(A + static_cast<int64_t>(r1) * K + k + 8 + 2 * t);
        if (nr < N && k + 2 * t + 1 < K)
          b0 = *reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(nr) * K + k + 2 * t);
        if (nr < N && k + 8 + 2 * t + 1 < K)
          b1 = *reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(nr) * K + k + 8 + 2 * t);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const int c0 = n0 + 2 * t;
      if (r0 < M && c0 < N) C[static_cast<int64_t>(r0) * N + c0] = __float2bfloat16_rn(d0);
      if (r0 < M && c0 + 1 < N) C[static_cast<int64_t>(r0) * N + c0 + 1] = __float2bfloat16_rn(d1);
      if (r1 < M && c0 < N) C[static_cast<int64_t>(r1) * N + c0] = __float2bfloat16_rn(d2);
      if (r1 < M && c0 + 1 < N) C[static_cast<int64_t>(r1) * N + c0 + 1] = __float2bfloat16_rn(d3);
    }
  }
  pdl_launch_dependents();
}

// Bit-exact SM121 HMMA.16816 small-M BF16 GEMM for M <= A_ROWS (A_ROWS in {2, 4, 8}),
// N % 8 == 0, K % 256 == 0, K >= 768.
// Matches cuBLASLt `cutlass_80_wmma_tensorop_bf16_s161616` (0 bit diffs across M = 2..8).
// 4-stage cp.async pipeline (K_TILE = 256, 0-bank-conflict stride = 264 bf16) with
// W prologue prefetched before `pdl_wait()`.
// Dynamic SMEM: 4 * (8 + A_ROWS) * 264 * 2 bytes.
template <int A_ROWS>
__device__ __forceinline__ void run_hmma_n8_pipe4_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok =
      (M <= A_ROWS)
      && ((N & 7) == 0)
      && ((K & 255) == 0)
      && (K >= 768)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);
  if (!fast_ok) {
    fallback_bf16_hmma_n8(A, W, C, M, N, K);
    return;
  }

  constexpr int THREADS = 128;
  constexpr int STAGES = 4;
  constexpr int K_TILE = 256;
  constexpr int K_PAD = K_TILE + 8;  // 264 bf16 = 132 u32; (g*4 + t)%32 == lane (0 conflicts)
  constexpr int W_STAGE = 8 * K_PAD;
  constexpr int A_STAGE = A_ROWS * K_PAD;
  constexpr int VECS_PER_ROW = K_TILE / 8;  // 32
  constexpr int W_VECS = 8 * VECS_PER_ROW;  // 256
  constexpr int A_VECS = A_ROWS * VECS_PER_ROW;

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 8;
  if (n0 >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  bf16* s_W = reinterpret_cast<bf16*>(smem_raw);
  bf16* s_A = s_W + STAGES * W_STAGE;

  auto issue_w = [&](int stg, int k_base) {
    bf16* sw = s_W + stg * W_STAGE;
#pragma unroll
    for (int idx = tid; idx < W_VECS; idx += THREADS) {
      const int r = idx >> 5;
      const int c = (idx & 31) << 3;
      cp_async_cg_16(sw + r * K_PAD + c, W + static_cast<int64_t>(n0 + r) * K + k_base + c);
    }
  };
  auto issue_a = [&](int stg, int k_base) {
    bf16* sa = s_A + stg * A_STAGE;
#pragma unroll
    for (int idx = tid; idx < A_VECS; idx += THREADS) {
      const int r = idx >> 5;
      const int c = (idx & 31) << 3;
      cp_async_ca_16_pred(sa + r * K_PAD + c, A + static_cast<int64_t>(r) * K + k_base + c, r < M);
    }
  };

  // Prefetch immutable W stages 0, 1, 2 BEFORE PDL wait.
  issue_w(0, 0);
  cp_async_commit();
  issue_w(1, K_TILE);
  cp_async_commit();
  issue_w(2, 2 * K_TILE);
  cp_async_commit();

  pdl_wait();

  // Issue A stages 0, 1, 2.
  issue_a(0, 0);
  cp_async_commit();
  issue_a(1, K_TILE);
  cp_async_commit();
  issue_a(2, 2 * K_TILE);
  cp_async_commit();

  const int num_tiles = K / K_TILE;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const bool g_ok = (g < A_ROWS);

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int next_tile = tile + 3;
    if (next_tile < num_tiles) {
      const int next_stg = next_tile & 3;
      issue_w(next_stg, next_tile * K_TILE);
      issue_a(next_stg, next_tile * K_TILE);
      cp_async_commit();
      cp_async_wait<3>();
    } else if (tile == num_tiles - 3) {
      cp_async_wait<2>();
    } else if (tile == num_tiles - 2) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (tid < 32) {
      const int stg = tile & 3;
      const uint32_t* sw_u32 =
          reinterpret_cast<const uint32_t*>(s_W + stg * W_STAGE) + g * (K_PAD / 2) + t;
      const uint32_t* sa_u32 =
          reinterpret_cast<const uint32_t*>(s_A + stg * A_STAGE) + g * (K_PAD / 2) + t;
#pragma unroll 8
      for (int ku = 0; ku < (K_TILE / 2); ku += 8) {
        const uint32_t b0 = sw_u32[ku];
        const uint32_t b1 = sw_u32[ku + 4];
        const uint32_t a0 = g_ok ? sa_u32[ku] : 0u;
        const uint32_t a2 = g_ok ? sa_u32[ku + 4] : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
      }
    }
    if (tile + 1 < num_tiles) __syncthreads();
  }

  if (tid < 32) {
    const int c0 = n0 + 2 * t;
    if (g < M) {
      *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + c0) =
          __floats2bfloat162_rn(d0, d1);
    }
  }
  pdl_launch_dependents();
}

// Bit-exact SM121 HMMA.16816 small-M BF16 GEMM for M in 9..16, N % 8 == 0, K == 2560.
// Issues all 40 KB of W[8, 2560] BEFORE `pdl_wait()`, then pipelines 2-stage A (K_TILE = 512).
// Dynamic SMEM: (5 * 8 * 520 + 2 * 16 * 520) * 2 = 74,880 bytes.
__device__ __forceinline__ void run_hmma_n8_m16_allw_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok =
      (M <= 16)
      && ((N & 7) == 0)
      && (K == 2560)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);
  if (!fast_ok) {
    fallback_bf16_hmma_n8(A, W, C, M, N, K);
    return;
  }

  constexpr int THREADS = 128;
  constexpr int K_TILE = 512;
  constexpr int K_PAD = K_TILE + 8;  // 520 bf16 = 260 u32; 260%32 == 4 (0 conflicts)
  constexpr int W_STAGE = 8 * K_PAD;
  constexpr int A_STAGE = 16 * K_PAD;
  constexpr int W_VECS = 8 * (K_TILE / 8);   // 512
  constexpr int A_VECS = 16 * (K_TILE / 8);  // 1024

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 8;
  if (n0 >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  bf16* s_W = reinterpret_cast<bf16*>(smem_raw);
  bf16* s_A = s_W + 5 * W_STAGE;

  auto issue_w = [&](int tile) {
    bf16* sw = s_W + tile * W_STAGE;
    const int kb = tile * K_TILE;
#pragma unroll
    for (int idx = tid; idx < W_VECS; idx += THREADS) {
      const int r = idx >> 6;
      const int c = (idx & 63) << 3;
      cp_async_cg_16(sw + r * K_PAD + c, W + static_cast<int64_t>(n0 + r) * 2560 + kb + c);
    }
  };
  auto issue_a = [&](int stg, int tile) {
    bf16* sa = s_A + stg * A_STAGE;
    const int kb = tile * K_TILE;
#pragma unroll
    for (int idx = tid; idx < A_VECS; idx += THREADS) {
      const int r = idx >> 6;
      const int c = (idx & 63) << 3;
      cp_async_ca_16_pred(sa + r * K_PAD + c, A + static_cast<int64_t>(r) * 2560 + kb + c, r < M);
    }
  };

  // Prefetch ALL 40 KB of immutable W[n0..n0+7, 0..2559] BEFORE PDL wait.
  issue_w(0);
  cp_async_commit();
  issue_w(1);
  cp_async_commit();
  issue_w(2);
  issue_w(3);
  issue_w(4);
  cp_async_commit();

  pdl_wait();

  issue_a(0, 0);
  cp_async_commit();
  issue_a(1, 1);
  cp_async_commit();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  auto run_mma = [&](int tile, int a_stg) {
    if (tid < 32) {
      const uint32_t* sw_u32 =
          reinterpret_cast<const uint32_t*>(s_W + tile * W_STAGE) + g * (K_PAD / 2) + t;
      const uint32_t* sa_base = reinterpret_cast<const uint32_t*>(s_A + a_stg * A_STAGE);
      const uint32_t* sa0_u32 = sa_base + g * (K_PAD / 2) + t;
      const uint32_t* sa1_u32 = sa_base + (g + 8) * (K_PAD / 2) + t;
#pragma unroll 8
      for (int ku = 0; ku < (K_TILE / 2); ku += 8) {
        const uint32_t b0 = sw_u32[ku];
        const uint32_t b1 = sw_u32[ku + 4];
        const uint32_t a0 = sa0_u32[ku];
        const uint32_t a2 = sa0_u32[ku + 4];
        const uint32_t a1 = sa1_u32[ku];
        const uint32_t a3 = sa1_u32[ku + 4];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
  };

  // Pending: [W0, W1, W2..4, A0, A1]. wait<1>() completes W0..W4 + A0.
  cp_async_wait<1>();
  __syncthreads();
  run_mma(0, 0);
  __syncthreads();

  issue_a(0, 2);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();
  run_mma(1, 1);
  __syncthreads();

  issue_a(1, 3);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();
  run_mma(2, 0);
  __syncthreads();

  issue_a(0, 4);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();
  run_mma(3, 1);
  __syncthreads();

  cp_async_wait<0>();
  __syncthreads();
  run_mma(4, 0);

  if (tid < 32) {
    const int c0 = n0 + 2 * t;
    if (g < M) {
      *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + c0) =
          __floats2bfloat162_rn(d0, d1);
    }
    if (g + 8 < M) {
      *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g + 8) * N + c0) =
          __floats2bfloat162_rn(d2, d3);
    }
  }
  pdl_launch_dependents();
}

}  // namespace

// Grid: [ceil(N / 8), 1, 1], Block: [128, 1, 1], Dynamic SMEM: 21120 / 25344 / 33792 / 74880 B.
extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n8_m2(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_pipe4_pdl<2>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n8_m4(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_pipe4_pdl<4>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n8_m8(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_pipe4_pdl<8>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 1) void bf16_hmma_n8_m16(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_m16_allw_pdl(A, W, C, M, N, K);
}
