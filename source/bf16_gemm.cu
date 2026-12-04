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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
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
// N % 8 == 0, K == 2560.
// Matches cuBLASLt `cutlass_80_wmma_tensorop_bf16_s161616` (0 bit diffs across M = 2..8).
// Prefetches ALL 40 KB of W[8, 2560] BEFORE `pdl_wait()`, then loads ALL of A[A_ROWS, 2560]
// in a single coalesced 8-warp burst with 1 `__syncthreads()`, followed by 80 back-to-back
// `ldmatrix.x4` + 2x `mma.sync.aligned.m16n8k16` steps in warp 0.
// Dynamic SMEM: (8 + A_ROWS) * 2568 * 2 bytes (51360 / 61632 / 82176 B).
template <int A_ROWS>
__device__ __forceinline__ void run_hmma_n8_allw_alla_pdl(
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
      && (K == 2560)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);
  if (!fast_ok) {
    fallback_bf16_hmma_n8(A, W, C, M, N, K);
    return;
  }

  constexpr int K_FIXED = 2560;
  constexpr int K_PAD = 2568;       // 1284 u32; 1284 % 32 == 4 (0 bank conflicts, 16B aligned)
  constexpr int VECS_PER_ROW = 320; // 2560 / 8

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 8;
  if (n0 >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  bf16* s_W = reinterpret_cast<bf16*>(smem_raw);
  bf16* s_A = s_W + 8 * K_PAD;

  // Prefetch ALL 40 KB of immutable W[n0..n0+7, 0..2559] BEFORE PDL wait.
  // 8 warps -> 1 warp per row of W, 10 coalesced 512B cp.async.cg bursts per warp.
  {
    const bf16* w_row = W + static_cast<int64_t>(n0 + warp) * K_FIXED;
    bf16* sw_row = s_W + warp * K_PAD;
#pragma unroll
    for (int v = lane; v < VECS_PER_ROW; v += 32) {
      cp_async_cg_16(sw_row + (v << 3), w_row + (v << 3));
    }
  }
  cp_async_commit();

  pdl_wait();

  // Load ALL of A[0..A_ROWS-1, 0..2559] in one coalesced 8-warp burst.
  if constexpr (A_ROWS == 2) {
    const int r = warp & 1;
    const int wk = warp >> 1;  // 0..3
    const bool r_ok = (r < M);
    const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED;
    bf16* sa_row = s_A + r * K_PAD;
#pragma unroll
    for (int v = wk * 32 + lane; v < VECS_PER_ROW; v += 128) {
      cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
    }
  } else if constexpr (A_ROWS == 4) {
    const int r = warp & 3;
    const int wk = warp >> 2;  // 0..1
    const bool r_ok = (r < M);
    const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED;
    bf16* sa_row = s_A + r * K_PAD;
#pragma unroll
    for (int v = wk * 32 + lane; v < VECS_PER_ROW; v += 64) {
      cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
    }
  } else {  // A_ROWS == 8
    const int r = warp;
    const bool r_ok = (r < M);
    const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED;
    bf16* sa_row = s_A + r * K_PAD;
#pragma unroll
    for (int v = lane; v < VECS_PER_ROW; v += 32) {
      cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // Signal dependent kernel (e.g. kda_decode_fused / kda_verify_fused) early so its
  // pre-pdl_wait prologue overlaps warp 0's ~1.1 us MMA chain.
  pdl_launch_dependents();

  if (tid < 32) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int sub = lane >> 3;  // 0..3
    const int r8 = lane & 7;    // 0..7
    const int r_a = (r8 < A_ROWS) ? r8 : 0;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool g_ok = (g < A_ROWS);

    const bf16* w_ld_base = s_W + r8 * K_PAD + sub * 8;
    const bf16* a_ld_base = s_A + r_a * K_PAD + sub * 8;

    uint32_t b0_0, b1_0, b0_1, b1_1;
    uint32_t a0_0, a2_0, a0_1, a2_1;
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, w_ld_base);
    ldmatrix_x4(a0_0, a2_0, a0_1, a2_1, a_ld_base);

#pragma unroll 4
    for (int k = 0; k < K_FIXED; k += 32) {
      uint32_t nb0_0 = 0u, nb1_0 = 0u, nb0_1 = 0u, nb1_1 = 0u;
      uint32_t na0_0 = 0u, na2_0 = 0u, na0_1 = 0u, na2_1 = 0u;
      if (k + 32 < K_FIXED) {
        ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, w_ld_base + k + 32);
        ldmatrix_x4(na0_0, na2_0, na0_1, na2_1, a_ld_base + k + 32);
      }
      const uint32_t ra0_0 = g_ok ? a0_0 : 0u;
      const uint32_t ra2_0 = g_ok ? a2_0 : 0u;
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(ra0_0), "r"(0), "r"(ra2_0), "r"(0), "r"(b0_0), "r"(b1_0));
      const uint32_t ra0_1 = g_ok ? a0_1 : 0u;
      const uint32_t ra2_1 = g_ok ? a2_1 : 0u;
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(ra0_1), "r"(0), "r"(ra2_1), "r"(0), "r"(b0_1), "r"(b1_1));
      b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
      a0_0 = na0_0; a2_0 = na2_0; a0_1 = na0_1; a2_1 = na2_1;
    }

    const int c0 = n0 + 2 * t;
    if (g < M) {
      *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + c0) =
          __floats2bfloat162_rn(d0, d1);
    }
  }
}

// Bit-exact SM121 HMMA.16816 small-M BF16 GEMM for M in 9..16, N % 8 == 0, K == 2560.
// Issues all 40 KB of W[8, 2560] BEFORE `pdl_wait()`, then pipelines 2-stage A (K_TILE = 640,
// 4 tiles) with 256 threads and `ldmatrix.x4`.
// Dynamic SMEM: (8 * 2568 + 2 * 16 * 648) * 2 = 82,560 bytes.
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

  constexpr int K_FIXED = 2560;
  constexpr int KW_PAD = 2568;  // 1284 u32; 1284 % 32 == 4 (0 conflicts, 16B aligned)
  constexpr int K_TILE = 640;   // 4 tiles of 640
  constexpr int KA_PAD = 648;   // 324 u32; 324 % 32 == 4 (0 conflicts, 16B aligned)
  constexpr int A_STAGE = 16 * KA_PAD;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 8;
  if (n0 >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  bf16* s_W = reinterpret_cast<bf16*>(smem_raw);
  bf16* s_A = s_W + 8 * KW_PAD;

  // Prefetch ALL 40 KB of immutable W[n0..n0+7, 0..2559] BEFORE PDL wait.
  {
    const bf16* w_row = W + static_cast<int64_t>(n0 + warp) * K_FIXED;
    bf16* sw_row = s_W + warp * KW_PAD;
#pragma unroll
    for (int v = lane; v < 320; v += 32) {
      cp_async_cg_16(sw_row + (v << 3), w_row + (v << 3));
    }
  }
  cp_async_commit();

  pdl_wait();

  auto issue_a = [&](int stg, int tile) {
    bf16* sa = s_A + stg * A_STAGE;
    const int kb = tile * K_TILE;
#pragma unroll
    for (int r = warp; r < 16; r += 8) {
      const bool r_ok = (r < M);
      const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED + kb;
      bf16* sa_row = sa + r * KA_PAD;
#pragma unroll
      for (int v = lane; v < 80; v += 32) {
        cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
      }
    }
  };

  issue_a(0, 0);
  cp_async_commit();
  issue_a(1, 1);
  cp_async_commit();

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int sub = lane >> 3;   // 0..3
  const int r8 = lane & 7;     // 0..7
  const int a_row16 = r8 + ((sub & 1) << 3);
  const int a_col16 = (sub & 2) << 2;  // 0 or 8

  auto run_mma = [&](int tile, int a_stg) {
    if (tid < 32) {
      const bf16* w_ld = s_W + r8 * KW_PAD + tile * K_TILE + sub * 8;
      const bf16* a_ld = s_A + a_stg * A_STAGE + a_row16 * KA_PAD + a_col16;
#pragma unroll 4
      for (int k = 0; k < K_TILE; k += 32) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        uint32_t a0_0, a1_0, a2_0, a3_0;
        uint32_t a0_1, a1_1, a2_1, a3_1;
        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, w_ld + k);
        ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, a_ld + k);
        ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, a_ld + k + 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(b0_0), "r"(b1_0));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(b0_1), "r"(b1_1));
      }
    }
  };

  // Pending: [W, A0, A1]. wait<1>() completes W + A0.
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

  cp_async_wait<0>();
  __syncthreads();
  pdl_launch_dependents();
  run_mma(3, 1);

  if (tid < 32) {
    const int g = lane >> 2;
    const int t = lane & 3;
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
}

// Bit-exact SM121 HMMA.16816 small-M BF16 GEMM with N_CTA in {1, 2} rows per CTA
// (grid = [N / N_CTA, 1, 1] -> 16 or 32 CTAs on GB10 for N=32, maximizing cold-HBM MLP).
// Prefetches ALL W[N_CTA, 2560] (5 or 10 KB) BEFORE `pdl_wait()`, then loads ALL A[A_ROWS, 2560]
// in one coalesced burst with ONLY 1 `__syncthreads()` (even at M=16!), then runs 80 back-to-back
// `ldmatrix.x4` + 2x `mma.sync.aligned.m16n8k16` steps in warp 0.
// Dynamic SMEM: (N_CTA + A_ROWS) * 2568 * 2 bytes.
template <int A_ROWS, int N_CTA>
__device__ __forceinline__ void run_hmma_smalln_allw_alla_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  static_assert(N_CTA == 1 || N_CTA == 2, "N_CTA must be 1 or 2");
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int n0 = blockIdx.x * N_CTA;
  const bool fast_ok =
      (M <= A_ROWS)
      && (n0 + N_CTA <= N)
      && (K == 2560)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
      && ((N_CTA == 1) || ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u && (N & 1) == 0));
  if (!fast_ok) {
    // Fallback: lane 0..31 of warp 0 executes exact sequential m16n8k16 for rows n0..min(n0+N_CTA,N)-1
    pdl_wait();
    const int tid = threadIdx.x;
    if (tid < 32 && n0 < N) {
      const int g = tid >> 2;
      const int t = tid & 3;
      for (int m0 = 0; m0 < M; m0 += 16) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = m0 + g;
        const int r1 = m0 + g + 8;
        const int nr = (g < N_CTA) ? (n0 + g) : n0;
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
          if (g < N_CTA && nr < N && k + 2 * t + 1 < K)
            b0 = *reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(nr) * K + k + 2 * t);
          if (g < N_CTA && nr < N && k + 8 + 2 * t + 1 < K)
            b1 = *reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(nr) * K + k + 8 + 2 * t);
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if (t == 0) {
          if (r0 < M && n0 < N) C[static_cast<int64_t>(r0) * N + n0] = __float2bfloat16_rn(d0);
          if (N_CTA == 2 && r0 < M && n0 + 1 < N) C[static_cast<int64_t>(r0) * N + n0 + 1] = __float2bfloat16_rn(d1);
          if (r1 < M && n0 < N) C[static_cast<int64_t>(r1) * N + n0] = __float2bfloat16_rn(d2);
          if (N_CTA == 2 && r1 < M && n0 + 1 < N) C[static_cast<int64_t>(r1) * N + n0 + 1] = __float2bfloat16_rn(d3);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  constexpr int K_FIXED = 2560;
  constexpr int K_PAD = 2568;       // 1284 u32; 1284 % 32 == 4 (0 bank conflicts, 16B aligned)
  constexpr int VECS_PER_ROW = 320; // 2560 / 8

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;  // 4 warps (128 threads)

  extern __shared__ uint8_t smem_raw[];
  bf16* s_W = reinterpret_cast<bf16*>(smem_raw);
  bf16* s_A = s_W + N_CTA * K_PAD;

  // Prefetch ALL W[n0..n0+N_CTA-1, 0..2559] BEFORE PDL wait.
  if constexpr (N_CTA == 1) {
    const bf16* w_row = W + static_cast<int64_t>(n0) * K_FIXED;
#pragma unroll
    for (int v = warp * 32 + lane; v < VECS_PER_ROW; v += 128) {
      cp_async_cg_16(s_W + (v << 3), w_row + (v << 3));
    }
  } else {
    const int wr = warp & 1;
    const int wk = warp >> 1;  // 0..1
    const bf16* w_row = W + static_cast<int64_t>(n0 + wr) * K_FIXED;
    bf16* sw_row = s_W + wr * K_PAD;
#pragma unroll
    for (int v = wk * 32 + lane; v < VECS_PER_ROW; v += 64) {
      cp_async_cg_16(sw_row + (v << 3), w_row + (v << 3));
    }
  }
  cp_async_commit();

  pdl_wait();

  // Load ALL A[0..A_ROWS-1, 0..2559] in one coalesced burst (blockDim.x == 128 = 4 warps).
  if constexpr (A_ROWS == 2) {
    const int r = warp & 1;
    const int wk = warp >> 1;
    const bool r_ok = (r < M);
    const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED;
    bf16* sa_row = s_A + r * K_PAD;
#pragma unroll
    for (int v = wk * 32 + lane; v < VECS_PER_ROW; v += 64) {
      cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
    }
  } else {
#pragma unroll
    for (int r = warp; r < A_ROWS; r += 4) {
      const bool r_ok = (r < M);
      const bf16* a_row = A + static_cast<int64_t>(r) * K_FIXED;
      bf16* sa_row = s_A + r * K_PAD;
#pragma unroll
      for (int v = lane; v < VECS_PER_ROW; v += 32) {
        cp_async_ca_16_pred(sa_row + (v << 3), a_row + (v << 3), r_ok);
      }
    }
  }
  (void)warps;
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  pdl_launch_dependents();

  if (tid < 32) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int sub = lane >> 3;  // 0..3
    const int r8 = lane & 7;    // 0..7
    const int r_w = (r8 < N_CTA) ? r8 : 0;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bf16* w_ld_base = s_W + r_w * K_PAD + sub * 8;

    if constexpr (A_ROWS <= 8) {
      const int r_a = (r8 < A_ROWS) ? r8 : 0;
      const bool g_ok = (g < A_ROWS);
      const bf16* a_ld_base = s_A + r_a * K_PAD + sub * 8;

      uint32_t b0_0, b1_0, b0_1, b1_1;
      uint32_t a0_0, a2_0, a0_1, a2_1;
      ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, w_ld_base);
      ldmatrix_x4(a0_0, a2_0, a0_1, a2_1, a_ld_base);

#pragma unroll 4
      for (int k = 0; k < K_FIXED; k += 32) {
        uint32_t nb0_0 = 0u, nb1_0 = 0u, nb0_1 = 0u, nb1_1 = 0u;
        uint32_t na0_0 = 0u, na2_0 = 0u, na0_1 = 0u, na2_1 = 0u;
        if (k + 32 < K_FIXED) {
          ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, w_ld_base + k + 32);
          ldmatrix_x4(na0_0, na2_0, na0_1, na2_1, a_ld_base + k + 32);
        }
        const uint32_t ra0_0 = g_ok ? a0_0 : 0u;
        const uint32_t ra2_0 = g_ok ? a2_0 : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(ra0_0), "r"(0), "r"(ra2_0), "r"(0), "r"(b0_0), "r"(b1_0));
        const uint32_t ra0_1 = g_ok ? a0_1 : 0u;
        const uint32_t ra2_1 = g_ok ? a2_1 : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(ra0_1), "r"(0), "r"(ra2_1), "r"(0), "r"(b0_1), "r"(b1_1));
        b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
        a0_0 = na0_0; a2_0 = na2_0; a0_1 = na0_1; a2_1 = na2_1;
      }
    } else {
      const int a_row16 = r8 + ((sub & 1) << 3);
      const int a_col16 = (sub & 2) << 2;
      const bf16* a_ld_base = s_A + a_row16 * K_PAD + a_col16;
#pragma unroll 4
      for (int k = 0; k < K_FIXED; k += 32) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        uint32_t a0_0, a1_0, a2_0, a3_0;
        uint32_t a0_1, a1_1, a2_1, a3_1;
        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, w_ld_base + k);
        ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, a_ld_base + k);
        ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, a_ld_base + k + 16);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(b0_0), "r"(b1_0));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(b0_1), "r"(b1_1));
      }
    }

    if (t == 0) {
      if (g < M) {
        if constexpr (N_CTA == 1) {
          C[static_cast<int64_t>(g) * N + n0] = __float2bfloat16_rn(d0);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + n0) =
              __floats2bfloat162_rn(d0, d1);
        }
      }
      if constexpr (A_ROWS == 16) {
        if (g + 8 < M) {
          if constexpr (N_CTA == 1) {
            C[static_cast<int64_t>(g + 8) * N + n0] = __float2bfloat16_rn(d2);
          } else {
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g + 8) * N + n0) =
                __floats2bfloat162_rn(d2, d3);
          }
        }
      }
    }
  }
}

}  // namespace

// Grid: [ceil(N / 8), 1, 1], Block: [256, 1, 1], Dynamic SMEM: 51360 / 61632 / 82176 / 82560 B.
extern "C" __global__ __launch_bounds__(256, 1) void bf16_hmma_n8_m2(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_allw_alla_pdl<2>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 1) void bf16_hmma_n8_m4(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_allw_alla_pdl<4>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 1) void bf16_hmma_n8_m8(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_allw_alla_pdl<8>(A, W, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 1) void bf16_hmma_n8_m16(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_hmma_n8_m16_allw_pdl(A, W, C, M, N, K);
}

// High-MLP bit-exact SM121 HMMA entries (N_CTA = 2 -> grid [16,1,1]; N_CTA = 1 -> grid [32,1,1]).
extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n2_m2(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<2, 2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n2_m4(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<4, 2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void bf16_hmma_n2_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<8, 2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void bf16_hmma_n2_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<16, 2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n1_m2(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<2, 1>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 2) void bf16_hmma_n1_m4(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<4, 1>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void bf16_hmma_n1_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<8, 1>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(128, 1) void bf16_hmma_n1_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_hmma_smalln_allw_alla_pdl<16, 1>(A, W, C, M, N, K);
}

// ---------------------------------------------------------------------------
// Ultra-low-latency PDL BF16 -> FP32 GEMV/small-M GEMM for MoE router_mm
// (`N = 256, K = 2560`, 41-44 calls/forward, M = 1..8).
//
// Grid = [N, 1, 1] (256 CTAs on 48 SMs), Block = [160, 1, 1] (5 warps/CTA).
// Each thread owns 16 consecutive K-elements (`tid*16..+15`), prefetching
// ALL 5120 B of its W row in ONE contiguous 256-bit `v8.b32` burst BEFORE
// `pdl_wait()`, streaming L2-cached A with dual-accumulator FP32 FMA ILP,
// zero SMEM for W/A, zero spills, full FP32 output.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ u32x8 ld_a_v8_l2(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.L1::evict_last.L2::evict_last.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ float dot_bf16_v8_f32(const u32x8& a, const u32x8& w) {
  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc0 = fmaf(__uint_as_float(a.v[i] << 16), __uint_as_float(w.v[i] << 16), acc0);
    acc1 = fmaf(__uint_as_float(a.v[i] & 0xFFFF0000u), __uint_as_float(w.v[i] & 0xFFFF0000u), acc1);
  }
  return acc0 + acc1;
}

__device__ __noinline__ void fallback_bf16_router_f32(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row < N) {
    const bf16* w_row = W + static_cast<int64_t>(row) * K;
    for (int m = tid; m < M; m += blockDim.x) {
      const bf16* a_row = A + static_cast<int64_t>(m) * K;
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc = fmaf(__bfloat162float(a_row[k]), __bfloat162float(w_row[k]), acc);
      }
      C[static_cast<int64_t>(m) * N + row] = acc;
    }
  }
  pdl_launch_dependents();
}

template <int M_CAP>
__device__ __forceinline__ void run_bf16_router_f32_n1_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K) {
  static_assert(M_CAP == 1 || M_CAP == 2 || M_CAP == 4 || M_CAP == 8);
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int row = blockIdx.x;
  const bool fast_ok = (K == 2560)
      && (M <= M_CAP)
      && (row < N)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_bf16_router_f32(A, W, C, M, N, K);
    return;
  }

  constexpr int K_FIXED = 2560;
  constexpr int WARPS = 5;
  const int tid = threadIdx.x;  // 0..159
  const int warp = tid >> 5;    // 0..4
  const int lane = tid & 31;    // 0..31
  const int k_off = tid * 16;

  // Prefetch ENTIRE 5120 B W row in ONE contiguous 256-bit burst BEFORE pdl_wait()!
  const u32x8 w_v = ld_w_v8_noalloc(W + static_cast<int64_t>(row) * K_FIXED + k_off);
  pdl_wait();

  __shared__ float s_red[WARPS][M_CAP];

  float acc[M_CAP];
  u32x8 a_cur = ld_a_v8_l2(A + k_off);
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    u32x8 a_next;
    if (m + 1 < M) {
      a_next = ld_a_v8_l2(A + static_cast<int64_t>(m + 1) * K_FIXED + k_off);
    }
    if (m < M) {
      acc[m] = dot_bf16_v8_f32(a_cur, w_v);
    }
    if (m + 1 < M) {
      a_cur = a_next;
    }
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        s_red[warp][m] = v;
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();

  if (tid < M) {
    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid];
    C[static_cast<int64_t>(tid) * N + row] = sum;
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(160, 6) void bf16_router_f32_n1_m1(
    const bf16* __restrict__ A, const bf16* __restrict__ W, float* __restrict__ C, int M, int N, int K) {
  run_bf16_router_f32_n1_pdl<1>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_router_f32_n1_m2(
    const bf16* __restrict__ A, const bf16* __restrict__ W, float* __restrict__ C, int M, int N, int K) {
  run_bf16_router_f32_n1_pdl<2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_router_f32_n1_m4(
    const bf16* __restrict__ A, const bf16* __restrict__ W, float* __restrict__ C, int M, int N, int K) {
  run_bf16_router_f32_n1_pdl<4>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_router_f32_n1_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, float* __restrict__ C, int M, int N, int K) {
  run_bf16_router_f32_n1_pdl<8>(A, W, C, M, N, K);
}

// ---------------------------------------------------------------------------
// Ultra-low-latency K-parallel zero-SMEM PDL BF16 -> BF16 small-N GEMM
// for KDA b_proj and MLA g_proj (`N = 32, K = 2560`, 42 calls/forward, M = 1..32).
//
// Grid = [N, 1, 1] (32 CTAs on 48 SMs), Block = [160, 1, 1] (5 warps/CTA).
// Each thread owns 16 consecutive K-elements (`tid * 16 .. +15`), prefetching
// ALL 5120 B of its W row in ONE contiguous 256-bit `v8.b32` burst BEFORE
// `pdl_wait()`, then streaming L2-cached A with dual-accumulator FP32 FMA ILP,
// zero SMEM for W/A, zero spills, and exact FP32 -> BF16 conversion.
// ---------------------------------------------------------------------------
namespace {

__device__ __noinline__ void fallback_bf16_smalln_bf16(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row < N) {
    const bf16* w_row = W + static_cast<int64_t>(row) * K;
    for (int m = tid; m < M; m += blockDim.x) {
      const bf16* a_row = A + static_cast<int64_t>(m) * K;
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc = fmaf(__bfloat162float(a_row[k]), __bfloat162float(w_row[k]), acc);
      }
      C[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(acc);
    }
  }
  pdl_launch_dependents();
}

template <int M_CAP>
__device__ __forceinline__ void run_bf16_smalln_bf16_n1_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  static_assert(M_CAP == 1 || M_CAP == 2 || M_CAP == 4 || M_CAP == 8 || M_CAP == 16 || M_CAP == 32);
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int row = blockIdx.x;
  const bool fast_ok = (K == 2560)
      && (M <= M_CAP)
      && (row < N)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_bf16_smalln_bf16(A, W, C, M, N, K);
    return;
  }

  constexpr int K_FIXED = 2560;
  constexpr int WARPS = 5;
  const int tid = threadIdx.x;  // 0..159
  const int warp = tid >> 5;    // 0..4
  const int lane = tid & 31;    // 0..31
  const int k_off = tid * 16;

  // Prefetch ENTIRE 5120 B W row in ONE contiguous 256-bit burst BEFORE pdl_wait()!
  const u32x8 w_v = ld_w_v8_noalloc(W + static_cast<int64_t>(row) * K_FIXED + k_off);
  pdl_wait();

  __shared__ float s_red[WARPS][M_CAP];

  if constexpr (M_CAP <= 16) {
    float acc[M_CAP];
    u32x8 a_cur = ld_a_v8_l2(A + k_off);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      u32x8 a_next;
      if (m + 1 < M) {
        a_next = ld_a_v8_l2(A + static_cast<int64_t>(m + 1) * K_FIXED + k_off);
      }
      if (m < M) {
        acc[m] = dot_bf16_v8_f32(a_cur, w_v);
      }
      if (m + 1 < M) {
        a_cur = a_next;
      }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m < M) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
          s_red[warp][m] = v;
        }
      }
    }
  } else {
    // M_CAP == 32: process in two 16-row register-light chunks to avoid any spills.
    u32x8 a_cur = ld_a_v8_l2(A + k_off);
#pragma unroll
    for (int m0 = 0; m0 < 32; m0 += 16) {
      float acc[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const int m = m0 + u;
        u32x8 a_next;
        if (m + 1 < M) {
          a_next = ld_a_v8_l2(A + static_cast<int64_t>(m + 1) * K_FIXED + k_off);
        }
        if (m < M) {
          acc[u] = dot_bf16_v8_f32(a_cur, w_v);
        }
        if (m + 1 < M) {
          a_cur = a_next;
        }
      }
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const int m = m0 + u;
        if (m < M) {
          float v = acc[u];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
          }
          if (lane == 0) {
            s_red[warp][m] = v;
          }
        }
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();

  if (tid < M) {
    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid];
    C[static_cast<int64_t>(tid) * N + row] = __float2bfloat16_rn(sum);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(160, 6) void bf16_smalln_bf16_n1_m1(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<1>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_smalln_bf16_n1_m2(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<2>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_smalln_bf16_n1_m4(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<4>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 6) void bf16_smalln_bf16_n1_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 4) void bf16_smalln_bf16_n1_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<16>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(160, 4) void bf16_smalln_bf16_n1_m32(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_smalln_bf16_n1_pdl<32>(A, W, C, M, N, K);
}

// ---------------------------------------------------------------------------
// Direct-register K-parallel HMMA.16816 small-N BF16 -> BF16 GEMM (ZERO SMEM
// for W/A, all warps active in parallel across K, PDL) for M = 4..32.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ void bf16_mma_m16n8k16_acc(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int A_MAX, int N_CTA, int WARPS_K>
__device__ __forceinline__ void run_bf16_kpar_mma_pdl(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    bf16* __restrict__ C,
    int M, int N, int K) {
  static_assert(A_MAX == 8 || A_MAX == 16 || A_MAX == 32);
  static_assert(N_CTA == 1 || N_CTA == 2 || N_CTA == 4 || N_CTA == 8);
  static_assert(2560 % (WARPS_K * 64) == 0);
  constexpr int K_FIXED = 2560;
  constexpr int M_TILES = (A_MAX + 15) / 16;
  constexpr int K_STEP = WARPS_K * 64;

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int n_base = blockIdx.x * N_CTA;
  const bool fast_ok = (K == K_FIXED)
      && (M <= A_MAX)
      && (n_base + N_CTA <= N)
      && ((N_CTA == 1) || ((N & 1) == 0 && (reinterpret_cast<uintptr_t>(C) & 3u) == 0u))
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    pdl_wait();
    const int tid = threadIdx.x;
    for (int nr = n_base; nr < min(n_base + N_CTA, N); ++nr) {
      const bf16* w_row = W + static_cast<int64_t>(nr) * K;
      for (int m = tid; m < M; m += blockDim.x) {
        const bf16* a_row = A + static_cast<int64_t>(m) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc = fmaf(__bfloat162float(a_row[k]), __bfloat162float(w_row[k]), acc);
        }
        C[static_cast<int64_t>(m) * N + nr] = __float2bfloat16_rn(acc);
      }
    }
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k0 = warp * 64;
  const bool w_ok = (g < N_CTA);
  const bf16* w_base = W + static_cast<int64_t>(n_base + (w_ok ? g : 0)) * K_FIXED + t * 16;

  // Prefetch first K-slice of immutable W BEFORE pdl_wait()!
  u32x8 w_cur = w_ok ? ld_w_v8_noalloc(w_base + k0) : u32x8{};
  pdl_wait();

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  const bf16* a_base = A + t * 16;
#pragma unroll
  for (int k = k0; k < K_FIXED; k += K_STEP) {
    const int k_next = k + K_STEP;
    u32x8 w_nxt = (w_ok && k_next < K_FIXED) ? ld_w_v8_noalloc(w_base + k_next) : u32x8{};

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + g;
      const u32x8 x0 = (m0 < M) ? ld_a_v8_l2(a_base + static_cast<int64_t>(m0) * K_FIXED + k) : u32x8{};
      u32x8 x1{};
      if constexpr (A_MAX > 8) {
        const int m1 = m0 + 8;
        if (m1 < M) {
          x1 = ld_a_v8_l2(a_base + static_cast<int64_t>(m1) * K_FIXED + k);
        }
      }
      bf16_mma_m16n8k16_acc(acc[mt], x0.v[0], x1.v[0], x0.v[1], x1.v[1], w_cur.v[0], w_cur.v[1]);
      bf16_mma_m16n8k16_acc(acc[mt], x0.v[2], x1.v[2], x0.v[3], x1.v[3], w_cur.v[2], w_cur.v[3]);
      bf16_mma_m16n8k16_acc(acc[mt], x0.v[4], x1.v[4], x0.v[5], x1.v[5], w_cur.v[4], w_cur.v[5]);
      bf16_mma_m16n8k16_acc(acc[mt], x0.v[6], x1.v[6], x0.v[7], x1.v[7], w_cur.v[6], w_cur.v[7]);
    }
    w_cur = w_nxt;
  }

  __shared__ float4 s_red[WARPS_K - 1][M_TILES][32];
  if (warp > 0) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      s_red[warp - 1][mt][lane] = make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
    }
  }
  __syncthreads();
  pdl_launch_dependents();

  if (warp == 0 && (2 * t < N_CTA)) {
    const int col0 = n_base + 2 * t;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int w = 0; w < WARPS_K - 1; ++w) {
        const float4 v = s_red[w][mt][lane];
        acc[mt][0] += v.x;
        acc[mt][1] += v.y;
        acc[mt][2] += v.z;
        acc[mt][3] += v.w;
      }
      const int m0 = mt * 16 + g;
      if (m0 < M) {
        if constexpr (N_CTA == 1) {
          C[static_cast<int64_t>(m0) * N + col0] = __float2bfloat16_rn(acc[mt][0]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(m0) * N + col0) =
              __floats2bfloat162_rn(acc[mt][0], acc[mt][1]);
        }
      }
      if constexpr (A_MAX > 8) {
        const int m1 = m0 + 8;
        if (m1 < M) {
          if constexpr (N_CTA == 1) {
            C[static_cast<int64_t>(m1) * N + col0] = __float2bfloat16_rn(acc[mt][2]);
          } else {
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(m1) * N + col0) =
                __floats2bfloat162_rn(acc[mt][2], acc[mt][3]);
          }
        }
      }
    }
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n1_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<8, 1, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n1_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<16, 1, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(320, 3) void bf16_kpar_mma_n1_w10_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<16, 1, 10>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n2_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<8, 2, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n2_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<16, 2, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n4_m8(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<8, 4, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n4_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<16, 4, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n4_m32(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<32, 4, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n8_m16(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<16, 8, 8>(A, W, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void bf16_kpar_mma_n8_m32(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int M, int N, int K) {
  run_bf16_kpar_mma_pdl<32, 8, 8>(A, W, C, M, N, K);
}
