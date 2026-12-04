// SPDX-License-Identifier: Apache-2.0
// Core BF16 elementwise, normalization, residual, SwiGLU (with optional Bailing V3 clamp),
// KDA gated RMSNorm, and MTP prologue kernels for Ling-3.0-flash-fp4.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) {
    out = warp_reduce_sum(out);
    if (lane == 0) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void embed_bf16(
    const long long* __restrict__ token_ids,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int rows,
    int hidden) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const long long tid = token_ids[row];
  const bf16* src = weight + tid * hidden;
  bf16* dst = out + (long long)row * hidden;
  const int vec = hidden >> 3;
  const float4* src4 = reinterpret_cast<const float4*>(src);
  float4* dst4 = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    dst4[i] = src4[i];
  }
  for (int i = (vec << 3) + threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void rms_norm_bf16(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const bf16* xr = x + (long long)row * hidden;
  bf16* yr = out + (long long)row * hidden;

  float sq = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq = fmaf(v, v, sq);
  }
  float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);

  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    yr[i] = __float2bfloat16_rn(v * w);
  }
}

// Fused residual += delta, then normed = RMSNorm(residual, weight, eps).
// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void add_rms_norm_bf16(
    bf16* __restrict__ residual,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ weight,
    bf16* __restrict__ normed,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  bf16* rr = residual + (long long)row * hidden;
  const bf16* dr = delta + (long long)row * hidden;
  bf16* nr = normed + (long long)row * hidden;

  float sq = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) + __bfloat162float(dr[i]);
    bf16 bv = __float2bfloat16_rn(v);
    rr[i] = bv;
    float f = __bfloat162float(bv);
    sq = fmaf(f, f, sq);
  }
  float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);

  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    nr[i] = __float2bfloat16_rn(v * w);
  }
}

// dst[i] += src[i]
// Grid: [ceil(rows * cols / 256), 1, 1], Block: [256, 1, 1]
extern "C" __global__ void add_bf16(
    bf16* __restrict__ dst,
    const bf16* __restrict__ src,
    int rows,
    int cols) {
  const long long n = (long long)rows * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
  }
}

// dst[i] += a[i] + b[i]
// Grid: [ceil(rows * cols / 256), 1, 1], Block: [256, 1, 1]
extern "C" __global__ void add2_bf16(
    bf16* __restrict__ dst,
    const bf16* __restrict__ a,
    const bf16* __restrict__ b,
    int rows,
    int cols) {
  const long long n = (long long)rows * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = __bfloat162float(dst[idx]) + (__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    dst[idx] = __float2bfloat16_rn(v);
  }
}

// SwiGLU on fused [rows, 2 * inter] = [gate | up] with optional Bailing V3 clamp:
//   if limit > 0: gate = min(silu(gate), limit), up = clamp(up, -limit, limit)
// Grid: [rows, ceil(inter / 256), 1], Block: [256, 1, 1]
extern "C" __global__ void silu_mul_bf16(
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ out,
    int rows,
    int inter,
    float limit) {
  const int row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= rows || col >= inter) return;
  const bf16* r = gate_up + (long long)row * (2 * inter);
  float g = __bfloat162float(r[col]);
  float u = __bfloat162float(r[inter + col]);
  g = g / (1.0f + expf(-g));
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
  }
  out[(long long)row * inter + col] = __float2bfloat16_rn(g * u);
}

// Copy the last row (rows - 1) of src [rows, hidden] into dst [1, hidden].
// Grid: [1, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void copy_last_row_bf16(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int rows,
    int hidden) {
  const bf16* sr = src + (long long)(rows - 1) * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = sr[i];
  }
}

// Copy rows * cols bf16 elements.
// Grid: [ceil(rows * cols / 256), 1, 1], Block: [256, 1, 1]
extern "C" __global__ void copy_bf16(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int rows,
    int cols) {
  const long long n = (long long)rows * cols;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = src[idx];
}

// MTP prologue: out[r] = cat(RMSNorm(emb[r], enorm_w), RMSNorm(hid[r], hnorm_w)) -> [rows, 2*hidden]
// Grid: [rows, 2, 1], Block: [256, 1, 1] (blockIdx.y == 0 -> enorm, 1 -> hnorm)
extern "C" __global__ void eh_cat_norm_bf16(
    const bf16* __restrict__ emb,
    const bf16* __restrict__ hid,
    const bf16* __restrict__ enorm_w,
    const bf16* __restrict__ hnorm_w,
    bf16* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  const int half = blockIdx.y;
  if (row >= rows) return;
  const bf16* xr = (half == 0 ? emb : hid) + (long long)row * hidden;
  const bf16* wr = (half == 0 ? enorm_w : hnorm_w);
  bf16* yr = out + (long long)row * (2 * hidden) + half * hidden;

  float sq = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq = fmaf(v, v, sq);
  }
  float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);

  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    yr[i] = __float2bfloat16_rn(v * __bfloat162float(wr[i]));
  }
}

// KDA FusedRMSNormGated(o, g, w, eps, activation='sigmoid')
// o: [rows, num_heads, head_dim] bf16
// g: [rows, g_stride] bf16 (supports sliced view into fused qkvfg buffer via g_col_offset!)
// w: [head_dim] bf16 (shared across all heads)
// out: [rows, num_heads, head_dim] bf16
// Grid: [rows, num_heads, 1], Block: [128, 1, 1] (requires head_dim == 128)
extern "C" __global__ void kda_o_norm_bf16(
    const bf16* __restrict__ o,
    const bf16* __restrict__ g,
    const bf16* __restrict__ w,
    bf16* __restrict__ out,
    int rows,
    int num_heads,
    int g_stride,
    int g_col_offset,
    float eps) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  if (row >= rows || head >= num_heads || d >= 128) return;

  const long long o_idx = ((long long)row * num_heads + head) * 128 + d;
  const float ov = __bfloat162float(o[o_idx]);

  // Reduce ov^2 over 128 threads (4 warps)
  __shared__ float smem[4];
  float sq = warp_reduce_sum(ov * ov);
  const int lane = d & 31;
  const int wid = d >> 5;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  float total = 0.0f;
  if (wid == 0) {
    float x = (lane < 4) ? smem[lane] : 0.0f;
    x = warp_reduce_sum(x);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  const float inv_rms = rsqrtf(smem[0] * (1.0f / 128.0f) + eps);

  const float gv = __bfloat162float(g[(long long)row * g_stride + g_col_offset + head * 128 + d]);
  const float sig_g = 1.0f / (1.0f + expf(-gv));
  const float wv = __bfloat162float(w[d]);
  out[o_idx] = __float2bfloat16_rn(ov * inv_rms * wv * sig_g);
}

// ============================================================================
// Bit-exact vectorized PDL v2 basic kernels (SM121):
//   - Preserve exact baseline FP32 FMA & block_reduce_sum_256 order (0 bit diffs).
//   - Single-pass 128-bit vectorized loads/stores + weight preload before PDL wait.
// ============================================================================

__device__ __forceinline__ void basic_pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void basic_pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void unpack_bf16x8_to_f32(uint4 v, float out[8]) {
  const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i + 0] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16x8(const float in[8]) {
  uint4 out;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
  out.x = *reinterpret_cast<const uint32_t*>(&b0);
  out.y = *reinterpret_cast<const uint32_t*>(&b1);
  out.z = *reinterpret_cast<const uint32_t*>(&b2);
  out.w = *reinterpret_cast<const uint32_t*>(&b3);
  return out;
}

// Grid: [rows, 1, 1], Block: [256, 1, 1], PDL
extern "C" __global__ void embed_bf16_pdl(
    const long long* __restrict__ token_ids,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int rows,
    int hidden) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  basic_pdl_wait();
  const long long tid = token_ids[row];
  const bf16* src = weight + tid * hidden;
  bf16* dst = out + (long long)row * hidden;
  const int vec = hidden >> 3;
  const float4* src4 = reinterpret_cast<const float4*>(src);
  float4* dst4 = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    dst4[i] = src4[i];
  }
  for (int i = (vec << 3) + threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = src[i];
  }
  basic_pdl_launch_dependents();
}

// Bit-exact single-pass vectorized RMSNorm with weight preload & PDL.
// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void rms_norm_bf16_v2(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const bf16* xr = x + (long long)row * hidden;
  bf16* yr = out + (long long)row * hidden;

  if (hidden == 2560) {
    __shared__ float s_x[2560];
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    const uint4 wv0 = w4[tid];
    uint4 wv1 = make_uint4(0, 0, 0, 0);
    if (tid < 64) wv1 = w4[256 + tid];

    basic_pdl_wait();

    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    float f0[8], f1[8];
    unpack_bf16x8_to_f32(x4[tid], f0);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
    sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);
    if (tid < 64) {
      unpack_bf16x8_to_f32(x4[256 + tid], f1);
      sx4[512 + tid * 2 + 0] = make_float4(f1[0], f1[1], f1[2], f1[3]);
      sx4[512 + tid * 2 + 1] = make_float4(f1[4], f1[5], f1[6], f1[7]);
    }
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / 2560.0f + eps);

    float wf0[8], out0[8];
    unpack_bf16x8_to_f32(wv0, wf0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = f0[u] * inv_rms;
      out0[u] = v * wf0[u];
    }
    y4[tid] = pack_f32x8_to_bf16x8(out0);
    if (tid < 64) {
      float wf1[8], out1[8];
      unpack_bf16x8_to_f32(wv1, wf1);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = f1[u] * inv_rms;
        out1[u] = v * wf1[u];
      }
      y4[256 + tid] = pack_f32x8_to_bf16x8(out1);
    }
    basic_pdl_launch_dependents();
    return;
  }

  basic_pdl_wait();
  float sq = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq = fmaf(v, v, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    yr[i] = __float2bfloat16_rn(v * w);
  }
  basic_pdl_launch_dependents();
}

// Bit-exact single-pass vectorized fused residual add + RMSNorm with weight preload & PDL.
// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void add_rms_norm_bf16_v2(
    bf16* __restrict__ residual,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ weight,
    bf16* __restrict__ normed,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  bf16* rr = residual + (long long)row * hidden;
  const bf16* dr = delta + (long long)row * hidden;
  bf16* nr = normed + (long long)row * hidden;

  if (hidden == 2560) {
    __shared__ float s_x[2560];
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    const uint4 wv0 = w4[tid];
    uint4 wv1 = make_uint4(0, 0, 0, 0);
    if (tid < 64) wv1 = w4[256 + tid];

    basic_pdl_wait();

    uint4* r4 = reinterpret_cast<uint4*>(rr);
    const uint4* d4 = reinterpret_cast<const uint4*>(dr);
    uint4* n4 = reinterpret_cast<uint4*>(nr);
    float rf0[8], df0[8], sum0[8], f0[8];
    unpack_bf16x8_to_f32(r4[tid], rf0);
    unpack_bf16x8_to_f32(d4[tid], df0);
#pragma unroll
    for (int u = 0; u < 8; ++u) sum0[u] = rf0[u] + df0[u];
    const uint4 rv0 = pack_f32x8_to_bf16x8(sum0);
    r4[tid] = rv0;
    unpack_bf16x8_to_f32(rv0, f0);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
    sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);

    float f1[8];
    if (tid < 64) {
      float rf1[8], df1[8], sum1[8];
      unpack_bf16x8_to_f32(r4[256 + tid], rf1);
      unpack_bf16x8_to_f32(d4[256 + tid], df1);
#pragma unroll
      for (int u = 0; u < 8; ++u) sum1[u] = rf1[u] + df1[u];
      const uint4 rv1 = pack_f32x8_to_bf16x8(sum1);
      r4[256 + tid] = rv1;
      unpack_bf16x8_to_f32(rv1, f1);
      sx4[512 + tid * 2 + 0] = make_float4(f1[0], f1[1], f1[2], f1[3]);
      sx4[512 + tid * 2 + 1] = make_float4(f1[4], f1[5], f1[6], f1[7]);
    }
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / 2560.0f + eps);

    float wf0[8], out0[8];
    unpack_bf16x8_to_f32(wv0, wf0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = f0[u] * inv_rms;
      out0[u] = v * wf0[u];
    }
    n4[tid] = pack_f32x8_to_bf16x8(out0);
    if (tid < 64) {
      float wf1[8], out1[8];
      unpack_bf16x8_to_f32(wv1, wf1);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = f1[u] * inv_rms;
        out1[u] = v * wf1[u];
      }
      n4[256 + tid] = pack_f32x8_to_bf16x8(out1);
    }
    basic_pdl_launch_dependents();
    return;
  }

  basic_pdl_wait();
  float sq = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) + __bfloat162float(dr[i]);
    bf16 bv = __float2bfloat16_rn(v);
    rr[i] = bv;
    float f = __bfloat162float(bv);
    sq = fmaf(f, f, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    nr[i] = __float2bfloat16_rn(v * w);
  }
  basic_pdl_launch_dependents();
}

// Bit-exact single-pass vectorized MTP eh_cat_norm with weight preload & PDL.
// Grid: [rows, 2, 1], Block: [256, 1, 1]
extern "C" __global__ void eh_cat_norm_bf16_v2(
    const bf16* __restrict__ emb,
    const bf16* __restrict__ hid,
    const bf16* __restrict__ enorm_w,
    const bf16* __restrict__ hnorm_w,
    bf16* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  const int half = blockIdx.y;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const bf16* xr = (half == 0 ? emb : hid) + (long long)row * hidden;
  const bf16* wr = (half == 0 ? enorm_w : hnorm_w);
  bf16* yr = out + (long long)row * (2 * hidden) + half * hidden;

  if (hidden == 2560) {
    __shared__ float s_x[2560];
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const uint4 wv0 = w4[tid];
    uint4 wv1 = make_uint4(0, 0, 0, 0);
    if (tid < 64) wv1 = w4[256 + tid];

    basic_pdl_wait();

    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    float f0[8], f1[8];
    unpack_bf16x8_to_f32(x4[tid], f0);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
    sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);
    if (tid < 64) {
      unpack_bf16x8_to_f32(x4[256 + tid], f1);
      sx4[512 + tid * 2 + 0] = make_float4(f1[0], f1[1], f1[2], f1[3]);
      sx4[512 + tid * 2 + 1] = make_float4(f1[4], f1[5], f1[6], f1[7]);
    }
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / 2560.0f + eps);

    float wf0[8], out0[8];
    unpack_bf16x8_to_f32(wv0, wf0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = f0[u] * inv_rms;
      out0[u] = v * wf0[u];
    }
    y4[tid] = pack_f32x8_to_bf16x8(out0);
    if (tid < 64) {
      float wf1[8], out1[8];
      unpack_bf16x8_to_f32(wv1, wf1);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = f1[u] * inv_rms;
        out1[u] = v * wf1[u];
      }
      y4[256 + tid] = pack_f32x8_to_bf16x8(out1);
    }
    basic_pdl_launch_dependents();
    return;
  }

  basic_pdl_wait();
  float sq = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq = fmaf(v, v, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    yr[i] = __float2bfloat16_rn(v * __bfloat162float(wr[i]));
  }
  basic_pdl_launch_dependents();
}

// Bit-exact 128-bit vectorized SwiGLU with PDL.
// Grid: [rows, ceil((inter / 8) / 128), 1], Block: [128, 1, 1] (requires inter % 8 == 0)
extern "C" __global__ void silu_mul_bf16_v2(
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ out,
    int rows,
    int inter,
    float limit) {
  const int row = blockIdx.x;
  const int col8 = (blockIdx.y * blockDim.x + threadIdx.x) << 3;
  if (row >= rows || col8 >= inter) return;

  basic_pdl_wait();
  const bf16* r = gate_up + (long long)row * (2 * inter);
  const uint4 gv = *reinterpret_cast<const uint4*>(r + col8);
  const uint4 uv = *reinterpret_cast<const uint4*>(r + inter + col8);
  float gf[8], uf[8], of[8];
  unpack_bf16x8_to_f32(gv, gf);
  unpack_bf16x8_to_f32(uv, uf);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    float g = gf[u];
    float up = uf[u];
    g = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
      g = fminf(g, limit);
      up = fmaxf(-limit, fminf(up, limit));
    }
    of[u] = g * up;
  }
  *reinterpret_cast<uint4*>(out + (long long)row * inter + col8) = pack_f32x8_to_bf16x8(of);
  basic_pdl_launch_dependents();
}

// Bit-exact 128-bit vectorized residual add with PDL.
// Grid: [ceil((rows * cols / 8) / 256), 1, 1], Block: [256, 1, 1] (requires (rows * cols) % 8 == 0)
extern "C" __global__ void add_bf16_v2(
    bf16* __restrict__ dst,
    const bf16* __restrict__ src,
    int rows,
    int cols) {
  const long long n8 = ((long long)rows * cols) >> 3;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n8) return;
  basic_pdl_wait();
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  float df[8], sf[8], of[8];
  unpack_bf16x8_to_f32(d4[idx], df);
  unpack_bf16x8_to_f32(s4[idx], sf);
#pragma unroll
  for (int u = 0; u < 8; ++u) of[u] = df[u] + sf[u];
  d4[idx] = pack_f32x8_to_bf16x8(of);
  basic_pdl_launch_dependents();
}

// Bit-exact vectorized copy_last_row with PDL.
// Grid: [1, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void copy_last_row_bf16_v2(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int rows,
    int hidden) {
  basic_pdl_wait();
  const bf16* sr = src + (long long)(rows - 1) * hidden;
  const int vec = hidden >> 3;
  const float4* src4 = reinterpret_cast<const float4*>(sr);
  float4* dst4 = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x; i < vec; i += blockDim.x) {
    dst4[i] = src4[i];
  }
  for (int i = (vec << 3) + threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = sr[i];
  }
  basic_pdl_launch_dependents();
}

// ============================================================================
// Fused Dual-Output BF16 + FP8-SM120 (1x128 E4M3, MN-major SA) Norms & SwiGLU
// Eliminates separate `fp8_quant_and_prep_sm120` HBM round-trips at T >= 512.
// ============================================================================

__device__ __forceinline__ void quant_bf16x8_halfwarp_sm120(
    uint4 bv,
    int kb,
    int row,
    int rows,
    int hidden,
    int vec_idx,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out) {
  const int lane16 = threadIdx.x & 15;
  const uint32_t hw_mask = ((threadIdx.x >> 4) & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  float q[8];
  unpack_bf16x8_to_f32(bv, q);
  float amax = fmaxf(fmaxf(fabsf(q[0]), fabsf(q[1])), fmaxf(fabsf(q[2]), fabsf(q[3])));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q[4]), fabsf(q[5])), fmaxf(fabsf(q[6]), fabsf(q[7]))));
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
  }
  const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
  const float inv_scale = __fdiv_rn(1.0f, scale);
  if (lane16 == 0) {
    sa_out[static_cast<int64_t>(kb) * rows + row] = scale;
  }
  uint16_t e4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(e4[i])
        : "f"(q[2 * i] * inv_scale), "f"(q[2 * i + 1] * inv_scale));
  }
  reinterpret_cast<uint2*>(aq_out + static_cast<int64_t>(row) * hidden)[vec_idx] =
      *reinterpret_cast<const uint2*>(e4);
}

// Dual-output RMSNorm: writes bit-exact BF16 `out` AND SM120 block128 FP8 `(aq_out, sa_out)`
// in one single pass (zero extra global reads of `x` or `out`).
// Grid: [rows, 1, 1], Block: [256, 1, 1], PDL.
extern "C" __global__ __launch_bounds__(256, 4) void rms_norm_bf16_fp8_v2(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const bf16* xr = x + (long long)row * hidden;
  bf16* yr = out + (long long)row * hidden;

  if (hidden == 2560) {
    __shared__ float s_x[2560];
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    const uint4 wv0 = w4[tid];
    uint4 wv1 = make_uint4(0, 0, 0, 0);
    if (tid < 64) wv1 = w4[256 + tid];

    basic_pdl_wait();

    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    float f0[8], f1[8];
    unpack_bf16x8_to_f32(x4[tid], f0);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
    sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);
    if (tid < 64) {
      unpack_bf16x8_to_f32(x4[256 + tid], f1);
      sx4[512 + tid * 2 + 0] = make_float4(f1[0], f1[1], f1[2], f1[3]);
      sx4[512 + tid * 2 + 1] = make_float4(f1[4], f1[5], f1[6], f1[7]);
    }
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / 2560.0f + eps);

    float wf0[8], out0[8];
    unpack_bf16x8_to_f32(wv0, wf0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = f0[u] * inv_rms;
      out0[u] = v * wf0[u];
    }
    const uint4 yv0 = pack_f32x8_to_bf16x8(out0);
    y4[tid] = yv0;
    quant_bf16x8_halfwarp_sm120(yv0, tid >> 4, row, rows, 2560, tid, aq_out, sa_out);

    if (tid < 64) {
      float wf1[8], out1[8];
      unpack_bf16x8_to_f32(wv1, wf1);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = f1[u] * inv_rms;
        out1[u] = v * wf1[u];
      }
      const uint4 yv1 = pack_f32x8_to_bf16x8(out1);
      y4[256 + tid] = yv1;
      quant_bf16x8_halfwarp_sm120(yv1, 16 + (tid >> 4), row, rows, 2560, 256 + tid, aq_out, sa_out);
    }
    basic_pdl_launch_dependents();
    return;
  }

  // Generic fallback for hidden != 2560 (requires hidden % 128 == 0)
  basic_pdl_wait();
  float sq = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    sq = fmaf(v, v, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(xr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    yr[i] = __float2bfloat16_rn(v * w);
  }
  __syncthreads();
  const int k_blocks = hidden >> 7;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  for (int kb = hw; kb < k_blocks; kb += 16) {
    const int vec_idx = (kb << 4) + lane16;
    const uint4 yv = reinterpret_cast<const uint4*>(yr)[vec_idx];
    quant_bf16x8_halfwarp_sm120(yv, kb, row, rows, hidden, vec_idx, aq_out, sa_out);
  }
  basic_pdl_launch_dependents();
}

// Dual-output fused residual add + RMSNorm: writes bit-exact BF16 `residual` & `normed`
// AND SM120 block128 FP8 `(aq_out, sa_out)` in one single pass.
// Grid: [rows, 1, 1], Block: [256, 1, 1], PDL.
extern "C" __global__ __launch_bounds__(256, 4) void add_rms_norm_bf16_fp8_v2(
    bf16* __restrict__ residual,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ weight,
    bf16* __restrict__ normed,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  bf16* rr = residual + (long long)row * hidden;
  const bf16* dr = delta + (long long)row * hidden;
  bf16* nr = normed + (long long)row * hidden;

  if (hidden == 2560) {
    __shared__ float s_x[2560];
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    const uint4 wv0 = w4[tid];
    uint4 wv1 = make_uint4(0, 0, 0, 0);
    if (tid < 64) wv1 = w4[256 + tid];

    basic_pdl_wait();

    uint4* r4 = reinterpret_cast<uint4*>(rr);
    const uint4* d4 = reinterpret_cast<const uint4*>(dr);
    uint4* n4 = reinterpret_cast<uint4*>(nr);
    float rf0[8], df0[8], sum0[8], f0[8];
    unpack_bf16x8_to_f32(r4[tid], rf0);
    unpack_bf16x8_to_f32(d4[tid], df0);
#pragma unroll
    for (int u = 0; u < 8; ++u) sum0[u] = rf0[u] + df0[u];
    const uint4 rv0 = pack_f32x8_to_bf16x8(sum0);
    __stcs(&r4[tid], rv0);
    unpack_bf16x8_to_f32(rv0, f0);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
    sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);

    float f1[8];
    if (tid < 64) {
      float rf1[8], df1[8], sum1[8];
      unpack_bf16x8_to_f32(r4[256 + tid], rf1);
      unpack_bf16x8_to_f32(d4[256 + tid], df1);
#pragma unroll
      for (int u = 0; u < 8; ++u) sum1[u] = rf1[u] + df1[u];
      const uint4 rv1 = pack_f32x8_to_bf16x8(sum1);
      __stcs(&r4[256 + tid], rv1);
      unpack_bf16x8_to_f32(rv1, f1);
      sx4[512 + tid * 2 + 0] = make_float4(f1[0], f1[1], f1[2], f1[3]);
      sx4[512 + tid * 2 + 1] = make_float4(f1[4], f1[5], f1[6], f1[7]);
    }
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / 2560.0f + eps);

    float wf0[8], out0[8];
    unpack_bf16x8_to_f32(wv0, wf0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = f0[u] * inv_rms;
      out0[u] = v * wf0[u];
    }
    const uint4 nv0 = pack_f32x8_to_bf16x8(out0);
    n4[tid] = nv0;
    quant_bf16x8_halfwarp_sm120(nv0, tid >> 4, row, rows, 2560, tid, aq_out, sa_out);

    if (tid < 64) {
      float wf1[8], out1[8];
      unpack_bf16x8_to_f32(wv1, wf1);
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float v = f1[u] * inv_rms;
        out1[u] = v * wf1[u];
      }
      const uint4 nv1 = pack_f32x8_to_bf16x8(out1);
      n4[256 + tid] = nv1;
      quant_bf16x8_halfwarp_sm120(nv1, 16 + (tid >> 4), row, rows, 2560, 256 + tid, aq_out, sa_out);
    }
    basic_pdl_launch_dependents();
    return;
  }

  basic_pdl_wait();
  float sq = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) + __bfloat162float(dr[i]);
    bf16 bv = __float2bfloat16_rn(v);
    rr[i] = bv;
    float f = __bfloat162float(bv);
    sq = fmaf(f, f, sq);
  }
  const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)hidden + eps);
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = __bfloat162float(rr[i]) * inv_rms;
    float w = __bfloat162float(weight[i]);
    nr[i] = __float2bfloat16_rn(v * w);
  }
  __syncthreads();
  const int k_blocks = hidden >> 7;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  for (int kb = hw; kb < k_blocks; kb += 16) {
    const int vec_idx = (kb << 4) + lane16;
    const uint4 nv = reinterpret_cast<const uint4*>(nr)[vec_idx];
    quant_bf16x8_halfwarp_sm120(nv, kb, row, rows, hidden, vec_idx, aq_out, sa_out);
  }
  basic_pdl_launch_dependents();
}

// Fused SwiGLU -> SM120 block128 FP8 (AQ, MN-major SA), skipping intermediate BF16 write/read!
// Grid: [rows, ceil((inter / 128) / 8), 1], Block: [128, 1, 1] (8 half-warps = 1024 elems/CTA), PDL.
extern "C" __global__ __launch_bounds__(128) void silu_mul_fp8_sm120_v2(
    const bf16* __restrict__ gate_up,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out,
    int rows,
    int inter,
    float limit) {
  const int row = blockIdx.x;
  const int kb = blockIdx.y * (blockDim.x >> 4) + (threadIdx.x >> 4);
  const int lane16 = threadIdx.x & 15;
  if (row >= rows || (kb << 7) >= inter) return;

  basic_pdl_wait();
  const int vec_idx = (kb << 4) + lane16;
  const int col8 = vec_idx << 3;
  const bf16* r = gate_up + (long long)row * (2 * inter);
  const uint4 gv = __ldcs(reinterpret_cast<const uint4*>(r + col8));
  const uint4 uv = __ldcs(reinterpret_cast<const uint4*>(r + inter + col8));
  float gf[8], uf[8], of[8];
  unpack_bf16x8_to_f32(gv, gf);
  unpack_bf16x8_to_f32(uv, uf);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    float g = gf[u];
    float up = uf[u];
    g = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
      g = fminf(g, limit);
      up = fmaxf(-limit, fminf(up, limit));
    }
    of[u] = g * up;
  }
  const uint4 ov = pack_f32x8_to_bf16x8(of);
  quant_bf16x8_halfwarp_sm120(ov, kb, row, rows, inter, vec_idx, aq_out, sa_out);
  basic_pdl_launch_dependents();
}
