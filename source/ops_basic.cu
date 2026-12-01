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
