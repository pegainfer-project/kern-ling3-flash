// SPDX-License-Identifier: Apache-2.0
// Kimi Delta Attention (KDA) CUDA kernels for Ling-3.0-flash-fp4:
//   - Depthwise causal short conv1d (W=4, silu, no bias): prefill, decode, verify (rows=R), commit
//   - Safe-gate KDA recurrence (H=32, K=128, V=128, FP32 state, lower_bound=-5.0, L2 eps=1e-6):
//     recurrent prefill (T <= 64), decode (rows=1), verify (rows=R), state commit
//
// KDA per-sequence state layout (per KDA layer line = 2,170,880 bytes):
//   [0 .. 2,097,152)       : float S[32][128][128]   (H=32, V=128, K=128 contiguous)
//   [2,097,152 .. 2,170,880): bf16 conv[3][12288]    (3 history taps oldest->newest, q|k|v)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int KDA_H = 32;
static constexpr int KDA_D = 128;
static constexpr int KDA_PROJ = KDA_H * KDA_D;          // 4096
static constexpr int KDA_QKV = 3 * KDA_PROJ;            // 12288
static constexpr int KDA_QKVFG = 5 * KDA_PROJ;          // 20480
static constexpr long long KDA_STATE_BYTES = (long long)KDA_H * KDA_D * KDA_D * 4LL; // 2,097,152
static constexpr long long KDA_CONV_BYTES = 3LL * KDA_QKV * 2LL;                      // 73,728
static constexpr long long KDA_LINE_BYTES = KDA_STATE_BYTES + KDA_CONV_BYTES;         // 2,170,880
static constexpr float KDA_LOWER_BOUND = -5.0f;
static constexpr float KDA_L2_EPS = 1e-6f;
static constexpr float KDA_Q_SCALE = 0.088388347648318447f; // 1 / sqrt(128)

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem4[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 4) ? smem4[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) smem4[0] = x;
  }
  __syncthreads();
  const float res = smem4[0];
  __syncthreads();
  return res;
}

// ============================================================================
// Short Conv1d (W=4, silu, no bias) on q|k|v (12288 channels)
// ============================================================================

// Single-sequence chunked prefill conv1d.
// Grid: [48, 1, 1], Block: [256, 1, 1] (48 * 256 = 12288 channels)
extern "C" __global__ void kda_conv1d_prefill(
    const bf16* __restrict__ qkvfg,     // [T, 20480] bf16
    const bf16* __restrict__ conv_w,    // [12288, 4] bf16
    void* __restrict__ kda_state,       // per-seq state base
    const int* __restrict__ kda_lines,  // [35, max_seqs] i32
    const long long* __restrict__ positions, // [T] i64
    bf16* __restrict__ qkv_out,         // [T, 12288] bf16
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= KDA_QKV) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  const bool reset = (positions[0] == 0);
  float h0 = reset ? 0.0f : __bfloat162float(hist[0 * KDA_QKV + c]);
  float h1 = reset ? 0.0f : __bfloat162float(hist[1 * KDA_QKV + c]);
  float h2 = reset ? 0.0f : __bfloat162float(hist[2 * KDA_QKV + c]);

  for (int t = 0; t < T; ++t) {
    const float x = __bfloat162float(qkvfg[(long long)t * KDA_QKVFG + c]);
    const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
    qkv_out[(long long)t * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc));
    h0 = h1;
    h1 = h2;
    h2 = x;
  }

  hist[0 * KDA_QKV + c] = __float2bfloat16_rn(h0);
  hist[1 * KDA_QKV + c] = __float2bfloat16_rn(h1);
  hist[2 * KDA_QKV + c] = __float2bfloat16_rn(h2);
}

// Batched decode conv1d (rows = 1 per seq).
// Grid: [48, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_decode(
    const bf16* __restrict__ qkvfg,     // [seqs, 20480] bf16
    const bf16* __restrict__ conv_w,    // [12288, 4] bf16
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,  // [35, max_seqs] i32
    bf16* __restrict__ qkv_out,         // [seqs, 12288] bf16
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  if (c >= KDA_QKV || seq >= seqs) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  const float h0 = __bfloat162float(hist[0 * KDA_QKV + c]);
  const float h1 = __bfloat162float(hist[1 * KDA_QKV + c]);
  const float h2 = __bfloat162float(hist[2 * KDA_QKV + c]);
  const bf16 x_bf = qkvfg[(long long)seq * KDA_QKVFG + c];
  const float x = __bfloat162float(x_bf);

  const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
  qkv_out[(long long)seq * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc));

  hist[0 * KDA_QKV + c] = hist[1 * KDA_QKV + c];
  hist[1 * KDA_QKV + c] = hist[2 * KDA_QKV + c];
  hist[2 * KDA_QKV + c] = x_bf;
}

// Batched speculative verify conv1d (rows = R per seq, 2 <= R <= 8, non-mutating on conv_hist).
// Saves raw (x_0 .. x_{R-1}) into conv_raw_step[layer_kda_idx][seq][R][12288] for commit after nacc.
// Grid: [48, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_verify(
    const bf16* __restrict__ qkvfg,         // [seqs * rows, 20480] bf16
    const bf16* __restrict__ conv_w,        // [12288, 4] bf16
    const void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs] i32
    bf16* __restrict__ qkv_out,             // [seqs * rows, 12288] bf16
    bf16* __restrict__ conv_raw_step,       // [35, max_seqs, rows, 12288] bf16
    int seqs,
    int rows,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  if (c >= KDA_QKV || seq >= seqs) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  const bf16* hist = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  float h0 = __bfloat162float(hist[0 * KDA_QKV + c]);
  float h1 = __bfloat162float(hist[1 * KDA_QKV + c]);
  float h2 = __bfloat162float(hist[2 * KDA_QKV + c]);

  const long long raw_base = ((long long)layer_kda_idx * max_seqs + seq) * (long long)rows * KDA_QKV;
  for (int r = 0; r < rows; ++r) {
    const long long tok_row = (long long)seq * rows + r;
    const bf16 x_bf = qkvfg[tok_row * KDA_QKVFG + c];
    const float x = __bfloat162float(x_bf);
    const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
    qkv_out[tok_row * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc));
    conv_raw_step[raw_base + (long long)r * KDA_QKV + c] = x_bf;
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
}

// Commit conv1d history across all 35 KDA layers given nacc[seq] in [1 .. rows].
// Grid: [48, seqs, 35], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_commit(
    const bf16* __restrict__ conv_raw_step, // [35, max_seqs, rows, 12288] bf16
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs] i32
    const int* __restrict__ nacc,           // [seqs] i32
    int seqs,
    int rows,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (c >= KDA_QKV || seq >= seqs) return;

  int n = nacc[seq];
  if (n < 1) n = 1;
  if (n > rows) n = rows;

  const int line = kda_lines[lk * max_seqs + seq];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);
  const long long raw_base = ((long long)lk * max_seqs + seq) * (long long)rows * KDA_QKV;

  const bf16 h1 = hist[1 * KDA_QKV + c];
  const bf16 h2 = hist[2 * KDA_QKV + c];

  // Virtual stream [h0, h1, h2, x_0, ..., x_{n-1}]; new history is indices [n, n+1, n+2].
  bf16 out_h[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int idx = n + t;
    if (idx == 1) {
      out_h[t] = h1;
    } else if (idx == 2) {
      out_h[t] = h2;
    } else {
      out_h[t] = conv_raw_step[raw_base + (long long)(idx - 3) * KDA_QKV + c];
    }
  }
  hist[0 * KDA_QKV + c] = out_h[0];
  hist[1 * KDA_QKV + c] = out_h[1];
  hist[2 * KDA_QKV + c] = out_h[2];
}

// ============================================================================
// KDA Recurrence (FP32 state S[H=32, V=128, K=128], safe_gate lower_bound=-5)
// ============================================================================

// Batched decode KDA step (rows = 1 per seq).
// Grid: [32, seqs, 1], Block: [128, 1, 1]
extern "C" __global__ void kda_decode_step(
    const bf16* __restrict__ qkv,       // [seqs, 12288] post-conv1d (q|k|v)
    const bf16* __restrict__ qkvfg,     // [seqs, 20480] (f at offset 12288)
    const bf16* __restrict__ b_raw,     // [seqs, 32]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,  // [35, max_seqs]
    bf16* __restrict__ out,             // [seqs, 4096]
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[KDA_D];
  __shared__ float s_k[KDA_D];
  __shared__ float s_dec[KDA_D];
  __shared__ float s_v[KDA_D];
  __shared__ float smem_red[4];

  const bf16* row_qkv = qkv + (long long)seq * KDA_QKV;
  const bf16* row_f = qkvfg + (long long)seq * KDA_QKVFG + 3 * KDA_PROJ;

  const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
  const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
  const float vv = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + tid]);
  const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

  const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
  const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);

  const float exp_a = expf(A_log[h]);
  const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + dt_bias[h * KDA_D + tid]));
  s_q[tid] = qv * q_inv;
  s_k[tid] = kv * k_inv;
  s_dec[tid] = expf(g);
  s_v[tid] = vv;
  __syncthreads();

  const float beta = sigmoid_f32(__bfloat162float(b_raw[(long long)seq * KDA_H + h]));
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  float* S = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;
  const float4 q4 = *reinterpret_cast<const float4*>(s_q + k0);
  const float4 k4 = *reinterpret_cast<const float4*>(s_k + k0);
  const float4 d4 = *reinterpret_cast<const float4*>(s_dec + k0);

  bf16* out_row = out + (long long)seq * KDA_PROJ + h * KDA_D;

  for (int v = wid; v < KDA_D; v += 4) {
    float4* sp = reinterpret_cast<float4*>(S + v * KDA_D + k0);
    float4 s4 = *sp;
    s4.x *= d4.x;
    s4.y *= d4.y;
    s4.z *= d4.z;
    s4.w *= d4.w;

    float pred = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
    pred = warp_sum(pred);
    pred = __shfl_sync(0xffffffffu, pred, 0);
    const float delta = beta * (s_v[v] - pred);

    s4.x = fmaf(delta, k4.x, s4.x);
    s4.y = fmaf(delta, k4.y, s4.y);
    s4.z = fmaf(delta, k4.z, s4.z);
    s4.w = fmaf(delta, k4.w, s4.w);
    *sp = s4;

    float ov = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
    ov = warp_sum(ov);
    if (lane == 0) {
      out_row[v] = __float2bfloat16_rn(ov);
    }
  }
}

static constexpr int KDA_MAX_VERIFY_ROWS = 8;

// Batched speculative verify KDA step (rows = R per seq, 2 <= R <= 8).
// Reads S_{p-1} ONCE, writes S_p back to kda_state (committed for nacc=1),
// and stages S_{p+1}..S_{p+R-1} into kda_state_steps[lk][seq][0..R-2] for commit if nacc >= 2.
// Grid: [32, seqs, 1], Block: [128, 1, 1]
extern "C" __global__ void kda_verify_step(
    const bf16* __restrict__ qkv,           // [seqs * rows, 12288]
    const bf16* __restrict__ qkvfg,         // [seqs * rows, 20480]
    const bf16* __restrict__ b_raw,         // [seqs * rows, 32]
    const float* __restrict__ A_log,        // [32]
    const float* __restrict__ dt_bias,      // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs]
    float* __restrict__ kda_state_steps,    // [35, max_seqs, rows - 1, 32, 128, 128] fp32
    bf16* __restrict__ out,                 // [seqs * rows, 4096]
    int seqs,
    int rows,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[KDA_MAX_VERIFY_ROWS][KDA_D];
  __shared__ float s_k[KDA_MAX_VERIFY_ROWS][KDA_D];
  __shared__ float s_dec[KDA_MAX_VERIFY_ROWS][KDA_D];
  __shared__ float s_v[KDA_MAX_VERIFY_ROWS][KDA_D];
  __shared__ float smem_red[4];

  const float exp_a = expf(A_log[h]);
  const float bias_val = dt_bias[h * KDA_D + tid];
  float beta_r[KDA_MAX_VERIFY_ROWS];

  for (int r = 0; r < rows; ++r) {
    const long long row = (long long)seq * rows + r;
    const bf16* row_qkv = qkv + row * KDA_QKV;
    const bf16* row_f = qkvfg + row * KDA_QKVFG + 3 * KDA_PROJ;

    const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
    const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
    const float vv = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + tid]);
    const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

    const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
    const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);
    const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val));

    s_q[r][tid] = qv * q_inv;
    s_k[r][tid] = kv * k_inv;
    s_dec[r][tid] = expf(g);
    s_v[r][tid] = vv;
    beta_r[r] = sigmoid_f32(__bfloat162float(b_raw[row * KDA_H + h]));
    __syncthreads();
  }

  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  float* S0 = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
  const int n_steps = rows - 1;
  const long long step_head_stride = (long long)KDA_H * KDA_D * KDA_D;
  float* S_steps_base = kda_state_steps +
      (((long long)layer_kda_idx * max_seqs + seq) * n_steps) * step_head_stride +
      (long long)h * KDA_D * KDA_D;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;

  for (int v = wid; v < KDA_D; v += 4) {
    float4* sp0 = reinterpret_cast<float4*>(S0 + v * KDA_D + k0);
    float4 s4 = *sp0;

    for (int r = 0; r < rows; ++r) {
      const float4 qr = *reinterpret_cast<const float4*>(s_q[r] + k0);
      const float4 kr = *reinterpret_cast<const float4*>(s_k[r] + k0);
      const float4 dr = *reinterpret_cast<const float4*>(s_dec[r] + k0);

      s4.x *= dr.x; s4.y *= dr.y; s4.z *= dr.z; s4.w *= dr.w;
      float pred = warp_sum(s4.x * kr.x + s4.y * kr.y + s4.z * kr.z + s4.w * kr.w);
      pred = __shfl_sync(0xffffffffu, pred, 0);
      const float delta = beta_r[r] * (s_v[r][v] - pred);
      s4.x = fmaf(delta, kr.x, s4.x);
      s4.y = fmaf(delta, kr.y, s4.y);
      s4.z = fmaf(delta, kr.z, s4.z);
      s4.w = fmaf(delta, kr.w, s4.w);

      if (r == 0) {
        *sp0 = s4;
      } else {
        float4* spr = reinterpret_cast<float4*>(
            S_steps_base + (long long)(r - 1) * step_head_stride + v * KDA_D + k0);
        *spr = s4;
      }

      float ov = warp_sum(s4.x * qr.x + s4.y * qr.y + s4.z * qr.z + s4.w * qr.w);
      if (lane == 0) {
        bf16* out_r = out + (long long)(seq * rows + r) * KDA_PROJ + h * KDA_D;
        out_r[v] = __float2bfloat16_rn(ov);
      }
    }
  }
}

// Commit KDA recurrent state across all 35 layers when nacc[seq] >= 2.
// Grid: [32, seqs, 35], Block: [256, 1, 1]
extern "C" __global__ void kda_state_commit(
    const float* __restrict__ kda_state_steps, // [35, max_seqs, rows - 1, 32, 128, 128] fp32
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,         // [35, max_seqs]
    const int* __restrict__ nacc,              // [seqs]
    int seqs,
    int rows,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (h >= KDA_H || seq >= seqs) return;
  int n = nacc[seq];
  if (n < 2) return;
  if (n > rows) n = rows;
  const int step_idx = n - 2; // 0 for nacc=2, 1 for nacc=3, ..., rows-2 for nacc=rows
  const int n_steps = rows - 1;

  const int line = kda_lines[lk * max_seqs + seq];
  float4* dst = reinterpret_cast<float4*>(
      reinterpret_cast<float*>(reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) +
      (long long)h * KDA_D * KDA_D);
  const float4* src = reinterpret_cast<const float4*>(
      kda_state_steps +
      ((((long long)lk * max_seqs + seq) * n_steps + step_idx) * KDA_H + h) * KDA_D * KDA_D);

  // 128 * 128 floats = 4096 float4s
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Single-sequence recurrent KDA prefill (exact FP32 recurrence, used for T <= 64 and Level 0 oracle).
// Holds S[v_slice][128] in registers across all T tokens so S is loaded once and stored once!
// Grid: [32, 16, 1], Block: [128, 1, 1] (blockIdx.y splits V=128 into 16 tiles of 8 v-rows -> 512 blocks!)
extern "C" __global__ void kda_recurrent_prefill(
    const bf16* __restrict__ qkv,            // [T, 12288] post-conv1d
    const bf16* __restrict__ qkvfg,          // [T, 20480]
    const bf16* __restrict__ b_raw,          // [T, 32]
    const float* __restrict__ A_log,         // [32]
    const float* __restrict__ dt_bias,       // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ out,                  // [T, 4096]
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int v_tile = blockIdx.y; // 0..15, each owns 8 v-rows (2 per warp across 4 warps)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (h >= KDA_H || v_tile >= 16) return;

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  float* S = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
  const bool reset = (positions[0] == 0);

  const int v0 = v_tile * 8 + wid * 2;
  const int v1 = v0 + 1;
  const int k0 = lane * 4;

  float4 s0 = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(S + v0 * KDA_D + k0);
  float4 s1 = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(S + v1 * KDA_D + k0);

  __shared__ float s_q[KDA_D];
  __shared__ float s_k[KDA_D];
  __shared__ float s_dec[KDA_D];
  __shared__ float smem_red[4];

  const float exp_a = expf(A_log[h]);
  const float bias_val = dt_bias[h * KDA_D + tid];

  for (int t = 0; t < T; ++t) {
    const bf16* row_qkv = qkv + (long long)t * KDA_QKV;
    const bf16* row_f = qkvfg + (long long)t * KDA_QKVFG + 3 * KDA_PROJ;

    const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
    const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
    const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

    const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
    const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);
    const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val));

    s_q[tid] = qv * q_inv;
    s_k[tid] = kv * k_inv;
    s_dec[tid] = expf(g);
    __syncthreads();

    const float beta = sigmoid_f32(__bfloat162float(b_raw[(long long)t * KDA_H + h]));
    const float4 q4 = *reinterpret_cast<const float4*>(s_q + k0);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + k0);
    const float4 d4 = *reinterpret_cast<const float4*>(s_dec + k0);

    // v0
    s0.x *= d4.x; s0.y *= d4.y; s0.z *= d4.z; s0.w *= d4.w;
    float p0 = warp_sum(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
    p0 = __shfl_sync(0xffffffffu, p0, 0);
    const float vv0 = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + v0]);
    const float dl0 = beta * (vv0 - p0);
    s0.x = fmaf(dl0, k4.x, s0.x); s0.y = fmaf(dl0, k4.y, s0.y);
    s0.z = fmaf(dl0, k4.z, s0.z); s0.w = fmaf(dl0, k4.w, s0.w);
    float ov0 = warp_sum(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
    if (lane == 0) out[(long long)t * KDA_PROJ + h * KDA_D + v0] = __float2bfloat16_rn(ov0);

    // v1
    s1.x *= d4.x; s1.y *= d4.y; s1.z *= d4.z; s1.w *= d4.w;
    float p1 = warp_sum(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
    p1 = __shfl_sync(0xffffffffu, p1, 0);
    const float vv1 = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + v1]);
    const float dl1 = beta * (vv1 - p1);
    s1.x = fmaf(dl1, k4.x, s1.x); s1.y = fmaf(dl1, k4.y, s1.y);
    s1.z = fmaf(dl1, k4.z, s1.z); s1.w = fmaf(dl1, k4.w, s1.w);
    float ov1 = warp_sum(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
    if (lane == 0) out[(long long)t * KDA_PROJ + h * KDA_D + v1] = __float2bfloat16_rn(ov1);
    __syncthreads();
  }

  *reinterpret_cast<float4*>(S + v0 * KDA_D + k0) = s0;
  *reinterpret_cast<float4*>(S + v1 * KDA_D + k0) = s1;
}

// ============================================================================
// Bit-exact Optimized KDA v2 Kernels (SM121):
//   - kda_conv1d_prefill_vec + kda_conv1d_prefill_save_hist: T-tiled uint4 vectorized
//   - kda_recurrent_prefill_qw8_fused: quarter-warp (8 lanes/v-row -> 6.7x fewer SHFL)
//     chunked BT=16 SMEM staging + fused kda_o_norm, 0 spills, 0 workspace, bit-exact!
//   - kda_decode_fused: fused conv1d + 2-row unrolled decode + o_norm, 0 spills, PDL
//   - kda_verify_fused: fused conv1d + 2-row unrolled replay-on-commit verify + o_norm,
//     0 spills, eliminates 3.52 GB kda_state_steps workspace, PDL
//   - kda_conv1d_commit_vec & kda_state_commit_replay: uint4 conv commit & 2-row replay, PDL
// ============================================================================

static constexpr int KDA_REPLAY_STRIDE = 3 * KDA_D + 4; // 388 floats (16B aligned)

__device__ __forceinline__ void kda_pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void kda_pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void warp_sum_xor4(float& v0, float& v1, float& v2, float& v3) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float t0 = __shfl_xor_sync(0xffffffffu, v0, o);
    const float t1 = __shfl_xor_sync(0xffffffffu, v1, o);
    const float t2 = __shfl_xor_sync(0xffffffffu, v2, o);
    const float t3 = __shfl_xor_sync(0xffffffffu, v3, o);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
  }
}

// Parallel T-tiled vectorized uint4 conv1d prefill (read-only on hist -> 100% race-free, bit-exact!).
// Grid: [12, ceil(T / 64), 1], Block: [128, 1, 1]
extern "C" __global__ __launch_bounds__(128, 4) void kda_conv1d_prefill_vec(
    const bf16* __restrict__ qkvfg,          // [T, 20480]
    const bf16* __restrict__ conv_w,         // [12288, 4]
    const void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ qkv_out,              // [T, 12288]
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int c0 = (blockIdx.x * 128 + threadIdx.x) * 8;
  const int t0 = blockIdx.y * 64;
  if (c0 >= KDA_QKV || t0 >= T) return;
  const int t_end = min(t0 + 64, T);

  float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint2 wu = *reinterpret_cast<const uint2*>(conv_w + (c0 + i) * 4);
    const bf16* wp = reinterpret_cast<const bf16*>(&wu);
    w0[i] = __bfloat162float(wp[0]);
    w1[i] = __bfloat162float(wp[1]);
    w2[i] = __bfloat162float(wp[2]);
    w3[i] = __bfloat162float(wp[3]);
  }

  kda_pdl_wait();

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  const bf16* hist = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const bool reset = (positions[0] == 0);
  auto load_tap = [&](int t_idx, float dst[8]) {
    uint4 v;
    if (t_idx >= 0) {
      v = *reinterpret_cast<const uint4*>(qkvfg + (long long)t_idx * KDA_QKVFG + c0);
    } else if (!reset) {
      v = *reinterpret_cast<const uint4*>(hist + (long long)(3 + t_idx) * KDA_QKV + c0);
    } else {
      v = make_uint4(0u, 0u, 0u, 0u);
    }
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  };

  float h0[8], h1[8], h2[8];
  load_tap(t0 - 3, h0);
  load_tap(t0 - 2, h1);
  load_tap(t0 - 1, h2);

  for (int t = t0; t < t_end; ++t) {
    const uint4 xv = *reinterpret_cast<const uint4*>(qkvfg + (long long)t * KDA_QKVFG + c0);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(x2[i]);
      const int k0 = 2 * i;
      const int k1 = k0 + 1;
      const float a0 = fmaf(w3[k0], xf.x, fmaf(w2[k0], h2[k0], fmaf(w1[k0], h1[k0], w0[k0] * h0[k0])));
      const float a1 = fmaf(w3[k1], xf.y, fmaf(w2[k1], h2[k1], fmaf(w1[k1], h1[k1], w0[k1] * h0[k1])));
      o2[i] = __floats2bfloat162_rn(silu_f32(a0), silu_f32(a1));
      h0[k0] = h1[k0]; h1[k0] = h2[k0]; h2[k0] = xf.x;
      h0[k1] = h1[k1]; h1[k1] = h2[k1]; h2[k1] = xf.y;
    }
    *reinterpret_cast<uint4*>(qkv_out + (long long)t * KDA_QKV + c0) = ov;
  }
  kda_pdl_launch_dependents();
}

// Save final 3 taps to conv1d history after parallel kda_conv1d_prefill_vec (100% race-free!).
// Grid: [12, 1, 1], Block: [128, 1, 1]
extern "C" __global__ void kda_conv1d_prefill_save_hist(
    const bf16* __restrict__ qkvfg,          // [T, 20480]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int c0 = (blockIdx.x * 128 + threadIdx.x) * 8;
  if (c0 >= KDA_QKV) return;

  kda_pdl_wait();

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const bool reset = (positions[0] == 0);
  const uint4 old_h1 = reset ? make_uint4(0u, 0u, 0u, 0u) : *reinterpret_cast<const uint4*>(hist + 1 * KDA_QKV + c0);
  const uint4 old_h2 = reset ? make_uint4(0u, 0u, 0u, 0u) : *reinterpret_cast<const uint4*>(hist + 2 * KDA_QKV + c0);

  uint4 new_h[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int t_idx = T - 3 + k;
    if (t_idx >= 0) {
      new_h[k] = *reinterpret_cast<const uint4*>(qkvfg + (long long)t_idx * KDA_QKVFG + c0);
    } else if (t_idx == -1) {
      new_h[k] = old_h2;
    } else if (t_idx == -2) {
      new_h[k] = old_h1;
    } else {
      new_h[k] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  *reinterpret_cast<uint4*>(hist + 0 * KDA_QKV + c0) = new_h[0];
  *reinterpret_cast<uint4*>(hist + 1 * KDA_QKV + c0) = new_h[1];
  *reinterpret_cast<uint4*>(hist + 2 * KDA_QKV + c0) = new_h[2];
  kda_pdl_launch_dependents();
}

// Quarter-warp (8 lanes/v-row -> 4 v-rows/warp, 6.7x fewer SHFL) chunked BT=16 bit-exact
// KDA recurrent prefill with fused kda_o_norm!
// Grid: [32, 1, 1], Block: [512, 1, 1] (16 warps = 64 quarter-warps x 2 v-rows = 128 v-rows)
extern "C" __global__ __launch_bounds__(512, 1) void kda_recurrent_prefill_qw8_fused(
    const bf16* __restrict__ qkv,            // [T, 12288] post-conv1d
    const bf16* __restrict__ qkvfg,          // [T, 20480] (f at +12288, g at +16384)
    const bf16* __restrict__ b_raw,          // [T, 32]
    const float* __restrict__ A_log,         // [32]
    const float* __restrict__ dt_bias,       // [4096]
    const bf16* __restrict__ o_norm_w,       // [128]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ out_normed,           // [T, 4096]
    int T,
    int layer_kda_idx,
    int max_seqs,
    float eps) {
  constexpr int BT = 16;
  constexpr int V_QW = 2;

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int qsub = lane >> 3; // 0..3
  const int ql = lane & 7;    // 0..7
  if (h >= KDA_H) return;

  __shared__ float s_q[BT][KDA_D];
  __shared__ float s_k[BT][KDA_D];
  __shared__ float s_dec[BT][KDA_D];
  __shared__ float s_v[BT][KDA_D];
  __shared__ float s_beta[BT];
  __shared__ bf16  s_out[BT][KDA_D];
  __shared__ float s_bias[KDA_D];
  __shared__ float s_ow[KDA_D];

  if (tid < KDA_D) {
    s_bias[tid] = dt_bias[h * KDA_D + tid];
    s_ow[tid] = __bfloat162float(o_norm_w[tid]);
  }

  const float exp_a = expf(A_log[h]);

  kda_pdl_wait();

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  float* S = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
  const bool reset = (positions[0] == 0);

  const int v_base_qw = (wid * 4 + qsub) * V_QW;
  const int k0 = ql * 4;
  const int k1 = (ql + 8) * 4;
  const int k2 = (ql + 16) * 4;
  const int k3 = (ql + 24) * 4;

  float4 s0[V_QW], s1[V_QW], s2[V_QW], s3[V_QW];
#pragma unroll
  for (int r = 0; r < V_QW; ++r) {
    float* row = S + (v_base_qw + r) * KDA_D;
    s0[r] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(row + k0);
    s1[r] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(row + k1);
    s2[r] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(row + k2);
    s3[r] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(row + k3);
  }
  __syncthreads();

  for (int t0 = 0; t0 < T; t0 += BT) {
    const int t_cnt = min(BT, T - t0);

    // Phase 1: Warp-parallel prep (1 warp per token, exact baseline L2 reduction tree!)
    if (wid < t_cnt) {
      const int t = t0 + wid;
      const bf16* row_qkv = qkv + (long long)t * KDA_QKV;
      const bf16* row_f = qkvfg + (long long)t * KDA_QKVFG + 3 * KDA_PROJ;
      const bf16* qp = row_qkv + h * KDA_D;
      const bf16* kp = row_qkv + KDA_PROJ + h * KDA_D;
      const bf16* vp = row_qkv + 2 * KDA_PROJ + h * KDA_D;
      const bf16* fp = row_f + h * KDA_D;

      const float q0 = __bfloat162float(qp[0 * 32 + lane]);
      const float q1 = __bfloat162float(qp[1 * 32 + lane]);
      const float q2 = __bfloat162float(qp[2 * 32 + lane]);
      const float q3 = __bfloat162float(qp[3 * 32 + lane]);
      const float kv0 = __bfloat162float(kp[0 * 32 + lane]);
      const float kv1 = __bfloat162float(kp[1 * 32 + lane]);
      const float kv2 = __bfloat162float(kp[2 * 32 + lane]);
      const float kv3 = __bfloat162float(kp[3 * 32 + lane]);

      float qs0 = q0 * q0, qs1 = q1 * q1, qs2 = q2 * q2, qs3 = q3 * q3;
      warp_sum_xor4(qs0, qs1, qs2, qs3);
      const float q_inv = rsqrtf(((qs0 + qs2) + (qs1 + qs3)) + KDA_L2_EPS) * KDA_Q_SCALE;

      float ks0 = kv0 * kv0, ks1 = kv1 * kv1, ks2 = kv2 * kv2, ks3 = kv3 * kv3;
      warp_sum_xor4(ks0, ks1, ks2, ks3);
      const float k_inv = rsqrtf(((ks0 + ks2) + (ks1 + ks3)) + KDA_L2_EPS);

      const float f0 = __bfloat162float(fp[0 * 32 + lane]);
      const float f1 = __bfloat162float(fp[1 * 32 + lane]);
      const float f2 = __bfloat162float(fp[2 * 32 + lane]);
      const float f3 = __bfloat162float(fp[3 * 32 + lane]);

      s_q[wid][0 * 32 + lane] = q0 * q_inv;
      s_q[wid][1 * 32 + lane] = q1 * q_inv;
      s_q[wid][2 * 32 + lane] = q2 * q_inv;
      s_q[wid][3 * 32 + lane] = q3 * q_inv;
      s_k[wid][0 * 32 + lane] = kv0 * k_inv;
      s_k[wid][1 * 32 + lane] = kv1 * k_inv;
      s_k[wid][2 * 32 + lane] = kv2 * k_inv;
      s_k[wid][3 * 32 + lane] = kv3 * k_inv;
      s_dec[wid][0 * 32 + lane] = expf(KDA_LOWER_BOUND * sigmoid_f32(exp_a * (f0 + s_bias[0 * 32 + lane])));
      s_dec[wid][1 * 32 + lane] = expf(KDA_LOWER_BOUND * sigmoid_f32(exp_a * (f1 + s_bias[1 * 32 + lane])));
      s_dec[wid][2 * 32 + lane] = expf(KDA_LOWER_BOUND * sigmoid_f32(exp_a * (f2 + s_bias[2 * 32 + lane])));
      s_dec[wid][3 * 32 + lane] = expf(KDA_LOWER_BOUND * sigmoid_f32(exp_a * (f3 + s_bias[3 * 32 + lane])));
      s_v[wid][0 * 32 + lane] = __bfloat162float(vp[0 * 32 + lane]);
      s_v[wid][1 * 32 + lane] = __bfloat162float(vp[1 * 32 + lane]);
      s_v[wid][2 * 32 + lane] = __bfloat162float(vp[2 * 32 + lane]);
      s_v[wid][3 * 32 + lane] = __bfloat162float(vp[3 * 32 + lane]);
      if (lane == 0) {
        s_beta[wid] = sigmoid_f32(__bfloat162float(b_raw[(long long)t * KDA_H + h]));
      }
    }
    __syncthreads();

    // Phase 2: Quarter-warp sequential recurrence (ZERO syncs inside, 6.7x fewer SHFL!)
    for (int bt = 0; bt < t_cnt; ++bt) {
      const float4 q0v = *reinterpret_cast<const float4*>(s_q[bt] + k0);
      const float4 q1v = *reinterpret_cast<const float4*>(s_q[bt] + k1);
      const float4 q2v = *reinterpret_cast<const float4*>(s_q[bt] + k2);
      const float4 q3v = *reinterpret_cast<const float4*>(s_q[bt] + k3);
      const float4 k0v = *reinterpret_cast<const float4*>(s_k[bt] + k0);
      const float4 k1v = *reinterpret_cast<const float4*>(s_k[bt] + k1);
      const float4 k2v = *reinterpret_cast<const float4*>(s_k[bt] + k2);
      const float4 k3v = *reinterpret_cast<const float4*>(s_k[bt] + k3);
      const float4 d0v = *reinterpret_cast<const float4*>(s_dec[bt] + k0);
      const float4 d1v = *reinterpret_cast<const float4*>(s_dec[bt] + k1);
      const float4 d2v = *reinterpret_cast<const float4*>(s_dec[bt] + k2);
      const float4 d3v = *reinterpret_cast<const float4*>(s_dec[bt] + k3);
      const float beta = s_beta[bt];

#pragma unroll
      for (int r = 0; r < V_QW; ++r) {
        s0[r].x *= d0v.x; s0[r].y *= d0v.y; s0[r].z *= d0v.z; s0[r].w *= d0v.w;
        s1[r].x *= d1v.x; s1[r].y *= d1v.y; s1[r].z *= d1v.z; s1[r].w *= d1v.w;
        s2[r].x *= d2v.x; s2[r].y *= d2v.y; s2[r].z *= d2v.z; s2[r].w *= d2v.w;
        s3[r].x *= d3v.x; s3[r].y *= d3v.y; s3[r].z *= d3v.z; s3[r].w *= d3v.w;

        const float p0 = s0[r].x * k0v.x + s0[r].y * k0v.y + s0[r].z * k0v.z + s0[r].w * k0v.w;
        const float p1 = s1[r].x * k1v.x + s1[r].y * k1v.y + s1[r].z * k1v.z + s1[r].w * k1v.w;
        const float p2 = s2[r].x * k2v.x + s2[r].y * k2v.y + s2[r].z * k2v.z + s2[r].w * k2v.w;
        const float p3 = s3[r].x * k3v.x + s3[r].y * k3v.y + s3[r].z * k3v.z + s3[r].w * k3v.w;
        // Exact baseline o=16, o=8 reduction tree: (p[ql] + p[ql+16]) + (p[ql+8] + p[ql+24])
        float p = (p0 + p2) + (p1 + p3);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 1);

        const float dl = beta * (s_v[bt][v_base_qw + r] - p);
        s0[r].x = fmaf(dl, k0v.x, s0[r].x); s0[r].y = fmaf(dl, k0v.y, s0[r].y);
        s0[r].z = fmaf(dl, k0v.z, s0[r].z); s0[r].w = fmaf(dl, k0v.w, s0[r].w);
        s1[r].x = fmaf(dl, k1v.x, s1[r].x); s1[r].y = fmaf(dl, k1v.y, s1[r].y);
        s1[r].z = fmaf(dl, k1v.z, s1[r].z); s1[r].w = fmaf(dl, k1v.w, s1[r].w);
        s2[r].x = fmaf(dl, k2v.x, s2[r].x); s2[r].y = fmaf(dl, k2v.y, s2[r].y);
        s2[r].z = fmaf(dl, k2v.z, s2[r].z); s2[r].w = fmaf(dl, k2v.w, s2[r].w);
        s3[r].x = fmaf(dl, k3v.x, s3[r].x); s3[r].y = fmaf(dl, k3v.y, s3[r].y);
        s3[r].z = fmaf(dl, k3v.z, s3[r].z); s3[r].w = fmaf(dl, k3v.w, s3[r].w);

        const float o0 = s0[r].x * q0v.x + s0[r].y * q0v.y + s0[r].z * q0v.z + s0[r].w * q0v.w;
        const float o1 = s1[r].x * q1v.x + s1[r].y * q1v.y + s1[r].z * q1v.z + s1[r].w * q1v.w;
        const float o2 = s2[r].x * q2v.x + s2[r].y * q2v.y + s2[r].z * q2v.z + s2[r].w * q2v.w;
        const float o3 = s3[r].x * q3v.x + s3[r].y * q3v.y + s3[r].z * q3v.z + s3[r].w * q3v.w;
        float o = (o0 + o2) + (o1 + o3);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        if (ql == 0) s_out[bt][v_base_qw + r] = __float2bfloat16_rn(o);
      }
    }
    __syncthreads();

    // Phase 3: Fused bit-exact kda_o_norm + coalesced write to out_normed (1 warp per token!)
    if (wid < t_cnt) {
      const int t = t0 + wid;
      const float ov0 = __bfloat162float(s_out[wid][0 * 32 + lane]);
      const float ov1 = __bfloat162float(s_out[wid][1 * 32 + lane]);
      const float ov2 = __bfloat162float(s_out[wid][2 * 32 + lane]);
      const float ov3 = __bfloat162float(s_out[wid][3 * 32 + lane]);
      float sq0 = ov0 * ov0, sq1 = ov1 * ov1, sq2 = ov2 * ov2, sq3 = ov3 * ov3;
      warp_sum_xor4(sq0, sq1, sq2, sq3);
      const float inv_rms = rsqrtf(((sq0 + sq2) + (sq1 + sq3)) * (1.0f / 128.0f) + eps);

      const bf16* gp = qkvfg + (long long)t * KDA_QKVFG + 4 * KDA_PROJ + h * KDA_D;
      bf16* dst = out_normed + (long long)t * KDA_PROJ + h * KDA_D;
      dst[0 * 32 + lane] = __float2bfloat16_rn(ov0 * inv_rms * s_ow[0 * 32 + lane] * sigmoid_f32(__bfloat162float(gp[0 * 32 + lane])));
      dst[1 * 32 + lane] = __float2bfloat16_rn(ov1 * inv_rms * s_ow[1 * 32 + lane] * sigmoid_f32(__bfloat162float(gp[1 * 32 + lane])));
      dst[2 * 32 + lane] = __float2bfloat16_rn(ov2 * inv_rms * s_ow[2 * 32 + lane] * sigmoid_f32(__bfloat162float(gp[2 * 32 + lane])));
      dst[3 * 32 + lane] = __float2bfloat16_rn(ov3 * inv_rms * s_ow[3 * 32 + lane] * sigmoid_f32(__bfloat162float(gp[3 * 32 + lane])));
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < V_QW; ++r) {
    float* row = S + (v_base_qw + r) * KDA_D;
    *reinterpret_cast<float4*>(row + k0) = s0[r];
    *reinterpret_cast<float4*>(row + k1) = s1[r];
    *reinterpret_cast<float4*>(row + k2) = s2[r];
    *reinterpret_cast<float4*>(row + k3) = s3[r];
  }
  kda_pdl_launch_dependents();
}

// Vectorized uint4 conv1d history commit across all 35 KDA layers given nacc[seq] in [1 .. rows].
// Grid: [12, seqs, 35], Block: [128, 1, 1]
extern "C" __global__ void kda_conv1d_commit_vec(
    const bf16* __restrict__ conv_raw_step, // [35, max_seqs, rows, 12288] bf16
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs] i32
    const int* __restrict__ nacc,           // [seqs] i32
    int seqs,
    int rows,
    int max_seqs) {
  const int c0 = (blockIdx.x * 128 + threadIdx.x) * 8;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (c0 >= KDA_QKV || seq >= seqs) return;

  kda_pdl_wait();

  int n = nacc[seq];
  if (n < 1) n = 1;
  if (n > rows) n = rows;

  const int line = kda_lines[lk * max_seqs + seq];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);
  const long long raw_base = ((long long)lk * max_seqs + seq) * (long long)rows * KDA_QKV;

  const uint4 h1 = *reinterpret_cast<const uint4*>(hist + 1 * KDA_QKV + c0);
  const uint4 h2 = *reinterpret_cast<const uint4*>(hist + 2 * KDA_QKV + c0);

  uint4 out_h[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int idx = n + t;
    if (idx == 1) {
      out_h[t] = h1;
    } else if (idx == 2) {
      out_h[t] = h2;
    } else {
      out_h[t] = *reinterpret_cast<const uint4*>(conv_raw_step + raw_base + (long long)(idx - 3) * KDA_QKV + c0);
    }
  }
  *reinterpret_cast<uint4*>(hist + 0 * KDA_QKV + c0) = out_h[0];
  *reinterpret_cast<uint4*>(hist + 1 * KDA_QKV + c0) = out_h[1];
  *reinterpret_cast<uint4*>(hist + 2 * KDA_QKV + c0) = out_h[2];
  kda_pdl_launch_dependents();
}

// Bit-exact fused kda_conv1d_decode + kda_decode_step + kda_o_norm (Block=256 = 8 warps, 2-row unroll, PDL!).
// Grid: [32, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 4) void kda_decode_fused(
    const bf16* __restrict__ qkvfg,     // [seqs, 20480]
    const bf16* __restrict__ conv_w,    // [12288, 4]
    const bf16* __restrict__ b_raw,     // [seqs, 32]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [4096]
    const bf16* __restrict__ o_norm_w,  // [128]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,  // [35, max_seqs]
    bf16* __restrict__ out_normed,      // [seqs, 4096]
    int seqs,
    int layer_kda_idx,
    int max_seqs,
    float eps) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[KDA_D];
  __shared__ float s_k[KDA_D];
  __shared__ float s_dec[KDA_D];
  __shared__ float s_v[KDA_D];
  __shared__ float s_out[KDA_D];
  __shared__ float s_beta;
  __shared__ float smem_red[8];

  const int c_q = h * KDA_D + tid;
  const int c_k = KDA_PROJ + c_q;
  const int c_v = 2 * KDA_PROJ + c_q;

  uint2 wq_u2 = make_uint2(0u, 0u), wk_u2 = make_uint2(0u, 0u), wv_u2 = make_uint2(0u, 0u);
  float exp_a = 0.0f, bias_val = 0.0f, nw = 0.0f;
  if (tid < KDA_D) {
    wq_u2 = *reinterpret_cast<const uint2*>(conv_w + c_q * 4);
    wk_u2 = *reinterpret_cast<const uint2*>(conv_w + c_k * 4);
    wv_u2 = *reinterpret_cast<const uint2*>(conv_w + c_v * 4);
    exp_a = expf(A_log[h]);
    bias_val = dt_bias[c_q];
    nw = __bfloat162float(o_norm_w[tid]);
  }

  kda_pdl_wait();

  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  char* line_ptr = reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES;
  float* S = reinterpret_cast<float*>(line_ptr) + (long long)h * KDA_D * KDA_D;
  bf16* hist = reinterpret_cast<bf16*>(line_ptr + KDA_STATE_BYTES);
  const bf16* row_in = qkvfg + (long long)seq * KDA_QKVFG;

  float q_conv = 0.0f, k_conv = 0.0f, v_conv = 0.0f;
  if (tid < KDA_D) {
    const bf16 hq0 = hist[0 * KDA_QKV + c_q], hq1 = hist[1 * KDA_QKV + c_q], hq2 = hist[2 * KDA_QKV + c_q];
    const bf16 hk0 = hist[0 * KDA_QKV + c_k], hk1 = hist[1 * KDA_QKV + c_k], hk2 = hist[2 * KDA_QKV + c_k];
    const bf16 hv0 = hist[0 * KDA_QKV + c_v], hv1 = hist[1 * KDA_QKV + c_v], hv2 = hist[2 * KDA_QKV + c_v];

    const bf16 xq_bf = row_in[c_q], xk_bf = row_in[c_k], xv_bf = row_in[c_v];
    hist[0 * KDA_QKV + c_q] = hq1; hist[1 * KDA_QKV + c_q] = hq2; hist[2 * KDA_QKV + c_q] = xq_bf;
    hist[0 * KDA_QKV + c_k] = hk1; hist[1 * KDA_QKV + c_k] = hk2; hist[2 * KDA_QKV + c_k] = xk_bf;
    hist[0 * KDA_QKV + c_v] = hv1; hist[1 * KDA_QKV + c_v] = hv2; hist[2 * KDA_QKV + c_v] = xv_bf;

    const bf16* wq = reinterpret_cast<const bf16*>(&wq_u2);
    const bf16* wk = reinterpret_cast<const bf16*>(&wk_u2);
    const bf16* wv = reinterpret_cast<const bf16*>(&wv_u2);

    const float aq = fmaf(__bfloat162float(wq[3]), __bfloat162float(xq_bf),
                     fmaf(__bfloat162float(wq[2]), __bfloat162float(hq2),
                     fmaf(__bfloat162float(wq[1]), __bfloat162float(hq1),
                          __bfloat162float(wq[0]) * __bfloat162float(hq0))));
    const float ak = fmaf(__bfloat162float(wk[3]), __bfloat162float(xk_bf),
                     fmaf(__bfloat162float(wk[2]), __bfloat162float(hk2),
                     fmaf(__bfloat162float(wk[1]), __bfloat162float(hk1),
                          __bfloat162float(wk[0]) * __bfloat162float(hk0))));
    const float av = fmaf(__bfloat162float(wv[3]), __bfloat162float(xv_bf),
                     fmaf(__bfloat162float(wv[2]), __bfloat162float(hv2),
                     fmaf(__bfloat162float(wv[1]), __bfloat162float(hv1),
                          __bfloat162float(wv[0]) * __bfloat162float(hv0))));

    q_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(aq)));
    k_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(ak)));
    v_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(av)));

    const float q_w = warp_sum_xor(q_conv * q_conv);
    const float k_w = warp_sum_xor(k_conv * k_conv);
    if ((tid & 31) == 0) {
      smem_red[tid >> 5] = q_w;
      smem_red[4 + (tid >> 5)] = k_w;
    }
    if (tid == 0) {
      s_beta = sigmoid_f32(__bfloat162float(b_raw[(long long)seq * KDA_H + h]));
    }
  }
  __syncthreads();

  if (tid < KDA_D) {
    // Exact baseline block_sum_128 order: (s0 + s2) + (s1 + s3)
    const float q_sq = (smem_red[0] + smem_red[2]) + (smem_red[1] + smem_red[3]);
    const float k_sq = (smem_red[4] + smem_red[6]) + (smem_red[5] + smem_red[7]);
    const float q_inv = rsqrtf(q_sq + KDA_L2_EPS) * KDA_Q_SCALE;
    const float k_inv = rsqrtf(k_sq + KDA_L2_EPS);
    const float fv = __bfloat162float(row_in[3 * KDA_PROJ + c_q]);
    const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val));
    s_q[tid] = q_conv * q_inv;
    s_k[tid] = k_conv * k_inv;
    s_dec[tid] = expf(g);
    s_v[tid] = v_conv;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;
  const float4 q4 = *reinterpret_cast<const float4*>(s_q + k0);
  const float4 k4 = *reinterpret_cast<const float4*>(s_k + k0);
  const float4 d4 = *reinterpret_cast<const float4*>(s_dec + k0);
  const float beta = s_beta;

  for (int v = wid * 2; v < KDA_D; v += 16) {
    float4* sp0 = reinterpret_cast<float4*>(S + v * KDA_D + k0);
    float4* sp1 = reinterpret_cast<float4*>(S + (v + 1) * KDA_D + k0);
    float4 s0 = *sp0;
    float4 s1 = *sp1;

    s0.x *= d4.x; s0.y *= d4.y; s0.z *= d4.z; s0.w *= d4.w;
    s1.x *= d4.x; s1.y *= d4.y; s1.z *= d4.z; s1.w *= d4.w;

    const float p0 = warp_sum_xor(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
    const float p1 = warp_sum_xor(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
    const float dl0 = beta * (s_v[v] - p0);
    const float dl1 = beta * (s_v[v + 1] - p1);

    s0.x = fmaf(dl0, k4.x, s0.x); s0.y = fmaf(dl0, k4.y, s0.y);
    s0.z = fmaf(dl0, k4.z, s0.z); s0.w = fmaf(dl0, k4.w, s0.w);
    s1.x = fmaf(dl1, k4.x, s1.x); s1.y = fmaf(dl1, k4.y, s1.y);
    s1.z = fmaf(dl1, k4.z, s1.z); s1.w = fmaf(dl1, k4.w, s1.w);

    *sp0 = s0;
    *sp1 = s1;

    const float o0 = warp_sum_xor(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
    const float o1 = warp_sum_xor(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
    if (lane == 0) {
      s_out[v] = o0;
      s_out[v + 1] = o1;
    }
  }
  __syncthreads();

  float ov_f = 0.0f;
  if (tid < KDA_D) {
    ov_f = __bfloat162float(__float2bfloat16_rn(s_out[tid]));
    const float w_sq = warp_sum_xor(ov_f * ov_f);
    if ((tid & 31) == 0) smem_red[tid >> 5] = w_sq;
  }
  __syncthreads();
  if (tid < KDA_D) {
    const float sum_sq = (smem_red[0] + smem_red[2]) + (smem_red[1] + smem_red[3]);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
    const float gv = __bfloat162float(row_in[4 * KDA_PROJ + c_q]);
    out_normed[(long long)seq * KDA_PROJ + c_q] = __float2bfloat16_rn(ov_f * inv_rms * nw * sigmoid_f32(gv));
  }
  kda_pdl_launch_dependents();
}

// Bit-exact fused kda_conv1d_verify + zero-spill replay-on-commit kda_verify_step + kda_o_norm (Block=256, PDL!).
// Grid: [32, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 4) void kda_verify_fused(
    const bf16* __restrict__ qkvfg,         // [seqs * rows, 20480]
    const bf16* __restrict__ conv_w,        // [12288, 4]
    const bf16* __restrict__ b_raw,         // [seqs * rows, 32]
    const float* __restrict__ A_log,        // [32]
    const float* __restrict__ dt_bias,      // [4096]
    const bf16* __restrict__ o_norm_w,      // [128]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs]
    bf16* __restrict__ conv_raw_step,       // [35, max_seqs, rows, 12288]
    float* __restrict__ replay_kvdb,        // [35, max_seqs, rows - 1, 32, 388]
    bf16* __restrict__ out_normed,          // [seqs * rows, 4096]
    int seqs,
    int rows,
    int layer_kda_idx,
    int max_seqs,
    float eps) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[4][KDA_D];
  __shared__ float s_k[4][KDA_D];
  __shared__ float s_dec[4][KDA_D];
  __shared__ float s_v[4][KDA_D];
  __shared__ float s_out[4][KDA_D];
  __shared__ float s_beta[4];
  __shared__ float smem_red[8];

  const int c_q = h * KDA_D + tid;
  const int c_k = KDA_PROJ + c_q;
  const int c_v = 2 * KDA_PROJ + c_q;

  float wq[4], wk[4], wv[4];
  float exp_a = 0.0f, bias_val = 0.0f, norm_w = 0.0f;
  if (tid < KDA_D) {
    const uint2 wq_u2 = *reinterpret_cast<const uint2*>(conv_w + c_q * 4);
    const uint2 wk_u2 = *reinterpret_cast<const uint2*>(conv_w + c_k * 4);
    const uint2 wv_u2 = *reinterpret_cast<const uint2*>(conv_w + c_v * 4);
    const bf16* wqp = reinterpret_cast<const bf16*>(&wq_u2);
    const bf16* wkp = reinterpret_cast<const bf16*>(&wk_u2);
    const bf16* wvp = reinterpret_cast<const bf16*>(&wv_u2);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      wq[t] = __bfloat162float(wqp[t]);
      wk[t] = __bfloat162float(wkp[t]);
      wv[t] = __bfloat162float(wvp[t]);
    }
    exp_a = expf(A_log[h]);
    bias_val = dt_bias[c_q];
    norm_w = __bfloat162float(o_norm_w[tid]);
  }

  kda_pdl_wait();

  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  char* line_ptr = reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES;
  float* S0 = reinterpret_cast<float*>(line_ptr) + (long long)h * KDA_D * KDA_D;
  const bf16* hist = reinterpret_cast<const bf16*>(line_ptr + KDA_STATE_BYTES);

  float hq[3], hk[3], hv[3];
  if (tid < KDA_D) {
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      hq[t] = __bfloat162float(hist[t * KDA_QKV + c_q]);
      hk[t] = __bfloat162float(hist[t * KDA_QKV + c_k]);
      hv[t] = __bfloat162float(hist[t * KDA_QKV + c_v]);
    }
  }

  const long long raw_base = ((long long)layer_kda_idx * max_seqs + seq) * (long long)rows * KDA_QKV;
  const int n_steps = rows - 1;
  float* rep_base = replay_kvdb + (((long long)layer_kda_idx * max_seqs + seq) * n_steps) * (long long)KDA_H * KDA_REPLAY_STRIDE;

  for (int r = 0; r < rows; ++r) {
    const long long row = (long long)seq * rows + r;
    float q_conv = 0.0f, k_conv = 0.0f, v_conv = 0.0f, fv = 0.0f, beta = 0.0f;
    if (tid < KDA_D) {
      const bf16* row_in = qkvfg + row * KDA_QKVFG;
      const bf16 xq_bf = row_in[c_q];
      const bf16 xk_bf = row_in[c_k];
      const bf16 xv_bf = row_in[c_v];
      fv = __bfloat162float(row_in[3 * KDA_PROJ + c_q]);

      conv_raw_step[raw_base + (long long)r * KDA_QKV + c_q] = xq_bf;
      conv_raw_step[raw_base + (long long)r * KDA_QKV + c_k] = xk_bf;
      conv_raw_step[raw_base + (long long)r * KDA_QKV + c_v] = xv_bf;

      const float xq = __bfloat162float(xq_bf);
      const float xk = __bfloat162float(xk_bf);
      const float xv = __bfloat162float(xv_bf);

      q_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(fmaf(wq[3], xq, fmaf(wq[2], hq[2], fmaf(wq[1], hq[1], wq[0] * hq[0]))))));
      k_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(fmaf(wk[3], xk, fmaf(wk[2], hk[2], fmaf(wk[1], hk[1], wk[0] * hk[0]))))));
      v_conv = __bfloat162float(__float2bfloat16_rn(silu_f32(fmaf(wv[3], xv, fmaf(wv[2], hv[2], fmaf(wv[1], hv[1], wv[0] * hv[0]))))));

      hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = xq;
      hk[0] = hk[1]; hk[1] = hk[2]; hk[2] = xk;
      hv[0] = hv[1]; hv[1] = hv[2]; hv[2] = xv;

      const float qw = warp_sum_xor(q_conv * q_conv);
      const float kw = warp_sum_xor(k_conv * k_conv);
      if ((tid & 31) == 0) {
        smem_red[tid >> 5] = qw;
        smem_red[4 + (tid >> 5)] = kw;
      }
      if (tid == 0) {
        beta = sigmoid_f32(__bfloat162float(b_raw[row * KDA_H + h]));
        s_beta[r] = beta;
      }
    }
    __syncthreads();

    if (tid < KDA_D) {
      const float q_sq = (smem_red[0] + smem_red[2]) + (smem_red[1] + smem_red[3]);
      const float k_sq = (smem_red[4] + smem_red[6]) + (smem_red[5] + smem_red[7]);
      const float q_inv = rsqrtf(q_sq + KDA_L2_EPS) * KDA_Q_SCALE;
      const float k_inv = rsqrtf(k_sq + KDA_L2_EPS);
      const float q_norm = q_conv * q_inv;
      const float k_norm = k_conv * k_inv;
      const float dec = expf(KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val)));
      s_q[r][tid] = q_norm;
      s_k[r][tid] = k_norm;
      s_dec[r][tid] = dec;
      s_v[r][tid] = v_conv;
      if (r >= 1) {
        float* rep = rep_base + ((long long)(r - 1) * KDA_H + h) * KDA_REPLAY_STRIDE;
        rep[tid] = k_norm;
        rep[KDA_D + tid] = v_conv;
        rep[2 * KDA_D + tid] = dec;
        if (tid == 0) rep[3 * KDA_D] = beta;
      }
    }
    __syncthreads();
  }

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;

  for (int v = wid * 2; v < KDA_D; v += 16) {
    float4* sp0 = reinterpret_cast<float4*>(S0 + v * KDA_D + k0);
    float4* sp1 = reinterpret_cast<float4*>(S0 + (v + 1) * KDA_D + k0);
    float4 s0 = *sp0;
    float4 s1 = *sp1;
    for (int r = 0; r < rows; ++r) {
      const float4 qr = *reinterpret_cast<const float4*>(s_q[r] + k0);
      const float4 kr = *reinterpret_cast<const float4*>(s_k[r] + k0);
      const float4 dr = *reinterpret_cast<const float4*>(s_dec[r] + k0);
      const float br = s_beta[r];
      s0.x *= dr.x; s0.y *= dr.y; s0.z *= dr.z; s0.w *= dr.w;
      s1.x *= dr.x; s1.y *= dr.y; s1.z *= dr.z; s1.w *= dr.w;

      const float p0 = warp_sum_xor(s0.x * kr.x + s0.y * kr.y + s0.z * kr.z + s0.w * kr.w);
      const float p1 = warp_sum_xor(s1.x * kr.x + s1.y * kr.y + s1.z * kr.z + s1.w * kr.w);
      const float dl0 = br * (s_v[r][v] - p0);
      const float dl1 = br * (s_v[r][v + 1] - p1);

      s0.x = fmaf(dl0, kr.x, s0.x); s0.y = fmaf(dl0, kr.y, s0.y);
      s0.z = fmaf(dl0, kr.z, s0.z); s0.w = fmaf(dl0, kr.w, s0.w);
      s1.x = fmaf(dl1, kr.x, s1.x); s1.y = fmaf(dl1, kr.y, s1.y);
      s1.z = fmaf(dl1, kr.z, s1.z); s1.w = fmaf(dl1, kr.w, s1.w);

      if (r == 0) {
        *sp0 = s0;
        *sp1 = s1;
      }
      const float o0 = warp_sum_xor(s0.x * qr.x + s0.y * qr.y + s0.z * qr.z + s0.w * qr.w);
      const float o1 = warp_sum_xor(s1.x * qr.x + s1.y * qr.y + s1.z * qr.z + s1.w * qr.w);
      if (lane == 0) {
        s_out[r][v] = o0;
        s_out[r][v + 1] = o1;
      }
    }
  }
  __syncthreads();

  for (int r = 0; r < rows; ++r) {
    float ov = 0.0f;
    if (tid < KDA_D) {
      ov = __bfloat162float(__float2bfloat16_rn(s_out[r][tid]));
      const float wsq = warp_sum_xor(ov * ov);
      if ((tid & 31) == 0) smem_red[tid >> 5] = wsq;
    }
    __syncthreads();
    if (tid < KDA_D) {
      const long long row = (long long)seq * rows + r;
      const float sum_sq = (smem_red[0] + smem_red[2]) + (smem_red[1] + smem_red[3]);
      const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
      const float gv = __bfloat162float(qkvfg[row * KDA_QKVFG + 4 * KDA_PROJ + c_q]);
      out_normed[row * KDA_PROJ + c_q] = __float2bfloat16_rn(ov * inv_rms * norm_w * sigmoid_f32(gv));
    }
    __syncthreads();
  }
  kda_pdl_launch_dependents();
}

// Bit-exact replay-on-commit KDA state update across all 35 layers when nacc[seq] >= 2 (PDL!).
// Grid: [32, seqs, 35], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 4) void kda_state_commit_replay(
    const float* __restrict__ replay_kvdb, // [35, max_seqs, rows - 1, 32, 388]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,     // [35, max_seqs]
    const int* __restrict__ nacc,          // [seqs]
    int seqs,
    int rows,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (h >= KDA_H || seq >= seqs) return;

  kda_pdl_wait();

  int n = nacc[seq];
  if (n < 2) return;
  if (n > rows) n = rows;
  const int n_replay = n - 1;
  const int n_steps = rows - 1;

  const int tid = threadIdx.x;
  __shared__ float s_k[3][KDA_D];
  __shared__ float s_v[3][KDA_D];
  __shared__ float s_dec[3][KDA_D];
  __shared__ float s_beta[3];

  const float* rep_base = replay_kvdb + (((long long)lk * max_seqs + seq) * n_steps) * (long long)KDA_H * KDA_REPLAY_STRIDE;
  if (tid < KDA_D) {
    for (int s = 0; s < n_replay; ++s) {
      const float* rep = rep_base + ((long long)s * KDA_H + h) * KDA_REPLAY_STRIDE;
      s_k[s][tid] = rep[tid];
      s_v[s][tid] = rep[KDA_D + tid];
      s_dec[s][tid] = rep[2 * KDA_D + tid];
      if (tid == 0) s_beta[s] = rep[3 * KDA_D];
    }
  }
  __syncthreads();

  const int line = kda_lines[lk * max_seqs + seq];
  float* S0 = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;

  for (int v = wid * 2; v < KDA_D; v += 16) {
    float4* sp0 = reinterpret_cast<float4*>(S0 + v * KDA_D + k0);
    float4* sp1 = reinterpret_cast<float4*>(S0 + (v + 1) * KDA_D + k0);
    float4 s0 = *sp0;
    float4 s1 = *sp1;
    for (int s = 0; s < n_replay; ++s) {
      const float4 ks = *reinterpret_cast<const float4*>(s_k[s] + k0);
      const float4 ds = *reinterpret_cast<const float4*>(s_dec[s] + k0);
      const float bs = s_beta[s];
      s0.x *= ds.x; s0.y *= ds.y; s0.z *= ds.z; s0.w *= ds.w;
      s1.x *= ds.x; s1.y *= ds.y; s1.z *= ds.z; s1.w *= ds.w;
      const float p0 = warp_sum_xor(s0.x * ks.x + s0.y * ks.y + s0.z * ks.z + s0.w * ks.w);
      const float p1 = warp_sum_xor(s1.x * ks.x + s1.y * ks.y + s1.z * ks.z + s1.w * ks.w);
      const float dl0 = bs * (s_v[s][v] - p0);
      const float dl1 = bs * (s_v[s][v + 1] - p1);
      s0.x = fmaf(dl0, ks.x, s0.x); s0.y = fmaf(dl0, ks.y, s0.y);
      s0.z = fmaf(dl0, ks.z, s0.z); s0.w = fmaf(dl0, ks.w, s0.w);
      s1.x = fmaf(dl1, ks.x, s1.x); s1.y = fmaf(dl1, ks.y, s1.y);
      s1.z = fmaf(dl1, ks.z, s1.z); s1.w = fmaf(dl1, ks.w, s1.w);
    }
    *sp0 = s0;
    *sp1 = s1;
  }
  kda_pdl_launch_dependents();
}

// ============================================================================
// Single-Kernel Zero-Workspace Fused Chunkwise WY TF32 Tensor Core KDA Prefill (SM121):
//   - 100% FP32 SMEM intermediates + TF32 m16n8k8 MMA (full 8-bit FP32 exponent,
//     ZERO FP16 exponent underflow!) + exact IEEE FP32 expf/sigmoid_f32/silu_f32!
//   - Fuses: cp.async overlapped rolling-history Conv1d(Q,K,V) + L2-norm +
//     512-thread parallel safe-gate cumsum + split-K=2 fused TF32 A_kk/A_qk +
//     block-triangular (I+A_kk)^{-1} overlapped with Kd/Qg/kb materialization +
//     zero-shuffle LDS.64 bi-directional XOR-swizzled TF32 inter-chunk recurrence +
//     vectorized 128-bit kda_o_norm + final 3-tap history save in ONE PDL launch!
//   - Grid: [32, 1, 1], Block: [512, 1, 1], Dynamic SMEM: 101,248 B (<= 101,376 B).
// ============================================================================

__device__ __forceinline__ float kda_warp_sum_xor(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ void kda_f32_to_tf32x2(float x, uint32_t& hi, uint32_t& lo) {
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi) : "f"(x));
  const float r = x - __uint_as_float(hi);
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo) : "f"(r));
}

__device__ __forceinline__ void kda_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void kda_mma_m16n8k8_tf32x3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1) {
  kda_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
  kda_mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
  kda_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
}

__device__ __forceinline__ void kda_cp_async_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
  if (pred) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
  }
}

__device__ __forceinline__ void kda_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void kda_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void kda_bar_sync_64_pair(int id) {
  switch (id) {
    case 0: asm volatile("bar.sync 1, 64;" ::: "memory"); break;
    case 1: asm volatile("bar.sync 2, 64;" ::: "memory"); break;
    case 2: asm volatile("bar.sync 3, 64;" ::: "memory"); break;
    case 3: asm volatile("bar.sync 4, 64;" ::: "memory"); break;
    case 4: asm volatile("bar.sync 5, 64;" ::: "memory"); break;
    case 5: asm volatile("bar.sync 6, 64;" ::: "memory"); break;
    case 6: asm volatile("bar.sync 7, 64;" ::: "memory"); break;
    default: asm volatile("bar.sync 8, 64;" ::: "memory"); break;
  }
}

// Bi-directional bank-conflict-free FP32 XOR swizzle:
//   - Row-major MMA (row=r0+g, col=k0+t)       -> 32 distinct banks (0 conflicts)
//   - Transposed MMA (row=k0+t, col=d0+g)      -> 32 distinct banks (0 conflicts)
//   - LDS.64 float2 (row=r0+g, col=k0+2*t)     -> 2 wavefronts (0 conflicts)
//   - STS.128/LDS.128 float4 (col % 4 == 0)    -> 16-byte aligned!
__device__ __forceinline__ int kda_swz_f32_bi(int row, int col) {
  return col ^ (((row & 3) << 3) | (row & 4));
}

__device__ __forceinline__ float& kda_m32(float (*mat)[32], int row, int col) {
  return mat[row][kda_swz_f32_bi(row, col)];
}

__device__ __forceinline__ bf16& kda_b16_elem(uint4* base_u4, int row, int col) {
  const int slab = col >> 6;
  const int c64 = col & 63;
  bf16* row_b = reinterpret_cast<bf16*>(base_u4 + (slab * 32 + row) * 8);
  return row_b[c64 ^ ((row & 7) << 3)];
}

__device__ __forceinline__ void kda_conv4_smem_bf16w_exact(
    const bf16 (*raw)[KDA_D], const bf16 (*cw)[KDA_D], int bt, int d_base, float out[4]) {
  const uint2 x0 = *reinterpret_cast<const uint2*>(&raw[bt + 0][d_base]);
  const uint2 x1 = *reinterpret_cast<const uint2*>(&raw[bt + 1][d_base]);
  const uint2 x2 = *reinterpret_cast<const uint2*>(&raw[bt + 2][d_base]);
  const uint2 x3 = *reinterpret_cast<const uint2*>(&raw[bt + 3][d_base]);
  const uint2 w0 = *reinterpret_cast<const uint2*>(&cw[0][d_base]);
  const uint2 w1 = *reinterpret_cast<const uint2*>(&cw[1][d_base]);
  const uint2 w2 = *reinterpret_cast<const uint2*>(&cw[2][d_base]);
  const uint2 w3 = *reinterpret_cast<const uint2*>(&cw[3][d_base]);
  const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0);
  const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1);
  const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&x2);
  const __nv_bfloat162* x3p = reinterpret_cast<const __nv_bfloat162*>(&x3);
  const __nv_bfloat162* w0p = reinterpret_cast<const __nv_bfloat162*>(&w0);
  const __nv_bfloat162* w1p = reinterpret_cast<const __nv_bfloat162*>(&w1);
  const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&w2);
  const __nv_bfloat162* w3p = reinterpret_cast<const __nv_bfloat162*>(&w3);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float2 fx0 = __bfloat1622float2(x0p[p]), fw0 = __bfloat1622float2(w0p[p]);
    const float2 fx1 = __bfloat1622float2(x1p[p]), fw1 = __bfloat1622float2(w1p[p]);
    const float2 fx2 = __bfloat1622float2(x2p[p]), fw2 = __bfloat1622float2(w2p[p]);
    const float2 fx3 = __bfloat1622float2(x3p[p]), fw3 = __bfloat1622float2(w3p[p]);
    const float a0 = fmaf(fw3.x, fx3.x, fmaf(fw2.x, fx2.x, fmaf(fw1.x, fx1.x, fw0.x * fx0.x)));
    const float a1 = fmaf(fw3.y, fx3.y, fmaf(fw2.y, fx2.y, fmaf(fw1.y, fx1.y, fw0.y * fx0.y)));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(silu_f32(a0), silu_f32(a1));
    const float2 f2 = __bfloat1622float2(b2);
    out[2 * p + 0] = f2.x;
    out[2 * p + 1] = f2.y;
  }
}

// Grid: [32, 1, 1], Block: [512, 1, 1], Dynamic SMEM: 101,248 B (<= 101,376 B on SM121)
extern "C" __global__ __launch_bounds__(512, 1) void kda_wy_prefill_tc_tf32(
    const bf16* __restrict__ qkvfg,          // [T, 20480]
    const bf16* __restrict__ conv_w,         // [12288, 4]
    const bf16* __restrict__ b_raw,          // [T, 32]
    const float* __restrict__ A_log,         // [32]
    const float* __restrict__ dt_bias,       // [4096]
    const bf16* __restrict__ o_norm_w,       // [128]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ out_normed,           // [T, 4096]
    int T,
    int layer_kda_idx,
    int max_seqs,
    float eps) {
  constexpr int BT = 32;

  const int h = blockIdx.x;
  if (h >= KDA_H || T <= 0) return;

  extern __shared__ __align__(128) uint8_t smem_raw[];

  // Region A (49,152 B):
  //   - Phase 0 / 3e-prefetch / 1a: raw_q, raw_k, raw_v, raw_f (35,072 B)
  //   - Phase 1b..2: s_gk (0..16384), s_q (16384..32768), s_k (32768..49152)
  //   - Phase 2post..3d: f_W (0..16384), f_Qg -> b_O (16384..32768), s_red (32768..49152)
  float (*s_gk)[KDA_D] = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 0);          // 16,384 B
  float (*s_q)[KDA_D]  = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 16384);      // 16,384 B
  float (*s_k)[KDA_D]  = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 32768);      // 16,384 B

  float (*f_W)[KDA_D]  = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 0);          // 16,384 B
  float (*f_Qg)[KDA_D] = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 16384);      // 16,384 B
  uint4* b_O           = reinterpret_cast<uint4*>(smem_raw + 16384);                //  8,192 B
  float4 (*s_red)[4][32] = reinterpret_cast<float4 (*)[4][32]>(smem_raw + 32768);   // 16,384 B

  bf16 (*raw_q)[KDA_D] = reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 0);           //  8,960 B
  bf16 (*raw_k)[KDA_D] = reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 8960);        //  8,960 B
  bf16 (*raw_v)[KDA_D] = reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 17920);       //  8,960 B
  bf16 (*raw_f)[KDA_D] = reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 26880);       //  8,192 B

  // Region B (32,768 B): FP32 XOR-swizzled f_U (vb->U->V_new) & f_Kd (aliases s_p2_red in Phase 2)
  float (*f_U)[KDA_D]  = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 49152);      // 16,384 B
  float (*f_Kd)[KDA_D] = reinterpret_cast<float (*)[KDA_D]>(smem_raw + 65536);      // 16,384 B
  float4 (*s_p2_red)[2][32] = reinterpret_cast<float4 (*)[2][32]>(smem_raw + 65536);//  6,144 B

  // Region C (12,288 B): FP32 XOR-swizzled s_Akk, s_Ai, s_Aqk; s_Akk+s_Ai aliases raw_g in Phase 3b..3d
  float (*s_Akk)[32]   = reinterpret_cast<float (*)[32]>(smem_raw + 81920);         //  4,096 B
  float (*s_seg)[KDA_D]= reinterpret_cast<float (*)[KDA_D]>(smem_raw + 81920);      //  2,048 B
  float (*s_Ai)[32]    = reinterpret_cast<float (*)[32]>(smem_raw + 86016);         //  4,096 B
  bf16 (*raw_g)[KDA_D] = reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 81920);       //  8,192 B
  float (*s_Aqk)[32]   = reinterpret_cast<float (*)[32]>(smem_raw + 90112);         //  4,096 B

  // Region D (7,040 B): persistent vectors + conv weights + rolling 3-tap history -> total 101,248 B
  float* vecs          = reinterpret_cast<float*>(smem_raw + 94208);
  float* s_bias        = vecs;                                                      //  512 B
  float* s_ow          = vecs + 128;                                                //  512 B
  float* s_dec         = vecs + 256;                                                //  512 B
  float* s_beta        = vecs + 384;                                                //  128 B
  bf16 (*s_cw_q)[KDA_D]= reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 95872);       // 1,024 B
  bf16 (*s_cw_k)[KDA_D]= reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 96896);       // 1,024 B
  bf16 (*s_cw_v)[KDA_D]= reinterpret_cast<bf16 (*)[KDA_D]>(smem_raw + 97920);       // 1,024 B
  bf16 (*s_hist)[3][KDA_D] = reinterpret_cast<bf16 (*)[3][KDA_D]>(smem_raw + 98944);// 2,304 B

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t_lane = lane & 3;  // 0..3
  const int wv = wid >> 1;      // 0..7
  const int wk = wid & 1;       // 0..1

  const int r_u4 = tid >> 4;        // 0..31
  const int c8_u4 = (tid & 15) * 8; // 0..120
  const int q_ch = h * KDA_D;
  const int k_ch = KDA_PROJ + h * KDA_D;
  const int v_ch = 2 * KDA_PROJ + h * KDA_D;
  const int f_ch = 3 * KDA_PROJ + h * KDA_D;
  const int g_ch = 4 * KDA_PROJ + h * KDA_D;

  // Phase 0: PDL-overlapped preload of static weights + KDA state S_glob & conv1d history!
  if (tid < KDA_D) {
    s_bias[tid] = dt_bias[h * KDA_D + tid];
    s_ow[tid] = __bfloat162float(o_norm_w[tid]);
  }
  {
    const int d = tid & 127;
    const int tap = tid >> 7;
    s_cw_q[tap][d] = conv_w[(h * KDA_D + d) * 4 + tap];
    s_cw_k[tap][d] = conv_w[(KDA_PROJ + h * KDA_D + d) * 4 + tap];
    s_cw_v[tap][d] = conv_w[(2 * KDA_PROJ + h * KDA_D + d) * 4 + tap];
  }
  const float exp_a = expf(A_log[h]);

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  const bool reset = (positions[0] == 0);

  if (tid < 144) {
    const int part = tid / 48;
    const int rem = tid - part * 48;
    const int tap = rem >> 4;
    const int c8 = (rem & 15) * 8;
    const bf16* hist_in = reinterpret_cast<const bf16*>(
        reinterpret_cast<const char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);
    uint4 hv = reset ? make_uint4(0u, 0u, 0u, 0u)
                     : *reinterpret_cast<const uint4*>(hist_in + tap * KDA_QKV + part * KDA_PROJ + h * KDA_D + c8);
    *reinterpret_cast<uint4*>(&s_hist[part][tap][c8]) = hv;
  }

  float s_reg[8][4];
  const int v_r0 = wv * 16 + g;
  const int v_r1 = v_r0 + 8;
  const int k_base_w = wk * 64;
  if (reset) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s_reg[n][0] = 0.f; s_reg[n][1] = 0.f; s_reg[n][2] = 0.f; s_reg[n][3] = 0.f;
    }
  } else {
    const float* S_in = reinterpret_cast<const float*>(
        reinterpret_cast<const char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int k0 = k_base_w + n * 8 + 2 * t_lane;
      const float2 f0 = *reinterpret_cast<const float2*>(S_in + v_r0 * KDA_D + k0);
      const float2 f1 = *reinterpret_cast<const float2*>(S_in + v_r1 * KDA_D + k0);
      s_reg[n][0] = f0.x; s_reg[n][1] = f0.y;
      s_reg[n][2] = f1.x; s_reg[n][3] = f1.y;
    }
  }

  // Wait for preceding qkvfg / b_raw GEMMs before reading qkvfg & b_raw!
  kda_pdl_wait();

  {
    const int t_cnt0 = min(BT, T);
    const bool valid0 = (r_u4 < t_cnt0);
    const bf16* row_ptr = qkvfg + (long long)(valid0 ? r_u4 : 0) * KDA_QKVFG + c8_u4;
    const uint32_t off_row = (uint32_t)((3 + r_u4) * KDA_D + c8_u4) * 2u;
    const uint32_t off_f   = (uint32_t)(r_u4 * KDA_D + c8_u4) * 2u;
    kda_cp_async_16(smem_base + 0     + off_row, row_ptr + q_ch, valid0);
    kda_cp_async_16(smem_base + 8960  + off_row, row_ptr + k_ch, valid0);
    kda_cp_async_16(smem_base + 17920 + off_row, row_ptr + v_ch, valid0);
    kda_cp_async_16(smem_base + 26880 + off_f,   row_ptr + f_ch, valid0);
    kda_cp_async_commit();
  }

  for (int t0 = 0; t0 < T; t0 += BT) {
    const int t_cnt = min(BT, T - t0);
    const bool has_next = (t0 + BT < T);

    if (tid < 144) {
      const int part = tid / 48;
      const int rem = tid - part * 48;
      const int hr = rem >> 4;
      const int hc8 = (rem & 15) * 8;
      bf16 (*dst_raw)[KDA_D] = (part == 0) ? raw_q : ((part == 1) ? raw_k : raw_v);
      *reinterpret_cast<uint4*>(&dst_raw[hr][hc8]) = *reinterpret_cast<const uint4*>(&s_hist[part][hr][hc8]);
    }
    if (tid < BT) {
      s_beta[tid] = (tid < t_cnt) ? sigmoid_f32(__bfloat162float(b_raw[(long long)(t0 + tid) * KDA_H + h])) : 0.f;
    }
    kda_cp_async_wait<0>();
    __syncthreads();

    if (tid < 144) {
      const int part = tid / 48;
      const int rem = tid - part * 48;
      const int hr = rem >> 4;
      const int hc8 = (rem & 15) * 8;
      const bf16 (*src_raw)[KDA_D] = (part == 0) ? raw_q : ((part == 1) ? raw_k : raw_v);
      *reinterpret_cast<uint4*>(&s_hist[part][hr][hc8]) = *reinterpret_cast<const uint4*>(&src_raw[t_cnt + hr][hc8]);
    }

    // Phase 1a: Consume raw_f, raw_v, raw_q, raw_k from Region A into registers + FP32 f_U (vb)
    float g_reg[8];
    if (r_u4 < t_cnt) {
      const uint4 fv = *reinterpret_cast<const uint4*>(&raw_f[r_u4][c8_u4]);
      const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fv);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 ff = __bfloat1622float2(f2[u]);
        const int d = c8_u4 + 2 * u;
        g_reg[2 * u + 0] = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (ff.x + s_bias[d + 0]));
        g_reg[2 * u + 1] = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (ff.y + s_bias[d + 1]));
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) g_reg[u] = 0.f;
    }

    float qr[2][4], kr[2][4];
    const int d_base = lane * 4;
#pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
      const int bt = half_i * 16 + wid;
      const int ds4 = kda_swz_f32_bi(bt, d_base);
      if (bt < t_cnt) {
        float qv[4], kv[4], vv[4];
        kda_conv4_smem_bf16w_exact(raw_q, s_cw_q, bt, d_base, qv);
        float qs = (qv[0] * qv[0] + qv[2] * qv[2]) + (qv[1] * qv[1] + qv[3] * qv[3]);
        const float q_inv = rsqrtf(kda_warp_sum_xor(qs) + KDA_L2_EPS) * KDA_Q_SCALE;
        qr[half_i][0] = qv[0] * q_inv; qr[half_i][1] = qv[1] * q_inv;
        qr[half_i][2] = qv[2] * q_inv; qr[half_i][3] = qv[3] * q_inv;

        kda_conv4_smem_bf16w_exact(raw_k, s_cw_k, bt, d_base, kv);
        float ks = (kv[0] * kv[0] + kv[2] * kv[2]) + (kv[1] * kv[1] + kv[3] * kv[3]);
        const float k_inv = rsqrtf(kda_warp_sum_xor(ks) + KDA_L2_EPS);
        kr[half_i][0] = kv[0] * k_inv; kr[half_i][1] = kv[1] * k_inv;
        kr[half_i][2] = kv[2] * k_inv; kr[half_i][3] = kv[3] * k_inv;

        kda_conv4_smem_bf16w_exact(raw_v, s_cw_v, bt, d_base, vv);
        const float beta = s_beta[bt];
        *reinterpret_cast<float4*>(&f_U[bt][ds4]) =
            make_float4(vv[0] * beta, vv[1] * beta, vv[2] * beta, vv[3] * beta);
      } else {
        qr[half_i][0] = 0.f; qr[half_i][1] = 0.f; qr[half_i][2] = 0.f; qr[half_i][3] = 0.f;
        kr[half_i][0] = 0.f; kr[half_i][1] = 0.f; kr[half_i][2] = 0.f; kr[half_i][3] = 0.f;
        *reinterpret_cast<float4*>(&f_U[bt][ds4]) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncthreads();

    // Phase 1b: Write s_gk, s_q, s_k (bi-directional XOR-swizzled float4 STS.128!) into Region A
    *reinterpret_cast<float4*>(&s_gk[r_u4][kda_swz_f32_bi(r_u4, c8_u4 + 0)]) = make_float4(g_reg[0], g_reg[1], g_reg[2], g_reg[3]);
    *reinterpret_cast<float4*>(&s_gk[r_u4][kda_swz_f32_bi(r_u4, c8_u4 + 4)]) = make_float4(g_reg[4], g_reg[5], g_reg[6], g_reg[7]);
#pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
      const int bt = half_i * 16 + wid;
      const int ds4 = kda_swz_f32_bi(bt, d_base);
      *reinterpret_cast<float4*>(&s_q[bt][ds4]) = make_float4(qr[half_i][0], qr[half_i][1], qr[half_i][2], qr[half_i][3]);
      *reinterpret_cast<float4*>(&s_k[bt][ds4]) = make_float4(kr[half_i][0], kr[half_i][1], kr[half_i][2], kr[half_i][3]);
    }
    __syncthreads();

    // Phase 1c: 512-thread parallel segmented natural-log cumsum of s_gk + exact s_dec = expf(c1_d)
    {
      const int d = tid & 127;
      const int seg = tid >> 7;
      float gloc[8];
      float acc = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int bt = seg * 8 + r;
        acc += s_gk[bt][kda_swz_f32_bi(bt, d)];
        gloc[r] = acc;
      }
      s_seg[seg][d] = acc;
      __syncthreads();

      const float p0 = s_seg[0][d];
      const float p1 = s_seg[1][d];
      const float p2 = s_seg[2][d];
      const float p3 = s_seg[3][d];
      const float c1_d = p0 + p1 + p2 + p3;
      const float pref = (seg == 0) ? 0.f : ((seg == 1) ? p0 : ((seg == 2) ? (p0 + p1) : (p0 + p1 + p2)));
      if (seg == 0) s_dec[d] = expf(c1_d);

#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int bt = seg * 8 + r;
        s_gk[bt][kda_swz_f32_bi(bt, d)] = pref + gloc[r];
      }
    }
    __syncthreads();

    // Phase 2: Intra-chunk A_kk & A_qk via 12 warps (split-K=2, fused TF32 MMA + exact expf)
    float dk0 = 0.f, dk1 = 0.f, dk2 = 0.f, dk3 = 0.f;
    float dq0 = 0.f, dq1 = 0.f, dq2 = 0.f, dq3 = 0.f;
    if (wid >= 12) {
      const int idx = (wid - 12) * 32 + lane;
      const int r0 = idx >> 4;
      const int c = 16 + (idx & 15);
      kda_m32(s_Akk, r0, c) = 0.f;
      kda_m32(s_Akk, r0 + 8, c) = 0.f;
      kda_m32(s_Aqk, r0, c) = 0.f;
      kda_m32(s_Aqk, r0 + 8, c) = 0.f;
      kda_m32(s_Ai, r0, c) = 0.f;
      kda_m32(s_Ai, r0 + 8, c) = 0.f;
    } else {
      const int blk = wid >> 2;
      const int n_half = (wid >> 1) & 1;
      const int ks = wid & 1;
      const int i_base = (blk == 0) ? 0 : 16;
      const int j_base = (blk == 1) ? 16 : 0;
      const int piv_row = (blk == 0) ? 7 : ((blk == 1) ? 23 : 15);

      const int i0 = i_base + g;
      const int i1 = i0 + 8;
      const int jb = j_base + n_half * 8 + g;
      const int k_start = ks * 64;
#pragma unroll 1
      for (int kk = k_start; kk < k_start + 64; kk += 8) {
        const int k0 = kk + t_lane;
        const int k1 = k0 + 4;
        const float gn0 = s_gk[piv_row][kda_swz_f32_bi(piv_row, k0)];
        const float gn1 = s_gk[piv_row][kda_swz_f32_bi(piv_row, k1)];

        const int i0k0 = kda_swz_f32_bi(i0, k0), i0k1 = kda_swz_f32_bi(i0, k1);
        const int i1k0 = kda_swz_f32_bi(i1, k0), i1k1 = kda_swz_f32_bi(i1, k1);
        const int jbk0 = kda_swz_f32_bi(jb, k0), jbk1 = kda_swz_f32_bi(jb, k1);

        const float e0 = expf(s_gk[i0][i0k0] - gn0);
        const float e1 = expf(s_gk[i1][i1k0] - gn0);
        const float e2 = expf(s_gk[i0][i0k1] - gn1);
        const float e3 = expf(s_gk[i1][i1k1] - gn1);

        uint32_t bh0, bl0, bh1, bl1;
        kda_f32_to_tf32x2(s_k[jb][jbk0] * expf(gn0 - s_gk[jb][jbk0]), bh0, bl0);
        kda_f32_to_tf32x2(s_k[jb][jbk1] * expf(gn1 - s_gk[jb][jbk1]), bh1, bl1);

        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        kda_f32_to_tf32x2(s_k[i0][i0k0] * e0, ah0, al0);
        kda_f32_to_tf32x2(s_k[i1][i1k0] * e1, ah1, al1);
        kda_f32_to_tf32x2(s_k[i0][i0k1] * e2, ah2, al2);
        kda_f32_to_tf32x2(s_k[i1][i1k1] * e3, ah3, al3);
        kda_mma_m16n8k8_tf32x3(dk0, dk1, dk2, dk3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);

        kda_f32_to_tf32x2(s_q[i0][i0k0] * e0, ah0, al0);
        kda_f32_to_tf32x2(s_q[i1][i1k0] * e1, ah1, al1);
        kda_f32_to_tf32x2(s_q[i0][i0k1] * e2, ah2, al2);
        kda_f32_to_tf32x2(s_q[i1][i1k1] * e3, ah3, al3);
        kda_mma_m16n8k8_tf32x3(dq0, dq1, dq2, dq3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
    }
    __syncthreads();

    if (wid < 12) {
      const int pair_id = wid >> 1;
      const int ks = wid & 1;
      if (ks == 1) {
        s_p2_red[pair_id][0][lane] = make_float4(dk0, dk1, dk2, dk3);
        s_p2_red[pair_id][1][lane] = make_float4(dq0, dq1, dq2, dq3);
      }
      kda_bar_sync_64_pair(pair_id);
      if (ks == 0) {
        const float4 rk = s_p2_red[pair_id][0][lane];
        const float4 rq = s_p2_red[pair_id][1][lane];
        dk0 += rk.x; dk1 += rk.y; dk2 += rk.z; dk3 += rk.w;
        dq0 += rq.x; dq1 += rq.y; dq2 += rq.z; dq3 += rq.w;

        const int blk = pair_id >> 1;
        const int n_half = pair_id & 1;
        const int i_base = (blk == 0) ? 0 : 16;
        const int j_base = (blk == 1) ? 16 : 0;
        const int i0 = i_base + g;
        const int i1 = i0 + 8;
        const int jc0 = j_base + n_half * 8 + 2 * t_lane;
        const int jc1 = jc0 + 1;

        const float b_i0 = s_beta[i0];
        const float b_i1 = s_beta[i1];
        kda_m32(s_Akk, i0, jc0) = (i0 > jc0) ? (b_i0 * dk0) : 0.f;
        kda_m32(s_Akk, i0, jc1) = (i0 > jc1) ? (b_i0 * dk1) : 0.f;
        kda_m32(s_Akk, i1, jc0) = (i1 > jc0) ? (b_i1 * dk2) : 0.f;
        kda_m32(s_Akk, i1, jc1) = (i1 > jc1) ? (b_i1 * dk3) : 0.f;

        kda_m32(s_Aqk, i0, jc0) = (i0 >= jc0) ? dq0 : 0.f;
        kda_m32(s_Aqk, i0, jc1) = (i0 >= jc1) ? dq1 : 0.f;
        kda_m32(s_Aqk, i1, jc0) = (i1 >= jc0) ? dq2 : 0.f;
        kda_m32(s_Aqk, i1, jc1) = (i1 >= jc1) ? dq3 : 0.f;
      }
    }
    __syncthreads();

    // Phase 2b (warps 0..3): (I + A_kk)^{-1} -> s_Ai
    // CONCURRENT with Phase 2post (warps 4..11): materialize FP32 f_Kd, f_Qg, f_W(kb) in-place!
    if (wid < 4) {
      if (lane < 8) {
        const int base = wid * 8;
        const int j = lane;
        float col[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) col[i] = (i == j) ? 1.f : 0.f;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
          float s = 0.f;
#pragma unroll
          for (int m = 0; m < i; ++m) {
            s = fmaf(kda_m32(s_Akk, base + i, base + m), col[m], s);
          }
          if (j < i) col[i] = -s;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) kda_m32(s_Ai, base + i, base + j) = col[i];
      }
      asm volatile("bar.sync 9, 128;" ::: "memory");

      if (wid < 2) {
        const int b = wid * 16;
        const int r8 = lane >> 2;         // 0..7
        const int c0 = (lane & 3) * 2;    // 0, 2, 4, 6
        const int c1 = c0 + 1;
        kda_m32(s_Ai, b + r8, b + 8 + c0) = 0.f;
        kda_m32(s_Ai, b + r8, b + 8 + c1) = 0.f;
        float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const float lv = kda_m32(s_Ai, b + 8 + r8, b + 8 + m);
          m0 = fmaf(lv, kda_m32(s_Akk, b + 8 + m, b + c0), m0);
          m1 = fmaf(lv, kda_m32(s_Akk, b + 8 + m, b + c1), m1);
        }
        kda_m32(s_Akk, b + r8, b + 8 + c0) = m0;
        kda_m32(s_Akk, b + r8, b + 8 + c1) = m1;
        __syncwarp();
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const float mv = kda_m32(s_Akk, b + r8, b + 8 + m);
          a0 = fmaf(mv, kda_m32(s_Ai, b + m, b + c0), a0);
          a1 = fmaf(mv, kda_m32(s_Ai, b + m, b + c1), a1);
        }
        kda_m32(s_Ai, b + 8 + r8, b + c0) = -a0;
        kda_m32(s_Ai, b + 8 + r8, b + c1) = -a1;

        asm volatile("bar.sync 10, 64;" ::: "memory");

        // 16x16 Schur Step 1: M21 = L_22^{-1} @ A_21
        const int n_half = wid;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
          uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
          kda_f32_to_tf32x2(kda_m32(s_Ai, 16 + g, 16 + kk + t_lane), ah0, al0);
          kda_f32_to_tf32x2(kda_m32(s_Ai, 16 + g + 8, 16 + kk + t_lane), ah1, al1);
          kda_f32_to_tf32x2(kda_m32(s_Ai, 16 + g, 16 + kk + t_lane + 4), ah2, al2);
          kda_f32_to_tf32x2(kda_m32(s_Ai, 16 + g + 8, 16 + kk + t_lane + 4), ah3, al3);
          kda_f32_to_tf32x2(kda_m32(s_Akk, 16 + kk + t_lane, n_half * 8 + g), bh0, bl0);
          kda_f32_to_tf32x2(kda_m32(s_Akk, 16 + kk + t_lane + 4, n_half * 8 + g), bh1, bl1);
          kda_mma_m16n8k8_tf32x3(d0, d1, d2, d3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
        const int sc0 = 16 + n_half * 8 + 2 * t_lane;
        kda_m32(s_Akk, g, sc0) = d0;
        kda_m32(s_Akk, g, sc0 + 1) = d1;
        kda_m32(s_Akk, g + 8, sc0) = d2;
        kda_m32(s_Akk, g + 8, sc0 + 1) = d3;

        asm volatile("bar.sync 10, 64;" ::: "memory");

        // 16x16 Schur Step 2: Ai_21 = -M21 @ L_11^{-1}
        d0 = 0.f; d1 = 0.f; d2 = 0.f; d3 = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
          uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
          kda_f32_to_tf32x2(kda_m32(s_Akk, g, 16 + kk + t_lane), ah0, al0);
          kda_f32_to_tf32x2(kda_m32(s_Akk, g + 8, 16 + kk + t_lane), ah1, al1);
          kda_f32_to_tf32x2(kda_m32(s_Akk, g, 16 + kk + t_lane + 4), ah2, al2);
          kda_f32_to_tf32x2(kda_m32(s_Akk, g + 8, 16 + kk + t_lane + 4), ah3, al3);
          kda_f32_to_tf32x2(kda_m32(s_Ai, kk + t_lane, n_half * 8 + g), bh0, bl0);
          kda_f32_to_tf32x2(kda_m32(s_Ai, kk + t_lane + 4, n_half * 8 + g), bh1, bl1);
          kda_mma_m16n8k8_tf32x3(d0, d1, d2, d3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
        const int oc0 = n_half * 8 + 2 * t_lane;
        kda_m32(s_Ai, 16 + g, oc0) = -d0;
        kda_m32(s_Ai, 16 + g, oc0 + 1) = -d1;
        kda_m32(s_Ai, 16 + g + 8, oc0) = -d2;
        kda_m32(s_Ai, 16 + g + 8, oc0 + 1) = -d3;
      }
    } else if (wid < 12) {
      const int p_tid = tid - 128; // 0..255
      const int d = p_tid & 127;
      const int seg = p_tid >> 7;  // 0..1
      const float c1_d = s_gk[31][kda_swz_f32_bi(31, d)];
      asm volatile("bar.sync 11, 256;" ::: "memory");
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int bt = seg * 16 + r;
        const int ds = kda_swz_f32_bi(bt, d);
        const float gk = s_gk[bt][ds];
        const float eg = expf(gk);
        const float kv_f = s_k[bt][ds];
        const float qv_f = s_q[bt][ds];
        f_Kd[bt][ds] = kv_f * expf(c1_d - gk);
        f_Qg[bt][ds] = qv_f * eg;
        f_W[bt][ds]  = s_beta[bt] * kv_f * eg;
      }
    }
    __syncthreads();

    // Phase 3a: W = Ai @ kb (f_W) and U = Ai @ vb (f_U) via TF32 m16n8k8 (full FP32 SMEM!)
    {
      const int mi = wid >> 3;
      const int ni = wid & 7;
      const int r0 = mi * 16 + g;
      const int r1 = r0 + 8;
      const int n0_b = ni * 16 + g;
      const int n1_b = n0_b + 8;
      const int cc0 = ni * 16 + 2 * t_lane;
      const int cc1 = cc0 + 8;

      float w00 = 0.f, w01 = 0.f, w02 = 0.f, w03 = 0.f;
      float w10 = 0.f, w11 = 0.f, w12 = 0.f, w13 = 0.f;
      float u00 = 0.f, u01 = 0.f, u02 = 0.f, u03 = 0.f;
      float u10 = 0.f, u11 = 0.f, u12 = 0.f, u13 = 0.f;

      #pragma unroll 1
      for (int kk = 0; kk < 32; kk += 8) {
        const int k0 = kk + t_lane;
        const int k1 = k0 + 4;
        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        kda_f32_to_tf32x2(kda_m32(s_Ai, r0, k0), ah0, al0);
        kda_f32_to_tf32x2(kda_m32(s_Ai, r1, k0), ah1, al1);
        kda_f32_to_tf32x2(kda_m32(s_Ai, r0, k1), ah2, al2);
        kda_f32_to_tf32x2(kda_m32(s_Ai, r1, k1), ah3, al3);

        const int sw0_0 = kda_swz_f32_bi(k0, n0_b), sw1_0 = kda_swz_f32_bi(k1, n0_b);
        const int sw0_1 = kda_swz_f32_bi(k0, n1_b), sw1_1 = kda_swz_f32_bi(k1, n1_b);
        uint32_t bh0, bl0, bh1, bl1;
        kda_f32_to_tf32x2(f_W[k0][sw0_0], bh0, bl0);
        kda_f32_to_tf32x2(f_W[k1][sw1_0], bh1, bl1);
        kda_mma_m16n8k8_tf32x3(w00, w01, w02, w03, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);

        kda_f32_to_tf32x2(f_W[k0][sw0_1], bh0, bl0);
        kda_f32_to_tf32x2(f_W[k1][sw1_1], bh1, bl1);
        kda_mma_m16n8k8_tf32x3(w10, w11, w12, w13, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);

        kda_f32_to_tf32x2(f_U[k0][sw0_0], bh0, bl0);
        kda_f32_to_tf32x2(f_U[k1][sw1_0], bh1, bl1);
        kda_mma_m16n8k8_tf32x3(u00, u01, u02, u03, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);

        kda_f32_to_tf32x2(f_U[k0][sw0_1], bh0, bl0);
        kda_f32_to_tf32x2(f_U[k1][sw1_1], bh1, bl1);
        kda_mma_m16n8k8_tf32x3(u10, u11, u12, u13, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
      __syncthreads();
      *reinterpret_cast<float2*>(&f_W[r0][kda_swz_f32_bi(r0, cc0)]) = make_float2(w00, w01);
      *reinterpret_cast<float2*>(&f_W[r1][kda_swz_f32_bi(r1, cc0)]) = make_float2(w02, w03);
      *reinterpret_cast<float2*>(&f_W[r0][kda_swz_f32_bi(r0, cc1)]) = make_float2(w10, w11);
      *reinterpret_cast<float2*>(&f_W[r1][kda_swz_f32_bi(r1, cc1)]) = make_float2(w12, w13);

      *reinterpret_cast<float2*>(&f_U[r0][kda_swz_f32_bi(r0, cc0)]) = make_float2(u00, u01);
      *reinterpret_cast<float2*>(&f_U[r1][kda_swz_f32_bi(r1, cc0)]) = make_float2(u02, u03);
      *reinterpret_cast<float2*>(&f_U[r0][kda_swz_f32_bi(r0, cc1)]) = make_float2(u10, u11);
      *reinterpret_cast<float2*>(&f_U[r1][kda_swz_f32_bi(r1, cc1)]) = make_float2(u12, u13);
    }
    // s_Akk + s_Ai [81920..90112) are now dead -> async prefetch cur raw_g overlapped with 3b & 3c!
    {
      const bool valid_cur = (r_u4 < t_cnt);
      const bf16* row_cur = qkvfg + (long long)(valid_cur ? (t0 + r_u4) : 0) * KDA_QKVFG + c8_u4;
      const uint32_t off_g = (uint32_t)(r_u4 * KDA_D + c8_u4) * 2u;
      kda_cp_async_16(smem_base + 81920 + off_g, row_cur + g_ch, valid_cur);
      kda_cp_async_commit();
    }
    __syncthreads();

    // Phase 3b: V_new = U - W @ S^T (zero-shuffle LDS.64 TF32x3 m16n8k8, exact FP32!)
    {
      float p[4][4] = {{0.f}};
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        kda_f32_to_tf32x2(s_reg[n][0], ah0, al0);
        kda_f32_to_tf32x2(s_reg[n][2], ah1, al1);
        kda_f32_to_tf32x2(s_reg[n][1], ah2, al2);
        kda_f32_to_tf32x2(s_reg[n][3], ah3, al3);
        const int k_col = k_base_w + n * 8 + 2 * t_lane;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const int tr = tt * 8 + g;
          const float2 w2 = *reinterpret_cast<const float2*>(&f_W[tr][kda_swz_f32_bi(tr, k_col)]);
          uint32_t bh0, bl0, bh1, bl1;
          kda_f32_to_tf32x2(w2.x, bh0, bl0);
          kda_f32_to_tf32x2(w2.y, bh1, bl1);
          kda_mma_m16n8k8_tf32x3(p[tt][0], p[tt][1], p[tt][2], p[tt][3],
              ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
      }
      if (wk == 1) {
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          s_red[wv][tt][lane] = make_float4(p[tt][0], p[tt][1], p[tt][2], p[tt][3]);
        }
      }
      kda_bar_sync_64_pair(wv);
      if (wk == 0) {
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const float4 r = s_red[wv][tt][lane];
          const int tc0 = tt * 8 + 2 * t_lane;
          const int tc1 = tc0 + 1;
          const int i00 = kda_swz_f32_bi(tc0, v_r0), i01 = kda_swz_f32_bi(tc1, v_r0);
          const int i10 = kda_swz_f32_bi(tc0, v_r1), i11 = kda_swz_f32_bi(tc1, v_r1);
          f_U[tc0][i00] = (tc0 < t_cnt) ? (f_U[tc0][i00] - (p[tt][0] + r.x)) : 0.f;
          f_U[tc1][i01] = (tc1 < t_cnt) ? (f_U[tc1][i01] - (p[tt][1] + r.y)) : 0.f;
          f_U[tc0][i10] = (tc0 < t_cnt) ? (f_U[tc0][i10] - (p[tt][2] + r.z)) : 0.f;
          f_U[tc1][i11] = (tc1 < t_cnt) ? (f_U[tc1][i11] - (p[tt][3] + r.w)) : 0.f;
        }
      }
    }
    __syncthreads();

    // Phase 3c: O = Q_g @ S^T + A_qk @ V_new (all 16 warps balanced, TF32x3 m16n8k8!)
    {
      float o[4][4] = {{0.f}};
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        kda_f32_to_tf32x2(s_reg[n][0], ah0, al0);
        kda_f32_to_tf32x2(s_reg[n][2], ah1, al1);
        kda_f32_to_tf32x2(s_reg[n][1], ah2, al2);
        kda_f32_to_tf32x2(s_reg[n][3], ah3, al3);
        const int k_col = k_base_w + n * 8 + 2 * t_lane;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const int tr = tt * 8 + g;
          const float2 q2 = *reinterpret_cast<const float2*>(&f_Qg[tr][kda_swz_f32_bi(tr, k_col)]);
          uint32_t bh0, bl0, bh1, bl1;
          kda_f32_to_tf32x2(q2.x, bh0, bl0);
          kda_f32_to_tf32x2(q2.y, bh1, bl1);
          kda_mma_m16n8k8_tf32x3(o[tt][0], o[tt][1], o[tt][2], o[tt][3],
              ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int j0 = wk * 16 + ks * 8 + t_lane;
        const int j1 = j0 + 4;
        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        kda_f32_to_tf32x2(f_U[j0][kda_swz_f32_bi(j0, v_r0)], ah0, al0);
        kda_f32_to_tf32x2(f_U[j0][kda_swz_f32_bi(j0, v_r1)], ah1, al1);
        kda_f32_to_tf32x2(f_U[j1][kda_swz_f32_bi(j1, v_r0)], ah2, al2);
        kda_f32_to_tf32x2(f_U[j1][kda_swz_f32_bi(j1, v_r1)], ah3, al3);
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const int tr = tt * 8 + g;
          uint32_t bh0, bl0, bh1, bl1;
          kda_f32_to_tf32x2(kda_m32(s_Aqk, tr, j0), bh0, bl0);
          kda_f32_to_tf32x2(kda_m32(s_Aqk, tr, j1), bh1, bl1);
          kda_mma_m16n8k8_tf32x3(o[tt][0], o[tt][1], o[tt][2], o[tt][3],
              ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
      }
      __syncthreads();
      if (wk == 1) {
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          s_red[wv][tt][lane] = make_float4(o[tt][0], o[tt][1], o[tt][2], o[tt][3]);
        }
      }
      kda_bar_sync_64_pair(wv);
      if (wk == 0) {
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const float4 r = s_red[wv][tt][lane];
          const int tc0 = tt * 8 + 2 * t_lane;
          const int tc1 = tc0 + 1;
          kda_b16_elem(b_O, tc0, v_r0) = __float2bfloat16_rn(o[tt][0] + r.x);
          kda_b16_elem(b_O, tc1, v_r0) = __float2bfloat16_rn(o[tt][1] + r.y);
          kda_b16_elem(b_O, tc0, v_r1) = __float2bfloat16_rn(o[tt][2] + r.z);
          kda_b16_elem(b_O, tc1, v_r1) = __float2bfloat16_rn(o[tt][3] + r.w);
        }
      }
    }
    kda_cp_async_wait<0>();
    __syncthreads();

    // Phase 3d: Vectorized 128-bit fused kda_o_norm (exact sigmoid_f32!)
    if (r_u4 < t_cnt) {
      const int slab_o = c8_u4 >> 6;
      const int c8_in_slab = (c8_u4 & 63) >> 3;
      const uint4 ov_u4 = b_O[(slab_o * 32 + r_u4) * 8 + (c8_in_slab ^ (r_u4 & 7))];
      const uint4 gv_u4 = *reinterpret_cast<const uint4*>(&raw_g[r_u4][c8_u4]);
      const __nv_bfloat162* o_in2 = reinterpret_cast<const __nv_bfloat162*>(&ov_u4);
      const __nv_bfloat162* g_in2 = reinterpret_cast<const __nv_bfloat162*>(&gv_u4);

      float of[8];
      float sq = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 ov = __bfloat1622float2(o_in2[u]);
        of[2 * u + 0] = ov.x;
        of[2 * u + 1] = ov.y;
        sq = fmaf(ov.x, ov.x, sq);
        sq = fmaf(ov.y, ov.y, sq);
      }
      const unsigned mask16 = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(mask16, sq, off);
      const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

      uint4 out_u4;
      __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 gf = __bfloat1622float2(g_in2[u]);
        const int d = c8_u4 + 2 * u;
        const float r0 = of[2 * u + 0] * inv_rms * s_ow[d + 0] * sigmoid_f32(gf.x);
        const float r1 = of[2 * u + 1] * inv_rms * s_ow[d + 1] * sigmoid_f32(gf.y);
        o2[u] = __floats2bfloat162_rn(r0, r1);
      }
      *reinterpret_cast<uint4*>(out_normed + (long long)(t0 + r_u4) * KDA_PROJ + q_ch + c8_u4) = out_u4;
    }
    __syncthreads();

    // Region A [0..49152) is now completely dead -> async prefetch NEXT chunk overlapped with Phase 3e!
    if (has_next) {
      const int t_cnt_n = min(BT, T - (t0 + BT));
      const bool valid_n = (r_u4 < t_cnt_n);
      const bf16* row_n = qkvfg + (long long)(valid_n ? (t0 + BT + r_u4) : 0) * KDA_QKVFG + c8_u4;
      const uint32_t off_row = (uint32_t)((3 + r_u4) * KDA_D + c8_u4) * 2u;
      const uint32_t off_f   = (uint32_t)(r_u4 * KDA_D + c8_u4) * 2u;
      kda_cp_async_16(smem_base + 0     + off_row, row_n + q_ch, valid_n);
      kda_cp_async_16(smem_base + 8960  + off_row, row_n + k_ch, valid_n);
      kda_cp_async_16(smem_base + 17920 + off_row, row_n + v_ch, valid_n);
      kda_cp_async_16(smem_base + 26880 + off_f,   row_n + f_ch, valid_n);
      kda_cp_async_commit();
    }

    // Phase 3e: State update S = S * s_dec + V_new^T @ K_decay (TF32x3 m16n8k8, exact FP32!)
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int k0 = k_base_w + n * 8 + 2 * t_lane;
      const float2 d2 = *reinterpret_cast<const float2*>(s_dec + k0);
      s_reg[n][0] *= d2.x; s_reg[n][1] *= d2.y;
      s_reg[n][2] *= d2.x; s_reg[n][3] *= d2.y;
    }
#pragma unroll 1
    for (int kt = 0; kt < 32; kt += 8) {
      const int tt0 = kt + t_lane;
      const int tt1 = tt0 + 4;
      uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
      kda_f32_to_tf32x2(f_U[tt0][kda_swz_f32_bi(tt0, v_r0)], ah0, al0);
      kda_f32_to_tf32x2(f_U[tt0][kda_swz_f32_bi(tt0, v_r1)], ah1, al1);
      kda_f32_to_tf32x2(f_U[tt1][kda_swz_f32_bi(tt1, v_r0)], ah2, al2);
      kda_f32_to_tf32x2(f_U[tt1][kda_swz_f32_bi(tt1, v_r1)], ah3, al3);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int kb = k_base_w + n * 8 + g;
        uint32_t bh0, bl0, bh1, bl1;
        kda_f32_to_tf32x2(f_Kd[tt0][kda_swz_f32_bi(tt0, kb)], bh0, bl0);
        kda_f32_to_tf32x2(f_Kd[tt1][kda_swz_f32_bi(tt1, kb)], bh1, bl1);
        kda_mma_m16n8k8_tf32x3(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3],
            ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
    }
    __syncthreads();
  }

  // Phase 4: Store final FP32 S (coalesced float2 STG.64) and final 3-tap conv1d history
  char* line_ptr_out = reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES;
  float* S_glob = reinterpret_cast<float*>(line_ptr_out) + (long long)h * KDA_D * KDA_D;
  bf16* hist_glob = reinterpret_cast<bf16*>(line_ptr_out + KDA_STATE_BYTES);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int k0 = k_base_w + n * 8 + 2 * t_lane;
    *reinterpret_cast<float2*>(S_glob + v_r0 * KDA_D + k0) = make_float2(s_reg[n][0], s_reg[n][1]);
    *reinterpret_cast<float2*>(S_glob + v_r1 * KDA_D + k0) = make_float2(s_reg[n][2], s_reg[n][3]);
  }
  if (tid < 144) {
    const int part = tid / 48;
    const int rem = tid - part * 48;
    const int tap = rem >> 4;
    const int c8 = (rem & 15) * 8;
    *reinterpret_cast<uint4*>(hist_glob + tap * KDA_QKV + part * KDA_PROJ + h * KDA_D + c8) =
        *reinterpret_cast<const uint4*>(&s_hist[part][tap][c8]);
  }
  kda_pdl_launch_dependents();
}
