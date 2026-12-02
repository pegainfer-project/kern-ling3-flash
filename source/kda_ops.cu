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
  constexpr int W_CTA = 16;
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
