// SPDX-License-Identifier: Apache-2.0
// Gated Multi-Latent Attention (MLA) kernels with FP8 E4M3 paged KV cache for Ling-3.0-flash-fp4:
//   - H = 32, qk_nope = 128, qk_rope = 64, qk_head_dim = 192, v_head_dim = 128, kv_lora_rank = 512
//   - rope_interleave = true, rope_theta = 6000000.0, scale = 1 / sqrt(192)
//   - Paged KV cache layout (PAGE_SIZE = 16, NUM_MLA_LAYERS = 8 [7 main + 1 MTP]):
//       bytes_per_token = 8 * 672 = 5376 bytes
//       Page-layer-major within each page of 16 tokens:
//         page_layer_base = (page_id * 8 + mla_idx) * (16 * 672)
//       Per token (672 bytes, 32-byte aligned):
//         [0..512)   : c_kv_fp8[512]   (__nv_fp8_e4m3, 4 groups of 128)
//         [512..640) : k_rope_bf16[64] (__nv_bfloat16, post-interleaved-RoPE)
//         [640..656) : scales[4]       (float, per-128-group dequant scale = amax / 448.0)
//         [656..672) : pad[16]
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

static constexpr int MLA_H = 32;
static constexpr int MLA_NOPE = 128;
static constexpr int MLA_ROPE = 64;
static constexpr int MLA_QK = 192;
static constexpr int MLA_V = 128;
static constexpr int MLA_LAT = 512;
static constexpr int MLA_KVDIM = 576; // 512 + 64
static constexpr int MLA_PAGE = 16;
static constexpr int MLA_LAYERS = 8;  // 7 main + 1 MTP
static constexpr long long MLA_SLOT_BYTES = 672LL;
static constexpr long long MLA_PAGE_LAYER_BYTES = MLA_PAGE * MLA_SLOT_BYTES; // 10,752
static constexpr long long MLA_PAGE_TOTAL_BYTES = MLA_LAYERS * MLA_PAGE_LAYER_BYTES; // 86,016 (= 16 * 5376)
static constexpr double MLA_ROPE_THETA = 6000000.0;
static constexpr float MLA_SCALE = 0.07216878364870323f; // 1 / sqrt(192)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ char* mla_slot_ptr(void* kv_cache, long long slot, int mla_idx) {
  const long long page = slot >> 4;
  const long long off = slot & 15LL;
  return reinterpret_cast<char*>(kv_cache) +
         page * MLA_PAGE_TOTAL_BYTES +
         (long long)mla_idx * MLA_PAGE_LAYER_BYTES +
         off * MLA_SLOT_BYTES;
}

__device__ __forceinline__ const char* mla_page_ptr(const void* kv_cache, int page, int mla_idx) {
  return reinterpret_cast<const char*>(kv_cache) +
         (long long)page * MLA_PAGE_TOTAL_BYTES +
         (long long)mla_idx * MLA_PAGE_LAYER_BYTES;
}

// ----------------------------------------------------------------------------
// 1. kv_a_layernorm + interleaved RoPE on k_rope + quantize c_kv -> FP8 paged KV
// Grid: [rows, 1, 1], Block: [256, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void mla_kv_norm_rope_cache_fp8(
    const bf16* __restrict__ kv_a,           // [rows, 576] = [c_kv(512) | k_rope(64)]
    const bf16* __restrict__ kv_norm_w,      // [512]
    const long long* __restrict__ positions, // [rows]
    const long long* __restrict__ slots,     // [rows]
    void* __restrict__ kv_cache,
    int rows,
    int mla_idx,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;
  const long long slot = slots[row];
  if (slot < 0) return;

  __shared__ float s_ckv[MLA_LAT];
  __shared__ float s_red[8];

  const bf16* kv_row = kv_a + (long long)row * MLA_KVDIM;
  // Each thread loads 2 elements of c_kv (256 * 2 = 512)
  const float x0 = __bfloat162float(kv_row[tid]);
  const float x1 = __bfloat162float(kv_row[tid + 256]);
  float sq = x0 * x0 + x1 * x1;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  sq = warp_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 8) ? s_red[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = s_red[0];

  s_ckv[tid] = x0 * inv_rms * __bfloat162float(kv_norm_w[tid]);
  s_ckv[tid + 256] = x1 * inv_rms * __bfloat162float(kv_norm_w[tid + 256]);
  __syncthreads();

  char* dst = mla_slot_ptr(kv_cache, slot, mla_idx);
  fp8* dst_fp8 = reinterpret_cast<fp8*>(dst);
  bf16* dst_rope = reinterpret_cast<bf16*>(dst + 512);
  float* dst_sc = reinterpret_cast<float*>(dst + 640);

  // Quantize 4 groups of 128: warps 0..3 -> groups 0..3 (each warp handles 128 elems = 4/lane)
  if (wid < 4) {
    const int g = wid;
    const float* grp = s_ckv + g * 128;
    const float v0 = grp[lane * 4 + 0];
    const float v1 = grp[lane * 4 + 1];
    const float v2 = grp[lane * 4 + 2];
    const float v3 = grp[lane * 4 + 3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) dst_sc[g] = sc;
    dst_fp8[g * 128 + lane * 4 + 0] = fp8(v0 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 1] = fp8(v1 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 2] = fp8(v2 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 3] = fp8(v3 * inv_sc);
  } else if (wid == 4) {
    // Warp 4 (32 lanes): interleaved RoPE on k_rope[64] -> non-interleaved [re_0..31 | im_0..31]
    const double pos = static_cast<double>(positions[row]);
    const double angle = pos * pow(MLA_ROPE_THETA, -(2.0 * lane) / 64.0);
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));
    const float re = __bfloat162float(kv_row[MLA_LAT + lane * 2 + 0]);
    const float im = __bfloat162float(kv_row[MLA_LAT + lane * 2 + 1]);
    dst_rope[lane] = __float2bfloat16_rn(re * c - im * s);
    dst_rope[32 + lane] = __float2bfloat16_rn(im * c + re * s);
  }
}

// ----------------------------------------------------------------------------
// 2. Q absorb (q_nope [rows, 32, 128] @ W_UK [32, 128, 512]) + interleaved Q RoPE
//    Produces q_abs [rows, 32, 576] = [q_abs_lat(512) | q_rope_rot(64)]
// ----------------------------------------------------------------------------
// Grid: [32, 16, ceil(rows / 8)], Block: [256, 1, 1]
//   blockIdx.x = head (0..31)
//   blockIdx.y = d_kv tile (0..15, 32 cols each -> 512 total)
//   blockIdx.z = row tile (8 rows each)
extern "C" __global__ void mla_q_absorb_bf16(
    const bf16* __restrict__ q_proj,     // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w,     // [32, 256, 512] (W_UK is [:, 0..127, :])
    bf16* __restrict__ q_abs,            // [rows, 32, 576]
    int rows) {
  const int h = blockIdx.x;
  const int col_tile = blockIdx.y; // 0..15
  const int r0 = blockIdx.z * 8;
  const int r_cnt = min(8, rows - r0);
  if (h >= MLA_H || col_tile >= 16 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31; // d_kv within tile (0..31)
  const int wid = tid >> 5;  // row within tile (0..7)
  const int d_kv = col_tile * 32 + lane;

  __shared__ bf16 s_q[8][MLA_NOPE];
  // Cooperative load of up to 8 rows x 128 bf16 = 1024 bf16 (4 per thread)
  for (int idx = tid; idx < r_cnt * MLA_NOPE; idx += 256) {
    const int rr = idx >> 7;
    const int dd = idx & 127;
    s_q[rr][dd] = q_proj[((long long)(r0 + rr) * MLA_H + h) * MLA_QK + dd];
  }
  __syncthreads();

  if (wid >= r_cnt) return;
  const bf16* w_head = kv_b_w + (long long)h * (256LL * MLA_LAT);
  float acc = 0.0f;
  const bf16* qr = s_q[wid];
  for (int d = 0; d < MLA_NOPE; ++d) {
    acc = fmaf(__bfloat162float(qr[d]), __bfloat162float(w_head[(long long)d * MLA_LAT + d_kv]), acc);
  }
  q_abs[((long long)(r0 + wid) * MLA_H + h) * MLA_KVDIM + d_kv] = __float2bfloat16_rn(acc);
}

// Interleaved RoPE on Q rope slice [rows, 32, 128..191] -> q_abs [rows, 32, 512..575]
// Grid: [rows, 32, 1], Block: [32, 1, 1]
extern "C" __global__ void mla_q_rope_bf16(
    const bf16* __restrict__ q_proj,         // [rows, 32, 192]
    const long long* __restrict__ positions, // [rows]
    bf16* __restrict__ q_abs,                // [rows, 32, 576]
    int rows) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x; // 0..31
  if (row >= rows || h >= MLA_H || lane >= 32) return;

  const double pos = static_cast<double>(positions[row]);
  const double angle = pos * pow(MLA_ROPE_THETA, -(2.0 * lane) / 64.0);
  const float c = static_cast<float>(cos(angle));
  const float s = static_cast<float>(sin(angle));

  const bf16* src = q_proj + ((long long)row * MLA_H + h) * MLA_QK + MLA_NOPE;
  bf16* dst = q_abs + ((long long)row * MLA_H + h) * MLA_KVDIM + MLA_LAT;
  const float re = __bfloat162float(src[lane * 2 + 0]);
  const float im = __bfloat162float(src[lane * 2 + 1]);
  dst[lane] = __float2bfloat16_rn(re * c - im * s);
  dst[32 + lane] = __float2bfloat16_rn(im * c + re * s);
}

// ----------------------------------------------------------------------------
// 3. Absorbed FP8 Paged MLA Attention (Unified for Prefill, Decode, & Verify!)
//    Each CTA processes 16 heads (h_grp in {0, 1}), 1 query row, and 1 KV split.
//    - Prefill: rows = T (1 seq), kv_limit = positions[row] + 1, splits = 1 -> writes o_lat directly
//    - Decode / Verify: rows = seqs * rows_per_seq, split-KV across splits_max -> partial_o + partial_lse,
//      then mla_attn_reduce merges splits -> o_lat.
// ----------------------------------------------------------------------------
// Exact token-range scan over [tok_start, tok_end) using page table bt_row.
__device__ __forceinline__ void mla_scan_kv_tokens(
    const bf16* __restrict__ q_row_base,
    const void* __restrict__ kv_cache,
    const int* __restrict__ bt_row,
    int mla_idx,
    int h_base,
    int tok_start,
    int tok_end,
    float* o0,
    float* o1,
    float& m0,
    float& l0,
    float& m1,
    float& l1) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;

  float q0_lat[16], q1_lat[16];
  const bf16* qp0 = q_row_base + (long long)h0 * MLA_KVDIM;
  const bf16* qp1 = q_row_base + (long long)h1 * MLA_KVDIM;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int idx = i * 32 + lane;
    q0_lat[i] = __bfloat162float(qp0[idx]);
    q1_lat[i] = __bfloat162float(qp1[idx]);
  }
  const float q0_r0 = __bfloat162float(qp0[512 + lane]);
  const float q0_r1 = __bfloat162float(qp0[544 + lane]);
  const float q1_r0 = __bfloat162float(qp1[512 + lane]);
  const float q1_r1 = __bfloat162float(qp1[544 + lane]);

  __shared__ bf16 s_kv[MLA_PAGE][18][32];

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
  }
  m0 = -__builtin_inff();
  l0 = 0.0f;
  m1 = -__builtin_inff();
  l1 = 0.0f;

  if (tok_start >= tok_end) return;

  const int p_first = tok_start >> 4;
  const int p_last = (tok_end - 1) >> 4;

  const int tok = tid >> 4; // 0..15
  const int sub = tid & 15; // 0..15

  for (int p = p_first; p <= p_last; ++p) {
    const int page_tok0 = p << 4;
    const int t_lo = max(0, tok_start - page_tok0);
    const int t_hi = min(MLA_PAGE, tok_end - page_tok0);

    const int page_id = bt_row[p];
    const char* pbase = mla_page_ptr(kv_cache, page_id, mla_idx);

    if (tok >= t_lo && tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const fp8* c_fp8 = reinterpret_cast<const fp8*>(tslot);
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float* sc = reinterpret_cast<const float*>(tslot + 640);

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float s = sc[g];
        const int base_idx = g * 128 + sub * 8;
        const uint2 packed = *reinterpret_cast<const uint2*>(c_fp8 + base_idx);
        const fp8* fp = reinterpret_cast<const fp8*>(&packed);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int idx = base_idx + u;
          s_kv[tok][idx >> 5][idx & 31] = __float2bfloat16_rn(float(fp[u]) * s);
        }
      }
      const int r_base = sub * 4;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = r_base + u;
        s_kv[tok][16 + (idx >> 5)][idx & 31] = k_rp[idx];
      }
    }
    __syncthreads();

    for (int t = t_lo; t < t_hi; ++t) {
      float kv_lat[16];
      float dot0 = 0.0f;
      float dot1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float v = __bfloat162float(s_kv[t][i][lane]);
        kv_lat[i] = v;
        dot0 = fmaf(q0_lat[i], v, dot0);
        dot1 = fmaf(q1_lat[i], v, dot1);
      }
      const float kr0 = __bfloat162float(s_kv[t][16][lane]);
      const float kr1 = __bfloat162float(s_kv[t][17][lane]);
      dot0 = fmaf(q0_r0, kr0, fmaf(q0_r1, kr1, dot0));
      dot1 = fmaf(q1_r0, kr0, fmaf(q1_r1, kr1, dot1));

      dot0 = warp_sum(dot0) * MLA_SCALE;
      dot1 = warp_sum(dot1) * MLA_SCALE;
      dot0 = __shfl_sync(0xffffffffu, dot0, 0);
      dot1 = __shfl_sync(0xffffffffu, dot1, 0);

      // Online softmax for h0
      const float m0_new = fmaxf(m0, dot0);
      const float a0 = (m0 == -__builtin_inff()) ? 0.0f : expf(m0 - m0_new);
      const float p0 = expf(dot0 - m0_new);
      l0 = l0 * a0 + p0;
      m0 = m0_new;
#pragma unroll
      for (int i = 0; i < 16; ++i) o0[i] = fmaf(p0, kv_lat[i], o0[i] * a0);

      // Online softmax for h1
      const float m1_new = fmaxf(m1, dot1);
      const float a1 = (m1 == -__builtin_inff()) ? 0.0f : expf(m1 - m1_new);
      const float p1 = expf(dot1 - m1_new);
      l1 = l1 * a1 + p1;
      m1 = m1_new;
#pragma unroll
      for (int i = 0; i < 16; ++i) o1[i] = fmaf(p1, kv_lat[i], o1[i] * a1);
    }
    __syncthreads();
  }
}

// Prefill absorbed FP8 paged MLA attention (single seq, causal up to positions[row]).
// Grid: [T, 2, 1], Block: [256, 1, 1]
extern "C" __global__ void mla_attn_fp8_prefill(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  const int row = blockIdx.x;
  const int h_grp = blockIdx.y; // 0 or 1
  if (row >= T || h_grp >= 2) return;

  const int h_base = h_grp * 16;
  const int kv_len = static_cast<int>(positions[row]) + 1;

  float o0[16], o1[16], m0, l0, m1, l1;
  mla_scan_kv_tokens(
      q_abs + (long long)row * MLA_H * MLA_KVDIM,
      kv_cache,
      block_table,
      mla_idx,
      h_base,
      0,
      kv_len,
      o0, o1, m0, l0, m1, l1);

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  bf16* dst0 = o_lat + ((long long)row * MLA_H + h0) * MLA_LAT;
  bf16* dst1 = o_lat + ((long long)row * MLA_H + h1) * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst0[i * 32 + lane] = __float2bfloat16_rn(o0[i] * inv_l0);
    dst1[i * 32 + lane] = __float2bfloat16_rn(o1[i] * inv_l1);
  }
}

// Split-KV absorbed FP8 paged MLA attention for Decode (rows_per_seq=1) and Verify (rows_per_seq=2).
// Query row (seq * rows_per_seq + r) attends [0 .. positions[row] + 1).
// Grid: [seqs * rows_per_seq, 2, num_splits], Block: [256, 1, 1]
extern "C" __global__ void mla_attn_fp8_split(
    const bf16* __restrict__ q_abs,          // [rows, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [rows]
    float* __restrict__ partial_o,           // [rows, 32, num_splits, 512] f32
    float* __restrict__ partial_m,           // [rows, 32, num_splits] f32
    float* __restrict__ partial_l,           // [rows, 32, num_splits] f32
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int row = blockIdx.x;
  const int h_grp = blockIdx.y;
  const int sp = blockIdx.z;
  const int total_rows = seqs * rows_per_seq;
  if (row >= total_rows || h_grp >= 2 || sp >= num_splits) return;

  const int seq = row / rows_per_seq;
  const int kv_len = static_cast<int>(positions[row]) + 1;
  // Split in multiples of MLA_PAGE (16) so page loads don't overlap across splits
  const int total_pages = (kv_len + MLA_PAGE - 1) >> 4;
  const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
  const int p0 = sp * pages_per_split;
  const int p1 = min(total_pages, p0 + pages_per_split);
  const int tok_start = min(kv_len, p0 << 4);
  const int tok_end = min(kv_len, p1 << 4);

  const int h_base = h_grp * 16;
  float o0[16], o1[16], m0, l0, m1, l1;
  mla_scan_kv_tokens(
      q_abs + (long long)row * MLA_H * MLA_KVDIM,
      kv_cache,
      block_table + (long long)seq * max_blocks,
      mla_idx,
      h_base,
      tok_start,
      tok_end,
      o0, o1, m0, l0, m1, l1);

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;

  const long long base0 = ((long long)row * MLA_H + h0) * num_splits + sp;
  const long long base1 = ((long long)row * MLA_H + h1) * num_splits + sp;
  if (lane == 0) {
    partial_m[base0] = m0;
    partial_l[base0] = l0;
    partial_m[base1] = m1;
    partial_l[base1] = l1;
  }
  float* po0 = partial_o + base0 * MLA_LAT;
  float* po1 = partial_o + base1 * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    po0[i * 32 + lane] = o0[i];
    po1[i * 32 + lane] = o1[i];
  }
}

// Merge split-KV partials into o_lat [rows, 32, 512] bf16.
// Grid: [rows, 32, 1], Block: [256, 1, 1] (each thread handles 2 latent dims: d and d+256)
extern "C" __global__ void mla_attn_fp8_reduce(
    const float* __restrict__ partial_o, // [rows, 32, num_splits, 512]
    const float* __restrict__ partial_m, // [rows, 32, num_splits]
    const float* __restrict__ partial_l, // [rows, 32, num_splits]
    bf16* __restrict__ o_lat,            // [rows, 32, 512]
    int rows,
    int num_splits) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x; // 0..255
  if (row >= rows || h >= MLA_H) return;

  const long long ml_base = ((long long)row * MLA_H + h) * num_splits;
  float m_all = -__builtin_inff();
  for (int sp = 0; sp < num_splits; ++sp) {
    m_all = fmaxf(m_all, partial_m[ml_base + sp]);
  }

  float l_all = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = partial_m[ml_base + sp];
    const float ls = partial_l[ml_base + sp];
    if (ls > 0.0f) {
      const float w = expf(ms - m_all);
      l_all += ls * w;
      const float* po = partial_o + (ml_base + sp) * MLA_LAT;
      acc0 = fmaf(w, po[tid], acc0);
      acc1 = fmaf(w, po[tid + 256], acc1);
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  bf16* dst = o_lat + ((long long)row * MLA_H + h) * MLA_LAT;
  dst[tid] = __float2bfloat16_rn(acc0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv_l);
}

// ----------------------------------------------------------------------------
// 4. V up-projection + head-wise sigmoid gate:
//    attn_out[r, h, d_v] = (o_lat[r, h, :] @ W_UV[h, d_v, :]) * sigmoid(g_raw[r, h])
//    W_UV[h] sits at kv_b_w[h, 128..255, 0..511].
// Grid: [32, 16, ceil(rows / 8)], Block: [256, 1, 1]
//   blockIdx.x = head (0..31)
//   blockIdx.y = d_v tile (0..15, 8 rows per tile -> 128 total; 1 warp per d_v row!)
//   blockIdx.z = row tile (8 rows per tile)
// ----------------------------------------------------------------------------
extern "C" __global__ void mla_v_up_gate_bf16(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512] (W_UV is [:, 128..255, :])
    const bf16* __restrict__ g_raw,  // [rows, 32] (head-wise gate logits)
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int h = blockIdx.x;
  const int dv_tile = blockIdx.y; // 0..15
  const int r0 = blockIdx.z * 8;
  const int r_cnt = min(8, rows - r0);
  if (h >= MLA_H || dv_tile >= 16 || r_cnt <= 0) return;

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5; // 0..7
  const int dv = dv_tile * 8 + wid;

  const bf16* w_row = kv_b_w + ((long long)h * 256LL + (MLA_NOPE + dv)) * MLA_LAT;
  // Each lane loads 16 contiguous bf16s (512 / 32 = 16 -> 2 uint4s!)
  const int k0 = lane * 16;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w_row + k0);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w_row + k0 + 8);
  const bf16* wp0 = reinterpret_cast<const bf16*>(&w0);
  const bf16* wp1 = reinterpret_cast<const bf16*>(&w1);
  float wf[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) wf[i] = __bfloat162float(wp0[i]);
#pragma unroll
  for (int i = 0; i < 8; ++i) wf[8 + i] = __bfloat162float(wp1[i]);

  for (int b = 0; b < r_cnt; ++b) {
    const int r = r0 + b;
    const bf16* ol = o_lat + ((long long)r * MLA_H + h) * MLA_LAT + k0;
    const uint4 a0 = *reinterpret_cast<const uint4*>(ol);
    const uint4 a1 = *reinterpret_cast<const uint4*>(ol + 8);
    const bf16* ap0 = reinterpret_cast<const bf16*>(&a0);
    const bf16* ap1 = reinterpret_cast<const bf16*>(&a1);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(wf[i], __bfloat162float(ap0[i]), dot);
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(wf[8 + i], __bfloat162float(ap1[i]), dot);
    dot = warp_sum(dot);
    if (lane == 0) {
      const float g = __bfloat162float(g_raw[(long long)r * MLA_H + h]);
      const float gate = 1.0f / (1.0f + expf(-g));
      out[((long long)r * MLA_H + h) * MLA_V + dv] = __float2bfloat16_rn(dot * gate);
    }
  }
}

// ============================================================================
// 5. Bit-exact optimized MLA Attention v2 (SM121):
//    - mla_attn_fp8_prefill_v2: Half-warp (16 lanes/head x 2 heads/subwarp = 4 heads/warp,
//      8 warps = 32 heads/CTA, 72 KB double-buffered float4 SMEM, 0 unpacks, 0 spills,
//      reverse causal CTA scheduling, exact baseline FMA/reduction/online-softmax order).
//    - mla_attn_fp8_split_v2_*: Shared-KV multi-row/multi-head half-warp split-KV kernels
//      with packed bf16x2 36 KB double-buffered SMEM, 0 bank conflicts, 0 spills, exact
//      per-row split boundaries, and PDL support.
//    - mla_attn_fp8_reduce_pdl: Bit-exact split-KV reduction with PDL wait.
// ============================================================================

__device__ __forceinline__ void mla_pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void mla_pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float subwarp16_sum_xor(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void subwarp16_sum_xor2(float& v0, float& v1) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    const float t0 = __shfl_xor_sync(0xffffffffu, v0, o);
    const float t1 = __shfl_xor_sync(0xffffffffu, v1, o);
    v0 += t0;
    v1 += t1;
  }
}

__device__ __forceinline__ uint32_t mla_fp8x2_scale_to_bf16x2(uint8_t b0, uint8_t b1, float s) {
  const uint16_t raw = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * s, f2.y * s);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float mla_bf16_lo_to_f32(uint32_t packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float mla_bf16_hi_to_f32(uint32_t packed) {
  return __uint_as_float(packed & 0xFFFF0000u);
}

__device__ __forceinline__ float4 mla_fp8x4_scale_to_f4(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, float s) {
  const uint32_t u0 = mla_fp8x2_scale_to_bf16x2(b0, b1, s);
  const uint32_t u1 = mla_fp8x2_scale_to_bf16x2(b2, b3, s);
  return make_float4(
      mla_bf16_lo_to_f32(u0), mla_bf16_hi_to_f32(u0),
      mla_bf16_lo_to_f32(u1), mla_bf16_hi_to_f32(u1));
}

struct MlaHW16F32Page {
  float4 lat[MLA_PAGE][8][16];
  float4 rope[MLA_PAGE][16];
};

__device__ __forceinline__ void mla_load_f32_page_w8(
    float4 s_lat[MLA_PAGE][8][16],
    float4 s_rope[MLA_PAGE][16],
    const char* __restrict__ pbase,
    int t_hi,
    int wid,
    int lane) {
  const int k = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int tw = 0; tw < 2; ++tw) {
    const int tok = wid + tw * 8;
    if (tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const uint8_t* gp = reinterpret_cast<const uint8_t*>(tslot) + lane;
      const float4 sc = *reinterpret_cast<const float4*>(tslot + 640);
      s_lat[tok][half * 4 + 0][k] = mla_fp8x4_scale_to_f4(gp[0],   gp[32],  gp[64],  gp[96],  sc.x);
      s_lat[tok][half * 4 + 1][k] = mla_fp8x4_scale_to_f4(gp[128], gp[160], gp[192], gp[224], sc.y);
      s_lat[tok][half * 4 + 2][k] = mla_fp8x4_scale_to_f4(gp[256], gp[288], gp[320], gp[352], sc.z);
      s_lat[tok][half * 4 + 3][k] = mla_fp8x4_scale_to_f4(gp[384], gp[416], gp[448], gp[480], sc.w);
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float r0 = __bfloat162float(k_rp[lane]);
      const float r1 = __bfloat162float(k_rp[32 + lane]);
      const float r2 = __shfl_down_sync(0xffffffffu, r0, 16);
      const float r3 = __shfl_down_sync(0xffffffffu, r1, 16);
      if (half == 0) s_rope[tok][k] = make_float4(r0, r1, r2, r3);
    }
  }
}

__device__ __forceinline__ void mla_hw16_f32_slow_update(
    const float4 a0, const float4 a1, const float4 a2, const float4 a3,
    const float4 b0, const float4 b1, const float4 b2, const float4 b3,
    float dot,
    float oa[16],
    float ob[16],
    float& m_s,
    float& l_s) {
  const float m_new = fmaxf(m_s, dot);
  const float a = (m_s == -__builtin_inff()) ? 0.0f : expf(m_s - m_new);
  const float pv = expf(dot - m_new);
  l_s = fmaf(l_s, a, pv);
  m_s = m_new;
  oa[0]  = fmaf(pv, a0.x, oa[0]  * a); ob[0]  = fmaf(pv, b0.x, ob[0]  * a);
  oa[1]  = fmaf(pv, a0.y, oa[1]  * a); ob[1]  = fmaf(pv, b0.y, ob[1]  * a);
  oa[2]  = fmaf(pv, a0.z, oa[2]  * a); ob[2]  = fmaf(pv, b0.z, ob[2]  * a);
  oa[3]  = fmaf(pv, a0.w, oa[3]  * a); ob[3]  = fmaf(pv, b0.w, ob[3]  * a);
  oa[4]  = fmaf(pv, a1.x, oa[4]  * a); ob[4]  = fmaf(pv, b1.x, ob[4]  * a);
  oa[5]  = fmaf(pv, a1.y, oa[5]  * a); ob[5]  = fmaf(pv, b1.y, ob[5]  * a);
  oa[6]  = fmaf(pv, a1.z, oa[6]  * a); ob[6]  = fmaf(pv, b1.z, ob[6]  * a);
  oa[7]  = fmaf(pv, a1.w, oa[7]  * a); ob[7]  = fmaf(pv, b1.w, ob[7]  * a);
  oa[8]  = fmaf(pv, a2.x, oa[8]  * a); ob[8]  = fmaf(pv, b2.x, ob[8]  * a);
  oa[9]  = fmaf(pv, a2.y, oa[9]  * a); ob[9]  = fmaf(pv, b2.y, ob[9]  * a);
  oa[10] = fmaf(pv, a2.z, oa[10] * a); ob[10] = fmaf(pv, b2.z, ob[10] * a);
  oa[11] = fmaf(pv, a2.w, oa[11] * a); ob[11] = fmaf(pv, b2.w, ob[11] * a);
  oa[12] = fmaf(pv, a3.x, oa[12] * a); ob[12] = fmaf(pv, b3.x, ob[12] * a);
  oa[13] = fmaf(pv, a3.y, oa[13] * a); ob[13] = fmaf(pv, b3.y, ob[13] * a);
  oa[14] = fmaf(pv, a3.z, oa[14] * a); ob[14] = fmaf(pv, b3.z, ob[14] * a);
  oa[15] = fmaf(pv, a3.w, oa[15] * a); ob[15] = fmaf(pv, b3.w, ob[15] * a);
}

// Bit-exact Prefill MLA attention v2 (Grid: [T, 1, 1], Block: [256, 1, 1], Dynamic SMEM: 73728 B)
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_prefill_v2(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  const int row = (T - 1) - (int)blockIdx.x;
  if (row < 0 || row >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int h0 = wid * 4 + sw * 2;
  const int h1 = h0 + 1;
  const int kv_len = static_cast<int>(positions[row]) + 1;

  float oa0[16], ob0[16], oa1[16], ob1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    oa0[i] = 0.0f; ob0[i] = 0.0f;
    oa1[i] = 0.0f; ob1[i] = 0.0f;
  }
  float m0 = -__builtin_inff(), l0 = 0.0f;
  float m1 = -__builtin_inff(), l1 = 0.0f;

  if (kv_len > 0) {
    float qa0[16], qb0[16], qa1[16], qb1[16];
    const bf16* qp0 = q_abs + ((long long)row * MLA_H + h0) * MLA_KVDIM;
    const bf16* qp1 = q_abs + ((long long)row * MLA_H + h1) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa0[i] = __bfloat162float(qp0[i * 32 + k]);
      qb0[i] = __bfloat162float(qp0[i * 32 + k + 16]);
      qa1[i] = __bfloat162float(qp1[i * 32 + k]);
      qb1[i] = __bfloat162float(qp1[i * 32 + k + 16]);
    }
    const float q0ar0 = __bfloat162float(qp0[512 + k]);
    const float q0ar1 = __bfloat162float(qp0[544 + k]);
    const float q0br0 = __bfloat162float(qp0[512 + k + 16]);
    const float q0br1 = __bfloat162float(qp0[544 + k + 16]);
    const float q1ar0 = __bfloat162float(qp1[512 + k]);
    const float q1ar1 = __bfloat162float(qp1[544 + k]);
    const float q1br0 = __bfloat162float(qp1[512 + k + 16]);
    const float q1br1 = __bfloat162float(qp1[544 + k + 16]);

    extern __shared__ MlaHW16F32Page s_pg[];
    const int p_last = (kv_len - 1) >> 4;

    mla_load_f32_page_w8(
        s_pg[0].lat, s_pg[0].rope,
        mla_page_ptr(kv_cache, block_table[0], mla_idx),
        min(MLA_PAGE, kv_len), wid, lane);
    __syncthreads();

    for (int p = 0; p <= p_last; ++p) {
      const int cur = p & 1;
      const int t_hi = min(MLA_PAGE, kv_len - (p << 4));
      for (int t = 0; t < t_hi; ++t) {
        const float4 a0 = s_pg[cur].lat[t][0][k];
        const float4 a1 = s_pg[cur].lat[t][1][k];
        const float4 a2 = s_pg[cur].lat[t][2][k];
        const float4 a3 = s_pg[cur].lat[t][3][k];
        const float4 b0 = s_pg[cur].lat[t][4][k];
        const float4 b1 = s_pg[cur].lat[t][5][k];
        const float4 b2 = s_pg[cur].lat[t][6][k];
        const float4 b3 = s_pg[cur].lat[t][7][k];
        const float4 kr = s_pg[cur].rope[t][k];

        float da0 = 0.0f, db0 = 0.0f, da1 = 0.0f, db1 = 0.0f;
        da0 = fmaf(qa0[0],  a0.x, da0); da1 = fmaf(qa1[0],  a0.x, da1); db0 = fmaf(qb0[0],  b0.x, db0); db1 = fmaf(qb1[0],  b0.x, db1);
        da0 = fmaf(qa0[1],  a0.y, da0); da1 = fmaf(qa1[1],  a0.y, da1); db0 = fmaf(qb0[1],  b0.y, db0); db1 = fmaf(qb1[1],  b0.y, db1);
        da0 = fmaf(qa0[2],  a0.z, da0); da1 = fmaf(qa1[2],  a0.z, da1); db0 = fmaf(qb0[2],  b0.z, db0); db1 = fmaf(qb1[2],  b0.z, db1);
        da0 = fmaf(qa0[3],  a0.w, da0); da1 = fmaf(qa1[3],  a0.w, da1); db0 = fmaf(qb0[3],  b0.w, db0); db1 = fmaf(qb1[3],  b0.w, db1);
        da0 = fmaf(qa0[4],  a1.x, da0); da1 = fmaf(qa1[4],  a1.x, da1); db0 = fmaf(qb0[4],  b1.x, db0); db1 = fmaf(qb1[4],  b1.x, db1);
        da0 = fmaf(qa0[5],  a1.y, da0); da1 = fmaf(qa1[5],  a1.y, da1); db0 = fmaf(qb0[5],  b1.y, db0); db1 = fmaf(qb1[5],  b1.y, db1);
        da0 = fmaf(qa0[6],  a1.z, da0); da1 = fmaf(qa1[6],  a1.z, da1); db0 = fmaf(qb0[6],  b1.z, db0); db1 = fmaf(qb1[6],  b1.z, db1);
        da0 = fmaf(qa0[7],  a1.w, da0); da1 = fmaf(qa1[7],  a1.w, da1); db0 = fmaf(qb0[7],  b1.w, db0); db1 = fmaf(qb1[7],  b1.w, db1);
        da0 = fmaf(qa0[8],  a2.x, da0); da1 = fmaf(qa1[8],  a2.x, da1); db0 = fmaf(qb0[8],  b2.x, db0); db1 = fmaf(qb1[8],  b2.x, db1);
        da0 = fmaf(qa0[9],  a2.y, da0); da1 = fmaf(qa1[9],  a2.y, da1); db0 = fmaf(qb0[9],  b2.y, db0); db1 = fmaf(qb1[9],  b2.y, db1);
        da0 = fmaf(qa0[10], a2.z, da0); da1 = fmaf(qa1[10], a2.z, da1); db0 = fmaf(qb0[10], b2.z, db0); db1 = fmaf(qb1[10], b2.z, db1);
        da0 = fmaf(qa0[11], a2.w, da0); da1 = fmaf(qa1[11], a2.w, da1); db0 = fmaf(qb0[11], b2.w, db0); db1 = fmaf(qb1[11], b2.w, db1);
        da0 = fmaf(qa0[12], a3.x, da0); da1 = fmaf(qa1[12], a3.x, da1); db0 = fmaf(qb0[12], b3.x, db0); db1 = fmaf(qb1[12], b3.x, db1);
        da0 = fmaf(qa0[13], a3.y, da0); da1 = fmaf(qa1[13], a3.y, da1); db0 = fmaf(qb0[13], b3.y, db0); db1 = fmaf(qb1[13], b3.y, db1);
        da0 = fmaf(qa0[14], a3.z, da0); da1 = fmaf(qa1[14], a3.z, da1); db0 = fmaf(qb0[14], b3.z, db0); db1 = fmaf(qb1[14], b3.z, db1);
        da0 = fmaf(qa0[15], a3.w, da0); da1 = fmaf(qa1[15], a3.w, da1); db0 = fmaf(qb0[15], b3.w, db0); db1 = fmaf(qb1[15], b3.w, db1);
        da0 = fmaf(q0ar0, kr.x, fmaf(q0ar1, kr.y, da0));
        db0 = fmaf(q0br0, kr.z, fmaf(q0br1, kr.w, db0));
        da1 = fmaf(q1ar0, kr.x, fmaf(q1ar1, kr.y, da1));
        db1 = fmaf(q1br0, kr.z, fmaf(q1br1, kr.w, db1));

        float dot0 = da0 + db0;
        float dot1 = da1 + db1;
        subwarp16_sum_xor2(dot0, dot1);
        dot0 *= MLA_SCALE;
        dot1 *= MLA_SCALE;

        if (m0 >= dot0 && m1 >= dot1 && m0 > -__builtin_inff() && m1 > -__builtin_inff()) {
          const float pv0 = expf(dot0 - m0);
          const float pv1 = expf(dot1 - m1);
          l0 += pv0;
          l1 += pv1;
          oa0[0]  = fmaf(pv0, a0.x, oa0[0]);  oa1[0]  = fmaf(pv1, a0.x, oa1[0]);  ob0[0]  = fmaf(pv0, b0.x, ob0[0]);  ob1[0]  = fmaf(pv1, b0.x, ob1[0]);
          oa0[1]  = fmaf(pv0, a0.y, oa0[1]);  oa1[1]  = fmaf(pv1, a0.y, oa1[1]);  ob0[1]  = fmaf(pv0, b0.y, ob0[1]);  ob1[1]  = fmaf(pv1, b0.y, ob1[1]);
          oa0[2]  = fmaf(pv0, a0.z, oa0[2]);  oa1[2]  = fmaf(pv1, a0.z, oa1[2]);  ob0[2]  = fmaf(pv0, b0.z, ob0[2]);  ob1[2]  = fmaf(pv1, b0.z, ob1[2]);
          oa0[3]  = fmaf(pv0, a0.w, oa0[3]);  oa1[3]  = fmaf(pv1, a0.w, oa1[3]);  ob0[3]  = fmaf(pv0, b0.w, ob0[3]);  ob1[3]  = fmaf(pv1, b0.w, ob1[3]);
          oa0[4]  = fmaf(pv0, a1.x, oa0[4]);  oa1[4]  = fmaf(pv1, a1.x, oa1[4]);  ob0[4]  = fmaf(pv0, b1.x, ob0[4]);  ob1[4]  = fmaf(pv1, b1.x, ob1[4]);
          oa0[5]  = fmaf(pv0, a1.y, oa0[5]);  oa1[5]  = fmaf(pv1, a1.y, oa1[5]);  ob0[5]  = fmaf(pv0, b1.y, ob0[5]);  ob1[5]  = fmaf(pv1, b1.y, ob1[5]);
          oa0[6]  = fmaf(pv0, a1.z, oa0[6]);  oa1[6]  = fmaf(pv1, a1.z, oa1[6]);  ob0[6]  = fmaf(pv0, b1.z, ob0[6]);  ob1[6]  = fmaf(pv1, b1.z, ob1[6]);
          oa0[7]  = fmaf(pv0, a1.w, oa0[7]);  oa1[7]  = fmaf(pv1, a1.w, oa1[7]);  ob0[7]  = fmaf(pv0, b1.w, ob0[7]);  ob1[7]  = fmaf(pv1, b1.w, ob1[7]);
          oa0[8]  = fmaf(pv0, a2.x, oa0[8]);  oa1[8]  = fmaf(pv1, a2.x, oa1[8]);  ob0[8]  = fmaf(pv0, b2.x, ob0[8]);  ob1[8]  = fmaf(pv1, b2.x, ob1[8]);
          oa0[9]  = fmaf(pv0, a2.y, oa0[9]);  oa1[9]  = fmaf(pv1, a2.y, oa1[9]);  ob0[9]  = fmaf(pv0, b2.y, ob0[9]);  ob1[9]  = fmaf(pv1, b2.y, ob1[9]);
          oa0[10] = fmaf(pv0, a2.z, oa0[10]); oa1[10] = fmaf(pv1, a2.z, oa1[10]); ob0[10] = fmaf(pv0, b2.z, ob0[10]); ob1[10] = fmaf(pv1, b2.z, ob1[10]);
          oa0[11] = fmaf(pv0, a2.w, oa0[11]); oa1[11] = fmaf(pv1, a2.w, oa1[11]); ob0[11] = fmaf(pv0, b2.w, ob0[11]); ob1[11] = fmaf(pv1, b2.w, ob1[11]);
          oa0[12] = fmaf(pv0, a3.x, oa0[12]); oa1[12] = fmaf(pv1, a3.x, oa1[12]); ob0[12] = fmaf(pv0, b3.x, ob0[12]); ob1[12] = fmaf(pv1, b3.x, ob1[12]);
          oa0[13] = fmaf(pv0, a3.y, oa0[13]); oa1[13] = fmaf(pv1, a3.y, oa1[13]); ob0[13] = fmaf(pv0, b3.y, ob0[13]); ob1[13] = fmaf(pv1, b3.y, ob1[13]);
          oa0[14] = fmaf(pv0, a3.z, oa0[14]); oa1[14] = fmaf(pv1, a3.z, oa1[14]); ob0[14] = fmaf(pv0, b3.z, ob0[14]); ob1[14] = fmaf(pv1, b3.z, ob1[14]);
          oa0[15] = fmaf(pv0, a3.w, oa0[15]); oa1[15] = fmaf(pv1, a3.w, oa1[15]); ob0[15] = fmaf(pv0, b3.w, ob0[15]); ob1[15] = fmaf(pv1, b3.w, ob1[15]);
        } else {
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
        }
      }

      if (p + 1 <= p_last) {
        mla_load_f32_page_w8(
            s_pg[(p + 1) & 1].lat, s_pg[(p + 1) & 1].rope,
            mla_page_ptr(kv_cache, block_table[p + 1], mla_idx),
            min(MLA_PAGE, kv_len - ((p + 1) << 4)), wid, lane);
      }
      __syncthreads();
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  bf16* dst0 = o_lat + ((long long)row * MLA_H + h0) * MLA_LAT;
  bf16* dst1 = o_lat + ((long long)row * MLA_H + h1) * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst0[i * 32 + k] = __float2bfloat16_rn(oa0[i] * inv_l0);
    dst0[i * 32 + k + 16] = __float2bfloat16_rn(ob0[i] * inv_l0);
    dst1[i * 32 + k] = __float2bfloat16_rn(oa1[i] * inv_l1);
    dst1[i * 32 + k + 16] = __float2bfloat16_rn(ob1[i] * inv_l1);
  }
}

template <int N_WARPS>
__device__ __forceinline__ void mla_load_bf16_page_hw16(
    uint4 s_lat[MLA_PAGE][4][16],
    uint2 s_rope[MLA_PAGE][16],
    const char* __restrict__ pbase,
    int t_lo,
    int t_hi,
    int wid,
    int lane) {
  const int k = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int tok = wid; tok < MLA_PAGE; tok += N_WARPS) {
    if (tok >= t_lo && tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const uint8_t* gp = reinterpret_cast<const uint8_t*>(tslot) + lane;
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float4 sc = *reinterpret_cast<const float4*>(tslot + 640);
      uint4 v_lo, v_hi;
      v_lo.x = mla_fp8x2_scale_to_bf16x2(gp[0],   gp[32],  sc.x);
      v_lo.y = mla_fp8x2_scale_to_bf16x2(gp[64],  gp[96],  sc.x);
      v_lo.z = mla_fp8x2_scale_to_bf16x2(gp[128], gp[160], sc.y);
      v_lo.w = mla_fp8x2_scale_to_bf16x2(gp[192], gp[224], sc.y);
      v_hi.x = mla_fp8x2_scale_to_bf16x2(gp[256], gp[288], sc.z);
      v_hi.y = mla_fp8x2_scale_to_bf16x2(gp[320], gp[352], sc.z);
      v_hi.z = mla_fp8x2_scale_to_bf16x2(gp[384], gp[416], sc.w);
      v_hi.w = mla_fp8x2_scale_to_bf16x2(gp[448], gp[480], sc.w);
      s_lat[tok][half * 2 + 0][k] = v_lo;
      s_lat[tok][half * 2 + 1][k] = v_hi;
      const uint16_t kr0 = *reinterpret_cast<const uint16_t*>(k_rp + lane);
      const uint16_t kr1 = *reinterpret_cast<const uint16_t*>(k_rp + 32 + lane);
      const uint32_t rp = static_cast<uint32_t>(kr0) | (static_cast<uint32_t>(kr1) << 16);
      const uint32_t rp_hi = __shfl_down_sync(0xffffffffu, rp, 16);
      if (half == 0) s_rope[tok][k] = make_uint2(rp, rp_hi);
    }
  }
}

template <int RPS, int H_TILE>
__device__ __forceinline__ void mla_split_hw16_impl(
    const bf16* __restrict__ q_abs,
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const long long* __restrict__ positions,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int seqs,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  constexpr int H_GRPS = MLA_H / H_TILE;
  constexpr int W_CTA = (RPS * H_TILE) / 2;
  const int hg = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  if (hg >= H_GRPS || seq >= seqs || sp >= num_splits) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int flat = wid * 2 + sw;
  const int rq = flat / H_TILE;
  const int lh = flat % H_TILE;
  const int my_row = seq * RPS + rq;
  const int my_head = hg * H_TILE + lh;

  // Wait for preceding q_abs / kv_cache producers under PDL
  mla_pdl_wait();

  // Compute exact baseline split boundaries (in SMEM for RPS > 1 to avoid live register spills!)
  __shared__ int s_meta[6]; // p_union_lo, p_union_hi, tok_union_lo, tok_union_hi, p_fast_lo, p_fast_hi
  if (tid == 0) {
    int p_ulo = 0x7fffffff, p_uhi = -1;
    int t_ulo = 0x7fffffff, t_uhi = 0;
    int p_flo = 0, p_fhi = 0x7fffffff;
    bool any_empty = false;
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const int kl = static_cast<int>(positions[seq * RPS + r]) + 1;
      const int tp = (kl + MLA_PAGE - 1) >> 4;
      const int pps = (tp + num_splits - 1) / num_splits;
      const int p0 = sp * pps;
      const int p1 = min(tp, p0 + pps);
      const int ts = min(kl, p0 << 4);
      const int te = min(kl, p1 << 4);
      if (ts < te) {
        p_ulo = min(p_ulo, ts >> 4);
        p_uhi = max(p_uhi, (te - 1) >> 4);
        t_ulo = min(t_ulo, ts);
        t_uhi = max(t_uhi, te);
        p_flo = max(p_flo, (ts + MLA_PAGE - 1) >> 4);
        p_fhi = min(p_fhi, te >> 4);
      } else {
        any_empty = true;
      }
    }
    if (any_empty) { p_flo = p_uhi + 1; p_fhi = -1; }
    s_meta[0] = p_ulo; s_meta[1] = p_uhi;
    s_meta[2] = t_ulo; s_meta[3] = t_uhi;
    s_meta[4] = p_flo; s_meta[5] = p_fhi;
  }
  __syncthreads();

  const int p_union_lo = s_meta[0];
  const int p_union_hi = s_meta[1];
  const int tok_union_lo = s_meta[2];
  const int tok_union_hi = s_meta[3];
  const int p_fast_lo = s_meta[4];
  const int p_fast_hi = s_meta[5];

  int my_tok_start = 0, my_tok_end = 0;
  if constexpr (RPS > 1) {
    const int kl = static_cast<int>(positions[my_row]) + 1;
    const int tp = (kl + MLA_PAGE - 1) >> 4;
    const int pps = (tp + num_splits - 1) / num_splits;
    const int p0 = sp * pps;
    const int p1 = min(tp, p0 + pps);
    my_tok_start = min(kl, p0 << 4);
    my_tok_end = min(kl, p1 << 4);
  }

  float oa[16], ob[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) { oa[i] = 0.0f; ob[i] = 0.0f; }
  float m_s = -__builtin_inff(), l_s = 0.0f;

  if (p_union_lo <= p_union_hi) {
    float qa[16], qb[16];
    const bf16* qp = q_abs + ((long long)my_row * MLA_H + my_head) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa[i] = __bfloat162float(qp[i * 32 + k]);
      qb[i] = __bfloat162float(qp[i * 32 + k + 16]);
    }
    const float qar0 = __bfloat162float(qp[512 + k]);
    const float qar1 = __bfloat162float(qp[544 + k]);
    const float qbr0 = __bfloat162float(qp[512 + k + 16]);
    const float qbr1 = __bfloat162float(qp[544 + k + 16]);

    __shared__ uint4 s_lat[2][MLA_PAGE][4][16];
    __shared__ uint2 s_rope[2][MLA_PAGE][16];
    const int* bt_row = block_table + (long long)seq * max_blocks;

    {
      const int p0_tok0 = p_union_lo << 4;
      mla_load_bf16_page_hw16<W_CTA>(
          s_lat[0], s_rope[0],
          mla_page_ptr(kv_cache, bt_row[p_union_lo], mla_idx),
          max(0, tok_union_lo - p0_tok0),
          min(MLA_PAGE, tok_union_hi - p0_tok0),
          wid, lane);
      __syncthreads();
    }

    for (int p = p_union_lo; p <= p_union_hi; ++p) {
      const int cur = (p - p_union_lo) & 1;
      const int page_tok0 = p << 4;
      const int t_lo = max(0, tok_union_lo - page_tok0);
      const int t_hi = min(MLA_PAGE, tok_union_hi - page_tok0);
      const bool fast = (RPS == 1) || (p >= p_fast_lo && p < p_fast_hi);

      for (int t = t_lo; t < t_hi; ++t) {
        const uint4 ka0 = s_lat[cur][t][0][k];
        const uint4 ka1 = s_lat[cur][t][1][k];
        const uint4 kb0 = s_lat[cur][t][2][k];
        const uint4 kb1 = s_lat[cur][t][3][k];
        const uint2 kr  = s_rope[cur][t][k];
        const uint32_t pa[8] = {ka0.x, ka0.y, ka0.z, ka0.w, ka1.x, ka1.y, ka1.z, ka1.w};
        const uint32_t pb[8] = {kb0.x, kb0.y, kb0.z, kb0.w, kb1.x, kb1.y, kb1.z, kb1.w};

        float da = 0.0f, db = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          da = fmaf(qa[2 * i + 0], mla_bf16_lo_to_f32(pa[i]), da);
          db = fmaf(qb[2 * i + 0], mla_bf16_lo_to_f32(pb[i]), db);
          da = fmaf(qa[2 * i + 1], mla_bf16_hi_to_f32(pa[i]), da);
          db = fmaf(qb[2 * i + 1], mla_bf16_hi_to_f32(pb[i]), db);
        }
        da = fmaf(qar0, mla_bf16_lo_to_f32(kr.x), fmaf(qar1, mla_bf16_hi_to_f32(kr.x), da));
        db = fmaf(qbr0, mla_bf16_lo_to_f32(kr.y), fmaf(qbr1, mla_bf16_hi_to_f32(kr.y), db));
        const float dot = subwarp16_sum_xor(da + db) * MLA_SCALE;

        const int abs_t = page_tok0 + t;
        if (fast || (abs_t >= my_tok_start && abs_t < my_tok_end)) {
          if (m_s >= dot && m_s > -__builtin_inff()) {
            const float pv = expf(dot - m_s);
            l_s += pv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              oa[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pa[i]), oa[2 * i + 0]);
              ob[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pb[i]), ob[2 * i + 0]);
              oa[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pa[i]), oa[2 * i + 1]);
              ob[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pb[i]), ob[2 * i + 1]);
            }
          } else {
            const float m_new = fmaxf(m_s, dot);
            const float a = (m_s == -__builtin_inff()) ? 0.0f : expf(m_s - m_new);
            const float pv = expf(dot - m_new);
            l_s = fmaf(l_s, a, pv);
            m_s = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              oa[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pa[i]), oa[2 * i + 0] * a);
              ob[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pb[i]), ob[2 * i + 0] * a);
              oa[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pa[i]), oa[2 * i + 1] * a);
              ob[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pb[i]), ob[2 * i + 1] * a);
            }
          }
        }
      }

      if (p + 1 <= p_union_hi) {
        const int nxt = (p + 1 - p_union_lo) & 1;
        const int nxt_tok0 = (p + 1) << 4;
        mla_load_bf16_page_hw16<W_CTA>(
            s_lat[nxt], s_rope[nxt],
            mla_page_ptr(kv_cache, bt_row[p + 1], mla_idx),
            max(0, tok_union_lo - nxt_tok0),
            min(MLA_PAGE, tok_union_hi - nxt_tok0),
            wid, lane);
      }
      __syncthreads();
    }
  }

  const long long base = ((long long)my_row * MLA_H + my_head) * num_splits + sp;
  if (k == 0) {
    partial_m[base] = m_s;
    partial_l[base] = l_s;
  }
  float* po = partial_o + base * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    po[i * 32 + k] = oa[i];
    po[i * 32 + k + 16] = ob[i];
  }
  mla_pdl_launch_dependents();
}

#define DEFINE_MLA_SPLIT_V2(NAME, RPS, H_TILE, BLOCK_THREADS)                                 \
  extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 1) void NAME(                        \
      const bf16* __restrict__ q_abs,                                                         \
      const void* __restrict__ kv_cache,                                                      \
      const int* __restrict__ block_table,                                                    \
      const long long* __restrict__ positions,                                                \
      float* __restrict__ partial_o,                                                          \
      float* __restrict__ partial_m,                                                          \
      float* __restrict__ partial_l,                                                          \
      int seqs,                                                                               \
      int rows_per_seq,                                                                       \
      int mla_idx,                                                                            \
      int max_blocks,                                                                         \
      int num_splits) {                                                                       \
    mla_split_hw16_impl<RPS, H_TILE>(                                                         \
        q_abs, kv_cache, block_table, positions,                                              \
        partial_o, partial_m, partial_l,                                                      \
        seqs, mla_idx, max_blocks, num_splits);                                               \
  }

DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h8,  1,  8, 128)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h16, 1, 16, 256)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h32, 1, 32, 512)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r2_h8,  2,  8, 256)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r2_h16, 2, 16, 512)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r4_h8,  4,  8, 512)
#undef DEFINE_MLA_SPLIT_V2

// Bit-exact split-KV reduce with PDL wait (Grid: [rows, 32, 1], Block: [256, 1, 1])
extern "C" __global__ void mla_attn_fp8_reduce_pdl(
    const float* __restrict__ partial_o, // [rows, 32, num_splits, 512]
    const float* __restrict__ partial_m, // [rows, 32, num_splits]
    const float* __restrict__ partial_l, // [rows, 32, num_splits]
    bf16* __restrict__ o_lat,            // [rows, 32, 512]
    int rows,
    int num_splits) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows || h >= MLA_H) return;

  const long long ml_base = ((long long)row * MLA_H + h) * num_splits;
  mla_pdl_wait();

  float m_all = -__builtin_inff();
  for (int sp = 0; sp < num_splits; ++sp) {
    m_all = fmaxf(m_all, partial_m[ml_base + sp]);
  }

  float l_all = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = partial_m[ml_base + sp];
    const float ls = partial_l[ml_base + sp];
    if (ls > 0.0f) {
      const float w = expf(ms - m_all);
      l_all += ls * w;
      const float* po = partial_o + (ml_base + sp) * MLA_LAT;
      acc0 = fmaf(w, po[tid], acc0);
      acc1 = fmaf(w, po[tid + 256], acc1);
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  bf16* dst = o_lat + ((long long)row * MLA_H + h) * MLA_LAT;
  dst[tid] = __float2bfloat16_rn(acc0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv_l);
}
