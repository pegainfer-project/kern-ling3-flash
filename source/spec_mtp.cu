// SPDX-License-Identifier: Apache-2.0
// MTP (num_nextn_predict_layers = 1, generalized k = rows - 1 speculative round)
// device glue kernels for Ling-3.0-flash-fp4.
//
// Per-sequence state `mtp_carry`: bytes_per_seq = 5120 bytes (2560 bf16 = last committed
// target post-model.norm hidden state h_{P-1}).
// Line table `mtp_lines`: [1, max_seqs] i32, stride = 5120.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int MTP_H = 2560;
static constexpr int MTP_PAGE = 16;

__device__ __forceinline__ long long lookup_kv_slot(
    const int* __restrict__ bt_row,
    long long pos) {
  if (pos < 0) return -1LL;
  const long long page = static_cast<long long>(bt_row[pos >> 4]);
  return (page << 4) | (pos & 15LL);
}

// ----------------------------------------------------------------------------
// 1. Prefill MTP KV preparation (single seq, rows = T):
//    - If positions[0] == 0:
//        rows i in 0..T-2: mtp_tok[i]=token_ids[i+1], mtp_h[i]=h_final[i],
//                          mtp_pos[i]=positions[i], mtp_slot[i]=slots[i]
//        row T-1:          mtp_tok[T-1]=0, mtp_h[T-1]=0, mtp_pos[T-1]=0, mtp_slot[T-1]=-1 (skip KV write)
//    - If positions[0] > 0 (continuation chunk):
//        row 0:            mtp_tok[0]=token_ids[0], mtp_h[0]=mtp_carry[seq0],
//                          mtp_pos[0]=positions[0]-1, mtp_slot[0]=lookup_kv_slot(bt, positions[0]-1)
//        rows i in 1..T-1: mtp_tok[i]=token_ids[i], mtp_h[i]=h_final[i-1],
//                          mtp_pos[i]=positions[i-1], mtp_slot[i]=slots[i-1]
//    - Always saves h_final[T-1] into mtp_carry[seq0] (at the end, after row 0 reads old mtp_carry!).
// Grid: [T, 1, 1], Block: [256, 1, 1] -> wait: race if block T-1 writes mtp_carry before block 0 reads it!
// So split into 2 tiny kernels: mtp_prefill_build_inputs (reads mtp_carry) + mtp_prefill_save_carry (writes mtp_carry).
// ----------------------------------------------------------------------------
// Grid: [T, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_prefill_build_inputs(
    const long long* __restrict__ token_ids,  // [T]
    const long long* __restrict__ positions,  // [T]
    const long long* __restrict__ slots,      // [T]
    const int* __restrict__ block_table,      // [seqs, max_blocks] (seq 0)
    const bf16* __restrict__ h_final,         // [T, 2560]
    const void* __restrict__ mtp_carry,       // per-seq state
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [T]
    long long* __restrict__ mtp_pos,          // [T]
    long long* __restrict__ mtp_slot,         // [T]
    bf16* __restrict__ mtp_h,                 // [T, 2560]
    int T) {
  const int row = blockIdx.x;
  if (row >= T) return;

  const bool is_start = (positions[0] == 0);
  const bf16* h_src = nullptr;

  if (is_start) {
    if (row < T - 1) {
      if (threadIdx.x == 0) {
        mtp_tok[row] = token_ids[row + 1];
        mtp_pos[row] = positions[row];
        mtp_slot[row] = slots[row];
      }
      h_src = h_final + (long long)row * MTP_H;
    } else {
      if (threadIdx.x == 0) {
        mtp_tok[row] = 0;
        mtp_pos[row] = 0;
        mtp_slot[row] = -1;
      }
      h_src = nullptr;
    }
  } else {
    if (row == 0) {
      if (threadIdx.x == 0) {
        const long long prev_p = positions[0] - 1;
        mtp_tok[0] = token_ids[0];
        mtp_pos[0] = prev_p;
        mtp_slot[0] = lookup_kv_slot(block_table, prev_p);
      }
      const int line = mtp_lines[0];
      h_src = reinterpret_cast<const bf16*>(
          reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
    } else {
      if (threadIdx.x == 0) {
        mtp_tok[row] = token_ids[row];
        mtp_pos[row] = positions[row - 1];
        mtp_slot[row] = slots[row - 1];
      }
      h_src = h_final + (long long)(row - 1) * MTP_H;
    }
  }

  bf16* h_dst = mtp_h + (long long)row * MTP_H;
  if (h_src != nullptr) {
    for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) h_dst[i] = h_src[i];
  } else {
    for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) h_dst[i] = __float2bfloat16_rn(0.0f);
  }
}

// Grid: [1, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_prefill_save_carry(
    const bf16* __restrict__ h_final,  // [T, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines, // [1, max_seqs]
    int T) {
  const int line = mtp_lines[0];
  bf16* dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* src = h_final + (long long)(T - 1) * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// ----------------------------------------------------------------------------
// 2. Plain decode MTP KV catch-up + carry update (rows = 1, seqs = 1..16):
//    Builds (token_ids[seq], mtp_carry[seq]) at pos = positions[seq] - 1,
//    then after reading mtp_carry, saves h_final[seq] into mtp_carry[seq].
// ----------------------------------------------------------------------------
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_decode_prep(
    const long long* __restrict__ token_ids,  // [seqs]
    const long long* __restrict__ positions,  // [seqs]
    const int* __restrict__ block_table,      // [seqs, max_blocks]
    const void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [seqs]
    long long* __restrict__ mtp_pos,          // [seqs]
    long long* __restrict__ mtp_slot,         // [seqs]
    bf16* __restrict__ mtp_h,                 // [seqs, 2560]
    int seqs,
    int max_blocks) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  if (threadIdx.x == 0) {
    const long long prev_p = positions[seq] - 1;
    mtp_tok[seq] = token_ids[seq];
    mtp_pos[seq] = (prev_p >= 0) ? prev_p : 0;
    mtp_slot[seq] = lookup_kv_slot(block_table + (long long)seq * max_blocks, prev_p);
  }
  const int line = mtp_lines[seq];
  const bf16* src = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_decode_save_carry(
    const bf16* __restrict__ h_final,  // [seqs, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines, // [1, max_seqs]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int line = mtp_lines[seq];
  bf16* dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* src = h_final + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// ----------------------------------------------------------------------------
// 3. Speculative round (generalized k = rows - 1, rows >= 2 per seq):
//    (a) mtp_round_draft_prep: prepares draft step 0 from anchor = token_ids[seq*rows],
//        pos = positions[seq*rows] - 1, slot = lookup(block_table[seq], pos), h = mtp_carry[seq].
//    (b) mtp_round_draft_next: for multi-step draft step in [1 .. k-1], stores previous
//        draft_tok into mtp_draft_toks[seq*k + (step - 1)] and stages next step's
//        (tok = draft_tok_prev, h = mtp_final_prev, pos = positions[seq*rows + step - 1],
//         slot = slots[seq*rows + step - 1]).
//    (c) mtp_splice_verify: stores final draft_tok into mtp_draft_toks[seq*k + k - 1]
//        and builds verify_ids[seq*rows + 0..k] = [anchor, draft_0, ..., draft_{k-1}].
//    (d) mtp_expand_sampling: expands [seqs] sampling params & seq_lens -> [seqs * rows].
//    (e) mtp_spec_count_and_commit: longest-prefix match of verified_tokens vs mtp_draft_toks,
//        writes nacc[seq] in [1 .. rows], updates mtp_carry[seq] = h_verify[seq*rows + (nacc - 1)],
//        and stages `catchup_stride` rows per seq (1 for k=1, rows for k>1) for MTP KV catch-up
//        with slot = -1 for skipped rows (r >= nacc - 1).
// ----------------------------------------------------------------------------
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_round_draft_prep(
    const long long* __restrict__ token_ids,  // [seqs * rows]
    const long long* __restrict__ positions,  // [seqs * rows]
    const int* __restrict__ block_table,      // [seqs, max_blocks]
    const void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [seqs]
    long long* __restrict__ mtp_pos,          // [seqs]
    long long* __restrict__ mtp_slot,         // [seqs]
    bf16* __restrict__ mtp_h,                 // [seqs, 2560]
    int seqs,
    int rows,
    int max_blocks) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  if (threadIdx.x == 0) {
    const long long prev_p = positions[(long long)seq * rows] - 1;
    mtp_tok[seq] = token_ids[(long long)seq * rows];
    mtp_pos[seq] = (prev_p >= 0) ? prev_p : 0;
    mtp_slot[seq] = lookup_kv_slot(block_table + (long long)seq * max_blocks, prev_p);
  }
  const int line = mtp_lines[seq];
  const bf16* src = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_round_draft_next(
    const long long* __restrict__ draft_tok_prev, // [seqs]
    const bf16* __restrict__ mtp_final_prev,      // [seqs, 2560]
    const long long* __restrict__ positions,      // [seqs * rows]
    const long long* __restrict__ slots,          // [seqs * rows]
    long long* __restrict__ mtp_draft_toks,       // [seqs * (rows - 1)]
    long long* __restrict__ mtp_tok,              // [seqs]
    long long* __restrict__ mtp_pos,              // [seqs]
    long long* __restrict__ mtp_slot,             // [seqs]
    bf16* __restrict__ mtp_h,                     // [seqs, 2560]
    int seqs,
    int rows,
    int step) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int k = rows - 1;
  if (threadIdx.x == 0) {
    const long long dprev = draft_tok_prev[seq];
    mtp_draft_toks[(long long)seq * k + (step - 1)] = dprev;
    mtp_tok[seq] = dprev;
    const long long pos_idx = (long long)seq * rows + (step - 1);
    mtp_pos[seq] = positions[pos_idx];
    mtp_slot[seq] = slots[pos_idx];
  }
  const bf16* src = mtp_final_prev + (long long)seq * MTP_H;
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_splice_verify(
    const long long* __restrict__ token_ids,      // [seqs * rows]
    const long long* __restrict__ draft_tok_last, // [seqs]
    long long* __restrict__ mtp_draft_toks,       // [seqs * (rows - 1)]
    long long* __restrict__ verify_ids,           // [seqs * rows]
    int seqs,
    int rows) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= rows) return;
  const int k = rows - 1;
  if (j == 0) {
    verify_ids[(long long)seq * rows] = token_ids[(long long)seq * rows];
  } else if (j < k) {
    verify_ids[(long long)seq * rows + j] = mtp_draft_toks[(long long)seq * k + (j - 1)];
  } else {
    const long long dlast = draft_tok_last[seq];
    mtp_draft_toks[(long long)seq * k + (k - 1)] = dlast;
    verify_ids[(long long)seq * rows + k] = dlast;
  }
}

// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_expand_sampling(
    const float* __restrict__ temperature,
    const int* __restrict__ top_k,
    const float* __restrict__ top_p,
    const float* __restrict__ min_p,
    const long long* __restrict__ seed,
    const int* __restrict__ seq_lens,
    float* __restrict__ row_temperature,
    int* __restrict__ row_top_k,
    float* __restrict__ row_top_p,
    float* __restrict__ row_min_p,
    long long* __restrict__ row_seed,
    int* __restrict__ row_seq_lens,
    int seqs,
    int rows) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= rows) return;
  const int row = seq * rows + j;
  row_temperature[row] = temperature[seq];
  row_top_k[row] = top_k[seq];
  row_top_p[row] = top_p[seq];
  row_min_p[row] = min_p[seq];
  row_seed[row] = seed[seq];
  // kern stages seq_lens[seq] = pos + rows; row j is at length pos + 1 + j.
  row_seq_lens[row] = seq_lens[seq] - (rows - 1) + j;
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_spec_count_and_commit(
    const long long* __restrict__ draft_toks,      // [seqs * (rows - 1)]
    const long long* __restrict__ verified_tokens, // [seqs * rows]
    const long long* __restrict__ positions,       // [seqs * rows]
    const long long* __restrict__ slots,           // [seqs * rows]
    const bf16* __restrict__ h_verify,             // [seqs * rows, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,             // [1, max_seqs]
    int* __restrict__ nacc,                        // [seqs]
    long long* __restrict__ catchup_tok,           // [seqs * catchup_stride]
    long long* __restrict__ catchup_pos,           // [seqs * catchup_stride]
    long long* __restrict__ catchup_slot,          // [seqs * catchup_stride]
    bf16* __restrict__ catchup_h,                  // [seqs * catchup_stride, 2560]
    int seqs,
    int rows,
    int catchup_stride) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int k = rows - 1;

  int a = 0;
  while (a < k && verified_tokens[(long long)seq * rows + a] == draft_toks[(long long)seq * k + a]) {
    ++a;
  }
  const int acc = a + 1;

  if (threadIdx.x == 0) {
    nacc[seq] = acc;
  }

  const int line = mtp_lines[seq];
  bf16* carry_dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* carry_src = h_verify + ((long long)seq * rows + a) * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    carry_dst[i] = carry_src[i];
  }

  for (int r = 0; r < catchup_stride; ++r) {
    const long long out_row = (long long)seq * catchup_stride + r;
    const bool valid = (r < a);
    if (threadIdx.x == 0) {
      if (valid) {
        const long long src_row = (long long)seq * rows + r;
        catchup_tok[out_row] = verified_tokens[src_row];
        catchup_pos[out_row] = positions[src_row];
        catchup_slot[out_row] = slots[src_row];
      } else {
        catchup_tok[out_row] = 0;
        catchup_pos[out_row] = 0;
        catchup_slot[out_row] = -1;
      }
    }
    bf16* ch_dst = catchup_h + out_row * MTP_H;
    if (valid) {
      const bf16* ch_src = h_verify + ((long long)seq * rows + r) * MTP_H;
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = ch_src[i];
    } else {
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = __float2bfloat16_rn(0.0f);
    }
  }
}

// ----------------------------------------------------------------------------
// 4. 3-Stage Static Single-Graph M = 4 Dynamic Tree Builder (seqs = 1..max_seqs)
//
// Packed uint32_t topology encoding (`tree_topo[seq]`):
//   Bits [ 0.. 7]: parent[0..3]    (2 bits/node: (topo >> (2*i)) & 3u;
//                                   parent[0] = 0, parent[i] < i for i >= 1)
//   Bits [ 8..23]: tree_mask[0..3] (4 bits/node: (topo >> (8 + 4*i)) & 0xFu;
//                                   bit j is 1 iff node j is on root->i path)
//   Bits [24..31]: depth[0..3]     (2 bits/node: (topo >> (24 + 2*i)) & 3u;
//                                   depth[0] = 0, depth[i] = depth[parent[i]] + 1)
//
// Per-seq scratch layout across Stage 0 -> Stage 1 -> Stage 2:
//   mtp_h_stage0    [seqs, 2560] bf16 : backup of Stage 0 mtp_final (for Branch B)
//   tree_cand_ids   [seqs, 5]    i64  : [0]=c0_0, [1]=c0_1, [2]=c0_2,
//                                       [3]=node2_id (Branch A: c1_0; Branch B: c0_1),
//                                       [4]=s1_alt_id (Branch A: c1_1; Branch B: c1_0)
//   tree_cand_probs [seqs, 5]    f32  : [0]=p0_0, [1]=p0_1, [2]=p0_2,
//                                       [3]=node2_prob (Branch A: p0_0*p1_0; Branch B: p0_1),
//                                       [4]=s1_alt_prob (Branch A: p0_0*p1_1; Branch B: p0_0*p1_0)
//   tree_branch     [seqs]       i32  : 0 = Branch A (p0_0*p1_0 >= p0_1),
//                                       1 = Branch B (p0_1 > p0_0*p1_0)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pack_tree4_topo(
    uint32_t p1, uint32_t p2, uint32_t p3) {
  const uint32_t p0 = 0u;
  const uint32_t d0 = 0u;
  const uint32_t m0 = 0x1u;
  const uint32_t d1 = d0 + 1u;  // p1 == 0
  const uint32_t m1 = m0 | 0x2u;
  const uint32_t d2 = (p2 == 0u ? d0 : d1) + 1u;
  const uint32_t m2 = (p2 == 0u ? m0 : m1) | 0x4u;
  const uint32_t d3 = (p3 == 0u ? d0 : (p3 == 1u ? d1 : d2)) + 1u;
  const uint32_t m3 = (p3 == 0u ? m0 : (p3 == 1u ? m1 : m2)) | 0x8u;

  const uint32_t parents = (p0 & 3u) | ((p1 & 3u) << 2) | ((p2 & 3u) << 4) | ((p3 & 3u) << 6);
  const uint32_t masks   = (m0 & 0xFu) | ((m1 & 0xFu) << 4) | ((m2 & 0xFu) << 8) | ((m3 & 0xFu) << 12);
  const uint32_t depths  = (d0 & 3u) | ((d1 & 3u) << 2) | ((d2 & 3u) << 4) | ((d3 & 3u) << 6);
  return parents | (masks << 8) | (depths << 24);
}

__device__ __forceinline__ uint32_t tree4_parent(uint32_t topo, int i) {
  return (topo >> (2 * i)) & 3u;
}

__device__ __forceinline__ uint32_t tree4_mask(uint32_t topo, int i) {
  return (topo >> (8 + 4 * i)) & 0xFu;
}

__device__ __forceinline__ uint32_t tree4_depth(uint32_t topo, int i) {
  return (topo >> (24 + 2 * i)) & 3u;
}

// Stage 0 -> Stage 1 transition:
//   - Backs up Stage 0 mtp_final[seq] into mtp_h_stage0[seq] (for Branch B in Stage 2).
//   - Saves Stage 0 Top-3 (c0_0..c0_2, p0_0..p0_2) into tree_cand_{ids,probs}[seq, 0..2].
//   - Stages Stage 1 MTP inputs for node [1] = c0_0 at pos P, slot(P).
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_tree4_stage0_next(
    const long long* __restrict__ top4_ids,     // [seqs, 4]
    const float* __restrict__ top4_probs,       // [seqs, 4]
    const bf16* __restrict__ mtp_final,         // [seqs, 2560]
    const long long* __restrict__ positions,    // [seqs * 4]
    const long long* __restrict__ slots,        // [seqs * 4]
    bf16* __restrict__ mtp_h_stage0,            // [seqs, 2560]
    long long* __restrict__ tree_cand_ids,      // [seqs, 5]
    float* __restrict__ tree_cand_probs,        // [seqs, 5]
    long long* __restrict__ mtp_tok,            // [seqs]
    long long* __restrict__ mtp_pos,            // [seqs]
    long long* __restrict__ mtp_slot,           // [seqs]
    bf16* __restrict__ mtp_h,                   // [seqs, 2560]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;

  if (threadIdx.x == 0) {
    const long long tbase = (long long)seq * 4;
    const long long cbase = (long long)seq * 5;
    const long long c0_0 = top4_ids[tbase + 0];
    tree_cand_ids[cbase + 0] = c0_0;
    tree_cand_ids[cbase + 1] = top4_ids[tbase + 1];
    tree_cand_ids[cbase + 2] = top4_ids[tbase + 2];
    tree_cand_probs[cbase + 0] = top4_probs[tbase + 0];
    tree_cand_probs[cbase + 1] = top4_probs[tbase + 1];
    tree_cand_probs[cbase + 2] = top4_probs[tbase + 2];

    mtp_tok[seq] = c0_0;
    mtp_pos[seq] = positions[tbase + 0];
    mtp_slot[seq] = slots[tbase + 0];
  }

  const bf16* src = mtp_final + (long long)seq * MTP_H;
  bf16* dst_h = mtp_h + (long long)seq * MTP_H;
  bf16* dst_s0 = mtp_h_stage0 + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    const bf16 v = src[i];
    dst_h[i] = v;
    dst_s0[i] = v;
  }
}

// Stage 1 -> Stage 2 transition:
//   - Compares score_deep = p0_0 * p1_0 vs score_fork = p0_1.
//   - Branch A (score_deep >= score_fork): [2] = c1_0 (p=1, d=2), stages Stage 2 with
//     (c1_0, mtp_final, pos = P + 1, slot = slot(P + 1)).
//   - Branch B (score_fork > score_deep):  [2] = c0_1 (p=0, d=1), stages Stage 2 with
//     (c0_1, mtp_h_stage0, pos = P, slot = slot(P)). Overwriting slot(P) replaces c0_0's
//     speculative MTP KV so Stage 2 self-attention over 0..P attends to (0..P-1, c0_1).
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_tree4_stage1_next(
    const long long* __restrict__ top4_ids,     // [seqs, 4]
    const float* __restrict__ top4_probs,       // [seqs, 4]
    const bf16* __restrict__ mtp_final,         // [seqs, 2560]
    const bf16* __restrict__ mtp_h_stage0,      // [seqs, 2560]
    const long long* __restrict__ positions,    // [seqs * 4]
    const long long* __restrict__ slots,        // [seqs * 4]
    long long* __restrict__ tree_cand_ids,      // [seqs, 5] (inout)
    float* __restrict__ tree_cand_probs,        // [seqs, 5] (inout)
    int* __restrict__ tree_branch,              // [seqs] (0=Branch A, 1=Branch B)
    long long* __restrict__ mtp_tok,            // [seqs]
    long long* __restrict__ mtp_pos,            // [seqs]
    long long* __restrict__ mtp_slot,           // [seqs]
    bf16* __restrict__ mtp_h,                   // [seqs, 2560]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;

  const long long tbase = (long long)seq * 4;
  const long long cbase = (long long)seq * 5;
  const float p0_0 = tree_cand_probs[cbase + 0];
  const float p0_1 = tree_cand_probs[cbase + 1];
  const float p1_0 = top4_probs[tbase + 0];
  const float score_deep = p0_0 * p1_0;
  const bool branch_b = (p0_1 > score_deep);

  if (threadIdx.x == 0) {
    const long long c1_0 = top4_ids[tbase + 0];
    if (!branch_b) {
      const long long c1_1 = top4_ids[tbase + 1];
      const float p1_1 = top4_probs[tbase + 1];
      tree_branch[seq] = 0;
      tree_cand_ids[cbase + 3] = c1_0;
      tree_cand_probs[cbase + 3] = score_deep;
      tree_cand_ids[cbase + 4] = c1_1;
      tree_cand_probs[cbase + 4] = p0_0 * p1_1;
      mtp_tok[seq] = c1_0;
      mtp_pos[seq] = positions[tbase + 1];
      mtp_slot[seq] = slots[tbase + 1];
    } else {
      const long long c0_1 = tree_cand_ids[cbase + 1];
      tree_branch[seq] = 1;
      tree_cand_ids[cbase + 3] = c0_1;
      tree_cand_probs[cbase + 3] = p0_1;
      tree_cand_ids[cbase + 4] = c1_0;
      tree_cand_probs[cbase + 4] = score_deep;
      mtp_tok[seq] = c0_1;
      mtp_pos[seq] = positions[tbase + 0];
      mtp_slot[seq] = slots[tbase + 0];
    }
  }

  const bf16* src = (branch_b ? mtp_h_stage0 : mtp_final) + (long long)seq * MTP_H;
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Stage 2 -> Verify finalize:
//   - Picks node [3] and its parent from the 3 active frontier candidates:
//     * Branch A ([1]=c0_0, [2]=c1_0): max of {c2_0 (p=2, p0_0*p1_0*p2_0),
//       c1_1 (p=1, p0_0*p1_1), c0_1 (p=0, p0_1)}; tie-break deepest >= mid >= root.
//     * Branch B ([1]=c0_0, [2]=c0_1): max of {c1_0 (p=1, p0_0*p1_0),
//       c2_0 (p=2, p0_1*p2_0), c0_2 (p=0, p0_2)}; tie-break main >= alt >= fan.
//   - Emits verify_ids[seq*4 + 0..3], tree_positions[seq*4 + 0..3] = P + depth[0..3],
//     and packed uint32_t tree_topo[seq].
// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_tree4_stage2_finalize(
    const long long* __restrict__ token_ids,       // [seqs * 4]
    const long long* __restrict__ positions,       // [seqs * 4]
    const long long* __restrict__ top4_ids,        // [seqs, 4]
    const float* __restrict__ top4_probs,          // [seqs, 4]
    const long long* __restrict__ tree_cand_ids,   // [seqs, 5]
    const float* __restrict__ tree_cand_probs,     // [seqs, 5]
    const int* __restrict__ tree_branch,           // [seqs]
    long long* __restrict__ verify_ids,            // [seqs * 4]
    long long* __restrict__ tree_positions,        // [seqs * 4]
    uint32_t* __restrict__ tree_topo,              // [seqs]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs || threadIdx.x != 0) return;

  const long long rbase = (long long)seq * 4;
  const long long cbase = (long long)seq * 5;
  const long long anchor = token_ids[rbase + 0];
  const long long P = positions[rbase + 0];

  const long long c0_0 = tree_cand_ids[cbase + 0];
  const long long node2_id = tree_cand_ids[cbase + 3];
  const float node2_prob = tree_cand_probs[cbase + 3];
  const long long s1_alt_id = tree_cand_ids[cbase + 4];
  const float s1_alt_prob = tree_cand_probs[cbase + 4];
  const long long c2_0 = top4_ids[rbase + 0];
  const float p2_0 = top4_probs[rbase + 0];
  const int branch = tree_branch[seq];

  uint32_t p2;
  uint32_t p3;
  long long id3;

  if (branch == 0) {
    // Branch A: [1]=c0_0 (p=0, d=1), [2]=c1_0 (p=1, d=2)
    p2 = 1u;
    const float score_deep3 = node2_prob * p2_0;           // p0_0 * p1_0 * p2_0
    const float score_mid   = s1_alt_prob;                 // p0_0 * p1_1
    const float score_root  = tree_cand_probs[cbase + 1];  // p0_1

    id3 = c2_0;
    float best_s = score_deep3;
    p3 = 2u;
    if (score_mid > best_s) {
      best_s = score_mid;
      id3 = s1_alt_id;
      p3 = 1u;
    }
    if (score_root > best_s) {
      best_s = score_root;
      id3 = tree_cand_ids[cbase + 1];
      p3 = 0u;
    }
  } else {
    // Branch B: [1]=c0_0 (p=0, d=1), [2]=c0_1 (p=0, d=1)
    p2 = 0u;
    const float score_main = s1_alt_prob;                 // p0_0 * p1_0
    const float score_alt  = node2_prob * p2_0;           // p0_1 * p2_0
    const float score_fan  = tree_cand_probs[cbase + 2];  // p0_2

    id3 = s1_alt_id;
    float best_s = score_main;
    p3 = 1u;
    if (score_alt > best_s) {
      best_s = score_alt;
      id3 = c2_0;
      p3 = 2u;
    }
    if (score_fan > best_s) {
      best_s = score_fan;
      id3 = tree_cand_ids[cbase + 2];
      p3 = 0u;
    }
  }

  const uint32_t topo = pack_tree4_topo(0u, p2, p3);
  tree_topo[seq] = topo;

  verify_ids[rbase + 0] = anchor;
  verify_ids[rbase + 1] = c0_0;
  verify_ids[rbase + 2] = node2_id;
  verify_ids[rbase + 3] = id3;

  tree_positions[rbase + 0] = P + static_cast<long long>(tree4_depth(topo, 0));
  tree_positions[rbase + 1] = P + static_cast<long long>(tree4_depth(topo, 1));
  tree_positions[rbase + 2] = P + static_cast<long long>(tree4_depth(topo, 2));
  tree_positions[rbase + 3] = P + static_cast<long long>(tree4_depth(topo, 3));
}

// Expand [seqs] sampling parameters -> [seqs * rows] with tree-depth aligned RNG seq_lens.
// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_expand_sampling_tree4(
    const float* __restrict__ temperature,
    const int* __restrict__ top_k,
    const float* __restrict__ top_p,
    const float* __restrict__ min_p,
    const long long* __restrict__ seed,
    const int* __restrict__ seq_lens,
    const uint32_t* __restrict__ tree_topo,
    float* __restrict__ row_temperature,
    int* __restrict__ row_top_k,
    float* __restrict__ row_top_p,
    float* __restrict__ row_min_p,
    long long* __restrict__ row_seed,
    int* __restrict__ row_seq_lens,
    int seqs,
    int rows) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= rows) return;
  const int row = seq * rows + j;
  const int d = static_cast<int>(tree4_depth(tree_topo[seq], j));
  row_temperature[row] = temperature[seq];
  row_top_k[row] = top_k[seq];
  row_top_p[row] = top_p[seq];
  row_min_p[row] = min_p[seq];
  row_seed[row] = seed[seq];
  // kern stages seq_lens[seq] = pos + rows; tree node j sits at depth d -> length pos + 1 + d.
  row_seq_lens[row] = seq_lens[seq] - (rows - 1) + d;
}

// Exact-Match M = 4 tree walk + winning-path output/carry/catchup commit.
// Reads sampled_tokens from a dedicated scratch buffer (zero aliasing with out_tokens).
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_tree4_count_and_commit(
    const long long* __restrict__ verify_ids,     // [seqs * 4]
    const uint32_t* __restrict__ tree_topo,       // [seqs]
    const long long* __restrict__ sampled_tokens, // [seqs * 4]
    const long long* __restrict__ positions,      // [seqs * 4] (original P + 0..3)
    const long long* __restrict__ slots,          // [seqs * 4] (original slot(P + 0..3))
    const bf16* __restrict__ h_verify,            // [seqs * 4, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,            // [1, max_seqs]
    long long* __restrict__ out_tokens,           // [seqs * 4] (round_tokens_k3)
    int* __restrict__ nacc,                       // [seqs]     (round_count)
    uint32_t* __restrict__ win_path,              // [seqs]     (packed 2-bit path[0..3])
    long long* __restrict__ catchup_tok,          // [seqs * 4]
    long long* __restrict__ catchup_pos,          // [seqs * 4]
    long long* __restrict__ catchup_slot,         // [seqs * 4]
    bf16* __restrict__ catchup_h,                 // [seqs * 4, 2560]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;

  __shared__ int s_path[4];
  __shared__ long long s_out_tok[4];
  __shared__ int s_acc;

  if (threadIdx.x == 0) {
    const uint32_t topo = tree_topo[seq];
    const long long rbase = (long long)seq * 4;
    int path[4] = {0, 0, 0, 0};
    long long out_tok[4] = {0, 0, 0, 0};
    int cur = 0;
    int acc = 0;
    while (acc < 4) {
      path[acc] = cur;
      const long long t_u = sampled_tokens[rbase + cur];
      out_tok[acc] = t_u;
      ++acc;
      int next_node = -1;
      for (int v = cur + 1; v < 4; ++v) {
        if (static_cast<int>(tree4_parent(topo, v)) == cur &&
            verify_ids[rbase + v] == t_u) {
          next_node = v;
          break;
        }
      }
      if (next_node < 0) break;
      cur = next_node;
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      s_path[r] = path[r];
      s_out_tok[r] = out_tok[r];
      out_tokens[rbase + r] = (r < acc) ? out_tok[r] : 0LL;
    }
    s_acc = acc;
    nacc[seq] = acc;
    win_path[seq] =
        static_cast<uint32_t>(path[0] & 3) |
        (static_cast<uint32_t>(path[1] & 3) << 2) |
        (static_cast<uint32_t>(path[2] & 3) << 4) |
        (static_cast<uint32_t>(path[3] & 3) << 6);
  }
  __syncthreads();

  const int acc = s_acc;
  const int a = acc - 1;
  const int line = mtp_lines[seq];
  bf16* carry_dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* carry_src = h_verify + ((long long)seq * 4 + s_path[a]) * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    carry_dst[i] = carry_src[i];
  }

  for (int r = 0; r < 4; ++r) {
    const long long out_row = (long long)seq * 4 + r;
    const bool valid = (r < a);
    if (threadIdx.x == 0) {
      if (valid) {
        catchup_tok[out_row] = s_out_tok[r];
        catchup_pos[out_row] = positions[out_row];
        catchup_slot[out_row] = slots[out_row];
      } else {
        catchup_tok[out_row] = 0LL;
        catchup_pos[out_row] = 0LL;
        catchup_slot[out_row] = -1LL;
      }
    }
    bf16* ch_dst = catchup_h + out_row * MTP_H;
    if (valid) {
      const bf16* ch_src = h_verify + ((long long)seq * 4 + s_path[r]) * MTP_H;
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = ch_src[i];
    } else {
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = __float2bfloat16_rn(0.0f);
    }
  }
}
