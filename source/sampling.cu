// SPDX-License-Identifier: Apache-2.0
// Self-contained exact FP32 logits sampling kernel for kern serving protocol.
// Supports:
//   - Greedy argmax (temperature <= 0 or top_k == 1), smallest index wins ties
//   - Temperature scaling, exact top-k, exact min-p, exact top-p (nucleus)
//   - Deterministic SplitMix64 PRNG keyed by (seed[row], seq_len[row])
//   - Pure CUDA, zero external headers/submodules.
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

static constexpr int SAMP_THREADS = 512;
static constexpr int SAMP_WARPS = SAMP_THREADS / 32; // 16

struct PairF32 {
  float v;
  int i;
};

__device__ __forceinline__ PairF32 pick_better(PairF32 a, PairF32 b) {
  return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

__device__ __forceinline__ uint32_t ord_f32(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float unord_f32(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & ~0x80000000u) : ~k;
  return __uint_as_float(u);
}

__device__ __forceinline__ double splitmix64_uniform(uint64_t seed, uint64_t step) {
  uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (step + 1ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  // Uniform in [0, 1) with 53-bit mantissa precision
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float block_reduce_sum_512(float v, float* smem16) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0) smem16[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < SAMP_WARPS) ? smem16[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
    if (lane == 0) smem16[0] = x;
  }
  __syncthreads();
  const float res = smem16[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ PairF32 block_reduce_max_512(PairF32 best, float* sv, int* si) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, best.v, o);
    int oi = __shfl_down_sync(0xffffffffu, best.i, o);
    best = pick_better(best, {ov, oi});
  }
  if (lane == 0) {
    sv[wid] = best.v;
    si[wid] = best.i;
  }
  __syncthreads();
  if (wid == 0) {
    PairF32 x = (lane < SAMP_WARPS) ? PairF32{sv[lane], si[lane]} : PairF32{-__builtin_inff(), INT_MAX};
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, x.v, o);
      int oi = __shfl_down_sync(0xffffffffu, x.i, o);
      x = pick_better(x, {ov, oi});
    }
    if (lane == 0) {
      sv[0] = x.v;
      si[0] = x.i;
    }
  }
  __syncthreads();
  PairF32 res = {sv[0], si[0]};
  __syncthreads();
  return res;
}

// Fast greedy-only FP32 argmax (used for MTP draft token selection).
// Grid: [rows, 1, 1], Block: [512, 1, 1]
extern "C" __global__ __launch_bounds__(512, 2) void argmax_f32(
    const float* __restrict__ logits,
    long long* __restrict__ out_tokens,
    int rows,
    int vocab_size) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float sv[SAMP_WARPS];
  __shared__ int si[SAMP_WARPS];

  const float* r = logits + (long long)row * vocab_size;
  PairF32 best = {-__builtin_inff(), INT_MAX};
  for (int j = threadIdx.x; j < vocab_size; j += SAMP_THREADS) {
    best = pick_better(best, {r[j], j});
  }
  best = block_reduce_max_512(best, sv, si);
  if (threadIdx.x == 0) {
    out_tokens[row] = static_cast<long long>(best.i);
  }
}

// Full sampling kernel: greedy + temperature + exact top-k + exact min-p + exact top-p.
// Grid: [rows, 1, 1], Block: [512, 1, 1]
extern "C" __global__ __launch_bounds__(512, 2) void sample_f32(
    const float* __restrict__ logits,       // [rows, vocab_size]
    const float* __restrict__ temperature,  // [rows]
    const int* __restrict__ top_k,          // [rows]
    const float* __restrict__ top_p,        // [rows]
    const float* __restrict__ min_p,        // [rows]
    const long long* __restrict__ seed,     // [rows]
    const int* __restrict__ seq_lens,       // [rows]
    long long* __restrict__ out_tokens,     // [rows]
    int rows,
    int vocab_size) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;

  __shared__ float s_red[SAMP_WARPS];
  __shared__ int s_idx[SAMP_WARPS];
  __shared__ uint32_t s_hist[256];
  __shared__ float s_fhist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem;
  __shared__ float s_rem_prob;
  __shared__ float s_cand_v[64];
  __shared__ int s_cand_i[64];
  __shared__ int s_cand_n;

  const float* r = logits + (long long)row * vocab_size;

  // 1. Exact max / argmax
  PairF32 best = {-__builtin_inff(), INT_MAX};
  for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
    const float v = r[j];
    if (!isnan(v)) best = pick_better(best, {v, j});
  }
  best = block_reduce_max_512(best, s_red, s_idx);
  const float max_val = best.v;
  const int argmax_i = (best.i < vocab_size) ? best.i : 0;

  const float temp = temperature[row];
  const int k_req = top_k[row];
  const float p_req = top_p[row];
  const float mp_req = min_p[row];

  if (temp <= 0.0f || k_req == 1) {
    if (tid == 0) out_tokens[row] = static_cast<long long>(argmax_i);
    return;
  }

  const float inv_t = 1.0f / temp;
  const float min_p_thresh = (mp_req > 0.0f && mp_req < 1.0f)
                                 ? (max_val + temp * logf(mp_req))
                                 : -__builtin_inff();
  const int eff_k = (k_req >= 1 && k_req < vocab_size) ? k_req : vocab_size;

  // 2. If top_k < vocab_size, find exact k-th largest key via 4-pass 8-bit MSB radix select
  uint32_t key_k = 0u;
  if (eff_k < vocab_size) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem = eff_k;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - pass * 8;
      const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
      const uint32_t pref = s_prefix;
      if (tid < 256) s_hist[tid] = 0u;
      __syncthreads();
      for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
        const float v = r[j];
        if (isnan(v)) continue;
        const uint32_t key = ord_f32(v);
        if ((key & mask) == pref) {
          atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int rem = s_rem;
        int chosen = 0;
        for (int b = 255; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (rem <= c) {
            chosen = b;
            break;
          }
          rem -= c;
        }
        s_prefix = pref | (static_cast<uint32_t>(chosen) << shift);
        s_rem = rem;
      }
      __syncthreads();
    }
    key_k = s_prefix;
  }

  // 3. Exact small-K path (eff_k <= 64, e.g. Ling-3.0 default top_k=20):
  //    Gather exact top-k candidates in SMEM, sort descending, apply min_p & top_p, sample!
  if (eff_k <= 64) {
    if (tid == 0) s_cand_n = 0;
    __syncthreads();
    // Pass A: gather all strictly > key_k
    for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
      const float v = r[j];
      if (!isnan(v) && ord_f32(v) > key_k) {
        const int pos = atomicAdd(&s_cand_n, 1);
        if (pos < 64) {
          s_cand_v[pos] = v;
          s_cand_i[pos] = j;
        }
      }
    }
    __syncthreads();
    // Pass B: fill ties == key_k (if any) up to eff_k (pick smallest indices deterministically)
    if (s_cand_n < eff_k) {
      // Collect up to 64 ties; thread 0 scans only if needed? Even better: gather into tail and sort by idx!
      // Usually 1 or 2 ties; let's gather up to 64 - s_cand_n ties via atomics, or simple warp-order if exact:
      // To keep tie-breaking deterministic even when > eff_k ties exist, thread 0 can scan only ties or we
      // sort ties. Here, we gather all ties up to remaining slots using a small 2nd buffer? Simple:
      // For real logits, ties at the k-th boundary are rare; still handle cleanly:
      for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
        const float v = r[j];
        if (!isnan(v) && ord_f32(v) == key_k) {
          const int pos = atomicAdd(&s_cand_n, 1);
          if (pos < 64) {
            s_cand_v[pos] = v;
            s_cand_i[pos] = j;
          }
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      const int n = min(s_cand_n, 64);
      // Insertion sort descending by (v, -i)
      for (int a = 1; a < n; ++a) {
        float kv = s_cand_v[a];
        int ki = s_cand_i[a];
        int b = a - 1;
        while (b >= 0 && (s_cand_v[b] < kv || (s_cand_v[b] == kv && s_cand_i[b] > ki))) {
          s_cand_v[b + 1] = s_cand_v[b];
          s_cand_i[b + 1] = s_cand_i[b];
          --b;
        }
        s_cand_v[b + 1] = kv;
        s_cand_i[b + 1] = ki;
      }
      const int k_use = min(n, eff_k);
      // Compute unnormalized probs after min_p filter
      float probs[64];
      float sum_p = 0.0f;
      int cnt_keep = 0;
      for (int a = 0; a < k_use; ++a) {
        if (a > 0 && s_cand_v[a] < min_p_thresh) break;
        const float pr = expf((s_cand_v[a] - max_val) * inv_t);
        probs[a] = pr;
        sum_p += pr;
        cnt_keep = a + 1;
      }
      // Apply top_p nucleus cutoff
      if (p_req > 0.0f && p_req < 1.0f && sum_p > 0.0f) {
        const float target_p = p_req * sum_p;
        float csum = 0.0f;
        int new_keep = 1;
        for (int a = 0; a < cnt_keep; ++a) {
          csum += probs[a];
          new_keep = a + 1;
          if (csum >= target_p) break;
        }
        cnt_keep = new_keep;
        sum_p = csum;
      }
      // Sample using deterministic SplitMix64(seed, seq_len)
      const double u = splitmix64_uniform(static_cast<uint64_t>(seed[row]), static_cast<uint64_t>(seq_lens[row]));
      const float thresh = static_cast<float>(u * static_cast<double>(sum_p));
      float cdf = 0.0f;
      int chosen = s_cand_i[0];
      for (int a = 0; a < cnt_keep; ++a) {
        cdf += probs[a];
        chosen = s_cand_i[a];
        if (cdf >= thresh) break;
      }
      out_tokens[row] = static_cast<long long>(chosen);
    }
    return;
  }

  // 4. General path (top_k > 64 or top_k disabled): exact min_p + top_k + radix top_p sampling!
  const uint32_t min_p_key = (mp_req > 0.0f && mp_req < 1.0f) ? ord_f32(min_p_thresh) : 0u;
  uint32_t floor_key = max(key_k, min_p_key);

  // Compute total probability mass of eligible tokens (key >= floor_key)
  float local_sum = 0.0f;
  for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
    const float v = r[j];
    if (!isnan(v) && ord_f32(v) >= floor_key) {
      local_sum += expf((v - max_val) * inv_t);
    }
  }
  float total_p = block_reduce_sum_512(local_sum, s_red);

  // Optional exact top_p nucleus threshold via 4-pass probability radix scan
  if (p_req > 0.0f && p_req < 1.0f && total_p > 0.0f) {
    if (tid == 0) {
      s_prefix = 0u;
      s_rem_prob = p_req * total_p;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - pass * 8;
      const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
      const uint32_t pref = s_prefix;
      if (tid < 256) s_fhist[tid] = 0.0f;
      __syncthreads();
      for (int j = tid; j < vocab_size; j += SAMP_THREADS) {
        const float v = r[j];
        if (isnan(v)) continue;
        const uint32_t key = ord_f32(v);
        if (key >= floor_key && (key & mask) == pref) {
          atomicAdd(&s_fhist[(key >> shift) & 0xFFu], expf((v - max_val) * inv_t));
        }
      }
      __syncthreads();
      if (tid == 0) {
        float rem = s_rem_prob;
        int chosen = 0;
        for (int b = 255; b >= 0; --b) {
          const float mass = s_fhist[b];
          if (rem <= mass) {
            chosen = b;
            break;
          }
          rem -= mass;
        }
        s_prefix = pref | (static_cast<uint32_t>(chosen) << shift);
        s_rem_prob = rem;
      }
      __syncthreads();
    }
    floor_key = max(floor_key, s_prefix);
  }

  // Recompute exact kept mass and sample via per-thread chunk prefix sum
  float t_sum = 0.0f;
  const int chunk = (vocab_size + SAMP_THREADS - 1) / SAMP_THREADS;
  const int lo = tid * chunk;
  const int hi = min(lo + chunk, vocab_size);
  for (int j = lo; j < hi; ++j) {
    const float v = r[j];
    if (!isnan(v) && ord_f32(v) >= floor_key) {
      t_sum += expf((v - max_val) * inv_t);
    }
  }
  const float kept_total = block_reduce_sum_512(t_sum, s_red);
  if (kept_total <= 0.0f) {
    if (tid == 0) out_tokens[row] = static_cast<long long>(argmax_i);
    return;
  }

  // Warp scan + 16-warp scan!
  const int lane = tid & 31;
  const int wid = tid >> 5;
  float w_inc = t_sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    float x = __shfl_up_sync(0xffffffffu, w_inc, o);
    if (lane >= o) w_inc += x;
  }
  if (lane == 31) s_red[wid] = w_inc;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < SAMP_WARPS) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      float y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane < SAMP_WARPS) s_red[lane] = x;
  }
  __syncthreads();
  const float warp_base = (wid > 0) ? s_red[wid - 1] : 0.0f;
  const float my_end = warp_base + w_inc;
  const float my_start = my_end - t_sum;

  const double u = splitmix64_uniform(static_cast<uint64_t>(seed[row]), static_cast<uint64_t>(seq_lens[row]));
  const float target = static_cast<float>(u * static_cast<double>(kept_total));

  if (tid == 0) s_idx[0] = argmax_i;
  __syncthreads();
  if (t_sum > 0.0f && my_start <= target && target < my_end) {
    float acc = my_start;
    int chosen = argmax_i;
    for (int j = lo; j < hi; ++j) {
      const float v = r[j];
      if (!isnan(v) && ord_f32(v) >= floor_key) {
        acc += expf((v - max_val) * inv_t);
        chosen = j;
        if (acc >= target) break;
      }
    }
    s_idx[0] = chosen;
  }
  __syncthreads();
  if (tid == 0) {
    out_tokens[row] = static_cast<long long>(s_idx[0]);
  }
}
