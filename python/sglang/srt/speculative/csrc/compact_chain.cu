/*
 * Private GPU experiment: nonbranching (top-k=1 chain) target-only speculative
 * verify draw, W = 4, deterministic = true.
 *
 * Adapted from sglang/speculative_sampling.cuh
 * (TreeSpeculativeSamplingTargetOnly) Copyright (c) 2025 by SGLang team.
 *   Copyright (c) 2024-2025 by FlashInfer team.
 * Licensed under the Apache License, Version 2.0 (the "License");
 *   http://www.apache.org/licenses/LICENSE-2.0
 * Acceptance comparisons, the residual relu(q - p) passes and the
 * flashinfer::sampling::DeviceSamplingFromProb call are kept equivalent to that
 * kernel; only the dense draft_probs tensor is removed (see notes).
 *
 * Differences against the tree kernel, all of them consequences of the chain
 * contract (next_token = [1,2,3,-1], next_sibling = -1, one candidate per row):
 *  - draft_probs is torch.zeros_like(target_probs) at the call site, so the
 * only entry the tree kernel ever writes into it is the single rejected id of
 * the terminal step. That id is kept in a register here and its q entry is
 *    suppressed in both residual passes; the bonus draw (all drafts accepted)
 *    gets no suppression. No dense scratch, and probs is read-only, so
 * replaying the kernel twice on the same inputs gives the same result.
 *  - optional per-row page map skips fully empty 4096-id chunks (see below).
 *  - fixed V, W, vec size, block size and DETERMINISTIC = true: no dispatch.
 */

#include <cuda_runtime.h>

#include <cstdint>

#include <flashinfer/sampling.cuh>

namespace flashinfer {
namespace sampling {

namespace {

using namespace cub;

constexpr uint32_t BLOCK_THREADS = 1024; // same as the tree kernel
constexpr uint32_t VEC_SIZE = 4;         // gcd(16/sizeof(float), V)
constexpr uint32_t W = 4;                // draft slots per request
constexpr uint32_t VOCAB = 248320;       // V
constexpr uint32_t CHUNKS =
    (VOCAB + BLOCK_THREADS * VEC_SIZE - 1) / (BLOCK_THREADS * VEC_SIZE);
constexpr uint32_t CHUNK_IDS = BLOCK_THREADS * VEC_SIZE; // 4096 ids per chunk
constexpr uint32_t PAGE_WORDS =
    8; // ceil(ceil(V / 1024) / 32) words, one row per probs row
constexpr uint32_t LAST_CHUNK = CHUNKS - 1;

using TempStorage = SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>;

/*
 * pages is a row of PAGE_WORDS uint32 (one row per [B,4] probs row); bit k
 * marks page k (1024 consecutive ids) as containing a positive probability, so
 * chunk i maps to the 4 bits 4i..4i+3, all inside one word. A chunk whose 4
 * bits are clear holds no positive probability, so relu(q - p) is zero over all
 * of it and the chunk can be dropped from both passes. The decision reads one
 * uniform word, so it is block uniform: no divergent CUB barrier is entered or
 * skipped.
 *
 * The physically last chunk is never skipped. DeviceSamplingFromProb only
 * publishes temp_storage.last_valid_id on the chunk where the scan ends, and
 * that publish also covers the zero-residual case; dropping the last chunk
 * would leave last_valid_id untouched (-1) and silently degrade the fallback to
 * V - 1.
 */
__device__ __forceinline__ bool skip_chunk(const uint32_t *pages, uint32_t i) {
  return pages != nullptr && i != LAST_CHUNK &&
         ((__ldg(pages + (i >> 3)) >> ((i & 7u) * 4u)) & 0xFu) == 0u;
}

// relu(q - p) for one thread's 4 ids, with p == q on the sole rejected id and 0
// elsewhere -- the sparse form of the tree kernel's dense draft_probs row.
template <typename Sink>
__device__ __forceinline__ void residual_from_q(const vec_t<float, VEC_SIZE> &q,
                                                int32_t rejected_id,
                                                uint32_t first_id, Sink &out) {
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    const float p = (first_id + j == (uint32_t)rejected_id) ? q[j] : 0.f;
    out[j] = fmaxf(q[j] - p, 0.f);
  }
}

__device__ __forceinline__ vec_t<float, VEC_SIZE> load_q(const float *row,
                                                         uint32_t first_id) {
  vec_t<float, VEC_SIZE> q;
  q.fill(0.f);
  if (first_id < VOCAB)
    q.load(row + first_id); // V % VEC_SIZE == 0, so no partial vector
  return q;
}

__global__ void __launch_bounds__(BLOCK_THREADS) pr_chain_kernel(
    int32_t *__restrict__ predicts, int32_t *__restrict__ accept_index,
    int32_t *__restrict__ counts, const int64_t *__restrict__ candidates,
    const int64_t *__restrict__ retrieve_index,
    const int64_t *__restrict__ next_token, const float *__restrict__ coins,
    const float *__restrict__ final_coins, const float *__restrict__ probs,
    const uint32_t *__restrict__ pages, const float threshold_single,
    const float threshold_acc) {
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  extern __shared__ __align__(alignof(TempStorage)) uint8_t smem_sampling[];
  auto &temp_storage = *reinterpret_cast<TempStorage *>(smem_sampling);

  const float capped_threshold_acc = fmaxf(threshold_acc, 1e-9f);
  const int64_t base = (int64_t)bx * W;

  // __launch_bounds__ keeps a 1024-thread block inside the 64k-register SM
  // budget (ptxas is free to spend more per thread without it, which is a
  // launch failure rather than a slowdown). Acceptance walk: chain, so at most
  // one candidate per row and a rejected sibling ends the walk; every thread
  // runs it redundantly on uniform loads and only thread 0 writes, hence no
  // location is written by several threads.
  int32_t cur_row = 0; // row of the residual distribution == last accepted slot
  int32_t rejected_id = -1;
  int32_t last_accepted = (int32_t)retrieve_index[base];
  uint32_t num_accepted = 0;
  float coin = coins[base];
  float prob_acc = 0.f;
  if (tx == 0) {
    accept_index[bx * W] = last_accepted;
  }
  for (uint32_t j = 1; j < W; ++j) {
    const int32_t nxt = (int32_t)next_token[base + cur_row];
    if (nxt < 0)
      break; // end of chain: nothing rejected, so nothing to suppress
    const float single =
        probs[(base + cur_row) * VOCAB + (int64_t)candidates[base + nxt]];
    prob_acc += single;
    if (coin <= prob_acc / capped_threshold_acc || single >= threshold_single) {
      // accept token
      prob_acc = 0.f;
      cur_row = nxt;
      coin = coins[base + nxt];
      const int32_t draft_index = (int32_t)retrieve_index[base + nxt];
      if (tx == 0) {
        predicts[last_accepted] = (int32_t)candidates[base + nxt];
        accept_index[bx * W + num_accepted + 1] = draft_index;
      }
      ++num_accepted;
      last_accepted = draft_index;
    } else {
      // keep the sole rejected id for the terminal step in a register
      rejected_id = (int32_t)candidates[base + nxt];
      break;
    }
  }
  if (tx == 0)
    counts[bx] = (int32_t)num_accepted;

  const float *row = probs + (base + cur_row) * VOCAB;
  const uint32_t *pages_row =
      pages != nullptr ? pages + (base + cur_row) * PAGE_WORDS : nullptr;

  // ---- sum of relu(target - draft) over the residual row
  float sum_relu_q_minus_p(0);
  for (uint32_t i = 0; i < CHUNKS; ++i) {
    if (skip_chunk(pages_row, i))
      continue;
    const uint32_t first_id = (i * BLOCK_THREADS + tx) * VEC_SIZE;
    float relu_q_minus_p[VEC_SIZE];
    residual_from_q(load_q(row, first_id), rejected_id, first_id,
                    relu_q_minus_p);
    sum_relu_q_minus_p += BlockReduce<float, BLOCK_THREADS, REDUCE_ALGO>(
                              temp_storage.block_prim.reduce)
                              .Sum<VEC_SIZE>(relu_q_minus_p);
    __syncthreads();
  }
  if (tx == 0) {
    temp_storage.block_aggregate.value = sum_relu_q_minus_p;
  }

  // sample from relu(target_probs - draft_probs); a different coin for the
  // final sampling
  if (tx == 0) {
    temp_storage.sampled_id = VOCAB;
    temp_storage.last_valid_id = -1;
  }
  __syncthreads();
  const float u = final_coins[bx] * temp_storage.block_aggregate.value;

  // ---- draw, ascending chunk order, identical to the tree kernel
  float aggregate_relu_q_minus_p(0);
  int last_valid_index = -1;
  vec_t<float, VEC_SIZE> relu_q_minus_p_vec;
  for (uint32_t i = 0; i < CHUNKS; ++i) {
    if (skip_chunk(pages_row, i))
      continue;
    const uint32_t first_id = (i * BLOCK_THREADS + tx) * VEC_SIZE;
    residual_from_q(load_q(row, first_id), rejected_id, first_id,
                    relu_q_minus_p_vec);
    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO,
                           /*DETERMINISTIC=*/true>(
        i, VOCAB, [](float x) { return x > 0; }, u, relu_q_minus_p_vec,
        aggregate_relu_q_minus_p, last_valid_index, &temp_storage);
    if (aggregate_relu_q_minus_p > u) {
      break;
    }
  }
  __syncthreads();
  // This would happen when u is very close to 1
  // and the sum of probabilities is smaller than u
  // In this case, we use the last valid index as the sampled id
  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == VOCAB) {
    if (temp_storage.last_valid_id == -1) {
      sampled_id = VOCAB - 1;
    } else {
      sampled_id = temp_storage.last_valid_id;
    }
  }
  // set the first rejected token; values at unused output slots are undefined
  if (tx == 0)
    predicts[last_accepted] = sampled_id;
}

} // namespace

} // namespace sampling

} // namespace flashinfer

/*
 * Launches one block per request on `stream`, asynchronously: no allocation, no
 * synchronization, no readback, nothing on the default stream, so the caller
 * can capture and replay it in a CUDA graph.
 *
 * predicts[B*4] (pre-zeroed), accept_index[B,4] (pre-set to -1) and counts[B]
 * are written by the kernel;
 * candidates/retrieve_index/next_token/next_sibling/coins are [B,4] and
 * final_coins is [B]; probs is [B,4,VOCAB] FP32 and read-only. next_sibling is
 * part of the tree-kernel signature and unused for a chain. pages_or_null:
 * [B*4,PAGE_WORDS] page map of the probs rows, or NULL to scan all. Returns
 * cudaError_t as an int, 0 on success.
 */
extern "C" int pr_chain(int32_t *predicts, int32_t *accept_index,
                        int32_t *counts, const int64_t *candidates,
                        const int64_t *retrieve_index,
                        const int64_t *next_token, const int64_t *next_sibling,
                        const float *coins, const float *final_coins,
                        const float *probs, const uint32_t *pages_or_null,
                        int batch, float threshold_single, float threshold_acc,
                        cudaStream_t stream) {
  using namespace flashinfer::sampling;
  (void)next_sibling; // chain: always -1
  if (batch <= 0)
    return 0;
  constexpr uint32_t smem_size = sizeof(TempStorage);
  cudaError_t err = cudaFuncSetAttribute(
      pr_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
  if (err != cudaSuccess)
    return (int)err;
  pr_chain_kernel<<<(unsigned)batch, BLOCK_THREADS, smem_size, stream>>>(
      predicts, accept_index, counts, candidates, retrieve_index, next_token,
      coins, final_coins, probs, pages_or_null, threshold_single,
      threshold_acc);
  return (int)cudaGetLastError();
}
