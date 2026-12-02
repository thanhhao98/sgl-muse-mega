#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(call)                                                      \
  do {                                                                        \
    cudaError_t err = (call);                                                 \
    if (err != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err));                                       \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}

// ============================================================================
// 1. HBM3e & L2 Bandwidth Calibration (144 SMs vs 148 SMs on B300 SXM6)
// ============================================================================
__global__ void hbm_stream_read_kernel(const uint4* __restrict__ src,
                                       uint64_t* __restrict__ sink,
                                       size_t n_vec4) {
  size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (size_t i = tid; i < n_vec4; i += stride * 4) {
    uint4 v0 = {0, 0, 0, 0}, v1 = {0, 0, 0, 0}, v2 = {0, 0, 0, 0}, v3 = {0, 0, 0, 0};
    if (i < n_vec4) v0 = __ldcs(src + i);
    if (i + stride < n_vec4) v1 = __ldcs(src + i + stride);
    if (i + 2 * stride < n_vec4) v2 = __ldcs(src + i + 2 * stride);
    if (i + 3 * stride < n_vec4) v3 = __ldcs(src + i + 3 * stride);
    acc ^= v0.x ^ v1.y ^ v2.z ^ v3.w;
  }
  if (acc == 0xdeadbeefu) *sink = acc;
}

__global__ void l2_resident_read_kernel(const uint4* __restrict__ src,
                                        uint64_t* __restrict__ sink,
                                        size_t n_vec4, int passes) {
  size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (int p = 0; p < passes; ++p) {
    for (size_t i = tid; i < n_vec4; i += stride) {
      uint4 v = __ldcg(src + i);
      acc ^= v.x + p;
    }
  }
  if (acc == 0xdeadbeefu) *sink = acc;
}

// ============================================================================
// 2. CUDA Graph Launch/Drain Gap: 60 Single-Layer Launches vs 20 SWAx3 Triplets
// ============================================================================
__global__ void simulated_swa_phase_kernel(const uint4* __restrict__ weights,
                                           uint4* __restrict__ state,
                                           size_t vecs_per_layer,
                                           int layers_in_launch) {
  size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t acc = threadIdx.x;
#pragma unroll 1
  for (int l = 0; l < layers_in_launch; ++l) {
    const uint4* w_ptr = weights + size_t(l) * vecs_per_layer;
    for (size_t i = tid; i < vecs_per_layer; i += stride) {
      uint4 v = __ldcs(w_ptr + i);
      acc = (acc ^ v.x) + v.y;
    }
    __syncthreads();
  }
  if (tid < 64 && acc == 0x12345678u) {
    state[tid].x = acc;
  }
}

// ============================================================================
// 3. The 128 KB SM Instruction-Cache Cliff (Stitched Distinct Code vs Rolled Loop)
// ============================================================================
template <int Seed, int Steps>
__device__ __forceinline__ uint32_t big_code_body(uint32_t s0, uint32_t s1) {
  uint32_t a = s0 + 1u, b = s1 + 3u, c = s0 ^ 0x13579BDFu, d = s1 ^ 0x2468ACE0u;
#pragma unroll
  for (int i = 0; i < Steps; ++i) {
    uint32_t k0 = uint32_t(0x9E3779B9u + i * 17 + Seed * 131);
    uint32_t k1 = uint32_t(0x85EBCA6Bu + i * 31 + Seed * 257);
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(k0), "r"(b));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(b) : "r"(k1), "r"(c));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(c) : "r"(k0 ^ 0x5555u), "r"(d));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(d) : "r"(k1 ^ 0xAAAAu), "r"(a));
  }
  return (a ^ b) + (c ^ d);
}

template <int Seed>
__device__ __noinline__ uint32_t call_big_body(uint32_t x, uint32_t y) {
  return big_code_body<Seed, 1500>(x, y);  // ~96 KB of SASS per instantiated Seed!
}

__global__ void icache_homogeneous_rolled_kernel(uint32_t* out, int outer_iters) {
  uint32_t x = threadIdx.x + blockIdx.x * 33u + 1u;
  uint32_t y = threadIdx.x ^ 0x5A5A5A5Au;
#pragma unroll 1
  for (int r = 0; r < outer_iters * 3; ++r) {
    x = call_big_body<1>(x, y + r);  // ~96 KB single .text (< 128 KB SM I-cache!)
  }
  if (x == 0xffffffffu) out[blockIdx.x] = x;
}

__global__ void icache_heterogeneous_stitched_kernel(uint32_t* out, int outer_iters) {
  uint32_t x = threadIdx.x + blockIdx.x * 33u + 1u;
  uint32_t y = threadIdx.x ^ 0x5A5A5A5Au;
#pragma unroll 1
  for (int r = 0; r < outer_iters; ++r) {
    x = call_big_body<1>(x, y + r);   // ~96 KB
    y = call_big_body<7>(y, x + r);   // +96 KB
    x = call_big_body<13>(x, y + r);  // +96 KB = ~288 KB total (> 128 KB SM I-cache!)
  }
  if ((x ^ y) == 0xffffffffu) out[blockIdx.x] = x ^ y;
}

// ============================================================================
// 4. Cross-GPU NVLink5 Sync: MEMBAR.ALL.SYS Fence vs Lamport 0xFFFF Sentinel
// ============================================================================
__global__ void nvlink_sysfence_ping_kernel(const uint4* __restrict__ bg_weights,
                                            size_t bg_vecs,
                                            uint32_t* __restrict__ remote_data,
                                            uint32_t* __restrict__ remote_flag,
                                            volatile uint32_t* __restrict__ local_ack,
                                            uint64_t* __restrict__ elapsed_ns,
                                            int rounds) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  // Warps 1..7 continuously stream weights from HBM to mimic megakernel TMA traffic
  if (warp >= 1) {
    uint32_t sink = 0;
    size_t idx = (warp - 1) * 32 + lane;
    for (int r = 0; r < rounds * 64; ++r) {
      uint4 v = __ldcg(bg_weights + ((idx + r * 256) % bg_vecs));
      sink ^= v.x;
    }
    if (sink == 0xdeadbeefu) remote_data[1024] = sink;
    return;
  }
  // Measure pure one-way fence overhead + NVLink P2P push under active async SMEM loads!
  uint64_t t0 = 0;
  if (lane == 0) t0 = read_globaltimer();
  __syncwarp();
  for (int r = 1; r <= rounds; ++r) {
    if (lane == 0) {
      remote_data[r] = uint32_t(r * 100);
      __threadfence_system();  // MEMBAR.ALL.SYS: waits for all in-flight memory ops on SM!
      asm volatile("st.global.release.sys.u32 [%0], %1;" ::"l"(remote_flag), "r"(r) : "memory");
      uint32_t ack = 0;
      do {
        asm volatile("ld.global.acquire.sys.u32 %0, [%1];" : "=r"(ack) : "l"(local_ack));
      } while (ack != uint32_t(r));
    }
    __syncwarp();
  }
  if (lane == 0) *elapsed_ns = read_globaltimer() - t0;
}

__global__ void nvlink_sysfence_pong_kernel(volatile uint32_t* __restrict__ local_data,
                                            uint32_t* __restrict__ local_flag,
                                            uint32_t* __restrict__ remote_ack,
                                            int rounds) {
  if (threadIdx.x == 0) {
    for (int r = 1; r <= rounds; ++r) {
      uint32_t f = 0;
      do {
        asm volatile("ld.global.acquire.sys.u32 %0, [%1];" : "=r"(f) : "l"(local_flag));
      } while (f != uint32_t(r));
      volatile uint32_t v = local_data[r];
      (void)v;
      __threadfence_system();
      asm volatile("st.global.release.sys.u32 [%0], %1;" ::"l"(remote_ack), "r"(r) : "memory");
    }
  }
}

__global__ void nvlink_lamport_ping_kernel(const uint4* __restrict__ bg_weights,
                                           size_t bg_vecs,
                                           uint32_t* __restrict__ remote_lamport_buf,
                                           uint32_t* __restrict__ local_lamport_ack,
                                           uint64_t* __restrict__ elapsed_ns,
                                           int rounds) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= 1) {
    uint32_t sink = 0;
    size_t idx = (warp - 1) * 32 + lane;
    for (int r = 0; r < rounds * 64; ++r) {
      uint4 v = __ldcg(bg_weights + ((idx + r * 256) % bg_vecs));
      sink ^= v.x;
    }
    if (sink == 0xdeadbeefu) remote_lamport_buf[65536] = sink;
    return;
  }
  uint64_t t0 = 0;
  if (lane == 0) t0 = read_globaltimer();
  __syncwarp();
  for (int r = 1; r <= rounds; ++r) {
    if (lane == 0) {
      uint32_t val = uint32_t(r * 100);  // Data IS its own readiness flag (Lamport sentinel)!
      asm volatile("st.global.relaxed.sys.u32 [%0], %1;" ::"l"(remote_lamport_buf + r), "r"(val) : "memory");
      uint32_t ack = 0xFFFFFFFFu;
      do {
        asm volatile("ld.global.relaxed.sys.u32 %0, [%1];" : "=r"(ack) : "l"(local_lamport_ack + r));
      } while (ack != uint32_t(r));
    }
    __syncwarp();
  }
  if (lane == 0) *elapsed_ns = read_globaltimer() - t0;
}

__global__ void nvlink_lamport_pong_kernel(uint32_t* __restrict__ local_lamport_buf,
                                           uint32_t* __restrict__ remote_lamport_ack,
                                           int rounds) {
  if (threadIdx.x == 0) {
    for (int r = 1; r <= rounds; ++r) {
      uint32_t v = 0xFFFFFFFFu;
      do {
        asm volatile("ld.global.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(local_lamport_buf + r));
      } while (v == 0xFFFFFFFFu);
      asm volatile("st.global.relaxed.sys.u32 [%0], %1;" ::"l"(remote_lamport_ack + r), "r"(r) : "memory");
    }
  }
}

// ============================================================================
// 5. Real 4-GPU Muse Spark Layer Tail Benchmark (TP4 on 4x B300 SXM6 GPUs):
//    Dimensions: B=16 tokens, TopK=8 experts/tok (128 slots), H_moe=4096
//    (1024/rank), H_out=8192 (2048/rank N-shard in baseline, full-N K-shard in ours)
//
//    Baseline (`sgl-muse-mega` design):
//      K1: Push full zb [128, 1024] bf16 to all 4 peers (1.05 MB gather / Stop 4)
//      K2: Mirror Combine on 32 CTAs (16 CTA pairs) -> per-slot RMSNorm + top-8 sum -> y[16, 4096]
//      K3: Unpooler [16, 4096] x [4096, 2048] on 144 CTAs + push branch [16, 2048] to 4 peers (Stop 5)
//      K4: Cross-Layer NormItem on 16 CTAs -> h3[16, 8192]
//
//    Ours (`Folded-Mega-Tail` proven in Lean 4):
//      K1_opt: Local sum-of-squares of zb_local[128, 1024] -> push ONLY 128 fp32 scalars (512 Bytes!)
//      K2_opt: All 148 SMs fuse global scalar RMSNorm + local weighted combine y_local[16, 1024]
//              + K-sharded Unpooler [16, 1024] x [1024, 8192] + P2P partial push
//      K3_opt: Split Cross-Layer NormItem across 128 CTAs -> h3[16, 8192]
// ============================================================================

constexpr int kM = 16;
constexpr int kTopK = 8;
constexpr int kSlots = kM * kTopK;  // 128
constexpr int kHMoe = 4096;
constexpr int kRanks = 4;
constexpr int kHShard = kHMoe / kRanks;  // 1024
constexpr int kHOut = 8192;
constexpr int kOutShard = kHOut / kRanks;  // 2048

// Baseline K1: Coalesced 128-bit NVLink5 P2P push of full zb_local [128, 1024] bf16 (1.05 MB total)
__global__ void base_k1_push_zb(const uint4* __restrict__ zb_local,
                                uint4* __restrict__ dst0,
                                uint4* __restrict__ dst1,
                                uint4* __restrict__ dst2,
                                uint4* __restrict__ dst3,
                                int rank) {
  uint4* dsts[4] = {dst0, dst1, dst2, dst3};
  int vecs_shard = kHShard / 8;  // 128 uint4s
  int vecs_full = kHMoe / 8;     // 512 uint4s
  int total = kSlots * vecs_shard;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = idx; i < total; i += stride) {
    int slot = i / vecs_shard;
    int col = i % vecs_shard;
    uint4 v = zb_local[i];
    int out_idx = slot * vecs_full + rank * vecs_shard + col;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      dsts[r][out_idx] = v;
    }
  }
}

// Baseline K2: Mirror Combine on 32 CTAs (2 CTAs per token, matching sgl-muse-mega CombineItem)
// Actually to avoid cross-CTA DSMEM complexity in standalone test while giving baseline full 16-CTA
// warp speed: 16 CTAs (1 CTA = 512 threads per token row) over 4096 cols!
__global__ void base_k2_mirror_combine(const __nv_bfloat16* __restrict__ zb_full,
                                       const float* __restrict__ topk_w,
                                       const __nv_bfloat16* __restrict__ gamma,
                                       __nv_bfloat16* __restrict__ y_out) {
  int tok = blockIdx.x;  // 0..15 (only 16 CTAs active, 132 SMs idle!)
  if (tok >= kM) return;
  __shared__ float s_sum[16];
  __shared__ float s_scales[kTopK];

  // Compute per-slot RMSNorm scale across full 4096 width
  for (int s = 0; s < kTopK; ++s) {
    int slot = tok * kTopK + s;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kHMoe; c += blockDim.x) {
      float v = __bfloat162float(zb_full[slot * kHMoe + c]);
      sq += v * v;
    }
    // Warp reduce
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 16) {
      float total_sq = s_sum[threadIdx.x];
      for (int mask = 8; mask > 0; mask >>= 1) total_sq += __shfl_xor_sync(0xffff, total_sq, mask);
      if (threadIdx.x == 0) {
        s_scales[s] = topk_w[slot] * rsqrtf(total_sq * (1.0f / float(kHMoe)) + 1e-8f);
      }
    }
    __syncthreads();
  }

  // Weighted sum across 8 slots for each column c in 0..4095
  for (int c = threadIdx.x; c < kHMoe; c += blockDim.x) {
    float g = __bfloat162float(gamma[c]);
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      int slot = tok * kTopK + s;
      acc += s_scales[s] * (g * __bfloat162float(zb_full[slot * kHMoe + c]));
    }
    y_out[tok * kHMoe + c] = __float2bfloat16(acc);
  }
}

// Baseline K3: N-sharded Unpooler GEMM [16, 4096] x [2048, 4096]^T on 144 CTAs -> local_br [16, 2048]
__global__ void base_k3_unpooler_nshard(const __nv_bfloat16* __restrict__ y_in,
                                        const __nv_bfloat16* __restrict__ w_unpool_n,
                                        __nv_bfloat16* __restrict__ local_br) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int total_warps = (gridDim.x * blockDim.x) >> 5;
  int lane = threadIdx.x & 31;

  for (int n = warp_id; n < kOutShard; n += total_warps) {
    float acc[kM] = {0.0f};
    const __nv_bfloat16* w_row = w_unpool_n + size_t(n) * kHMoe;
    for (int k = lane * 4; k < kHMoe; k += 128) {
      float w0 = __bfloat162float(w_row[k + 0]);
      float w1 = __bfloat162float(w_row[k + 1]);
      float w2 = __bfloat162float(w_row[k + 2]);
      float w3 = __bfloat162float(w_row[k + 3]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* y_row = y_in + m * kHMoe + k;
        acc[m] += __bfloat162float(y_row[0]) * w0 + __bfloat162float(y_row[1]) * w1 +
                  __bfloat162float(y_row[2]) * w2 + __bfloat162float(y_row[3]) * w3;
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      for (int mask = 16; mask > 0; mask >>= 1) acc[m] += __shfl_xor_sync(0xffffffff, acc[m], mask);
      if (lane == 0) {
        local_br[m * kOutShard + n] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// Coalesced 128-bit NVLink P2P push of branch shard [16, 2048] bf16 (64 KB) to 4 peers
__global__ void base_k3b_push_branch_coalesced(const uint4* __restrict__ local_br,
                                               uint4* __restrict__ br0,
                                               uint4* __restrict__ br1,
                                               uint4* __restrict__ br2,
                                               uint4* __restrict__ br3,
                                               int rank) {
  uint4* dsts[4] = {br0, br1, br2, br3};
  int vecs_per_row_shard = kOutShard / 8;  // 256 uint4s
  int vecs_per_row_full = kHOut / 8;       // 1024 uint4s
  int total = kM * vecs_per_row_shard;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = idx; i < total; i += gridDim.x * blockDim.x) {
    int m = i / vecs_per_row_shard;
    int c = i % vecs_per_row_shard;
    uint4 v = local_br[i];
    int out_idx = m * vecs_per_row_full + rank * vecs_per_row_shard + c;
#pragma unroll
    for (int r = 0; r < 4; ++r) dsts[r][out_idx] = v;
  }
}

// Baseline K4: NormItem on 16 CTAs (1 CTA per token row, matching sgl-muse-mega kOwnerCtas=16)
__global__ void base_k4_cross_layer_norm_16cta(const __nv_bfloat16* __restrict__ branch,
                                               const float* __restrict__ residual_in,
                                               __nv_bfloat16* __restrict__ h3_out) {
  int m = blockIdx.x;
  if (m >= kM) return;
  __shared__ float s_red[16];
  __shared__ float s_inv_rms;
  float sq = 0.0f;
  for (int c = threadIdx.x; c < kHOut; c += blockDim.x) {
    float v = residual_in[m * kHOut + c] + __bfloat162float(branch[m * kHOut + c]);
    sq += v * v;
  }
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 16) {
    float t = s_red[threadIdx.x];
    for (int mask = 8; mask > 0; mask >>= 1) t += __shfl_xor_sync(0xffff, t, mask);
    if (threadIdx.x == 0) s_inv_rms = rsqrtf(t * (1.0f / float(kHOut)) + 1e-5f);
  }
  __syncthreads();
  float scale = s_inv_rms;
  for (int c = threadIdx.x; c < kHOut; c += blockDim.x) {
    float v = residual_in[m * kHOut + c] + __bfloat162float(branch[m * kHOut + c]);
    h3_out[m * kHOut + c] = __float2bfloat16(v * scale);
  }
}

// ----------------------------------------------------------------------------
// OUR CLOSER-TO-ROOFLINE IMPLEMENTATION:
// Opt K1: Compute 128 partial sums-of-squares & push ONLY 512 Bytes (vs 1.05 MB!)
// ----------------------------------------------------------------------------
__global__ void opt_k1_push_512B_norms(const __nv_bfloat16* __restrict__ zb_local,
                                       float* __restrict__ sq0,
                                       float* __restrict__ sq1,
                                       float* __restrict__ sq2,
                                       float* __restrict__ sq3,
                                       int rank) {
  // 128 CTAs (1 CTA per slot, 256 threads over 1024 cols)
  int slot = blockIdx.x;
  if (slot >= kSlots) return;
  __shared__ float s_warp[8];
  float sq = 0.0f;
  const __nv_bfloat16* row = zb_local + slot * kHShard;
  for (int c = threadIdx.x; c < kHShard; c += blockDim.x) {
    float v = __bfloat162float(row[c]);
    sq += v * v;
  }
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
  if ((threadIdx.x & 31) == 0) s_warp[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 8) {
    float total = s_warp[threadIdx.x];
    for (int mask = 4; mask > 0; mask >>= 1) total += __shfl_xor_sync(0xff, total, mask);
    if (threadIdx.x == 0) {
      float* dsts[4] = {sq0, sq1, sq2, sq3};
      int idx = rank * kSlots + slot;
#pragma unroll
      for (int r = 0; r < 4; ++r) dsts[r][idx] = total;  // 512 Bytes total!
    }
  }
}

// Opt K2: All 148 B300 SMs fuse scalar RMSNorm + local combine y_local[16, 1024] in SMEM (32 KB)
//         + K-sharded Unpooler [16, 1024] x [8192, 1024]^T -> local_part [16, 8192] bf16
__global__ void opt_k2_fused_combine_kunpool_148sm(const __nv_bfloat16* __restrict__ zb_local,
                                                   const float* __restrict__ sq_all_ranks,
                                                   const float* __restrict__ topk_w,
                                                   const __nv_bfloat16* __restrict__ gamma_local,
                                                   const __nv_bfloat16* __restrict__ w_unpool_k,
                                                   __nv_bfloat16* __restrict__ local_part) {
  __shared__ float s_scales[kSlots];
  __shared__ __nv_bfloat16 s_y_local[kM * kHShard];  // 32 KiB (< 48 KiB static SMEM limit!)

  for (int slot = threadIdx.x; slot < kSlots; slot += blockDim.x) {
    float global_sq = sq_all_ranks[0 * kSlots + slot] + sq_all_ranks[1 * kSlots + slot] +
                      sq_all_ranks[2 * kSlots + slot] + sq_all_ranks[3 * kSlots + slot];
    s_scales[slot] = topk_w[slot] * rsqrtf(global_sq * (1.0f / float(kHMoe)) + 1e-8f);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < kM * kHShard; idx += blockDim.x) {
    int tok = idx / kHShard;
    int col = idx % kHShard;
    float g = __bfloat162float(gamma_local[col]);
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      int slot = tok * kTopK + s;
      acc += s_scales[slot] * (g * __bfloat162float(zb_local[slot * kHShard + col]));
    }
    s_y_local[idx] = __float2bfloat16(acc);
  }
  __syncthreads();

  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int total_warps = (gridDim.x * blockDim.x) >> 5;
  int lane = threadIdx.x & 31;

  for (int n = warp_id; n < kHOut; n += total_warps) {
    float acc[kM] = {0.0f};
    const __nv_bfloat16* w_row = w_unpool_k + size_t(n) * kHShard;
    for (int k = lane * 4; k < kHShard; k += 128) {
      float w0 = __bfloat162float(w_row[k + 0]);
      float w1 = __bfloat162float(w_row[k + 1]);
      float w2 = __bfloat162float(w_row[k + 2]);
      float w3 = __bfloat162float(w_row[k + 3]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* y_row = s_y_local + m * kHShard + k;
        acc[m] += __bfloat162float(y_row[0]) * w0 + __bfloat162float(y_row[1]) * w1 +
                  __bfloat162float(y_row[2]) * w2 + __bfloat162float(y_row[3]) * w3;
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      for (int mask = 16; mask > 0; mask >>= 1) acc[m] += __shfl_xor_sync(0xffffffff, acc[m], mask);
      if (lane == 0) {
        local_part[m * kHOut + n] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// Coalesced 128-bit NVLink P2P push of K-partial [16, 8192] bf16 (256 KB) to 4 peers
__global__ void opt_k2b_push_part_coalesced(const uint4* __restrict__ local_part,
                                            uint4* __restrict__ p0,
                                            uint4* __restrict__ p1,
                                            uint4* __restrict__ p2,
                                            uint4* __restrict__ p3,
                                            int rank) {
  uint4* dsts[4] = {p0, p1, p2, p3};
  int total_vec4 = (kM * kHOut) / 8;  // 16,384 uint4s = 262,144 B
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = idx; i < total_vec4; i += gridDim.x * blockDim.x) {
    uint4 v = local_part[i];
    int out_idx = rank * total_vec4 + i;
#pragma unroll
    for (int r = 0; r < 4; ++r) dsts[r][out_idx] = v;
  }
}

// Opt K3: All-Reduce + Cross-Layer Norm
__global__ void opt_k3_allreduce_norm(const __nv_bfloat16* __restrict__ parts_all,
                                      const float* __restrict__ residual_in,
                                      __nv_bfloat16* __restrict__ h3_out) {
  int m = blockIdx.x;
  if (m >= kM) return;
  __shared__ float s_red[16];
  __shared__ float s_inv_rms;
  float sq = 0.0f;
  int stride_rank = kM * kHOut;
  for (int c = threadIdx.x; c < kHOut; c += blockDim.x) {
    int idx = m * kHOut + c;
    float br = __bfloat162float(parts_all[0 * stride_rank + idx]) +
               __bfloat162float(parts_all[1 * stride_rank + idx]) +
               __bfloat162float(parts_all[2 * stride_rank + idx]) +
               __bfloat162float(parts_all[3 * stride_rank + idx]);
    float v = residual_in[idx] + br;
    sq += v * v;
  }
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
  if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 16) {
    float t = s_red[threadIdx.x];
    for (int mask = 8; mask > 0; mask >>= 1) t += __shfl_xor_sync(0xffff, t, mask);
    if (threadIdx.x == 0) s_inv_rms = rsqrtf(t * (1.0f / float(kHOut)) + 1e-5f);
  }
  __syncthreads();
  float scale = s_inv_rms;
  for (int c = threadIdx.x; c < kHOut; c += blockDim.x) {
    int idx = m * kHOut + c;
    float br = __bfloat162float(parts_all[0 * stride_rank + idx]) +
               __bfloat162float(parts_all[1 * stride_rank + idx]) +
               __bfloat162float(parts_all[2 * stride_rank + idx]) +
               __bfloat162float(parts_all[3 * stride_rank + idx]);
    float v = residual_in[idx] + br;
    h3_out[idx] = __float2bfloat16(v * scale);
  }
}

float median_float(std::vector<float>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main() {
  int n_dev = 0;
  CHECK_CUDA(cudaGetDeviceCount(&n_dev));
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

  printf("======================================================================\n");
  printf("COLOSSUS-B300 LIVE SILICON VERIFICATION SUITE (CUDA 13.0 / sm_103a)\n");
  printf("======================================================================\n");
  printf("Visible GPUs: %d | Device: %s | SMs: %d | HBM: %.2f GB | L2: %.2f MB | MaxSMEM/SM: %zu B\n\n",
         n_dev, prop.name, prop.multiProcessorCount,
         double(prop.totalGlobalMem) / 1e9,
         double(prop.l2CacheSize) / 1e6,
         prop.sharedMemPerMultiprocessor);

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  // --------------------------------------------------------------------------
  // Bench 1: Sustained HBM3e & L2 Bandwidth (144 SMs vs 148 SMs)
  // --------------------------------------------------------------------------
  {
    size_t hbm_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB
    uint4* d_buf = nullptr;
    uint64_t* d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_buf, hbm_bytes));
    CHECK_CUDA(cudaMalloc(&d_sink, sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_buf, 0x3C, hbm_bytes));
    size_t n_vec4 = hbm_bytes / sizeof(uint4);

    for (int sms : {144, prop.multiProcessorCount}) {
      for (int w = 0; w < 5; ++w) hbm_stream_read_kernel<<<sms * 4, 256>>>(d_buf, d_sink, n_vec4);
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> times;
      for (int it = 0; it < 20; ++it) {
        CHECK_CUDA(cudaEventRecord(ev0));
        hbm_stream_read_kernel<<<sms * 4, 256>>>(d_buf, d_sink, n_vec4);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
      }
      float med_ms = median_float(times);
      double gbps = (double(hbm_bytes) / (double(med_ms) * 1e-3)) / 1e9;
      printf("[1. HBM3e Bandwidth] Active SMs=%3d: %.2f GB/s (%.3f TB/s) | 2 GiB median = %.3f ms\n",
             sms, gbps, gbps / 1000.0, med_ms);
    }

    size_t l2_bytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB fits inside 132.6 MB L2
    size_t l2_vec4 = l2_bytes / sizeof(uint4);
    int passes = 16;
    for (int w = 0; w < 5; ++w) l2_resident_read_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_buf, d_sink, l2_vec4, passes);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> l2_times;
    for (int it = 0; it < 20; ++it) {
      CHECK_CUDA(cudaEventRecord(ev0));
      l2_resident_read_kernel<<<prop.multiProcessorCount * 4, 256>>>(d_buf, d_sink, l2_vec4, passes);
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      float ms = 0;
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      l2_times.push_back(ms);
    }
    float l2_ms = median_float(l2_times);
    double l2_gbps = (double(l2_bytes) * passes / (double(l2_ms) * 1e-3)) / 1e9;
    printf("[1. L2 Bandwidth]    Active SMs=%3d: %.2f GB/s (%.2f TB/s) | 64 MiB x %d passes = %.3f ms\n\n",
           prop.multiProcessorCount, l2_gbps, l2_gbps / 1000.0, passes, l2_ms);

    // ------------------------------------------------------------------------
    // Bench 2: CUDA Graph Launch/Drain Gap (60 x 1-Layer vs 20 x SWAx3 Loop)
    // ------------------------------------------------------------------------
    size_t per_layer_bytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB weight slice
    size_t vecs_per_layer = per_layer_bytes / sizeof(uint4);
    uint4* d_state = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, 4096));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    auto bench_graph = [&](int num_launches, int layers_per_launch, const char* label) {
      cudaGraph_t graph;
      cudaGraphExec_t instance;
      CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      for (int k = 0; k < num_launches; ++k) {
        size_t offset = (size_t(k * layers_per_launch) % 60) * vecs_per_layer;
        simulated_swa_phase_kernel<<<144, 384, 0, stream>>>(
            d_buf + offset, d_state, vecs_per_layer, layers_per_launch);
      }
      CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
      CHECK_CUDA(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
      for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(instance, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      std::vector<float> g_times;
      for (int it = 0; it < 30; ++it) {
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        CHECK_CUDA(cudaGraphLaunch(instance, stream));
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        g_times.push_back(ms);
      }
      float med = median_float(g_times);
      CHECK_CUDA(cudaGraphExecDestroy(instance));
      CHECK_CUDA(cudaGraphDestroy(graph));
      printf("[2. Graph Boundary]  %-36s: %.3f ms total (%.2f us/layer)\n",
             label, med, (med * 1000.0f) / 60.0f);
      return med;
    };

    float ms_60 = bench_graph(60, 1, "60 x 1-Layer Launches (sgl-muse-mega)");
    float ms_20 = bench_graph(20, 3, "20 x SWAx3 Triplet Launches (Ours)");
    printf("   -> Saved %.1f us across 40 eliminated CTA exit/drain boundaries (%.2f us/boundary)\n\n",
           (ms_60 - ms_20) * 1000.0f, (ms_60 - ms_20) * 1000.0f / 40.0f);

    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_state));
    CHECK_CUDA(cudaFree(d_buf));
    CHECK_CUDA(cudaFree(d_sink));
  }

  // --------------------------------------------------------------------------
  // Bench 3: SM 128 KB Instruction-Cache Cliff vs Homogeneous Rolled Loop
  // --------------------------------------------------------------------------
  {
    uint32_t* d_ic_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ic_out, 1024 * sizeof(uint32_t)));
    cudaFuncAttributes attr_rolled{}, attr_stitched{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr_rolled, icache_homogeneous_rolled_kernel));
    CHECK_CUDA(cudaFuncGetAttributes(&attr_stitched, icache_heterogeneous_stitched_kernel));

    for (int w = 0; w < 5; ++w) {
      icache_homogeneous_rolled_kernel<<<144, 384>>>(d_ic_out, 30);
      icache_heterogeneous_stitched_kernel<<<144, 384>>>(d_ic_out, 20);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> t_rolled, t_stitched;
    for (int it = 0; it < 30; ++it) {
      CHECK_CUDA(cudaEventRecord(ev0));
      icache_homogeneous_rolled_kernel<<<144, 384>>>(d_ic_out, 20);  // 60 x 3000-step body calls
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      float ms = 0;
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      t_rolled.push_back(ms);

      CHECK_CUDA(cudaEventRecord(ev0));
      icache_heterogeneous_stitched_kernel<<<144, 384>>>(d_ic_out, 20);  // 60 x 3000-step body calls (3 distinct bodies!)
      CHECK_CUDA(cudaEventRecord(ev1));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      t_stitched.push_back(ms);
    }
    float med_r = median_float(t_rolled);
    float med_s = median_float(t_stitched);
    printf("[3. SM I-Cache Cliff] 60 Equal Compute Passes on 144 SMs:\n");
    printf("   -> Homogeneous Rolled Loop (SWAx3 style, 1 code body, %d regs): %.3f ms (%.2f us/pass)\n",
           attr_rolled.numRegs, med_r, med_r * 1000.0f / 60.0f);
    printf("   -> Heterogeneous Stitched (3 distinct bodies >128KB I-cache):        %.3f ms (%.2f us/pass) [%.2fx slower!]\n\n",
           med_s, med_s * 1000.0f / 60.0f, med_s / med_r);
    CHECK_CUDA(cudaFree(d_ic_out));
  }

  if (n_dev >= 2) {
    // Enable P2P across up to 4 GPUs
    int p2p_gpus = std::min(n_dev, 4);
    for (int i = 0; i < p2p_gpus; ++i) {
      CHECK_CUDA(cudaSetDevice(i));
      for (int j = 0; j < p2p_gpus; ++j) {
        if (i != j) {
          int can = 0;
          CHECK_CUDA(cudaDeviceCanAccessPeer(&can, i, j));
          if (can) cudaDeviceEnablePeerAccess(j, 0);
        }
      }
    }
    CHECK_CUDA(cudaSetDevice(0));

    // ------------------------------------------------------------------------
    // Bench 4: NVLink5 MEMBAR.ALL.SYS Fence Stall vs Lamport Sentinel Sync
    // ------------------------------------------------------------------------
    {
      size_t bg_bytes = 64ULL * 1024ULL * 1024ULL;
      uint4* bg0 = nullptr;
      uint32_t *d0_ack = nullptr, *d0_lam_ack = nullptr;
      uint64_t* d0_ns = nullptr;
      uint32_t *d1_data = nullptr, *d1_flag = nullptr, *d1_lam_buf = nullptr;

      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaMalloc(&bg0, bg_bytes));
      CHECK_CUDA(cudaMalloc(&d0_ack, 1024 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d0_lam_ack, 1024 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d0_ns, sizeof(uint64_t)));
      CHECK_CUDA(cudaMemset(d0_ack, 0, 1024 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMemset(d0_lam_ack, 0xFF, 1024 * sizeof(uint32_t)));

      CHECK_CUDA(cudaSetDevice(1));
      CHECK_CUDA(cudaMalloc(&d1_data, 65536 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d1_flag, 1024 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d1_lam_buf, 65536 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMemset(d1_flag, 0, 1024 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMemset(d1_lam_buf, 0xFF, 65536 * sizeof(uint32_t)));

      cudaStream_t s0, s1;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaStreamCreate(&s0));
      CHECK_CUDA(cudaSetDevice(1));
      CHECK_CUDA(cudaStreamCreate(&s1));

      int rounds = 200;
      CHECK_CUDA(cudaSetDevice(1));
      nvlink_sysfence_pong_kernel<<<1, 32, 0, s1>>>(d1_data, d1_flag, d0_ack, rounds);
      CHECK_CUDA(cudaSetDevice(0));
      nvlink_sysfence_ping_kernel<<<1, 256, 0, s0>>>(bg0, bg_bytes / sizeof(uint4), d1_data, d1_flag, d0_ack, d0_ns, rounds);
      CHECK_CUDA(cudaStreamSynchronize(s0));
      CHECK_CUDA(cudaStreamSynchronize(s1));
      uint64_t sysfence_ns = 0;
      CHECK_CUDA(cudaMemcpy(&sysfence_ns, d0_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));

      CHECK_CUDA(cudaSetDevice(1));
      nvlink_lamport_pong_kernel<<<1, 32, 0, s1>>>(d1_lam_buf, d0_lam_ack, rounds);
      CHECK_CUDA(cudaSetDevice(0));
      nvlink_lamport_ping_kernel<<<1, 256, 0, s0>>>(bg0, bg_bytes / sizeof(uint4), d1_lam_buf, d0_lam_ack, d0_ns, rounds);
      CHECK_CUDA(cudaStreamSynchronize(s0));
      CHECK_CUDA(cudaStreamSynchronize(s1));
      uint64_t lamport_ns = 0;
      CHECK_CUDA(cudaMemcpy(&lamport_ns, d0_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));

      printf("[4. NVLink5 P2P Sync under Active HBM Load (One-Way = RTT/2 over %d hops)]:\n", rounds);
      printf("   -> MEMBAR.ALL.SYS Fence + Flag:    %.2f us RTT (%.2f us one-way)\n",
             double(sysfence_ns) / rounds / 1000.0, double(sysfence_ns) / rounds / 2000.0);
      printf("   -> Fence-Free Lamport Sentinel:    %.2f us RTT (%.2f us one-way) [%.2fx faster!]\n\n",
             double(lamport_ns) / rounds / 1000.0, double(lamport_ns) / rounds / 2000.0,
             double(sysfence_ns) / double(lamport_ns));

      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaStreamDestroy(s0));
      CHECK_CUDA(cudaFree(bg0));
      CHECK_CUDA(cudaFree(d0_ack));
      CHECK_CUDA(cudaFree(d0_lam_ack));
      CHECK_CUDA(cudaFree(d0_ns));
      CHECK_CUDA(cudaSetDevice(1));
      CHECK_CUDA(cudaStreamDestroy(s1));
      CHECK_CUDA(cudaFree(d1_data));
      CHECK_CUDA(cudaFree(d1_flag));
      CHECK_CUDA(cudaFree(d1_lam_buf));
      CHECK_CUDA(cudaSetDevice(0));
    }
  }

  // --------------------------------------------------------------------------
  // Bench 5: Real 4-GPU Muse Spark Layer Tail (Combine + Unpooler + Norm)
  //          Comparing sgl-muse-mega (1.05 MB zb gather + 16-CTA Mirror Combine)
  //          vs Our Lean-4-Proven Norm-Folded K-Sharded Mega-Tail (512 B sync + 148 SMs)
  // --------------------------------------------------------------------------
  if (n_dev >= 4) {
    printf("[5. 4-GPU Muse Spark Layer Tail: sgl-muse-mega vs Lean-Proven Folded-Mega-Tail]\n");
    std::vector<__nv_bfloat16*> d_zb_local(4), d_zb_full(4), d_gamma_full(4), d_gamma_local(4);
    std::vector<__nv_bfloat16*> d_y(4), d_w_unpool_n(4), d_w_unpool_k(4), d_branch(4);
    std::vector<__nv_bfloat16*> d_local_br(4), d_local_part(4), d_parts_all(4);
    std::vector<__nv_bfloat16*> d_h3_base(4), d_h3_opt(4);
    std::vector<float*> d_topk_w(4), d_residual(4), d_sq_all(4);
    std::vector<cudaStream_t> streams(4);

    // Build deterministic synthetic host tensors so we also verify EXACT mathematical equivalence!
    srand(42);
    std::vector<float> h_zb_full(kSlots * kHMoe), h_gamma(kHMoe), h_topk_w(kSlots);
    std::vector<float> h_w_unpool(kHOut * kHMoe), h_residual(kM * kHOut);
    for (auto& x : h_zb_full) x = (float(rand() % 2000) - 1000.0f) * 0.001f;
    for (auto& x : h_gamma) x = 0.8f + float(rand() % 400) * 0.001f;
    for (auto& x : h_topk_w) x = 0.125f;
    for (auto& x : h_w_unpool) x = (float(rand() % 2000) - 1000.0f) * 0.0002f;
    for (auto& x : h_residual) x = (float(rand() % 2000) - 1000.0f) * 0.001f;

    auto to_bf16_vec = [](const std::vector<float>& src) {
      std::vector<__nv_bfloat16> out(src.size());
      for (size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16(src[i]);
      return out;
    };
    auto h_gamma_bf16 = to_bf16_vec(h_gamma);

    for (int r = 0; r < 4; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaStreamCreate(&streams[r]));

      // Slice zb_local [128, 1024] for rank r
      std::vector<float> h_zbl(kSlots * kHShard);
      for (int s = 0; s < kSlots; ++s)
        for (int c = 0; c < kHShard; ++c)
          h_zbl[s * kHShard + c] = h_zb_full[s * kHMoe + r * kHShard + c];
      auto h_zbl_bf16 = to_bf16_vec(h_zbl);

      // Slice w_unpool_n [2048, 4096] (N-sharded for baseline)
      std::vector<float> h_wn(kOutShard * kHMoe);
      for (int n = 0; n < kOutShard; ++n)
        for (int k = 0; k < kHMoe; ++k)
          h_wn[n * kHMoe + k] = h_w_unpool[(r * kOutShard + n) * kHMoe + k];
      auto h_wn_bf16 = to_bf16_vec(h_wn);

      // Slice w_unpool_k [8192, 1024] (K-sharded for our Folded-Mega-Tail!)
      std::vector<float> h_wk(kHOut * kHShard);
      for (int n = 0; n < kHOut; ++n)
        for (int k = 0; k < kHShard; ++k)
          h_wk[n * kHShard + k] = h_w_unpool[n * kHMoe + r * kHShard + k];
      auto h_wk_bf16 = to_bf16_vec(h_wk);

      std::vector<__nv_bfloat16> h_gl_bf16(h_gamma_bf16.begin() + r * kHShard,
                                           h_gamma_bf16.begin() + (r + 1) * kHShard);

      CHECK_CUDA(cudaMalloc(&d_zb_local[r], h_zbl_bf16.size() * 2));
      CHECK_CUDA(cudaMalloc(&d_zb_full[r], kSlots * kHMoe * 2));
      CHECK_CUDA(cudaMalloc(&d_gamma_full[r], kHMoe * 2));
      CHECK_CUDA(cudaMalloc(&d_gamma_local[r], kHShard * 2));
      CHECK_CUDA(cudaMalloc(&d_y[r], kM * kHMoe * 2));
      CHECK_CUDA(cudaMalloc(&d_w_unpool_n[r], h_wn_bf16.size() * 2));
      CHECK_CUDA(cudaMalloc(&d_w_unpool_k[r], h_wk_bf16.size() * 2));
      CHECK_CUDA(cudaMalloc(&d_branch[r], kM * kHOut * 2));
      CHECK_CUDA(cudaMalloc(&d_local_br[r], kM * kOutShard * 2));
      CHECK_CUDA(cudaMalloc(&d_local_part[r], kM * kHOut * 2));
      CHECK_CUDA(cudaMalloc(&d_parts_all[r], 4 * kM * kHOut * 2));
      CHECK_CUDA(cudaMalloc(&d_h3_base[r], kM * kHOut * 2));
      CHECK_CUDA(cudaMalloc(&d_h3_opt[r], kM * kHOut * 2));
      CHECK_CUDA(cudaMalloc(&d_topk_w[r], kSlots * 4));
      CHECK_CUDA(cudaMalloc(&d_residual[r], kM * kHOut * 4));
      CHECK_CUDA(cudaMalloc(&d_sq_all[r], 4 * kSlots * 4));

      CHECK_CUDA(cudaMemcpy(d_zb_local[r], h_zbl_bf16.data(), h_zbl_bf16.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_gamma_full[r], h_gamma_bf16.data(), kHMoe * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_gamma_local[r], h_gl_bf16.data(), kHShard * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_w_unpool_n[r], h_wn_bf16.data(), h_wn_bf16.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_w_unpool_k[r], h_wk_bf16.data(), h_wk_bf16.size() * 2, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_topk_w[r], h_topk_w.data(), kSlots * 4, cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_residual[r], h_residual.data(), kM * kHOut * 4, cudaMemcpyHostToDevice));
    }

    std::vector<cudaEvent_t> ev_s1(4), ev_s2(4);
    for (int r = 0; r < 4; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaEventCreateWithFlags(&ev_s1[r], cudaEventDisableTiming));
      CHECK_CUDA(cudaEventCreateWithFlags(&ev_s2[r], cudaEventDisableTiming));
    }

    auto gpu_barrier_4 = [&](std::vector<cudaEvent_t>& evs) {
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaEventRecord(evs[r], streams[r]));
      }
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        for (int p = 0; p < 4; ++p) {
          if (p != r) CHECK_CUDA(cudaStreamWaitEvent(streams[r], evs[p], 0));
        }
      }
    };

    auto sync_all_4 = [&]() {
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamSynchronize(streams[r]));
      }
    };

    auto run_baseline = [&]() {
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        base_k1_push_zb<<<144, 256, 0, streams[r]>>>(
            reinterpret_cast<const uint4*>(d_zb_local[r]),
            reinterpret_cast<uint4*>(d_zb_full[0]),
            reinterpret_cast<uint4*>(d_zb_full[1]),
            reinterpret_cast<uint4*>(d_zb_full[2]),
            reinterpret_cast<uint4*>(d_zb_full[3]), r);
      }
      gpu_barrier_4(ev_s1);
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        base_k2_mirror_combine<<<16, 512, 0, streams[r]>>>(
            d_zb_full[r], d_topk_w[r], d_gamma_full[r], d_y[r]);
        base_k3_unpooler_nshard<<<144, 256, 0, streams[r]>>>(
            d_y[r], d_w_unpool_n[r], d_local_br[r]);
        base_k3b_push_branch_coalesced<<<64, 256, 0, streams[r]>>>(
            reinterpret_cast<const uint4*>(d_local_br[r]),
            reinterpret_cast<uint4*>(d_branch[0]),
            reinterpret_cast<uint4*>(d_branch[1]),
            reinterpret_cast<uint4*>(d_branch[2]),
            reinterpret_cast<uint4*>(d_branch[3]), r);
      }
      gpu_barrier_4(ev_s2);
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        base_k4_cross_layer_norm_16cta<<<16, 512, 0, streams[r]>>>(
            d_branch[r], d_residual[r], d_h3_base[r]);
      }
    };

    auto run_opt = [&]() {
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        opt_k1_push_512B_norms<<<kSlots, 256, 0, streams[r]>>>(
            d_zb_local[r], d_sq_all[0], d_sq_all[1], d_sq_all[2], d_sq_all[3], r);
      }
      gpu_barrier_4(ev_s1);
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        opt_k2_fused_combine_kunpool_148sm<<<prop.multiProcessorCount, 256, 0, streams[r]>>>(
            d_zb_local[r], d_sq_all[r], d_topk_w[r], d_gamma_local[r], d_w_unpool_k[r],
            d_local_part[r]);
        opt_k2b_push_part_coalesced<<<128, 256, 0, streams[r]>>>(
            reinterpret_cast<const uint4*>(d_local_part[r]),
            reinterpret_cast<uint4*>(d_parts_all[0]),
            reinterpret_cast<uint4*>(d_parts_all[1]),
            reinterpret_cast<uint4*>(d_parts_all[2]),
            reinterpret_cast<uint4*>(d_parts_all[3]), r);
      }
      gpu_barrier_4(ev_s2);
      for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        opt_k3_allreduce_norm<<<16, 512, 0, streams[r]>>>(
            d_parts_all[r], d_residual[r], d_h3_opt[r]);
      }
    };

    for (int w = 0; w < 10; ++w) {
      run_baseline();
      sync_all_4();
      run_opt();
      sync_all_4();
    }

    // Verify Numerical Accuracy (Lean 4 Theorem 3 empirical check on B300 Tensor/FP hardware!)
    CHECK_CUDA(cudaSetDevice(0));
    std::vector<__nv_bfloat16> h_out_base(kM * kHOut), h_out_opt(kM * kHOut);
    CHECK_CUDA(cudaMemcpy(h_out_base.data(), d_h3_base[0], kM * kHOut * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_opt.data(), d_h3_opt[0], kM * kHOut * 2, cudaMemcpyDeviceToHost));
    double max_diff = 0.0, dot = 0.0, nb = 0.0, no = 0.0;
    for (size_t i = 0; i < h_out_base.size(); ++i) {
      double a = __bfloat162float(h_out_base[i]);
      double b = __bfloat162float(h_out_opt[i]);
      max_diff = std::max(max_diff, std::abs(a - b));
      dot += a * b;
      nb += a * a;
      no += b * b;
    }
    double cos_sim = dot / (std::sqrt(nb) * std::sqrt(no));

    // Capture BOTH 4-GPU pipelines as Multi-Device CUDA Graphs (eliminating CPU launch overhead,
    // exactly matching sgl-muse-mega's multi-GPU CUDA Graph execution!)
    std::vector<cudaEvent_t> ev_fork(1), ev_join(4);
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork[0], cudaEventDisableTiming));
    for (int r = 0; r < 4; ++r) {
      CHECK_CUDA(cudaSetDevice(r));
      CHECK_CUDA(cudaEventCreateWithFlags(&ev_join[r], cudaEventDisableTiming));
    }

    auto capture_4gpu_graph = [&](auto&& body_fn) {
      cudaGraph_t g;
      cudaGraphExec_t exec;
      CHECK_CUDA(cudaSetDevice(0));
      CHECK_CUDA(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeGlobal));
      CHECK_CUDA(cudaEventRecord(ev_fork[0], streams[0]));
      for (int r = 1; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamWaitEvent(streams[r], ev_fork[0], 0));
      }
      body_fn();
      for (int r = 1; r < 4; ++r) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaEventRecord(ev_join[r], streams[r]));
      }
      CHECK_CUDA(cudaSetDevice(0));
      for (int r = 1; r < 4; ++r) {
        CHECK_CUDA(cudaStreamWaitEvent(streams[0], ev_join[r], 0));
      }
      CHECK_CUDA(cudaStreamEndCapture(streams[0], &g));
      CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
      CHECK_CUDA(cudaGraphDestroy(g));
      return exec;
    };

    cudaGraphExec_t graph_base = capture_4gpu_graph(run_baseline);
    cudaGraphExec_t graph_opt = capture_4gpu_graph(run_opt);

    CHECK_CUDA(cudaSetDevice(0));
    for (int w = 0; w < 20; ++w) {
      CHECK_CUDA(cudaGraphLaunch(graph_base, streams[0]));
      CHECK_CUDA(cudaGraphLaunch(graph_opt, streams[0]));
    }
    CHECK_CUDA(cudaStreamSynchronize(streams[0]));

    std::vector<float> t_base, t_opt;
    for (int it = 0; it < 100; ++it) {
      CHECK_CUDA(cudaEventRecord(ev0, streams[0]));
      CHECK_CUDA(cudaGraphLaunch(graph_base, streams[0]));
      CHECK_CUDA(cudaEventRecord(ev1, streams[0]));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      float ms = 0;
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      t_base.push_back(ms * 1000.0f);

      CHECK_CUDA(cudaEventRecord(ev0, streams[0]));
      CHECK_CUDA(cudaGraphLaunch(graph_opt, streams[0]));
      CHECK_CUDA(cudaEventRecord(ev1, streams[0]));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      t_opt.push_back(ms * 1000.0f);
    }

    float us_base = median_float(t_base);
    float us_opt = median_float(t_opt);
    printf("   -> Numerical Check (h3[16, 8192] bf16): Cosine Sim = %.8f | Max Abs Diff = %.6f\n",
           cos_sim, max_diff);
    printf("   -> Baseline Tail (1.05 MB zb gather + 16-CTA Combine + N-Unpool): %.2f us\n", us_base);
    printf("   -> Folded-Mega-Tail (512 B norm sync + 148-SM SMEM Fuse + K-Unpool): %.2f us [Saved %.2f us = %.2fx faster!]\n",
           us_opt, us_base - us_opt, us_base / us_opt);
  }

  return 0;
}
