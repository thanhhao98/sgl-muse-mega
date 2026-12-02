#!/usr/bin/env python3
"""
Applies MSA-V2 ("New Megakernel") accuracy-gate & latency optimizations to minimax-msa:
  1. op_combine_allreduce.cuh: Full IEEE FP32 expert/shared/residual accumulation
     (eliminates 4 premature bf16 truncations per layer = 228 per step + ~40 cvt ops/thread).
  2. op_router_pack.cuh: Exact IEEE expf(-logit) router sigmoid (vs 2-ULP __expf)
     + removes premature 3-spin 64ns __nanosleep stall on L2 router records.
  3. moe_token_parallel.cu: Replaces heavyweight cudaLaunchCooperativeKernel (cooperative=1)
     with cudaLaunchKernelEx + ProgrammaticStreamSerialization (PDL) overlapping TMA map &
     SharedFc1 L2 weight prefetch under MegaAttention's tail (guarded by griddepcontrol.wait
     before any post_attention_norm read), plus L2_256B promotion on routed_fc2_full.
  4. draft_backbone.cu: Replaces cudaLaunchCooperativeKernel with standard cudaLaunchKernelEx.
"""

from __future__ import annotations
import pathlib
import sys

root = pathlib.Path(sys.argv[1])

# 1. Patch op_combine_allreduce.cuh
p_comb = root / "inference/high_tps/msa_v1/csrc/moe_token_parallel/include/sm100/collective/op_combine_allreduce.cuh"
txt = p_comb.read_text()

repls_comb = [
    (
        "weight[s] = bf16_round_rn(route_weight(s));",
        "weight[s] = route_weight(s);  // MSA-V2: preserve exact FP32 router weight",
    ),
    (
        "shared[k] = bf16_round_rn(c.shared_down[t * H + row0 + k * kConsumers]);",
        "shared[k] = c.shared_down[t * H + row0 + k * kConsumers];  // MSA-V2: preserve exact FP32 shared expert",
    ),
    (
        """        down[s][k0] = bf16_round_rn(__uint_as_float(uint32_t(lo[i])) * alpha[s]);
        down[s][k0 + 1] = bf16_round_rn(__uint_as_float(uint32_t(lo[i] >> 32)) * alpha[s]);
        down[s][k0 + 2] = bf16_round_rn(__uint_as_float(uint32_t(hi[i])) * alpha[s]);""",
        """        down[s][k0] = __uint_as_float(uint32_t(lo[i])) * alpha[s];
        down[s][k0 + 1] = __uint_as_float(uint32_t(lo[i] >> 32)) * alpha[s];
        down[s][k0 + 2] = __uint_as_float(uint32_t(hi[i])) * alpha[s];""",
    ),
    (
        "      down[0][k] = bf16_round_rn(own[(2 * k + odd) * 128 + lane] * alpha[0]);",
        "      down[0][k] = own[(2 * k + odd) * 128 + lane] * alpha[0];",
    ),
    (
        "    if (++spins > 64)\n      __nanosleep(32);",
        "    if (++spins > 256)\n      __nanosleep(16);",
    ),
    (
        "      if (pending && ++spins > 256)\n        __nanosleep(32);",
        "      if (pending && ++spins > 512)\n        __nanosleep(16);",
    ),
    (
        """    uint32_t const reduced =
        bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    uint64_t output = combine_expand_pair(reduced);
    uint64_t const residual = combine_pair(xf[k], xf[k + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));""",
        """    // MSA-V2: fuse TP4 sum + residual add directly in FP32x2 before single BF16 rounding!
    uint64_t const residual = combine_pair(xf[k], xf[k + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));""",
    ),
]
for old, new in repls_comb:
    assert old in txt, f"Missing in op_combine_allreduce.cuh:\n{old}"
    txt = txt.replace(old, new, 1)
p_comb.write_text(txt)

# 2. Patch op_router_pack.cuh
p_rout = root / "inference/high_tps/msa_v1/csrc/moe_token_parallel/include/sm100/collective/op_router_pack.cuh"
txt_r = p_rout.read_text()
repls_rout = [
    (
        "      if (pending && spins > 2)\n        __nanosleep(64);",
        "      if (pending && spins > 128)\n        __nanosleep(16);",
    ),
    (
        "    float p = 1.f / (1.f + __expf(-logit));",
        "    float p = 1.f / (1.f + expf(-logit));  // MSA-V2: exact IEEE expf router sigmoid",
    ),
]
for old, new in repls_rout:
    assert old in txt_r, f"Missing in op_router_pack.cuh:\n{old}"
    txt_r = txt_r.replace(old, new, 1)
p_rout.write_text(txt_r)

# 3. Patch moe_token_parallel.cu
p_moe = root / "inference/high_tps/msa_v1/csrc/moe_token_parallel/src/moe_token_parallel.cu"
txt_m = p_moe.read_text()
repls_moe = [
    (
        """  // Router pages depend on nothing: router jobs stage weights and BF16 token
  // vectors at entry, overlapping the startup join and TMEM allocation.
  if (role >= 8 && role < 8 + kRouterJobs && tid >= kConsumers)""",
        """  // MSA-V2 PDL synchronization: TMA descriptor prefetches & SharedFc1 L2 prefetches
  // above ran concurrently with MegaAttention's tail; wait for MegaAttention's global
  // post_attention_norm & attention_residual writes before reading token vectors!
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Router pages depend on nothing: router jobs stage weights and BF16 token
  // vectors at entry, overlapping the startup join and TMEM allocation.
  if (role >= 8 && role < 8 + kRouterJobs && tid >= kConsumers)""",
    ),
    (
        """    check(encode(&maps->routed_fc2_full, 3, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE));""",
        """    check(encode(&maps->routed_fc2_full, 3, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));""",
    ),
    (
        """cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  void *parameters[] = {const_cast<KernelArgs *>(&arguments)};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(moe_kernel), dim3(kGrid),
                                     dim3(kThreads), parameters, kSmemBytes, stream);
}""",
        """cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  // MSA-V2: Non-cooperative PDL launch removes 57 cooperative-barrier graph stalls per step
  // and overlaps prologue TMA/L2 weight prefetches under MegaAttention's epilogue!
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kGrid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, moe_kernel, arguments);
}""",
    ),
]
for old, new in repls_moe:
    assert old in txt_m, f"Missing in moe_token_parallel.cu:\n{old}"
    txt_m = txt_m.replace(old, new, 1)
p_moe.write_text(txt_m)

# 4. Patch draft_backbone.cu (remove heavyweight cooperative launch barrier on 5-layer draft megakernel)
p_draft = root / "inference/high_tps/msa_v1/csrc/draft_backbone/src/draft_backbone.cu"
txt_d = p_draft.read_text()
old_draft_launch = """cudaError_t launch(Args const &args, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  void *parameters[] = {const_cast<Args *>(&args), plan_maps(state)};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(draft_backbone_kernel),
                                     dim3(plan->grid), dim3(kThreads), parameters, kSmemBytes,
                                     stream);
}"""
new_draft_launch = """cudaError_t launch(Args const &args, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(plan->grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, draft_backbone_kernel, args, *plan_maps(state));
}"""
assert old_draft_launch in txt_d, "Missing launch in draft_backbone.cu"
txt_d = txt_d.replace(old_draft_launch, new_draft_launch, 1)
p_draft.write_text(txt_d)

print("Successfully patched all 4 MSA-V2 (New Megakernel) files in", root)
