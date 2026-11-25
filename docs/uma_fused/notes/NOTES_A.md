# NOTES_A — agent A: TF32 e2e speed-up around the fused edge blocks (uma-s-1p2, energy + forces)

Agent A, 2026-11-24 15:52- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/int-a` (copy of the int worktree), GPU 0,
no commits. `source wt_env.sh` first. TF32 compiled only (FP32 ignored). Agent B (int-b) does host overhead /
CUDA graphs / capacity shapes — not touched here.

## Commands
* e2e (TF32, compiled, fairchem baseline in the same process, forces/energy vs fairchem):
  `./run_a.sh <tag> [systems...]` -> `logs/a_<tag>_<system>.log` (default systems ch4_16k_splited ch4_2k_splited).
  Toggles (env, fused model only): `A_FFN=0` (no FFN gate patch), `A_EDE=0` (stock EDE), `A_NORM=0` (stock RMSNorm)
  — all default on; `A_RAD16=1` (experimental FP16 radial fc3) default off.
  Step 1 (glue) is always on in FusedEdgeBlockV3 (no toggle; to compare, use logs/a_base_ch4_16k_splited.log).
* EDE kernel test (fp64 reference = fairchem formula; repro; timing):
  `timeout 300 python benchmarks/uma_fused/test_ede_fused.py --capture $UMA_CAP2K` (and `$UMA_CAP16K`).
* Glue check (prepare_graph new == old bitwise, gather kernel timing):
  `CAP=$UMA_CAP16K timeout 300 python <scratch>/chk_glue.py` (scratch script, inlined in "Step 1" below).

## Files (all in `dynamis_model/src/dynamis_model/nnp/uma_fused/` unless noted)
* `glue_kernels.py` (new): `gather_cast_f16(src fp32 [E,C], idx [Ep]) -> fp16 [Ep,C]`, one Triton pass.
* `fused_block_v3.py` (changed): `FusedEdgeBlockV3.prepare_graph` override: radial via `gather_cast_f16`,
  packed wigner `d` / `dinv` cached across layers in `_GEO_CACHE` keyed on (wigner is-identity + `_version`,
  wigner_inv_env identity + version, topo identity); `GEO_STATS` hit/miss counters. Public interface unchanged.
* `fairchem_patches.py` (new): `patch_spectral_atomwise(m)` (FFN gate Linear on the 2-D view x[:,0,:]),
  `patch_edge_degree_embedding(m)` (EDE -> ede_fused, only UMASFastGPUBackend / lmax 2),
  `patch_rms_norm_sh(m)` (RMSNorm degree mean without GEMV), `patch_unified_radial_f16(m)` (experimental, off).
* `ede_fused.py` (new): Triton fused EDE scatter fwd + bwd, custom ops `dynamis::ede_scatter[_bwd]`.
* `benchmarks/uma_fused/e2e_forces.py` (changed): applies the fairchem patches to the fused model only
  (`A_FFN`, `A_EDE`, `A_NORM`, `A_RAD16`),
  prints geo-cache stats.
* `benchmarks/uma_fused/test_ede_fused.py` (new), `run_a.sh`, `run_a_seq.sh` (new runners).
* `run_e2e.sh`, `run_e2e2.sh`, `benchmarks/uma_fused/run_profile_components.sh`: `/Dynamis-wt/int/` -> `/int-a/`.

## Baseline (this node, 15:53 UTC, `logs/a_base_ch4_16k_splited.log`)
16k TF32 compiled: fairchem 121.70 ms, fused v3 **80.52 ms**, forces rel 1.03e-3 / max 5.13e-3 eV/A, E diff 1.25 eV
(7.6e-8 rel). 2k: NOTES_INT 21.05 ms (fairchem 22.11) — the 2k "base" log here already ran with steps 1+2
(code edited before that process started): 21.10 ms (fairchem 22.31), forces 8.16e-4 / 5.43e-3.

## Step 1 — per-layer glue
* wigner / dinv: packed once per predict, then cache hits for the other 3 layers. Verified in e2e:
  geo cache {'hit': 27, 'miss': 9} over 9 predicts (= 1 miss + 3 hits per predict; the compiled graph passes the
  very same tensor objects to all 4 custom-op calls).
* radial: `radial.half().index_select(0, pc)` (1.41 ms / layer at 16k) -> `gather_cast_f16` **0.80 ms / layer**
  (5.3 GB moved, ~6.7 TB/s, at copy roofline). Bitwise identical packed d / r / dinv (old vs new prepare_graph, 16k).
* NOT done (next session): the radial MLP's last Linear writing FP16 packed rows directly (removes the fp32 [E,1536]
  write + read entirely, ~0.8 ms/layer more + the fp32 bias epilogue). Needs the tile perm `pc` inside the compiled
  graph BEFORE the radial MLP (data-dependent Ep -> unbacked symint in the fake impl) and the custom op to accept a
  packed radial + return packed d radial; fairchem's `_unified_radial_mlp` (execution_backends.get_layer_radial_emb)
  would need patching to gather h [E,128] by pc before fc3 (fp16 GEMM, fp32 acc = TF32-equivalent precision).

## Step 2 — FFN gate GEMV
Cause: `SpectralAtomwise.forward` does `self.scalar_mlp(x.narrow(1, 0, 1))`: a Linear on a non-contiguous 3-D
[N,1,128] view (strides (1152,128,1)); inductor/aten turns it into a bmm with the weight expanded per atom
([N,1,128]x[N,128,256] gemvx, 2.17 ms @ 2 TF/s at 16k). Fix (per-instance monkeypatch, fused model only):
`self.scalar_mlp(x[:, 0, :]).unsqueeze(1)` — same math, one [N,128]x[128,256] GEMM.

## Step 3 — fused EDE (Triton, `ede_fused.py`)
* fwd: one program per target node, walks the node's edges through a cached stable argsort of scatter_target
  (the captured / e2e edge order is NOT sorted by target: `tgt sorted: False`), chunks of 16 edges,
  acc[16(l),128] += W^T[16, 64(e,k)] @ R[64, 128] (`tl.dot`, input_precision="ieee" = fp32 FMA), * 1/rescale.
  Reads the full L-ordered wigner_inv [E,9,9] at m0 columns k*(k+1) = 0, 2, 6 (no [E,9,3] gather in the graph,
  no indexing_backward). Output y [N,9,C]; wrapper returns x + y.
* bwd: same walk, dOut[n] rows loaded per l, explicit FMAs (dots in "ieee" mode were 3 ms; FMA version 0.93 ms at
  16k), dR [E,384] and dW [E,9,9] (zero-init, m0 columns written). BE_BWD=4, 4 warps (env EDE_BE_BWD / EDE_NW_BWD).
* Accuracy vs fp64 (fairchem formula), 16k: y 3.9e-8 (fairchem fp32 1.4e-7), dradial 4.5e-8 (4.5e-8),
  dwinv 7.9e-8 (9.8e-8); 2k identical levels. Bitwise reproducible.
* Standalone timing (eager, 16k): fused fwd 0.36 ms, fwd+bwd 1.33 ms vs fairchem eager fwd 7.9 / fwd+bwd 18.7 ms
  (kernels: fwd 0.33 ms, bwd 0.93 ms). 2k: 0.13 / 0.42 vs 1.18 / 2.70.

## e2e results (TF32 compiled, ms / predict)
| run | 16k fused | 16k fairchem | 2k fused | 2k fairchem | forces rel / max abs vs fairchem (16k) | log |
|---|---|---|---|---|---|---|
| base (v3, NOTES_INT) | 80.52 | 121.70 | 21.05 | 22.11 | 1.03e-3 / 5.13e-3 | a_base_* |
| steps 1+2+3 (s123) | **65.69** | 121.30 | 21.60 | 22.34 | 1.04e-3 / 5.38e-3 (2k 8.00e-4 / 5.33e-3) | a_s123_* |
| step 1 only (s1: A_FFN=0 A_EDE=0) | 76.78 | 122.42 | — | — | 1.04e-3 / 4.97e-3 | a_s1_* |
| steps 1+2 (s12: A_EDE=0) | 74.72 | 120.92 | — | — | 1.04e-3 / 5.02e-3 | a_s12_* |
| 1+2+3 + experimental A_RAD16=1 (s123r) | 64.78 | 122.19 | 21.68 | 22.55 | 1.09e-3 / 5.90e-3 (2k 8.84e-4 / 5.78e-3) | a_s123r_* |

| 1+2+3 + RMSNorm patch (s123n: A_NORM=1, now default) | **65.09** | 122.33 | **20.63** | 22.42 | 1.04e-3 / 5.00e-3 (2k 8.50e-4 / 4.90e-3) | a_s123n_* |
| final defaults re-run (a_final, 16:28) | **64.58** | 121.12 | — | — | 1.03e-3 / 4.73e-3, E diff 1.23 eV | a_final_* |

=> 16k TF32: step 1 -3.7 ms, step 2 -2.1 ms, step 3 -9.0 ms; total **80.52 -> 65.69 ms (-14.8 ms, 1.85x vs fairchem)**.
Energy diff vs fairchem TF32 1.23 eV (7.4e-8 rel) = unchanged vs base (fairchem TF32 itself is ~4.7 eV off FP32,
NOTES_INT). Forces vs fairchem TF32 1.04e-3 rel = base (fairchem TF32 run-to-run is 8.3e-4).
Edge block itself unchanged: `test_autograd_v3.py --capture $UMA_CAP2K --layer 1 --op` after all changes: out 4.39e-4,
dx 6.61e-4, dwigner 5.90e-4, dwigner_inv 1.03e-3, dradial 8.12e-4 (= NOTES_INT exactly), bitwise reproducible, op == apply.

### Step 4 (extra): RMSNorm degree-balanced mean — default ON (`A_NORM`, `fairchem_patches.patch_rms_norm_sh`)
`EquivariantRMSNormArraySphericalHarmonicsV2` computes the degree-balanced mean with einsum("nic, ia -> nac") against
a [9,1] buffer -> `gemvx [N*128,9]x[9,1]`, 0.54 ms per predict at 16k (9 norms). Patched to
`(feature.pow(2) * w.view(1,-1,1)).sum(1, keepdim=True)` (inductor fuses it into the reduction), applied to the 9 norm
modules (backbone.norm + norm_1/norm_2 of 4 blocks). 16k 65.69/65.42 -> 65.09 ms (~-0.4, near noise); 2k 20.63 ms.
Forces unchanged (1.04e-3 / 5.0e-3).

### Step 1b (experimental, default OFF): A_RAD16=1
`fairchem_patches.patch_unified_radial_f16`: radial fc3 as FP16 x FP16 Linear (fp32 acc in the GEMM) returning FP16
[E,1536]; `FusedEdgeBlockV3.bwd_impl` then returns d radial in FP16 (`state["rdtype"]`). Gain only -0.9 ms at 16k
(64.78 vs 65.69, near noise), forces slightly worse (1.09e-3 / max 5.9e-3 vs 1.04e-3 / 5.4e-3) because d radial is
rounded to FP16 before fc3's backward. Not worth it as is; the real win needs fc3 to write PACKED rows (see Step 1 "NOT
done") so the gather pass disappears too, and d radial should stay fp32 (custom autograd around fc3).

2k note: no wall-clock gain at 2k (21.1-21.6 ms, noise-level): the 2k predict is host-launch bound (NOTES_PROFILE:
GPU idle ~40 %), so GPU savings do not show until agent B's CUDA graphs / host work land. The fused EDE adds a few small
launches (stable sort + searchsorted + zeros) per predict; under a CUDA graph they cost ~10-20 us GPU.

## State at end of session 1 (16:4x UTC) / how to resume
* Everything above is live in the worktree; defaults = steps 1+2+3 + RMSNorm patch on, A_RAD16 off. Re-measure with `./run_a.sh <tag>`.
* Interfaces: `FusedEdgeBlockV3` public API unchanged (prepare_graph override + bwd_impl casting d radial to the radial's
  dtype, a no-op for fp32 radial). The fairchem patches live in `fairchem_patches.py` and are applied by
  `e2e_forces.patch()` (so `profile_e2e_components.py` picks them up too); Dynamis' own UMA wrapper does NOT apply them
  yet — wire `patch_spectral_atomwise` / `patch_edge_degree_embedding` wherever FusedEdgeBlockV3 gets wired in.
* EDE caveats: Triton kernels compile per C (constexpr) only, sizes are runtime args (no recompiles in MD). One program
  per node walks edges serially in chunks of 16 (fwd) / 4 (bwd): a node with a huge degree would serialise, fine for MD
  graphs (~36-40 edges/atom). Edges with scatter_target outside [0, N) would leave d radial uninitialised (never the case
  single-GPU; check before using with halo-local targets).

## Next steps (suggested, in order of expected 16k TF32 gain)
1. Radial MLP -> packed FP16 directly (~-3 ms: the remaining 4 x 0.8 ms gather pass + half of fc3's fp32 write): compute
   pc (tile perm) before the radial MLP via a tiny custom op returning the cached topology perm (fake impl needs an
   unbacked SymInt for Ep, or pad Ep to a capacity known up front — coordinate with agent B's capacity-shape work),
   gather h [E,128] (cheap) and run fc3 into FP16 packed rows; custom autograd so d radial stays fp32 into fc3's backward.
2. RMSNorm (~3 ms fwd+bwd after the GEMV patch): one fused Triton/inductor-friendly norm (the fwd still does an
   index_select of the affine weight and a cat for centering) — small.
3. EDE radial MLP (its own rad_func, [E,..]->[E,384]) could be fused into the EDE kernel's load (K=128 GEMM per chunk).

## Profile after steps 1+2+3 (16k TF32, `logs/a_prof_s123_16k.log/.json`, `profile_e2e_components.py --path v3`)
ms/predict 65.42 (unprofiled); GPU busy 61.08, idle 4.35. Components (ms/predict, fwd+bwd): edge blocks 40.48
(s1k 8.19, K2 CuTe 6.51, K1 `_seg_kernel` 4.92, K0 4.49, ngk 4.37+3.75, S2 nvjet 3.63, `_gather_cast_kernel` 3.17 =
0.79/layer, rest fills/casts) | radial GEMMs (GEMM_E: fc3 fwd 2.35 + bwd 2.21, 128x128 layers 0.87, ...) 7.19 + RAD
elementwise 3.48 | RMSNorm 2.97 (+ the degree-mean GEMV `gemvx [N*128,9]x[9,1]` 0.54 under GEMM_N) | FFN 0.97 (was 3.8)
| EDE 0.31 + `_ede_bwd_kernel` 0.93 (under OTHER) (was 9.3) | wigner 0.98 | balance 0.48.
=> next big items: the edge kernels themselves (other agents), radial (gather pass 3.2 + fc3 fp32 4.6), RMSNorm 3.5.

## Merge fix (int2, 2026-11-24 ~17:00 UTC): A's geometry cache in B's cap mode + one radial gather kernel
Problem: in the merged `fused_block_v3.py` the `cuda_graph="cap"` path re-gathered wigner / dinv into per-block
buffers in every layer (`geo cache {'hit': 0, 'miss': 0}`; 16k 68.55 ms, 2k 16.82 ms).
* `_cap_geo(cs, wigner, wigner_inv_env)` (new): packed `d` / masked `dinv` at capacity live in the per-device cap
  state `_CAP[dev]["geo"]`, shared by all blocks -> fixed addresses for every block's captured graphs (gs["d"] /
  gs["dinv"] are these buffers). Packed by the first block of a predict (index_select x2 + masked_fill of padding
  rows, moved out of the graph body: `_fwd_graph_body(..., mask_dinv=False)` in cap mode), the other 3 layers hit.
  Key = (topology update counter `cs["upd"]` (bumped by every `GPUTopology.update`, i.e. new edge_index without
  epoch, or epoch change), wigner._version, wigner_inv_env._version) + identity of the two tensors via weakrefs
  (a freed tensor whose address is recycled cannot alias; no strong refs kept). Capacity re-allocation -> new cs ->
  new buffers (blocks' gs is keyed on cs["gen"]). Inside an outer CUDA-graph capture: always re-pack, cache cleared.
  Backward reads the same buffers: valid because a predict's backward runs before the next predict's forward (same
  rule as B's graph-pool outputs). Static-graph mode (`cuda_graph=True`) unchanged (still per-block gathers).
* Radial: B's `_gather_half` kept (moved to `glue_kernels.py`; A's `_gather_cast_kernel` removed,
  `gather_cast_f16` is now an allocating wrapper used by the eager path). Cap 16k (712832 x 1536 rows): B with device
  counts 0.774 ms, B all rows 0.820, A 0.850; 2k 0.112 / 0.118 / 0.122 ms; identical bits.
* Verification (`<scratch>/chk_cap_geo.py`, 2k, 4 blocks with layers 0-3 weights, cap + epoch, fwd L0..3 then bwd
  L3..0 per step; steps: base, new wigner tensors, in-place wigner edit (version bump), topology change (3 % edges
  dropped + epoch bump), base again): out / dx / dD / dDinv / dradial of every layer and step **bitwise identical**
  to the pre-fix cap path; base == base-again bitwise; geo {'hit': 15, 'miss': 5}. Eager path
  `test_autograd_v3.py --capture $UMA_CAP2K --layer 1 --op`: errors = NOTES_INT exactly (out 4.39e-4, dx 6.61e-4,
  dwigner 5.90e-4, dwigner_inv 1.03e-3, dradial 8.12e-4), repro, op == apply.
* e2e `e2e_forces.py --compile --path v3 --graph cap --epoch --perturb 0.05` (logs/mf_e2e_{16k,2k}.log):

| system | fairchem | fused before fix | fused after fix | geo cache | forces vs fairchem rel / max abs | after nbr-list change (fused) 1st/2nd/3rd, steady | perturbed forces |
|---|---|---|---|---|---|---|---|
| 16k | 121.44 | 68.55 | **66.60** | 57 hit / 19 miss | 1.04e-3 / 5.36e-3, E diff 1.25 eV | 70.1 / 66.7 / 66.3, 66.54 | 3.41e-4 |
| 2k | 22.52 | 16.82 | **16.38** | 57 / 19 | 8.05e-4 / 4.55e-3, E diff 0.11 eV | 18.7 / 16.5 / 16.2, 15.71 | 3.55e-4 |
("forces bitwise reproducible: False" in e2e is fairchem's own TF32 non-determinism, as in every earlier log.)

### Component profile after the merge fix (TF32 compiled, v3 `--graph cap --epoch`, all A patches on; 17:00-17:05 UTC, under the gpu0 flock)
`profile_e2e_components.py` got `--graph none|static|cap` and `--epoch` (as e2e_forces.py) and attributes kernels under
`dynamis::ede_scatter[_bwd]` to EDE (were OTHER). Kernels replayed from the fused op's CUDA graphs show up in the torch
profiler correlated to the `cudaGraphLaunch` issued inside `dynamis::uma_edge_block[_bwd]`, so the existing CPU-ancestor
rule attributes them to EDGE (checked: k0 / `_seg_kernel` / K2t / s1k / ngk / nvjet appear with the expected per-layer
counts and times). `summarize_profile_components.py` prints a single-path table for json files not named
`prof_<path>_<sys>.json`; edge "glue" = aten / memcpy / memset / `_gather_half` / gpu_pack kernels inside the op, the
rest of the op = "kernels" (K0, K1, K2t, S0-S3 incl. cuBLAS). RAD includes the radial GEMMs; the 5 [E,128]x[128,128]
layers are split 4:1 RAD:EDE as before (EDE includes its own radial MLP).
Logs: `logs/mf_capprofile_{16k,2k}.{log,json}`, tables `logs/mf_capprofile_summary.md`. ms / predict (fwd+bwd):

| component | 16k | 2k |
|---|---|---|
| edge-block kernels (K0, K1, K2t, S0-S3) | 37.29 | 6.66 |
| edge-op glue (radial `_gather_half` 3.09 / 0.45, geo pack x1, copies, fills) | 4.38 | 0.70 |
| radial MLP (4 layers, incl. GEMMs) | 9.17 | 1.44 |
| EDE (fused Triton + its radial MLP) | 3.25 | 0.56 |
| RMSNorm | 3.22 | 0.56 |
| FFN | 1.30 | 0.29 |
| balance_channels | 0.48 | 0.08 |
| Wigner 1.40/0.25 + embeddings/edge prep 0.94/0.18 + head 0.09/0.04 + memcpy 0.16/0.14 + outside-graph aten 0.55/0.32 + other 0.18/0.06 | 3.32 | 0.99 |
| **GPU busy (union)** | **62.40** | **11.26** |
| host gaps (wall - busy) | 4.20 | 4.49 |
| **wall (unprofiled)** | **66.60** | **15.75** |
=> 16k: edge op 41.7 (67 %), radial 9.2, everything else 11.6, gaps 4.2. 2k: edge 7.4, rest 3.9, host gaps 4.5 (28 % of wall).
Biggest single items left: s1k 8.4, K2t 6.5, K1 5.0, K0 4.6, ngk 8.1, S2 nvjet 4.2 (at Ep_cap rows), `_gather_half` 3.1,
radial fc3 fwd 2.36 + bwd 2.21 (16k).
