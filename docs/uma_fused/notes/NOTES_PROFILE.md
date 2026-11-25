# NOTES_PROFILE — where does a full uma-s-1p2 energy+forces predict spend its time (v3 fused edge blocks)

Profiling agent, 2026-11-24 15:04-16:30 UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/int`, GPU 0 (GB200), no
code changes to the library; measurement only. CH4 16k (N = 16002, E = 580148) and 2k (N = 1998, E = 79740),
`torch.compile` on (fairchem `compile=True`, dynamic shapes), fairchem stock = `umas_fast_gpu` + merged MoLE,
v3 = `FusedEdgeBlockV3` through the `dynamis::uma_edge_block[_bwd]` custom ops (same as `e2e_forces.py --compile --path v3`).

## Method
* Script: `benchmarks/uma_fused/profile_e2e_components.py --system <sys> --path fairchem|v3 [--no-tf32] --json logs/prof_*.json`
  (runner `benchmarks/uma_fused/run_profile_components.sh`, tables by `summarize_profile_components.py logs/prof_*.json`
  -> `logs/prof_tables.md`; raw logs `logs/prof_{fairchem,v3}_{2k,16k}[_fp32].log/.json`).
* ms/predict: best of 3 x 10 predicts after warm-up, no profiler (`data.clone()` + `predict`, as `e2e_forces.py`).
* torch.profiler (CPU+CUDA, record_shapes) over 3 predicts, numbers divided by 3.
* **Component mapping of inductor kernels**: `torch._inductor.codegen.triton.get_fused_kernel_name` is monkeypatched so
  every generated Triton kernel gets `c<TAG>` in its name, TAG = majority vote over the FX `stack_trace` of the nodes it
  fuses (rules: `self.edge_wise(` / `norm_1|norm_2|self.norm(` / `self.atom_wise(` / `balance_channels` /
  `edge_degree_embedding(` / `get_layer_radial_emb` / `_get_rotmat_and_wigner|prepare_wigner` / embeddings / head).
  Backward-graph nodes carry the forward stack trace, so backward kernels are tagged too (only ~6 of 250 kernels untagged,
  < 0.1 ms). Caches disabled (`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`) so all kernels are regenerated.
* Extern GEMMs (inductor -> `aten::mm/addmm/bmm`, cuBLAS/CUTLASS) are mapped by their recorded shapes (E / N
  normalised; table `SHAPE_RULES` in the summarizer; the 5 `[E,128]x[128,128]` layers are split 4:1 radial:EDE).
  FLOPs from shapes -> TFLOP/s.
* Kernels launched under `dynamis::uma_edge_block*` (CPU ancestor) = edge block; split into "kernels" (K0, K1 `_seg_kernel`,
  K2t CuTe, S1 `s1k`, S3 `ngk`, cuBLAS `nvjet` S0/S2) and "aten glue" (FP16 casts, index_select/gather, pack scatters, fills).
  fairchem stock: `wigner_*` Triton kernels + inductor `cEDGE` kernels + SO2 GEMMs (shape rule) = edge block.
* fwd / bwd: CPU ancestor `CompiledFunctionBackward` / `autograd::engine*` = backward.
* GPU busy = union of all device intervals (kernels + memcpy + memset); host gaps = unprofiled wall - busy (the profiler
  itself doubles the host time at 2k, so profiled wall is not used).

## Results: ms/predict (re-measured, same process type for both paths)
| system / mode | fairchem | v3 | speedup | v3 GPU busy | v3 host gaps |
|---|---|---|---|---|---|
| 16k FP32 (Dynamis default) | 402.2 | **141.3** | 2.85x | 137.6 | 3.7 |
| 16k TF32 | 119.9 | **79.2** | 1.51x | 76.0 | 3.2 |
| 2k FP32 | 63.9 | **26.9** | 2.38x | 21.9 | 5.0 |
| 2k TF32 | 22.1 | **21.5** | 1.03x | 13.0 | **8.5** (host bound) |
(NOTES_INT had 144.0 / 80.3 / 26.1 / 21.1: same within run-to-run noise; 2k TF32 v3 reps 21.5-23.0, host-bound jitter.)

## Breakdown by component (GPU ms per predict; v3 vs fairchem)
Summary for v3 (sum fwd+bwd):

| v3 component | 16k FP32 | 16k TF32 | 2k FP32 | 2k TF32 |
|---|---|---|---|---|
| edge blocks: fused kernels | 36.7 | 36.7 | 6.5 | 6.5 |
| edge blocks: aten glue inside the op (radial .half()+gather, wigner/dinv pack, fills) | 7.9 | 7.9 | 1.2 | 1.2 |
| **radial MLPs (4 layers, unified)** | **63.3** | 9.4 | **9.3** | 1.4 |
| edge_degree_embedding | 14.9 | 9.3 | 2.1 | 1.3 |
| node RMSNorm (9 calls) | 4.7 | 4.5 | 0.75 | 0.73 |
| node FFN (scalar gate MLP + 2 SO3 linears) | 5.6 | 3.8 | 0.84 | 0.64 |
| balance_channels | 0.5 | 0.5 | 0.08 | 0.08 |
| Wigner / rotation | 1.6 | 1.5 | 0.29 | 0.27 |
| embeddings + edge-feature prep + edge vectors + head | 1.75 | 1.6 | 0.4 | 0.4 |
| memcpy/memset + aten outside compiled graph (predict wrapper) | 0.8 | 0.8 | 0.46 | 0.46 |
| GPU busy | 137.6 | 76.0 | 21.9 | 13.0 |
| host gaps (GPU idle) | 3.7 | 3.2 | 5.0 | 8.5 |
| **wall** | **141.3** | **79.2** | **26.9** | **21.5** |

Full fwd/bwd tables, fairchem vs v3 (generated, `logs/prof_tables.md`) are at the end of this file.
Fairchem stock edge blocks for comparison: 306.3 (16k FP32), 85.6 (16k TF32), 44.7 (2k FP32), 12.4 (2k TF32) ms;
every non-edge component is identical between the two paths (same compiled graph), as expected.

## Top non-edge items (v3) — kernels, shapes, throughput, SIMT vs tensor core
1. **Radial MLP** (`_unified_radial_mlp`: [E,288]->[E,512] (4 layers batched) -> LN/SiLU -> 4x [E,128]x[128,128] -> 4x [E,128]x[128,1536]).
   * FP32 16k = 63.3 ms (fwd 43.4, bwd 19.9): last layer `cutlass3x_sm100_simt_sgemm ... bias_f32_relu` [E,128]x[128,1536]
     4x = 18.3 ms @ 50 TFLOP/s (**SIMT sgemm**), followed by a **separate `cublasLt::epilogue::impl::globalKernel`
     bias pass over the [E,1536] fp32 output: 16.5 ms** (7.1 GB r+w per layer @ 1.73 TB/s — pure overhead of the FP32 SIMT
     addmm path; does not exist in TF32); bwd dX [E,1536]x[1536,128] SIMT 13.2 ms @ 69 TF/s; first layer
     [E,288]x[288,512] 3.1 + 3.1 ms @ 56; hidden 1.6 + 1.6 ms @ 47-49; LayerNorm/SiLU Triton ~2.4 ms; other epilogues ~2.6 ms.
     2k FP32: 9.3 ms (sgemm 2.6 + epilogue 2.25 + bwd 2.25 + ...). FLOPs: 0.91 TFLOP fwd + 0.91 bwd for the last layer at 16k.
   * TF32 16k = 9.4 ms: `cutlass3x_sm100_tensorop_s256x256x8tf32gemm` 2.35 ms @ 388 TF/s, bwd 2.22 ms @ 412 TF/s
     (**tensor core**), LN-backward Triton 1.9 ms, rest small.
   * v3 then re-reads this [E,1536] fp32 output to cast it to FP16 and gather it into packed order (glue below).
2. **edge_degree_embedding** (16k: 14.9 ms FP32 / 9.3 ms TF32; 2k 2.1 / 1.3):
   per-edge bmm [E,9,3]x[E,3,128] -> [E,9,128] fp32 (2.67 GB at 16k) `cutlass_80_simt_sgemm_128x32` batched: 3.0 ms
   (12 TF/s, ~0.9 TB/s write, SIMT in both modes); bwd [E,3,9]x[E,9,128] SIMT 3.5 ms (FP32) / inductor-padded
   [E,4,12]x[E,12,128] `tensorop tf32` 3.36 ms (TF32, 19 TF/s); bwd gemv [E,9,128]x[E,128,3] `gemmSN_TN` 1.5 ms (24 TF/s,
   ~1.8 TB/s); its rad_func GEMMs ([E,288]->128->128->384) ~6 ms in FP32 (incl. 1.1 ms epilogue pass) / ~1 ms TF32.
   Materialising [E,9,128] and scattering it is the cost; a gather/scatter-fused kernel would be ~1 ms.
3. **v3 edge-op aten glue** (7.9 ms at 16k = 18 % of the edge-block total, 1.2 ms at 2k), forward only, per layer:
   `radial.half()` 0.75 + `index_select(pc)` 0.69 ms ([E,1536]: 3.6 GB fp32 read + 1.8 GB fp16 write+read+write),
   wigner `.float().index_select` + dinv pack scatter 0.42 ms, fills/casts 0.2 ms. Wigner / dinv are identical for all
   4 layers but are re-packed 4x per predict.
4. **node FFN** (16k 5.6 FP32 / 3.8 TF32): the gate `scalar_mlp` on `x.narrow(1,0,1)` ([N,1,128]) is lowered by inductor
   to a **batched GEMV with the weight expanded per atom**: [N,1,128]x[N,128,256] `internal::gemvx` 2.17 ms @ 2 TF/s
   (FP32) / `tensorop tf32` batched 1.81 ms @ 2 TF/s (TF32); bwd [N,1,256]x[N,256,128] 0.66-0.69 ms @ 6 TF/s.
   A 2-D [N,128]x[128,256] GEMM is ~1 GFLOP = ~0.03 ms. SO3 linears [9,N,128]x[9,128,128] bmm: 1.8 ms FP32 SIMT @ 42 TF/s,
   0.32 ms TF32 @ 230 TF/s.
5. **node RMSNorm** (9 calls; 16k 4.7 / 4.5 ms): per predict (9 calls) the main Triton pointwise/reduction kernels take ~1.0 ms fwd and 0.9 + 0.8 ms bwd
   (each touches a few [N,9,128] fp32 = 74 MB tensors -> roughly 1.5-2 TB/s), plus a gemv [N*128,9]x[9,1]
   (`internal::gemvx`, 0.5-0.9 ms, ~0.1-0.15 TB/s — degree-weighted mean lowered to a GEMV).
6. Host gaps: 3.2-3.7 ms at 16k (2.5 %), but **5.0 ms (FP32) / 8.5 ms (TF32) at 2k — at 2k TF32 the GPU is idle 40 % of
   the predict**: ~615-650 device launches per predict, 20 DtoH syncs in the predict wrapper / graph setup, and the
   fused op's host work (see host timing below).

## Headroom estimates (wall minus the component's GPU time, host gaps assumed unchanged)
| v3, ms/predict | 16k FP32 | 16k TF32 | 2k FP32 | 2k TF32 |
|---|---|---|---|---|
| today | 141.3 | 79.2 | 26.9 | 21.5 |
| edge blocks (kernels + glue) -> 0 | 96.7 | 31.2 | 19.2 | 13.4 (host-bound: GPU 5.3 vs gaps 8.5) |
| only edge glue -> 0 | 133.4 | 71.3 | 25.7 | ~21.5 (host bound) |
| radial MLP -> 0 | 78.0 | 69.7 | 17.6 | 20.1 |
| radial MLP at TF32 cost (bias epilogue gone + tensor cores) | 87.4 | — | 19.0 | — |
| radial epilogue pass alone removed | 124.8 | — | 24.7 | — |
| edge_degree_embedding -> 0 | 126.4 | 69.9 | 24.8 | 20.2 |
| node FFN + RMSNorm + balance -> 0 | 130.6 | 70.4 | 25.2 | 20.1 |
| FFN gate GEMV fixed (~-2.8 ms) | 138.5 | 76.7 | 26.5 | ~21.5 |
| host gaps -> 0 (CUDA graph / fewer syncs) | 137.6 | 76.0 | 21.9 | 13.0 |
Everything except edge + radial + EDE: 16k FP32 ~14.8 ms, 16k TF32 ~12.7 ms, 2k ~2.6-2.8 ms GPU.

## Ranked: what dominates now (v3)
* **16k FP32 (Dynamis default)**: radial MLP 63.3 (45 %, of which 16.5 ms is a pure bias-epilogue pass and the rest SIMT
  sgemm at 50-70 TF/s) > fused edge blocks 36.7 + glue 7.9 (32 %) > edge_degree_embedding 14.9 (11 %) > FFN 5.6 >
  RMSNorm 4.7 > host gaps 3.7 > rest ~4.
* **16k TF32**: edge blocks 44.6 (56 %; 36.7 kernels + 7.9 glue) >> radial 9.4 ≈ EDE 9.3 > RMSNorm 4.5 > FFN 3.8 > gaps 3.2.
* **2k FP32**: radial 9.3 > edge 7.7 (6.5 + 1.2) > host gaps 5.0 > EDE 2.1 > FFN+norm 1.7.
* **2k TF32**: host gaps 8.5 (GPU idle 40 %) > edge 7.7 > radial 1.4 ≈ EDE 1.3 > node 1.5.
* Cheapest wins outside the edge kernels: (a) FP32 radial: drop the separate bias epilogue / run the radial's last layer in
  FP16/BF16 tensor cores writing FP16 packed rows directly (the fused blocks consume FP16 radial anyway) — up to ~-50 ms
  at 16k FP32 and removes most of the 7.9 ms glue; (b) pack wigner / dinv once per predict, not per layer (~-1.2 ms 16k);
  (c) fused EDE (gather-bmm-scatter, no [E,9,128] round trip): ~-10 ms FP32 / ~-6 ms TF32 at 16k;
  (d) 2-D Linear for the FFN gate (~-2.8 ms 16k); (e) CUDA graphs / fewer host syncs for small systems (2k: up to -5..-8.5 ms).

## Host timing (2k, v3, no profiler)
`profile_e2e_components.py --system ch4_2k_splited --path v3 [--no-tf32] --host-timing` wraps
`FusedEdgeBlockV3.fwd_impl / bwd_impl` with perf_counter (logs `logs/prof_host_v3_2k*.log`):

| 2k v3 | wall | host inside edge fwd_impl (4 calls) | host inside bwd_impl (4 calls) | GPU time of the edge ops |
|---|---|---|---|---|
| TF32 | 21.1 ms | 4.33 ms | 2.48 ms | 7.7 ms |
| FP32 | 26.3 ms | 6.53 ms | 2.42 ms | 7.7 ms |

These host times include any wait inside the op: there is one DtoH copy (sync) per predict inside the edge op (profile:
`Memcpy DtoH` under `dynamis::uma_edge_block`), which is why FP32 (GPU further behind, slow SIMT radial before it) shows
more "host" time. Pure launch cost is therefore <= ~1.1 ms per forward call and ~0.6 ms per backward call (TF32 numbers):
~6.8 ms of host work per predict for 4 blocks vs 7.7 ms of GPU work — at 2k the fused op is roughly host/GPU balanced, and
the rest of the predict (inductor graph + predict wrapper, ~615 launches, 20 DtoH syncs) supplies the remaining gaps.
CUDA-graphing the op internals (or caching from_dlpack / TMA descriptors, NOTES_INT open issue 3) and removing the
per-predict sync are the 2k levers.

## Caveats
* Inductor dedupes identical kernel sources inside one graph; a shared kernel keeps the first tag (negligible here).
  One EDE scatter kernel (`cEMB_fused_add_addmm_copy_div_embedding_index_index_add`, 0.6 ms at 16k, 0.15 ms at 2k) is
  tagged EMB by majority vote — it is the x_message init + EDE index_add; EDE is underestimated by that much.
* Shape rules are specific to uma-s-1p2 widths (288 / 512 / 1536 / 384); re-check `SHAPE_RULES` for other models.
* No ncu on this node: GB/s figures are bytes-moved estimates from tensor sizes / measured kernel time.
* 2k TF32 wall is host-bound and jittery (21.5-23.0 ms between repetitions).

## Generated tables (fwd / bwd per component, ms per predict; plus top non-edge kernels)


### 16k FP32 (N=16002, E=580148), ms/predict

| component | fairchem fwd | bwd | sum | v3 fwd | bwd | sum |
|---|---|---|---|---|---|---|
| edge blocks: kernels | 150.21 | 156.09 | 306.30 | 16.14 | 20.57 | 36.71 |
| edge blocks: aten glue in op (casts/gathers/fills) | 0.00 | 0.00 | 0.00 | 7.46 | 0.41 | 7.87 |
| radial MLPs (4 layers) | 43.33 | 19.87 | 63.20 | 43.35 | 19.94 | 63.29 |
| Wigner / rotation | 0.70 | 0.84 | 1.54 | 0.71 | 0.85 | 1.56 |
| edge_degree_embedding | 7.27 | 7.40 | 14.68 | 7.49 | 7.41 | 14.90 |
| node: RMSNorm | 2.49 | 2.20 | 4.69 | 2.42 | 2.23 | 4.65 |
| node: FFN (scalar MLP gate + SO3 linears) | 3.46 | 2.09 | 5.56 | 3.48 | 2.11 | 5.59 |
| node: balance_channels | 0.29 | 0.19 | 0.48 | 0.28 | 0.19 | 0.48 |
| embeddings + edge-feature prep + edge vectors | 1.15 | 0.30 | 1.45 | 1.00 | 0.62 | 1.61 |
| energy head | 0.11 | 0.03 | 0.14 | 0.11 | 0.03 | 0.14 |
| memcpy / memset | 0.13 | 0.00 | 0.13 | 0.13 | 0.00 | 0.13 |
| aten outside compiled graph (predict wrapper, glue) | 0.52 | 0.03 | 0.55 | 0.52 | 0.03 | 0.56 |
| other | 0.12 | 0.00 | 0.12 | 0.12 | 0.00 | 0.12 |
| **GPU kernel sum** | **209.78** | **189.06** | **398.84** | **83.21** | **54.40** | **137.61** |
| GPU busy (union) | | | 398.84 | | | 137.57 |
| host gaps (wall - busy) | | | 3.35 | | | 3.74 |
| **wall ms/predict (unprofiled, best of 3x10)** | | | **402.19** | | | **141.31** |

Top non-edge kernels, v3 16k FP32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 18.290 | RAD | 18.290 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 50  |
| 16.528 | RAD | 16.528 | 0.000 | `void cublasLt::epilogue::impl::globalKernel<8, 32, float, fl` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] |  |
| 13.200 | RAD | 0.000 | 13.200 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[E, 1536], [1536, 128], [E, 128]] | bwd 69  |
| 3.487 | EDE | 0.000 | 3.487 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_al` | [[E, 3, 9], [E, 9, 128], [E, 3, 128]] | bwd 10  |
| 3.076 | RAD | 3.076 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[512], [E, 288], [288, 512], [], [], [E, 512]] | fwd 56  |
| 3.067 | RAD | 0.000 | 3.067 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x128x16_1x1` | [[E, 512], [512, 288], [E, 288]] | bwd 56  |
| 3.029 | EDE | 3.029 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 12  |
| 2.173 | FFN | 2.173 | 0.000 | `std::enable_if<true, void>::type internal::gemvx::kernel<int` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 1.632 | RAD | 1.632 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[128], [E, 128], [128, 128], [], [], [E, 128]] | fwd 47  |
| 1.564 | RAD | 0.000 | 1.564 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[E, 128], [128, 128], [E, 128]] | bwd 49  |
| 1.509 | EDE | 0.000 | 1.509 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 24  |
| 1.473 | RAD | 0.000 | 1.473 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |

Top non-edge kernels, fairchem 16k FP32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 18.403 | RAD | 18.403 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 50  |
| 16.531 | RAD | 16.531 | 0.000 | `void cublasLt::epilogue::impl::globalKernel<8, 32, float, fl` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] |  |
| 13.118 | RAD | 0.000 | 13.118 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[E, 1536], [1536, 128], [E, 128]] | bwd 70  |
| 3.487 | EDE | 0.000 | 3.487 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_al` | [[E, 3, 9], [E, 9, 128], [E, 3, 128]] | bwd 10  |
| 3.069 | RAD | 0.000 | 3.069 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x128x16_1x1` | [[E, 512], [512, 288], [E, 288]] | bwd 56  |
| 3.048 | RAD | 3.048 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[512], [E, 288], [288, 512], [], [], [E, 512]] | fwd 56  |
| 2.933 | EDE | 2.933 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 12  |
| 2.169 | FFN | 2.169 | 0.000 | `std::enable_if<true, void>::type internal::gemvx::kernel<int` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 1.615 | RAD | 1.615 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[128], [E, 128], [128, 128], [], [], [E, 128]] | fwd 47  |
| 1.561 | RAD | 0.000 | 1.561 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[E, 128], [128, 128], [E, 128]] | bwd 49  |
| 1.505 | EDE | 0.000 | 1.505 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 24  |
| 1.474 | RAD | 0.000 | 1.474 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |

### 16k TF32 (N=16002, E=580148), ms/predict

| component | fairchem fwd | bwd | sum | v3 fwd | bwd | sum |
|---|---|---|---|---|---|---|
| edge blocks: kernels | 34.64 | 50.98 | 85.62 | 16.27 | 20.46 | 36.73 |
| edge blocks: aten glue in op (casts/gathers/fills) | 0.00 | 0.00 | 0.00 | 7.48 | 0.41 | 7.89 |
| radial MLPs (4 layers) | 4.10 | 5.04 | 9.14 | 4.42 | 5.02 | 9.44 |
| Wigner / rotation | 0.72 | 0.77 | 1.49 | 0.68 | 0.77 | 1.46 |
| edge_degree_embedding | 3.65 | 5.56 | 9.21 | 3.75 | 5.55 | 9.30 |
| node: RMSNorm | 2.12 | 2.35 | 4.47 | 2.08 | 2.37 | 4.45 |
| node: FFN (scalar MLP gate + SO3 linears) | 2.49 | 1.42 | 3.92 | 2.39 | 1.42 | 3.82 |
| node: balance_channels | 0.29 | 0.19 | 0.49 | 0.29 | 0.19 | 0.48 |
| embeddings + edge-feature prep + edge vectors | 1.16 | 0.24 | 1.40 | 1.00 | 0.55 | 1.55 |
| energy head | 0.07 | 0.01 | 0.09 | 0.07 | 0.01 | 0.09 |
| memcpy / memset | 0.13 | 0.00 | 0.13 | 0.14 | 0.00 | 0.14 |
| aten outside compiled graph (predict wrapper, glue) | 0.52 | 0.03 | 0.56 | 0.52 | 0.04 | 0.56 |
| other | 0.12 | 0.00 | 0.12 | 0.12 | 0.00 | 0.12 |
| **GPU kernel sum** | **50.02** | **66.61** | **116.63** | **39.22** | **36.80** | **76.02** |
| GPU busy (union) | | | 116.63 | | | 75.98 |
| host gaps (wall - busy) | | | 3.27 | | | 3.18 |
| **wall ms/predict (unprofiled, best of 3x10)** | | | **119.90** | | | **79.16** |

Top non-edge kernels, v3 16k TF32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 3.362 | EDE | 0.000 | 3.362 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[E, 4, 12], [E, 12, 128], [E, 4, 128]] | bwd 19  |
| 2.988 | EDE | 2.988 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 12  |
| 2.353 | RAD | 2.353 | 0.000 | `cutlass3x_sm100_tensorop_s256x256x8tf32gemm_f32_f32_f32_f32_` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 388  |
| 2.217 | RAD | 0.000 | 2.217 | `cutlass3x_sm100_tensorop_s128x256x8tf32gemm_f32_f32_f32_f32_` | [[E, 1536], [1536, 128], [E, 128]] | bwd 412  |
| 1.814 | FFN | 1.814 | 0.000 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 1.507 | EDE | 0.000 | 1.507 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 24  |
| 1.464 | RAD | 0.000 | 1.464 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 1.013 | NORM | 1.013 | 0.000 | `triton_poi_cNORM_fused_add_copy_index_select_mul_pow_slice_v` |  |  |
| 0.982 | NORM | 0.000 | 0.982 | `triton_poi_cNORM_fused_add_div_expand_index_select_select_sl` |  |  |
| 0.925 | NORM | 0.000 | 0.925 | `triton_red_cNORM_fused_add_bmm_clone_copy_div_expand_index_s` |  |  |
| 0.689 | FFN | 0.000 | 0.689 | `cutlass3x_sm100_tensorop_s64x64x8tf32gemm_f32_f32_f32_f32_f3` | [[N, 1, 256], [N, 256, 128], [N, 1, 128]] | bwd 6  |
| 0.625 | EMB+EPREP+GRAPH | 0.625 | 0.000 | `triton_poi_cEMB_fused_add_addmm_copy_div_embedding_index_ind` |  |  |

Top non-edge kernels, fairchem 16k TF32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 3.375 | EDE | 0.000 | 3.375 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[E, 4, 12], [E, 12, 128], [E, 4, 128]] | bwd 19  |
| 2.927 | EDE | 2.927 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 12  |
| 2.354 | RAD | 2.354 | 0.000 | `cutlass3x_sm100_tensorop_s256x256x8tf32gemm_f32_f32_f32_f32_` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 388  |
| 2.217 | RAD | 0.000 | 2.217 | `cutlass3x_sm100_tensorop_s128x256x8tf32gemm_f32_f32_f32_f32_` | [[E, 1536], [1536, 128], [E, 128]] | bwd 412  |
| 1.811 | FFN | 1.811 | 0.000 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 1.511 | EDE | 0.000 | 1.511 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 24  |
| 1.479 | RAD | 0.000 | 1.479 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 0.997 | NORM | 0.997 | 0.000 | `triton_poi_cNORM_fused_add_copy_index_select_mul_pow_slice_v` |  |  |
| 0.982 | NORM | 0.000 | 0.982 | `triton_poi_cNORM_fused_add_div_expand_index_select_select_sl` |  |  |
| 0.898 | NORM | 0.000 | 0.898 | `triton_red_cNORM_fused_add_bmm_clone_copy_div_expand_index_s` |  |  |
| 0.691 | FFN | 0.000 | 0.691 | `cutlass3x_sm100_tensorop_s64x64x8tf32gemm_f32_f32_f32_f32_f3` | [[N, 1, 256], [N, 256, 128], [N, 1, 128]] | bwd 6  |
| 0.616 | EMB+EPREP+GRAPH | 0.616 | 0.000 | `triton_poi_cEMB_fused_add_addmm_copy_div_embedding_index_ind` |  |  |

### 2k FP32 (N=1998, E=79740), ms/predict

| component | fairchem fwd | bwd | sum | v3 fwd | bwd | sum |
|---|---|---|---|---|---|---|
| edge blocks: kernels | 22.31 | 22.40 | 44.71 | 2.62 | 3.89 | 6.51 |
| edge blocks: aten glue in op (casts/gathers/fills) | 0.00 | 0.00 | 0.00 | 1.09 | 0.08 | 1.17 |
| radial MLPs (4 layers) | 6.02 | 3.27 | 9.29 | 6.02 | 3.27 | 9.30 |
| Wigner / rotation | 0.15 | 0.15 | 0.30 | 0.13 | 0.15 | 0.29 |
| edge_degree_embedding | 1.06 | 1.08 | 2.14 | 1.05 | 1.08 | 2.13 |
| node: RMSNorm | 0.41 | 0.33 | 0.74 | 0.42 | 0.34 | 0.75 |
| node: FFN (scalar MLP gate + SO3 linears) | 0.51 | 0.32 | 0.83 | 0.51 | 0.33 | 0.84 |
| node: balance_channels | 0.05 | 0.03 | 0.08 | 0.04 | 0.03 | 0.08 |
| embeddings + edge-feature prep + edge vectors | 0.19 | 0.06 | 0.25 | 0.23 | 0.11 | 0.34 |
| energy head | 0.04 | 0.01 | 0.05 | 0.04 | 0.01 | 0.05 |
| memcpy / memset | 0.12 | 0.00 | 0.12 | 0.12 | 0.00 | 0.12 |
| aten outside compiled graph (predict wrapper, glue) | 0.31 | 0.02 | 0.32 | 0.31 | 0.02 | 0.32 |
| other | 0.02 | 0.00 | 0.02 | 0.02 | 0.00 | 0.02 |
| **GPU kernel sum** | **31.19** | **27.67** | **58.86** | **12.60** | **9.32** | **21.92** |
| GPU busy (union) | | | 58.86 | | | 21.89 |
| host gaps (wall - busy) | | | 5.06 | | | 5.00 |
| **wall ms/predict (unprofiled, best of 3x10)** | | | **63.91** | | | **26.90** |

Top non-edge kernels, v3 2k FP32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 2.597 | RAD | 2.597 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 48  |
| 2.251 | RAD | 0.000 | 2.251 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[E, 1536], [1536, 128], [E, 128]] | bwd 56  |
| 2.246 | RAD | 2.246 | 0.000 | `void cublasLt::epilogue::impl::globalKernel<8, 32, float, fl` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] |  |
| 0.483 | EDE | 0.000 | 0.483 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_al` | [[E, 3, 9], [E, 9, 128], [E, 3, 128]] | bwd 2  |
| 0.449 | RAD | 0.000 | 0.449 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_32x64x16_1x1x` | [[E, 512], [512, 288], [E, 288]] | bwd 52  |
| 0.439 | RAD | 0.439 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[512], [E, 288], [288, 512], [], [], [E, 512]] | fwd 54  |
| 0.406 | EDE | 0.406 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 3  |
| 0.288 | FFN | 0.288 | 0.000 | `std::enable_if<true, void>::type internal::gemvx::kernel<int` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 0.269 | RAD | 0.269 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[128], [E, 128], [128, 128], [], [], [E, 128]] | fwd 39  |
| 0.256 | RAD | 0.000 | 0.256 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[E, 128], [128, 128], [E, 128]] | bwd 41  |
| 0.219 | RAD | 0.000 | 0.219 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 0.217 | EDE | 0.000 | 0.217 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 5  |

Top non-edge kernels, fairchem 2k FP32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 2.599 | RAD | 2.599 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 48  |
| 2.251 | RAD | 0.000 | 2.251 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[E, 1536], [1536, 128], [E, 128]] | bwd 56  |
| 2.245 | RAD | 2.245 | 0.000 | `void cublasLt::epilogue::impl::globalKernel<8, 32, float, fl` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] |  |
| 0.483 | EDE | 0.000 | 0.483 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_al` | [[E, 3, 9], [E, 9, 128], [E, 3, 128]] | bwd 2  |
| 0.449 | RAD | 0.000 | 0.449 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_32x64x16_1x1x` | [[E, 512], [512, 288], [E, 288]] | bwd 52  |
| 0.438 | RAD | 0.438 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x128x16_1x` | [[512], [E, 288], [288, 512], [], [], [E, 512]] | fwd 54  |
| 0.405 | EDE | 0.405 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 3  |
| 0.287 | FFN | 0.287 | 0.000 | `std::enable_if<true, void>::type internal::gemvx::kernel<int` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 0.268 | RAD | 0.268 | 0.000 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[128], [E, 128], [128, 128], [], [], [E, 128]] | fwd 39  |
| 0.255 | RAD | 0.000 | 0.255 | `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1` | [[E, 128], [128, 128], [E, 128]] | bwd 41  |
| 0.217 | RAD | 0.000 | 0.217 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 0.213 | EDE | 0.000 | 0.213 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 5  |

### 2k TF32 (N=1998, E=79740), ms/predict

| component | fairchem fwd | bwd | sum | v3 fwd | bwd | sum |
|---|---|---|---|---|---|---|
| edge blocks: kernels | 5.13 | 7.31 | 12.44 | 2.63 | 3.86 | 6.50 |
| edge blocks: aten glue in op (casts/gathers/fills) | 0.00 | 0.00 | 0.00 | 1.09 | 0.08 | 1.18 |
| radial MLPs (4 layers) | 0.65 | 0.79 | 1.44 | 0.64 | 0.80 | 1.44 |
| Wigner / rotation | 0.16 | 0.14 | 0.31 | 0.13 | 0.14 | 0.27 |
| edge_degree_embedding | 0.54 | 0.79 | 1.32 | 0.54 | 0.79 | 1.33 |
| node: RMSNorm | 0.37 | 0.35 | 0.71 | 0.38 | 0.36 | 0.73 |
| node: FFN (scalar MLP gate + SO3 linears) | 0.38 | 0.25 | 0.63 | 0.39 | 0.25 | 0.64 |
| node: balance_channels | 0.05 | 0.03 | 0.08 | 0.05 | 0.03 | 0.08 |
| embeddings + edge-feature prep + edge vectors | 0.19 | 0.05 | 0.24 | 0.23 | 0.10 | 0.33 |
| energy head | 0.03 | 0.01 | 0.04 | 0.03 | 0.01 | 0.04 |
| memcpy / memset | 0.13 | 0.00 | 0.13 | 0.12 | 0.00 | 0.12 |
| aten outside compiled graph (predict wrapper, glue) | 0.30 | 0.02 | 0.32 | 0.31 | 0.02 | 0.32 |
| other | 0.04 | 0.00 | 0.04 | 0.02 | 0.00 | 0.02 |
| **GPU kernel sum** | **7.96** | **9.74** | **17.70** | **6.57** | **6.44** | **13.01** |
| GPU busy (union) | | | 17.70 | | | 12.98 |
| host gaps (wall - busy) | | | 4.43 | | | 8.54 |
| **wall ms/predict (unprofiled, best of 3x10)** | | | **22.13** | | | **21.52** |

Top non-edge kernels, v3 2k TF32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 0.466 | EDE | 0.000 | 0.466 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[E, 4, 12], [E, 12, 128], [E, 4, 128]] | bwd 4  |
| 0.406 | EDE | 0.406 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 3  |
| 0.369 | RAD | 0.000 | 0.369 | `cutlass3x_sm100_tensorop_s128x256x8tf32gemm_f32_f32_f32_f32_` | [[E, 1536], [1536, 128], [E, 128]] | bwd 339  |
| 0.355 | RAD | 0.355 | 0.000 | `cutlass3x_sm100_tensorop_s256x256x8tf32gemm_f32_f32_f32_f32_` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 353  |
| 0.239 | FFN | 0.239 | 0.000 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 0.219 | RAD | 0.000 | 0.219 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 0.214 | EDE | 0.000 | 0.214 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 5  |
| 0.153 | NORM | 0.153 | 0.000 | `triton_poi_cNORM_fused_add_copy_index_select_mul_pow_slice_v` |  |  |
| 0.146 | EMB+EPREP+GRAPH | 0.146 | 0.000 | `triton_poi_cEMB_fused_add_addmm_copy_div_embedding_index_ind` |  |  |
| 0.142 | NORM | 0.000 | 0.142 | `triton_red_cNORM_fused_add_bmm_clone_copy_div_expand_index_s` |  |  |
| 0.134 | NORM | 0.000 | 0.134 | `triton_poi_cNORM_fused_add_div_expand_index_select_select_sl` |  |  |
| 0.104 | FFN | 0.000 | 0.104 | `cutlass3x_sm100_tensorop_s64x64x8tf32gemm_f32_f32_f32_f32_f3` | [[N, 1, 256], [N, 256, 128], [N, 1, 128]] | bwd 5  |

Top non-edge kernels, fairchem 2k TF32:

| ms | comp | fwd | bwd | kernel | shapes (normalised) | TFLOP/s |
|---|---|---|---|---|---|---|
| 0.466 | EDE | 0.000 | 0.466 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[E, 4, 12], [E, 12, 128], [E, 4, 128]] | bwd 4  |
| 0.405 | EDE | 0.405 | 0.000 | `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_al` | [[E, 9, 3], [E, 3, 128], [E, 9, 128]] | fwd 3  |
| 0.364 | RAD | 0.000 | 0.364 | `cutlass3x_sm100_tensorop_s128x256x8tf32gemm_f32_f32_f32_f32_` | [[E, 1536], [1536, 128], [E, 128]] | bwd 345  |
| 0.351 | RAD | 0.351 | 0.000 | `cutlass3x_sm100_tensorop_s256x256x8tf32gemm_f32_f32_f32_f32_` | [[1536], [E, 128], [128, 1536], [], [], [E, 1536]] | fwd 357  |
| 0.236 | FFN | 0.236 | 0.000 | `cutlass3x_sm100_tensorop_s128x64x8tf32gemm_f32_f32_f32_f32_f` | [[N, 1, 128], [N, 128, 256], [N, 1, 256]] | fwd 2  |
| 0.216 | RAD | 0.000 | 0.216 | `triton_red_cRAD_fused_native_layer_norm_native_layer_norm_ba` |  |  |
| 0.214 | EDE | 0.000 | 0.214 | `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, c` | [[E, 9, 128], [E, 128, 3], [E, 9, 3]] | bwd 5  |
| 0.158 | NORM | 0.158 | 0.000 | `triton_poi_cNORM_fused_add_copy_index_select_mul_pow_slice_v` |  |  |
| 0.139 | NORM | 0.000 | 0.139 | `triton_red_cNORM_fused_add_bmm_clone_copy_div_expand_index_s` |  |  |
| 0.135 | NORM | 0.000 | 0.135 | `triton_poi_cNORM_fused_add_div_expand_index_select_select_sl` |  |  |
| 0.103 | FFN | 0.000 | 0.103 | `cutlass3x_sm100_tensorop_s64x64x8tf32gemm_f32_f32_f32_f32_f3` | [[N, 1, 256], [N, 256, 128], [N, 1, 128]] | bwd 5  |
| 0.096 | FFN | 0.047 | 0.048 | `cutlass3x_sm100_tensorop_s128x128x8tf32gemm_f32_f32_f32_f32_` | [[9, N, 128], [9, 128, 128], [9, N, 128]] | fwd 99 bwd 98  |
