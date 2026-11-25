# NOTES_INT — integration of B4 forward + split backward (contract v3)

Integration agent, 2026-11-24 06:14-07:05 UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/int`
(branch wip/uma-int, GPU 0, no commits). `source wt_env.sh` first.

## What was wired
New / changed files (package dir `dynamis_model/src/dynamis_model/nnp/uma_fused/`):
* **`fused_block_v3.py` (new)** — `FusedEdgeBlockV3(FusedEdgeBlockSplit)`: the library entry point.
  * forward `_fwd_b4`: `prepare_graph` (row-major FP16 packed radial, zero-padded dinv) ->
    K0 `k0_rotate.k0` (grid Ep/2, BE=2, nw=2) -> A [Ep, 2304] FP16 (transient, freed after K1) ->
    K1 `k1_conv1.K1` -> save_z / save_g FP16 ilv -> K2 `cute_block_fwd_k2t.block_fwd_host` (probe 0,
    save_act False; compiled via `FusedEdgeBlock._run` under key "fwd_k2t" + shapes; dummy 1-row save_v).
    State saved for backward: `save=(sz, sg, None)` — zp / g only, no save_v, no y.
  * backward: `fused_block_split._bwd_split` (S0 cuBLAS Wt, S1 generated CUDA, S2 cuBLAS, S3 generated CUDA).
  * `blk.apply(...)` = torch.autograd.Function `_V3Fn`; `blk.op(...)` = torch.library custom op path
    (`dynamis::uma_edge_block` / `_bwd`) — dispatches through the new hooks below; `blk(...)` = forward only.
* **`k0_rotate.py` (new)** — K0 Triton kernel, verbatim copy of the generated `benchmarks/uma_fused/_k0_gen.py`.
* **`k1_conv1.py` (new)** — K1 (fused persistent warp-specialised Triton GEMMs + bias/sigmoid/ilv epilogue),
  from `benchmarks/uma_fused/k1_triton3.py`. Changes: descriptor cache keyed by (ptr, shape) and bounded
  (the benchmark keyed by data_ptr only -> stale descriptors if an allocation is recycled with another
  size); sets a Triton allocator only if none is set.
* `fused_block.py` (changed, 2 lines): the custom ops call `blk.fwd_impl` / `blk.bwd_impl` if the block class
  defines them, else the old `_fwd_impl` / `_bwd_impl` (old path unchanged).
* `fused_block_split.py` (changed, appended): `FusedEdgeBlockSplit.bwd_impl = _bwd_split` so the Split class's
  custom-op (torch.compile) path now also uses the split backward (bwd agent's wiring note R2.13).
* Tile packing: `fused_block.pack_node_tiles` (window 32) is the SAME algorithm as the tests'
  `node_tiles_local` (TILE_LOCAL=1); only difference: the tests pad to an even tile count (2-CTA clusters),
  K2t runs CLUSTER = 1 so no padding is needed. Verified on the 2k graph: identical perm / slot / tile_nodes
  (668 tiles both; `--check-pack`). At 16k the library gives 4842 tiles = the tests' count. No change needed.
* Old paths kept: `FusedEdgeBlock` (round-1 forward with save_v + old backward), `FusedEdgeBlockSplit`
  (old forward + split backward).

Benchmarks (`benchmarks/uma_fused/`):
* `test_autograd_v3.py` (new): fp64 autograd reference, `--path v3|split|old`, `--op` (custom-op path bitwise ==
  apply), `--check-pack`, CUDA-event timing.
* `e2e_forces.py`: new `--path v3|split|old` (default **v3**).
* `benchmarks/profile_uma_breakdown.py`, `benchmarks/_ch4_io.py`: copied from the main checkout (e2e imports them;
  they were missing in this worktree). Data: `DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines`.
* `run_e2e.sh`: the four e2e runs, logs in `logs/int_e2e_*.log`.

## How to call
```python
from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3
from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights
blk = FusedEdgeBlockV3(EdgeBlockWeights.from_edgewise(edgewise), "cuda")
out = blk.apply(x, edge_index, wigner, wigner_inv_env, radial)   # eager autograd
out = blk.op(x, edge_index, wigner, wigner_inv_env, radial)      # inside torch.compile
```
x [N, 9, 128], edge_index grouped by target, wigner / wigner_inv_env [E, 9, 9], radial [E, 1536].

## Verification 1 — library autograd vs fp64 autograd (2k, `$UMA_CAP2K`)
`timeout 900 python benchmarks/uma_fused/test_autograd_v3.py --capture $UMA_CAP2K --layer L [--op --check-pack]`

| 2k layer | out | dx | dwigner | dwigner_inv | dradial | bitwise repro | op == apply |
|---|---|---|---|---|---|---|---|
| 0 | 3.07e-4 | 6.24e-4 | 4.33e-4 | 1.99e-3 | 6.50e-4 | yes | |
| 1 | 4.39e-4 | 6.61e-4 | 5.90e-4 | 1.03e-3 | 8.12e-4 | yes | yes (bitwise) |
| 2 | 5.29e-4 | 6.93e-4 | 6.69e-4 | 1.42e-3 | 7.62e-4 | yes | |
| 3 | 2.54e-4 | 6.09e-4 | 4.60e-4 | 1.19e-3 | 6.15e-4 | yes | |

= forward agent's B4 node errors (3.07/4.39/5.29/2.54e-4) and the bwd agent's split-backward grads (R2.6) exactly;
better than the old path (round-1 2k L1: out 4.18e-4, dx 9.39e-4, dD 1.00e-3, dDinv 1.10e-3, dradial 1.16e-3), except
dwigner_inv at layer 0 (1.99e-3 = old path 1.95e-3; set by FP16 zp, see NOTES_BWD R2.6).
2k timing: fwd only 0.68 ms (after the K1 cache fix below; 1.05 with the leaking cache), fwd+bwd 1.62-1.65 ms
(old path 3.24, split 2.06-2.14). The fwd+bwd step is partly host-launch bound at 2k.

**Bug found + fixed (06:25)**: the K1 descriptor cache copied from k1_triton3.py kept a reference to every call's A
(2.9 GB at 16k) and zp / g buffers (TensorDescriptor holds its tensor) -> e2e 16k OOM (160 GB allocated). K1 now
builds its descriptors per call, no cache. Re-verified 2k L1: identical errors, reproducible, op == apply.

## Verification 1b — 16k layer 2 timing (`$UMA_CAP16K`, `--no-ref --op`), same process type for all three
| path | fwd only (with save) | fwd+bwd step | repro | op == apply |
|---|---|---|---|---|
| **v3** | **4.13-4.15** | **9.28-9.43** (runs: 9.76 first, 9.28, 9.43, 9.39, 9.36) | yes | yes |
| split (old fwd + split bwd) | 6.94 | 12.21 | yes | yes |
| old | 6.94 | 20.23 | yes | yes |
(the very first no_grad forward timing in a process is a warm-up outlier, 9.2-9.5 ms; ignore.)
Re-timed after the K1 cache fix (06:38): 16k L2 fwd 4.08 / fwd+bwd 9.33, 9.33 ms; 16k L1 fwd 4.08 / fwd+bwd 9.35, 9.32 ms.
Per kernel, torch.profiler over 5 steps (16k L2, ms per step): K0 1.12 | K1 (4 seg launches) 1.28 | K2t 1.77 |
S1 1.95 | S2 cuBLAS 1.18 (+ S0 ~0.1) | S3 tgt 1.09 + src 0.94 | misc fills/copies ~0.2. GPU sum ~9.3 = wall time.
=> fwd+bwd 20.28 -> ~9.35 ms (2.17x), backward ~5.2 ms, forward ~4.1 ms.

## Verification 2 — e2e uma-s-1p2 (`run_e2e.sh`; `e2e_forces.py --compile [--no-tf32] --path v3`)
(fairchem baseline measured in the same process; previous fused path from DESIGN.md, other node / day)
Logs: `logs/int_e2e_<system>[_fp32].log` (v3), `logs/int_e2e_old_*.log` (old path, same node), summaries `logs/int_e2e_all*.log`.

| system / mode | fairchem | fused v3 | speedup | prev. fused (DESIGN.md) | forces rel / max abs vs fairchem | energy diff |
|---|---|---|---|---|---|---|
| 2k, compiled FP32 (Dynamis default) | 63.08 ms | **26.12 ms** | **2.42x** | 34.2 (fairchem 66.2) | 6.32e-4 / 3.65e-3 eV/A (|F| rms 0.84) | 0.023 eV (1.1e-8 rel) |
| 16k, compiled FP32 (Dynamis default) | 404.46 ms | **144.00 ms** | **2.81x** | 191.7 (fairchem 408.6) | 6.49e-4 / 3.60e-3 eV/A (|F| rms 0.64) | 6.8e-4 eV (4e-11 rel) |
| 2k, compiled TF32 | 22.11 ms | **21.05 ms** | 1.05x | 29.5-33.3 vs 23.2-23.6 (0.7-0.8x) | 8.23e-4 / 3.91e-3 (fairchem TF32 run-to-run 6.5e-4) | 0.10 eV |
| 16k, compiled TF32 | 121.62 ms | **80.25 ms** | **1.52x** | 129.2 vs 123.5 = 0.96x | 1.04e-3 / 4.81e-3 (fairchem TF32 run-to-run 8.25e-4) | 1.24 eV (7.5e-8 rel; TF32 fairchem itself is off by ~4.7 eV vs FP32) |

Same node, previous fused path (`--path old`, compiled FP32): 2k 32.32 ms (fairchem 63.59, forces 8.74e-4 rel,
max 7.29e-3), 16k 186.01 ms (fairchem 403.88, forces 7.52e-4, max 5.94e-3). => v3 saves 6.2 ms (2k) / 42 ms (16k)
per predict (4 layers: ~10.5 ms per layer at 16k = the microbenchmark's 20.2 -> 9.3), and forces are closer to fairchem.

First fused predict (packing + CuTe K2t compile + nvcc of S1/S3 if not cached): 23-49 s.
"forces bitwise reproducible: False" in e2e: the fused blocks are bitwise reproducible in isolation (Verification 1, incl.
the custom-op path); the rest of fairchem's compiled model is not (fairchem FP32 alone: 1.0-1.5e-6 rel run to run).
(The first 2k FP32 run, 38.5 ms, was made with the leaking K1 descriptor cache; superseded.)

## Open issues
1. **nvcc at runtime** (backward S1 `split_s1_cu.py`, S3 `node_geo_cu.py`): generated .cu -> `nvcc -O3 -arch sm_100a -shared`
   (~10 s per kernel on first use, cached in `/tmp/uma_*_cu_<uid>/` by source hash) -> ctypes on torch's current stream.
   Needs a CUDA toolkit with nvcc on every compute node and a writable /tmp; the .so cache is per node (lost with /tmp).
   Options: emit the generated .cu at build time into dynamis_model's (empty) C++ extension (CMake, sm_100a), or port to
   CuTe DSL / NVRTC (torch.cuda has no NVRTC wrapper, but cuda-python does). Not done.
2. **K2t `cute.compile` is shape-specialised** (key = all tensor shapes incl. Ep and N; first compile ~40 s). In MD the
   packed edge count changes at every neighbour-list rebuild -> a ~40 s recompile each time (same problem as the old
   CuTe forward/backward). K0 / K1 (Triton, sizes are runtime args) and S1 / S3 (ctypes) do not recompile.
   Fix: `mark_layout_dynamic` / dynamic leading dims on the per-edge tensors, or pad Ep / N to buckets.
3. Small systems are host-launch bound: 2k fwd 1.05 ms vs ~0.66 ms GPU (K2 call converts 22 tensors with from_dlpack per
   call; 4 K1 launches build TMA descriptors; ~13 launches per forward). CUDA graphs over the custom ops or caching the
   from_dlpack wrappers per (ptr, shape) would remove most of it.
4. K1 sets a global Triton allocator (only if none is set) — needed for Triton TMA descriptors.
5. Custom-op path keeps the "one forward per block between backwards" stash rule (inference / MD only; no activation
   checkpointing / double forward). Unchanged from the old path.
6. Transient memory: A [Ep, 2304] FP16 (2.86 GB at 16k) per forward call; saved per layer zp + g = 1.65 GB at 16k
   (old path also saved v: +1.43 GB).
7. `FusedEdgeBlockV3.__init__` still builds the old backward's weight copies (via FusedEdgeBlock.__init__; a few MB).

## Commands (all from the worktree root after `source wt_env.sh`)
* `timeout 900 python benchmarks/uma_fused/test_autograd_v3.py --capture $UMA_CAP2K --layer {0..3} [--op --check-pack]`
* `timeout 900 python benchmarks/uma_fused/test_autograd_v3.py --capture $UMA_CAP16K --layer 2 --no-ref [--path old|split]`
* `DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines timeout 1200 python benchmarks/uma_fused/e2e_forces.py --compile [--no-tf32] --system ch4_16k_splited [--path v3|split|old]`
  (or `./run_e2e.sh`, `./run_e2e2.sh`)

## Next steps (suggested)
1. Packaging of the backward CUDA (open issue 1) and dynamic shapes for K2t (open issue 2) before MD use in Dynamis.
2. Wire FusedEdgeBlockV3 into Dynamis' own `distributed_escnmd_backbone` edge-wise block (halo exchange) — e2e here uses
   fairchem's stock backbone.
3. Performance per NOTES_FWD R2 / NOTES_BWD R2.7: S1 mma.sync design (~-1.3 ms at 16k), S2+S3 fusion (~-0.7), CuTe K1 (~-0.1).
