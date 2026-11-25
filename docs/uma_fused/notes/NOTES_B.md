# NOTES_B — fused UMA-s edge block for real MD: host overhead, GPU packing, capacity, CUDA graphs (TF32)

Agent B, 2026-11-24 15:52-16:45 UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/int-b` (copy of `int`), GPU 1,
no commits. `source /mnt/home/hqin1/git/Dynamis-wt/int-b/wt_env.sh` first (scripts' `/Dynamis-wt/int/` paths fixed
to `int-b`: run_e2e.sh, run_e2e2.sh, benchmarks/uma_fused/run_profile_components.sh).
Another agent (int-a) does per-layer glue / FFN gating / edge_degree_embedding — not touched here.

## TL;DR (16:26)
* Use `FusedEdgeBlockV3(w, dev, cuda_graph="cap")` + `fused_block.set_topology_epoch(k)` (bump k at every
  neighbour-list rebuild). e2e compiled TF32: **2k 21.5 -> 17.09 ms** (fairchem 22.2), **16k 79.2-80.3 -> 80.16 ms**
  (unchanged, GPU bound; fairchem 121). First predict after a neighbour-list change: **20.2 ms (2k) / 83.4 ms (16k)**
  instead of host packing (0.05 / 0.37 s) + K2t recompile (~25-40 s). No host sync on the hot path; host enqueue
  per block fwd+bwd 1.62 -> 0.16 ms.
* GPU packing identical to the host packer (2k 51 ms -> 0.3 ms, 16k 0.37 s -> 2 ms); 32-window look-ahead
  93.3-93.6 % fill vs 81.9-84.1 % for next-fit.
* Accuracy: static-graph mode bitwise == eager path; cap mode bitwise == eager at 16k, at 2k dDinv differs at 7.7e-9
  rel (S0 cuBLAS at M = N_cap); run-to-run bitwise everywhere. Eager v3 path re-verified (2k L1: same errors as
  NOTES_INT, repro, op == apply).
* Not done: whole-predict graphs (reduce-overhead fails/slower with fairchem, 4b), shared graph pool, faster greedy.

## Status / what exists now
Library (`dynamis_model/src/dynamis_model/nnp/uma_fused/`):
* `fused_block.py`: **`set_topology_epoch(epoch)`** — the caller (MD driver / graph builder) declares the
  neighbour-list generation; while set, the host topology cache is hit by epoch, no `torch.equal` content check
  = **the per-predict DtoH sync is gone** (it was `torch.equal(cached_ei, edge_index)` in `prepare_topology`, hit
  every predict because fairchem's `data.clone()` hands a new edge_index tensor). Default None = old behaviour.
* `cute_block_fwd_k2t.py`: host function takes `stream: cuda.CUstream` (after `num_ctas`) and launches on it
  (before: no stream -> legacy default stream, not capturable). Backup of the old file: `.k2t_orig_backup.py`.
  It also takes `cnt` ([1] int32 device tile count) after `dbg` (see device counts below). NOTE
  `benchmarks/uma_fused/test_block_fwd_b4.py` still calls the old signature (not updated).
* `fused_block_v3.py`: `FusedEdgeBlockV3(w, dev, cuda_graph=False|True|"cap")` (env default
  `DYNAMIS_UMA_CUDA_GRAPH=1` -> True). `_k2()` = K2t launcher on torch's current stream.
  * `cuda_graph=True` ("static"): per block one CUDA graph for the forward (dinv padding mask, x->FP16, K0, K1, K2t)
    and one for the backward (S0..S3), captured per (topology, N, E) after one eager warm-up; per call only the
    packing gathers into static buffers (`index_select(out=)`, same ops as `prepare_graph`) + replay. Topology from
    the host packer (prepare_topology cache) -> a neighbour-list change still costs host packing + K2 recompile
    (new Ep) + recapture.
  * `cuda_graph="cap"` (**capacity mode**, the target design): topology packed on the GPU into fixed-capacity
    buffers (`gpu_pack.GPUTopology`, shared by all blocks per device, rebuilt in place, no host sync) when the
    edge_index tensor / epoch changes; N_cap = E_cap headroom `DYNAMIS_UMA_CAP_HEADROOM` (1.15), tile_cap =
    E_cap / (128 * 0.85). Graphs captured once per capacity; K2 compiled once per capacity. Outputs are views
    [:N] / [:E] of capacity buffers. Lazy overflow check: counts copied to pinned memory with an event, verified at
    the next rebuild (raises OverflowError naming the invalid step) — no sync on the hot path.
    Graph outputs live in the block's graph pool: valid until that block's next call (fine for MD / inference).
* **Device-side tile counts** (cap mode, `DYNAMIS_UMA_DEVICE_COUNTS=1` default): the kernels read the real tile
  count `counts[0]` from device memory and skip capacity-padding tiles: K0 (`cnt_ptr`, `DYN` constexpr: early exit),
  K1 `_seg_kernel` (`cnt_ptr`, `DYN`: persistent loop bound `min(cnt, NT)`), K2t (new tensor arg `cnt` after `dbg`,
  `num_pairs = min(cnt[0], Ep_cap/128)`; non-cap paths pass a static [1] tensor via `_tile_count`), S1 (`cnt`
  pointer, early return; dh rows of padding tiles stay uninitialised -> S2 garbage rows that S3 never reads).
  S2 cuBLAS runs at capacity (M from the host). S3 is node-parallel over the CSR (real edges only) -> no change.
  Tile capacity = measured tiles at (re)allocation * 1.15 (`DYNAMIS_UMA_CAP_MEASURED=1`; the only host sync of the
  cap path: one `.item()` per capacity re-allocation). Backups of the pre-count kernels: `.bak_b/`.
* `gpu_pack.py` (new): `pack_node_tiles_gpu(tgt, tile_cap, window=32)` -> (perm, slot, tile_nodes, counts) — same
  greedy as `pack_node_tiles` (window 32, ties -> earliest), generated CUDA via nvcc+ctypes: segment-start scatter
  (grid) + greedy (1 CTA, segment lengths uint8 in smem, warp 0: window candidates = lanes, `__reduce_max_sync`)
  + fill (grid over tile_cap*128). counts = [tiles, segments, overflow, bad-degree]. `window=-1` = next-fit.
  `build_csr_nosync` (== node_bwd.build_csr order, no nonzero/bincount syncs), `GPUTopology` (in-place update).

Benchmarks (`benchmarks/uma_fused/`): `host_bench_v3.py` (op-level host enqueue vs wall, bitwise vs eager path,
`--graph none|static|cap`, `--perturb f` = drop a fraction of edges and time the first calls after the change),
`test_gpu_pack.py` (GPU vs host packing, fill per window), `e2e_forces.py` new flags `--graph none|static|cap`,
`--epoch`, `--perturb sigma` (displace atoms, rebuild with radius_graph_pbc_cuda, time first predicts after the
change, compare forces vs fairchem on the new graph). Runner: `./run_b_e2e.sh <system> <flags>` ->
`logs/b_e2e_<system>_<flags>.log`.

## Results
### 1. op-level host overhead (2k, layer 1, `host_bench_v3.py --capture $UMA_CAP2K`)
| mode | host enqueue fwd+bwd | wall fwd+bwd | bitwise == eager | run-to-run |
|---|---|---|---|---|
| eager (before) | 1.62 ms | 1.95 ms | — | yes |
| static graph | **0.117 ms** | 1.89 ms | **yes** | yes |
| cap graph, tile_cap = E_cap/(128*0.85), padding tiles computed | 0.17 ms | 2.11 ms | out yes; dDinv 7.7e-9 rel (S0 cuBLAS M = N_cap) | yes |
| cap graph + device counts | 0.16 ms | 1.98 ms | same | yes |
| cap graph + device counts + measured tile_cap (current default) | 0.16 ms | **1.94 ms** | same | yes |
cProfile of the eager path (per fwd+bwd): cuBLAS torch.mm x7 0.22 ms, from_dlpack x22 0.28 ms, Triton launches
(K0 + 4 K1 + descriptor building) ~0.3 ms, index_select/to/empty ~0.3 ms.

### 2. e2e uma-s-1p2 compiled TF32 (`e2e_forces.py --compile --path v3`), ms/predict
| system | fairchem | v3 before (NOTES_PROFILE) | `--epoch` (no sync only) | `--graph static --epoch` |
|---|---|---|---|---|
| 2k | 22.6 | 21.5 (21.5-23.0) | 23.25 (noise) | **17.27** (1.31x) |
| 16k | 121.5 | 79.2-80.3 | | 80.89 (GPU-bound, unchanged) |
Capacity mode (current default design), same command + `--graph cap [--epoch] --perturb 0.05` (atoms displaced
N(0, 0.05 A), neighbour list rebuilt with radius_graph_pbc_cuda: 2k E 79740 -> 79210):
| system / mode | fairchem | fused ms/predict | 1st / 2nd / 3rd predict after the nbr-list change (fused) | same, fairchem | steady after | forces vs fairchem (new graph) |
|---|---|---|---|---|---|---|
| 2k cap, no epoch (GPU re-pack every predict, no sync), before device counts | 23.2 | 19.83 | 21.8 / 20.7 / 20.8 | 44.6 / 24.0 / 23.6 | 20.12 | 3.43e-4 |
| 2k cap, no epoch | 22.2 | **19.22** | 20.3 / 19.8 / 19.5 | 36.7 / 22.7 / 22.4 | 18.92 | 3.28e-4 |
| 2k cap + epoch (re-pack only when the epoch changes) | 22.1 | **18.23** (17.25 steady later) | **19.0** / 17.2 / 17.2 | 213 / 22.7 / 22.2 | 17.25 | 3.30e-4 |
| **2k cap + epoch + gather_half (current default)** | 22.2 | **17.09** | **20.2** / 17.7 / 17.7 | 36.3 / 22.9 / 22.7 | 17.13 | 3.44e-4 |
| 16k cap, no epoch (pre-gather_half) | 121.8 | 85.40 | 85.3 / 84.8 / 85.1 | 138 / 121.5 / 121.2 | 84.49 | 3.33e-4 |
| 16k cap + epoch (pre-gather_half) | 121.3 | 82.39 | 85.4 / 82.1 / 82.2 | 137 / 121 / 120.5 | 82.27 | 3.37e-4 |
| **16k cap + epoch + gather_half (current default)** | 121.0 | **80.16** | **83.4** / 80.2 / 80.1 | 292 / 122.6 / 122.2 | 79.84 | 3.34e-4 |
16k E 580148 -> 578534 after the perturbation. Logs: `logs/b_e2e_*.log` (`*_nogather.log`, `*_nocounts.log` = older code).
(fairchem's 1st predict after the change includes inductor work for the new E; the fused path's extra cost of a
neighbour-list change is ~2 ms: GPU pack + topology update, no recompile, no recapture.)
Forces vs fairchem unchanged (2k 8.5e-4 rel, 16k 1.03e-3; fairchem TF32 run-to-run 6.6e-4 / 8.2e-4).
Removing the sync alone does not help (the rest of the predict has ~20 syncs, NOTES_PROFILE); the gain is from the
graph replay removing ~1.5 ms of host work per block call.

### 3. GPU tile packing (`test_gpu_pack.py`) — identical perm / slot / tile_nodes to the host packer (window 32)
| graph | host pack | GPU pack (w 32) | fill w32 | w16 | w8 | next-fit (w -1) | 1 seg/tile (w 0) |
|---|---|---|---|---|---|---|---|
| 2k (E 79740, 1998 segs) | 51 ms | 0.29-0.32 ms | 93.26 % (668 tiles) | 91.48 | 89.51 | 81.86 % (761) | 31 % |
| 16k (E 580148, 16002 segs) | 354-371 ms | 1.9-2.1 ms | 93.61 % (4842) | 91.75 | 87.77 | 84.12 % (5388) | 28 % |
=> the 32-segment look-ahead is worth +11-14 % fewer tiles vs next-fit. GPU pack time is the serial greedy
(~60 ns per pick); next-fit is not faster -> latency bound, could be parallelised by chunking (see next steps).

### 4. capacity mode, neighbour-list change (op level, 2k, `--graph cap --perturb 0.02`, E 79740 -> 78173)
current default (counts + measured cap): first call after the change 4.2 ms, then 3.2 ms; before counts: 4.9 / 3.5 ms with a fresh edge_index tensor each call (GPU re-pack every call,
no sync) — before: host packing 51 ms (2k) / 0.37 s (16k) + K2t recompile ~25-40 s for every new Ep.
Output bitwise == eager path on the new graph (out max diff 0.0; grads see table 1 note).

16k op level (`host_bench_v3.py --capture $UMA_CAP16K --graph cap --perturb 0.02`, E 580148 -> 568548): fwd+bwd
incl. the per-call gathers 10.9 ms wall, host enqueue 0.22 ms; **bitwise == eager path (all outputs, both graphs;
at 16k even dDinv)**; first call after the change 14.2 ms, then 14.0 ms with a GPU re-pack per call.

### 4b. torch.compile mode="reduce-overhead" (cudagraph trees) over the whole predict — evaluated, NOT viable now
`e2e_forces.py --compile --graph cap --epoch --reduce-overhead` (2k): fairchem alone gets SLOWER (33.6 ms vs 22.2:
dynamic=True + graph breaks at fairchem's `@torch.compiler.disable` regions + ~20 syncs in the predict wrapper), and
the fused op fails in the cudagraph-trees warm-up: "storage data ptrs are not allocated in pool" — our outputs come
from the op's own graph pool. (Cap mode already records its kernels directly when it sees an outer capture,
`torch.cuda.is_current_stream_capturing()`; the failure is the eager warm-up run returning foreign-pool tensors —
would need a clone of the outputs in warm-up, i.e. a way to detect cudagraph-trees warm-up.) Whole-predict graphs
need Dynamis' own static-shape model path (capacity-padded graph from the builder), not fairchem's predict.
Log: `logs/b_e2e_ch4_2k_splited_graphcapepochreduceoverhead.log`.

### 5. Size specialisation audit (capacity design)
* K2t `cute.compile`: keyed on all tensor shapes -> in cap mode every shape is a capacity -> one compile per
  capacity (re-allocation when E > E_cap or N > N_cap only).
* Triton K0 / gather_half: no integer args. K1 `_seg_kernel`: runtime ints `NT`, `NPROG` -> Triton specialises
  ints on ==1 and %16 -> an Ep change can trigger a K1 re-JIT (~1-2 s, disk-cached) in the non-cap paths; in cap
  mode NT = tile_cap is fixed. S1 / S3 (nvcc + ctypes): Ep / N plain runtime ints, no specialisation.
* cuBLAS S0 / S2: M from the host -> run at N_cap / Ep_cap in cap mode (S0 at N_cap changes the cuBLAS kernel
  -> dDinv differs from the eager path by ~1e-8 rel, deterministic run to run).

### 6. Fused radial cast+gather (`gather_half`, Triton, graph modes, `DYNAMIS_UMA_GATHER_HALF=1`)
`radial.half()` + `index_select` (2 passes, ~9 GB of traffic per layer at 16k) -> one gather kernel reading fp32,
writing FP16 (same RNE rounding: static graph mode stays bitwise == eager path), skipping padding tiles in cap mode.

## Caveats of the graph modes
* Returned tensors live in the block's CUDA-graph pool and are overwritten by that block's next call (MD /
  inference fine; do not keep a block's output across two calls of the same block).
* One private graph pool per block: transient A (2.9 GB at 16k) etc. are held per block (4 x); share one pool
  across the blocks (replay order = capture order) to save memory.
* Custom-op "one forward per block between backwards" rule unchanged.
* `set_topology_epoch` is a global (per process) declaration; with cap mode and no epoch the GPU re-packs at every
  predict (no sync, +0.6 ms at 2k / +3 ms at 16k per predict).

## Commands
* op level: `timeout 900 python benchmarks/uma_fused/host_bench_v3.py --capture $UMA_CAP2K --graph none|static|cap
  [--perturb 0.02] [--new-ei] [--epoch] [--prof]`
* packing: `timeout 600 python benchmarks/uma_fused/test_gpu_pack.py --capture $UMA_CAP2K $UMA_CAP16K`
* e2e: `./run_b_e2e.sh ch4_2k_splited --graph cap --epoch --perturb 0.05` (log `logs/b_e2e_<sys>_<flags>.log`);
  flags: `--graph none|static|cap`, `--epoch`, `--perturb sigma`, `--reduce-overhead`.

## Next steps (in order)
1. (done 16:08) device counts + measured tile capacity. Remaining capacity costs: S2 cuBLAS over Ep_cap rows, the
   per-call gathers (index_select of d / dinv / radial over Ep_cap rows; radial.half() is a separate pass -> fuse
   cast+gather into one kernel, or let K0/S3 gather radial by perm directly).
2. S0 at capacity changes cuBLAS M -> dDinv differs from the eager path at 1e-8 rel (run-to-run bitwise is kept).
   If bitwise equality across capacities matters, use a fixed-M-blocking GEMM (or run S0 per 128-node chunk).
3. Faster GPU greedy (2 ms at 16k): chunk the segment list (e.g. 64 chunks, greedy per warp, tile ids by prefix
   sum) — changes tiles at chunk borders only; or fold into the graph builder (user's plan).
4. Whole-predict CUDA graph: see 4b (not via fairchem + reduce-overhead). In Dynamis' own UMA path: pad N / E to
   capacity in the graph builder, capture embedding -> blocks -> head -> backward once per capacity.
5. Fold GPU packing into radius_graph_pbc_cuda (user's plan): `pack_node_tiles_gpu(tgt, tile_cap, window)` is the
   clean function (tgt grouping -> perm, slot, tile_nodes, counts); `GPUTopology.update` adds the packed src/tgt,
   CSR (no-sync), orig.
6. Packaging: S1 / S3 / gpu_pack still nvcc at runtime (cache in /tmp per node) — NOTES_INT open issue 1.
7. Distributed MD: N changes (halo / migration) are handled by N_cap (x copied into x32[:N], outputs [:N]); not yet
   exercised with Dynamis' distributed backbone.
