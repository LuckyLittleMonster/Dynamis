# NOTES_INTEG_B — multi-GPU (domain-decomposed) integration of the fused UMA-s path

integ-b agent, 2026-11-24 23:10- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/integ-b` (copy of int2), GPUs 1,2,3, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/integ-b/wt_env.sh`. Job 237442 ends 01:07 UTC.

## TL;DR (00:05, 2026-11-25)
* Stock distributed Dynamis UMA path needed fairchem-2.22 compat fixes (integ-a's uma.py, copied here); with them it is
  correct (W=2/3 vs W=1: forces 6.5-8.4e-4 = TF32 noise). TF32 compiled, GPUDirect, ms per UMAModel call per rank:
  2k W=2 39.9, W=3 42.2 (host-bound; 1 GPU fairchem 21.6); 16k W=2 87.8, W=3 65.7 (1 GPU fairchem 120.2).
  Halo exchange itself is small (0.1-0.9 ms per push incl. peer wait; 4-13 ms/call on the waiting rank).
* Fused per-op path (integ-a's `UMAModel(fused=True)`) works distributed with NO extra hook (ghosts = sources only,
  backbone filters edges to local targets, ghost dx flows through FeaturePushToExchange.backward): forces = fused error
  level (8.4e-4 at 2k, 1.04e-3 at 16k vs W=1). 2k W=2 39.8 ms (= stock, host-bound), 16k W=2 55.7 ms (1.58x).
* GPUDirectExchanger is capturable but NOT replay-safe (host generation counter frozen in the graph -> stale ghosts,
  measured). New `dynamis_model/comm/symm_exchanger.py` (SymmMemExchanger, torch symmetric memory + device barrier):
  correct eager (fwd+bwd) and under replay, also faster per push (0.3 vs 0.8 ms).
* Distributed WHOLE-CALL CUDA graph (integ-a's fused_graph + SymmMemExchanger + edge pre-filter in __call__ + Dynamis
  Timer off) WORKS: 2k W=2 **14.0 ms** (stock 39.9, 2.8x), 16k W=2 **41.4 ms** (stock 87.8, 2.1x; 1-GPU fused graph
  48.9); correct incl. neighbour-list changes (perturbation test, no re-capture).
* Commands: `source wt_env.sh` (now GPUs 1,2 only); `torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py
  --system ch4_16k_splited --fused --graph --exchanger symm [--perturb 0.05] --dump x.npz`;
  compare: `python benchmarks/uma_fused/dist_bench.py --compare a.npz b.npz`. Capture test:
  `torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_capture_test.py`.
* Blockers / open: (1) Dynamis Timer records device events inside captures -> must be capture-aware (now Level.Off);
  (2) GraphedPredict key must include num_local / partition epoch (int slicing baked in) -> re-capture on repartition,
  and re-capture must stay collective-aligned (exactly 1 executed predict per call on every rank); (3) exit hang in
  barrier/destroy after graph runs; (4) 16k W=2 graph 41.4 ms vs ideal ~25 ms: host work outside the graph (radius
  graph on N_full + .item() syncs, pos/type pushes, edge filter, ghost-force push-back) not yet profiled;
  (5) ghost rows still get FFN/norm work (26-120 % extra rows); (6) W=3 fused not measured (GPU 3 reassigned).

## Status
* 23:10 started. 00:11: baseline, design, fused per-op + distributed whole-call graph done (TL;DR); no GPU runs active.
* 23:12 stock Dynamis UMA path was BROKEN against installed fairchem-core 2.22 (Dynamis written for 2.16):
  `tf32_context_manager()` now needs `tf32` arg; blocks / edge_degree_embedding take `scatter_target` instead of
  `data["gp_node_offset"]` (AttributeError). integ-a fixed both (its NOTES "Compat"); I copied integ-a's `uma.py` +
  `uma_fused/dynamis_fused.py` snapshot (23:16) into this worktree (my pre-copy version: `nnp/.uma_pre_integ_b_backup.py`).
  Also: stock path W=1 with compile=True fails in dynamo ("sources must not be empty for symbol s78", inside blocks[i]
  after FeaturePushToExchange graph break) -> W=1 references below are TF32 EAGER.

## How the distributed UMA path works (Dynamis, read 23:10-23:15)
* Launch: `torchrun --nproc_per_node=W` (one rank per GPU, `TorchDistEnv(is_distributed=True)` -> NCCL+gloo PG,
  device cuda:LOCAL_RANK). `Simulator.setup(xyz)` -> SimState partitions (sfc_morton, edge-weighted) ->
  `UMAModel.initialize_buffers(partition_info)` sets up 2 + (num_layers+1) exchangers (pos, type, feat0..feat4).
  Note Simulator's cell = eye * `side_length_angstrom` (NOT read from the xyz) -> must pass the lattice (76 A at 16k).
* One-node exchanger = `GPUDirectExchanger` (default; C++ FeatureExchanger/IPCExchanger): CUDA-IPC / fabric buffers,
  push kernel writes this rank's send rows straight into each peer's ghost region, then
  `cuStreamWriteValue32(own counter, g)` + `cuStreamWaitValue32(peer counters >= g)` with g = HOST-side ++call_counter_.
  Returns `x_buffer.clone()` = [local | ghosts ordered by source rank]. Backward: push ghost grads to owners'
  grad_recv buffers, same counter sync, `index_add_` onto local rows. `PythonNCCLExchanger` (multi-node) =
  all_to_all_single with splits from `.cpu().tolist()` (host sync per push).
* `UMAModel.__call__`: push positions + types (FeaturePushToExchange, autograd) -> x_full = [local | ghost];
  radius_graph_pbc_cuda on all N_full atoms EVERY call; AtomicData with num_local (python int), num_global.
  Backbone (`DistributedESCNMDBackbone.forward`): edges filtered to targets < num_local (sources may be ghosts);
  EDE -> FeaturePushToExchange(feat[-1]) refreshes ghost rows; per layer i: block(x [N_full]) (scatter output rows for
  ghosts = 0 messages, but residual/FFN still computed on ghost rows = wasted work), balance_channels (sums over
  x[:num_local], all_reduce, natoms = num_global), then FeaturePushToExchange(feat[i]) overwrites ghost rows with the
  owners' values. MoLE: global mean composition via all_reduce over local atoms (cached). Head: MaskedHeadWrapper
  energy = sum over local atoms only; forces = -dE_local/d(pos_full) (autograd goes through every
  FeaturePushToExchange.backward = reverse halo push) -> ghost forces pushed back to owners by a dummy
  position-push backward. Element refs: undo_refs then subtract ghost refs. Energy denorm mean only on rank 0.
  Overlap mode (enable_overlap + interior_mask): splits edges by interior / boundary target (not used by default).

## Baseline: stock (non-fused) distributed UMA, TF32 (logs/integb/*.log, script benchmarks/uma_fused/dist_bench.py)
`torchrun --nproc_per_node=W benchmarks/uma_fused/dist_bench.py --system ch4_2k_splited [--settings turbo|tf32eager] --dump x.npz`
(turbo = tf32 + compile + merged MoLE + external graph, GPUDirect exchanger, sfc_morton). ms = median wall per
model call (energy + forces + ghost-force push-back, synchronized), same positions every call. Exchange = cuda-event
time inside all pushes (fwd per layer + autograd bwd + pos/type), INCLUDES waiting for slower peers.
| system | W | settings | N_local / N_ghost (rank0) | E (rank0, local-target) | ms/call | exchange ms (rank0 / rank1) | forces vs W=1 eager |
|---|---|---|---|---|---|---|---|
| 2k | 1 | tf32 eager | 1998 / 0 | 79740 | 71.3 | - | ref |
| 2k | 2 | tf32 eager | 999 / 417 | 42003 | 85.4 | 26.0 / 2.0 | 6.5e-4 rel (energy 1.8e-3 eV) |
| 2k | 2 | turbo | 999 / 417 | 42003 | 46.6 | 7.8 / 3.8 | 6.6e-4 rel (energy 1.4e-2 eV) |
| 16k | 1 | tf32 eager | 16002 / 0 | 580148 | 283.3 | - | ref |
| 16k | 2 | turbo | 8001 / 1160 | 288628 | 88.7 | 5.7 / 1.5 | 8.2e-4 rel (energy 4.7e-2 eV) |
Forces W=2 vs W=1 6.5-8.2e-4 rel = TF32 + atomics noise floor (fairchem run-to-run 7.7e-4 at 2k, NOTES_NPAD) -> the
stock distributed path is correct. Reference single-GPU numbers (int2 e2e, fairchem stock compiled TF32): 2k 21.6 ms,
16k 120.2 ms; fused whole-graph 9.0 / 48.9 ms. => at 2k the stock distributed call (46.6 ms) is 2x SLOWER than one
GPU: host-bound (radius graph + python + dynamo graph breaks at every FeaturePushToExchange + .item() syncs); the
pure exchange time is small (sub-ms per push when peers are balanced; feat4.fwd 1-3 ms = waiting for the slower rank).
A recompile still happens inside the timed loop (max 0.5-0.9 s once) despite warm-up -> dynamic-shape guards.
| 2k | 3 | turbo | 666 / 467 (r1: 787 ghosts) | 26552 | 43.8 | 11.2 / 2.5 / 2.6 | 6.5e-4 rel (energy 1.0e-2 eV) |
| 16k | 3 | turbo | 5334 / 1402 (r1: 2340) | 184912 | 68.7 | 4.3 / 2.7 / 2.9 | 8.4e-4 rel (energy 1.9e-2 eV) |
Scaling of the stock path at 16k: 1 GPU fairchem compiled 120 ms -> W=2 88.7 -> W=3 68.7 ms (host overhead ~40 ms
floor, see 2k: 46.6 / 43.8 ms). Ghost fraction: 2k W=3 ~70-120 % of N_local (!), 16k W=3 26-44 %.

## Capturability of the halo exchange (23:28, `benchmarks/uma_fused/dist_capture_test.py`, logs/integb/capture_W2.log)
Test: 2 ranks, 2k partition, F = 1152; capture ONE forward push in a CUDA graph on every rank, last rank sleeps
(torch.cuda._sleep 2e8 cycles) inside its graph before pushing; replay 6x with new inputs, compare ghost rows with an
eager push of the same input.
* GPUDirectExchanger: capture SUCCEEDS (IPC push kernel / CE memcpys + cuStreamWriteValue32/WaitValue32 are
  capturable), but replays are WRONG: rank 0 max |ghost err| per replay = 0 1 1 1 1 1 (stale ghost rows = previous
  input). Cause: the generation g = host `++call_counter_` is frozen into the captured mem-op nodes -> from the 2nd
  replay on `wait(peer counter >= g)` is already satisfied. (Same for the watchdog slot `g & 1`.)
  Fix options: (a) device-resident generation: tiny kernels `signal` (atomicAdd own gen, st.release.sys to own
  counter word) / `wait` (spin ld.acquire.sys on peers' words until >= own gen) replacing the stream mem-ops;
  (b) per-replay host update of the mem-op node params (cudaGraphExecBatchMemOpNodeSetParams) - fragile;
  (c) torch symmetric memory (below). NCCL exchanger: all_to_all_single is capturable only if the splits are
  host constants (today `.cpu().tolist()` per push = host sync -> not capturable; precompute splits at setup).
* SymmMemExchanger prototype (pure torch ops: buffers from `torch.distributed._symmetric_memory.empty` +
  `rendezvous`, push = index_select + index_copy_ into the peer's buffer view `hdl.get_buffer(peer)`, sync =
  `hdl.barrier(channel=0)` = device-side signal pads): ghost err 0 0 0 0 0 0 on both ranks under replay with the
  delayed peer -> CORRECT and capturable. => a whole-predict CUDA graph across ranks is feasible with a symm-mem (or
  device-generation IPC) exchanger; all ranks must replay their graphs in lockstep (same number of pushes).

## Fused path on 2 GPUs with integ-a's switch (23:30, first run; timing polluted, see v2 table)
`torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_2k_splited --fused` (UMAModel(fused=True),
integ-a snapshot): runs out of the box, NO extra distributed hook needed. Forces vs stock W=2 8.3e-4 rel, vs W=1
eager 8.5e-4 rel (= the usual fused-vs-fairchem 8.3e-4 at 2k), energy -0.12 eV (usual ~0.1 eV at 2k).
!! My first exchange-timing wrapper was traced by dynamo (recompile_limit hit) -> v1 ms numbers above are
pessimistic; wrapper now `torch.compiler.disable` and the ms loop runs with the exchange timer OFF (v2 below).

## Design: fused UMA-s edge blocks in the domain-decomposed path
1. Ghost (halo) atoms are edge SOURCES only. Dynamis already filters edges to local targets (edge_index[1] <
   num_local, boolean mask keeps radius_graph's target grouping) -> the fused packer's node-aligned tiles cover only
   local target segments; sources gather x rows incl. ghosts. Op output = zeros(x.shape[0]) + scatter into target
   rows -> ghost rows of the message are 0 (same as fairchem). Backward: build_csr(src, tgt, N = x.shape[0]) gives dx
   for ALL rows incl. ghost sources -> those flow into FeaturePushToExchange.backward (reverse push, owners index_add).
   Verified: forces W=2 fused vs stock W=2 = 8.3e-4 (fused error level).
   Waste to remove later: norm_2 / FFN / residual (and norm_1 + edge-degree for ghosts) run on ghost rows although the
   next exchange overwrites them (ghost fraction 26-44 % at 16k W=3, 40-120 % at 2k). Only norm_1(x_ghost) is needed
   (sources read normed features) -> compute atom-wise ops on x[:num_local] only (saves ~N_ghost/N_full of the
   atom-wise cost, ~1/3 at 16k W=3).
2. Out rows for ghosts: kept (zeros) because x keeps the [local | ghost] layout the exchanger expects.
3. Per-layer exchange between fused blocks: unchanged. FeaturePushToExchange stays OUTSIDE the custom op (after
   block i + balance_channels); dynamo graph-breaks there anyway (pybind exchanger), so each layer's compiled region
   contains its fused .op (custom op) + atom-wise ops. Autograd order in backward: block i+1 bwd (fused .op bwd) ->
   push_i bwd (reverse halo, lockstep on all ranks) -> block i bwd. No change to the op boundaries needed.
4. Owned-atom mask: today Dynamis uses python-int `num_local` slicing (MaskedHeadWrapper energy of x[:num_local],
   balance_channels sums over x[:num_local] + all_reduce, natoms = num_global; MoLE composition = all_reduce'd mean
   over local atoms, cached once; element refs: undo for all then subtract ghost refs). That is fine for per-op cap
   mode. For a whole-predict graph with atom padding (NPAD) the row layout becomes [local | halo ghosts | pad atoms]
   with N_local / N_ghost changing on every repartition / halo rebuild -> replace the int slicing by a device mask
   `owned[N_cap]` (1 for rows < N_local, 0 for halo ghosts AND pad atoms): energy head * owned (NPAD's
   install_atom_mask with mask = owned), balance_channels index_add weighted by owned + cross-rank sum, element refs
   masked (NPAD torch.where form; Dynamis' "subtract ghost refs" becomes refs * owned). Pad atoms: Z = 1, pos 0, only
   their own far self-loops (NPAD) - must sit AFTER the halo ghosts so the exchanger's [local | ghost] rows stay
   contiguous; exchanger buffers sized at capacity, send/recv index tensors padded to capacity (dummy row).
5. Topology epoch: Dynamis rebuilds the neighbour list in every __call__ -> integ-a's new_topology() bump per call
   (one GPU re-pack shared by all 4 layers, no host sync) also covers halo rebuilds / repartitions (new N_full, new
   exchanger buffers). Capacities (cap mode N_cap/E_cap) must be decided per rank; overflow on ONE rank only
   re-captures that rank's per-op graphs (no collective needed in cap mode, the exchange is outside the op graphs).
6. CUDA graphs: per-op cap mode works distributed today (all fused runs use it). Whole-predict graph needs
   (a) a replay-safe exchanger: GPUDirect is NOT (frozen host generation counter, measured stale ghosts),
       SymmMemExchanger (new, `dynamis_model/comm/symm_exchanger.py`) is (pure torch ops + symm-mem barrier);
   (b) no host syncs inside: `.item()` on num_local, `batch.max().item()`, boolean-mask edge filtering (nonzero),
       PythonNCCL `.tolist()` splits, radius graph (data-dependent E) -> neighbour list must move OUT of the graph
       (as in GraphedPredict: edges padded to E_cap, filtered to local targets BEFORE the graph, padding self-loops on
       pad atoms / local atoms only, never on halo ghosts) or become a fixed-capacity Verlet list (cutoff + skin, the
       halo already has a 0.5 A ghost buffer) with masked (envelope 0) edges;
   (c) balance_channels all_reduce (4 layers x [1,3] floats) inside the graph: NCCL all_reduce capture or a
       symm-mem reduction (write partial to every peer + barrier + fixed-order local sum = deterministic);
   (d) collective re-capture: every rank must replay the same graph sequence (same number of barriers); an
       E/N-capacity overflow on any rank -> all ranks re-capture together (1-int all_reduce of the overflow flag per
       step, or capacities chosen generously and checked only at halo rebuild / repartition, which are collective).

## !! 23:41 GPU change (coordinator): integ-b now has GPUs 1 and 2 ONLY (2-rank runs only); GPU 3 reassigned.
The last 3-GPU run (v2_stock_16k_W3, started 23:39) was allowed to finish; v2_fused_16k_W3 was cancelled (batch2 driver
killed). `wt_env.sh` still exports CUDA_VISIBLE_DEVICES=1,2,3 -> successors: `export CUDA_VISIBLE_DEVICES=1,2` and
use flock gpu1/gpu2 locks only. No more W=3 runs this session.

## v2 table (23:31-23:43, exchange timer OFF in the ms loop, torch.compiler.disable'd wrapper; logs/integb/v2_*.log)
TF32 + compile + merged MoLE, GPUDirect exchanger, sfc_morton; fused = UMAModel(fused=True) per-op cap mode.
ms = median wall per UMAModel.__call__ (sync'd); exchange = rank-0 time inside pushes (incl. waiting for peers).
| system | W | stock ms | fused ms | speedup | exch. stock / fused (r0) | fused vs stock forces | fused vs W=1 eager | stock vs W=1 eager |
|---|---|---|---|---|---|---|---|---|
| 2k | 2 | 39.9 | 39.8 | 1.00 | 7.9 / 11.9 | 6.9e-4 (E -0.12 eV) | 8.4e-4 | 6.6e-4 |
| 2k | 3 | 42.2 | 43.5 | 0.97 | 12.9 / 15.3 | 7.0e-4 (E -0.14 eV) | - | 6.5e-4 |
| 16k | 2 | 87.8 | **55.7** | **1.58** | 4.9 / 6.3 | 8.7e-4 (E -1.16 eV) | 1.04e-3 | 8.2e-4 |
| 16k | 3 | 65.7 | (cancelled, GPU 3 gone) | | 4.2 / - | | | 8.4e-4 |
Reference single GPU: fairchem compiled 21.6 (2k) / 120.2 (16k); int2 fused whole-graph 9.0 / 48.9; integ-a's
UMAModel.__call__ W=1: stock 28.4, fused-graph 15.3 ms (2k).
* Correctness: fused distributed == fused error level everywhere (2k 8.4e-4, 16k 1.04e-3 vs W=1 eager; energy
  -0.12 / -1.1 eV = the usual FP16-operand offset); stock distributed vs W=1 = run-to-run TF32 noise.
* 2k: ~40 ms per call for BOTH -> entirely host-bound (GPU work per rank is a few ms). 16k W=2: fused saves 32 ms
  (88 -> 56) = GPU-bound part. Stock 16k W=3 65.7 ms (W=2 87.8, W=1 fairchem 120).
* Exchange share is small vs the host overhead; rank 0 always shows more exchange time (= it waits for the others).

## SymmMemExchanger in the full model (23:44, logs/integb/v3_stock_symm_2k_W2.log)
`dist_bench.py --exchanger symm` (stock, 2k, W=2): forces vs GPUDirect run 4.0e-4 rel, vs W=1 eager 6.5e-4 (noise
level) -> forward AND backward (reverse ghost-grad push + index_add) correct. 36.9 ms/call vs 39.9 (GPUDirect);
per-layer feature push 0.21-0.32 ms vs 0.71-0.86 (GPUDirect; incl. peer wait), backward push 0.04 ms vs 0.4.

## Whole-call CUDA graph, distributed (23:45-, `dist_bench.py --fused --graph --exchanger symm`)
Changes in this worktree (on top of integ-a's uma.py snapshot 23:42 - re-copying integ-a's uma.py clobbers them!):
* `UMAModel.__call__`: if num_local < num_atoms and (fused_graph or env DYNAMIS_PREFILTER_EDGES=1): drop ghost-target
  edges eagerly before predict and set data["edges_local_only"] = 1; `DistributedESCNMDBackbone.forward` then skips its
  boolean-mask filter (nonzero = host sync, not capturable) and treats the edges as local.
* integ-a's `graphed_uma_call` / GraphedPredict pads with self-loops that may land on halo-ghost rows (envelope 0 ->
  exact zero messages into ghost rows, harmless).
* Attempt 1: ran through warm-ups + capture, then `CUDA error: invalid argument` at the next eager push. CUDA_LOG_FILE:
  "cuEventQuery/cuEventSynchronize: Event is not valid ... graph capture that is no longer running" = Dynamis' C++
  `Timer` (Where.Device in FeaturePushToExchange) records events DURING the capture and later queries them.
  -> whole-call graph needs `Timer.set_level(Level.Off)` (or a capture-aware Timer: skip device records while
  `torch.cuda.is_current_stream_capturing()`). dist_bench --graph now sets Level.Off.
* cProfile of the per-op fused path (2k W=2, symm): no single python hot spot; host time is spread over dynamo frame
  entry/guards (~20 ms/call cumulative in eval_frame), aot-autograd wrappers, ~80 inductor triton launches/call,
  FeaturePushToExchange (Timer + autograd) and balance_channels (dist_nn.all_reduce x4 + its backward).
* Attempt 2 (23:50, Timer off): **WORKS**. 2k W=2, fused + whole-call graph (integ-a's graphed_uma_call, pad 1.01) +
  SymmMemExchanger: **14.2 ms/call** (per-op fused 39.8, stock 39.9 -> 2.8x), first call 50 s.
  Forces vs per-op fused W=2 7.7e-4, vs stock W=2 8.4e-4, vs W=1 eager 8.4e-4 (energy -0.10 eV) = fused error level.
  (logs/integb/v3_fusedgraph_symm_2k_W2.log). Inside the graph: 5 feature pushes fwd + 5 bwd (symm-mem barrier),
  4 balance_channels NCCL all_reduces fwd + bwd (NCCL captured fine), MaskedHeadWrapper int num_local slicing (static
  per capture: the GraphedPredict key must include num_local / the partition -> re-capture on repartition).
  Outside: position/type pushes, radius graph, ghost-target edge filter, graph input copies, ghost-force push-back.
* Collective alignment on re-capture: GraphedPredict re-captures per rank (E > E_cap or N change on THAT rank). The
  fast path (no warm-up: capture executes nothing, then 1 replay) and the slow path with warmup_recapture=1 (1 eager
  run, no replay) both execute exactly ONE predict -> same collective sequence as a peer that just replays. Keep it
  that way (warmup_recapture must stay 1; the first capture uses warmup_first=2 on ALL ranks at the same call).
  A GPUDirect exchanger inside the graph would replay with stale ghosts (frozen generation) -> symm required.
* Exit hang (graph path only): after printing + dumping, the whole-call-graph run hung in the final
  dist.barrier()/destroy_process_group() (per-op symm runs exit fine). Not investigated (symm-mem / captured-NCCL
  teardown?); dist_bench now hard-exits (os._exit(0)) after the dump. A real MD driver must care about teardown.

## v4 (23:57-00:01) neighbour-list changes through the distributed whole-call graph (`--perturb 0.05`)
After timing: 3 rounds of displacing every atom by 0.05*N(0,1) A (seeded per global vertex id, halo kept), model
called twice per round (new radius graph each call); dump = last call. 2k W=2, SymmMemExchanger:
| path | perturbed-call ms | ms/call (static) | forces vs stock (same perturbation) |
|---|---|---|---|
| stock | 37.1-38.6 | 37.9 | ref |
| fused per-op | 42.0-48.9 | 42.8 | 2.7e-4 rel (max 5.2e-2 eV/A) |
| fused whole-call graph | 13.3-14.2 (no re-capture: in-place re-pack + replay) | 14.0 | 2.6e-4 rel (max 3.7e-2); vs per-op fused 2.0e-4 |
(relative errors are lower than before because the perturbed configuration has much larger forces.)
=> the distributed whole-call graph is correct across neighbour-list changes within E_cap, with the per-layer halo
exchange (symm) and the NCCL all_reduces replayed inside the graph.
16k W=2 (00:01-00:04, SymmMemExchanger): whole-call graph **41.4 ms/call** (first call 57 s), per-op fused 54.1 ms
(GPUDirect per-op 55.7), stock (GPUDirect) 87.8. Graph forces vs stock W=2 1.04e-3, vs W=1 eager 1.05e-3 (energy
-1.19 eV) = fused error level; per-op symm vs per-op GPUDirect 5.9e-4 (noise). 1-GPU fused whole graph (int2 e2e) 48.9 ms
-> W=2 is only 1.18x faster: per rank ~50 % of the edges (288k) + 14 % ghost rows -> ~25-28 ms GPU expected; the rest
is host work outside the graph (not profiled yet).
* Negative control (00:05, logs/integb/v5_fg_gpudirect_2k_pert.log): whole-call graph with the GPUDirect exchanger,
  same perturbation test: forces still OK (vs symm graph 1.4e-4, vs stock 2.8e-4), 14.2 ms. The stale-ghost race
  needs a peer that is late at the push; with balanced ranks + per-call sync it did not show here. It is real
  (dist_capture_test with an injected in-graph delay: stale ghosts from replay 2 on) -> do not ship GPUDirect in graphs.

## v5 (00:05-00:10) where the 16k W=2 whole-call time goes (`--breakdown`: synced wall per section, rank 0)
| 16k W=2 graph, symm | ms/call | graphed_call | radius_graph | pos+type push | ghost-force push-back | rest (python, AtomicData, filter) |
|---|---|---|---|---|---|---|
| per-call new topology (normal) | 42.2 | 37.8 | 1.7 | 0.8 | 0.2 | ~2.4 |
| `--static-topo` (no epoch bump: no re-pack / pad_edges) | 38.5 | 34.7 | 1.7 | 0.7 | 0.2 | ~2.3 |
* GPU re-pack + edge padding per call ~3 ms at 16k/2 (Dynamis rebuilds the neighbour list every call). A Verlet list
  (cutoff + skin, rebuilt only when the drift watchdog trips) would remove radius graph + re-pack from most steps.
* The graph body itself is ~34.7 ms per rank vs 48.9 ms for the whole 16k system on 1 GPU (static topology) -> 1.4x
  for 2 GPUs. Halo pushes are cheap (per-op symm run: 0.06-0.13 ms per layer push when balanced; the 1.4-1.9 ms
  feat3.back/feat4.fwd entries are waits for the peer), so the gap is compute: atom-wise work on all N_full = 9161 rows
  (57 % of 16002; ghosts = 14 % of them), fixed per-launch / per-layer costs that do not halve, and peer waits at the 10
  in-graph barriers + 8 all_reduces (load imbalance: rank 1 has 1 % more edges). Next: skip atom-wise ops on ghost
  rows; measure in-graph wait (clock64 probes or per-rank solo timing of the same graph without peers).
| 2k W=2 graph, symm, `--static-topo` | 11.6 | 7.9 (r1 7.5) | 1.5 | 0.7 | 0.2 | ~2.2 |
(2k normal per-call topology: 14.0 ms.) At 2k the graph body is only 7.9 ms; host work outside the graph is ~4 ms of
11.6 -> per-step costs outside the graph matter as much as kernels at this size.

## Files (this worktree)
* `dynamis_model/src/dynamis_model/nnp/uma.py` = integ-a's version (23:42 snapshot) + integ-b edge
  pre-filter (`edges_local_only`, active with fused_graph or DYNAMIS_PREFILTER_EDGES=1). Backup of the original stock
  file: `nnp/.uma_pre_integ_b_backup.py` (has only my tf32 one-liner).
* `dynamis_model/src/dynamis_model/nnp/uma_fused/dynamis_fused.py` = integ-a's copy (unchanged).
* NEW `dynamis_model/src/dynamis_model/comm/symm_exchanger.py` (SymmMemExchanger; pass `exchanger=SymmMemExchanger` to
  UMAModel). Limitations: single node only (torch symm mem / NVLink P2P), buffers sized exactly at setup (re-created by
  initialize_buffers on every repartition / halo rebuild -> new addresses -> whole-call graph must re-capture then),
  fp32 features only.
* NEW `benchmarks/uma_fused/dist_bench.py` (all distributed numbers here), `benchmarks/uma_fused/dist_capture_test.py`.
* logs: `logs/integb/*.log|npz` (v2 = valid timing table, v1 = stock_/eager_ files: forces valid, turbo ms polluted).

## Next steps (for a successor)
1. Make Dynamis' Timer capture-aware (skip device records while capturing) instead of Level.Off.
2. GraphedPredict key += (num_local, partition epoch); call graph invalidation from Simulator.sync_and_repartition /
   rebuild_halo (exchanger buffers re-allocated there); keep re-capture collective-aligned (warmup_recapture = 1).
3. Capacity-padded SymmMemExchanger (fixed buffers + device index tensors padded to capacity with a dump row) so halo
   rebuilds do not force re-capture; combine with NPAD atom padding: rows [local | halo ghosts | pad atoms], owned mask.
4. Skip atom-wise ops (norm_2/FFN/residual) on ghost rows; keep norm_1 for ghosts (they are sources).
5. Verlet neighbour list (cutoff + skin, rebuilt with the halo) to drop radius graph + re-pack from most steps.
6. Investigate the exit hang after graph runs; run a real NVE MD (Simulator.run) with the distributed graph path,
   W=3+ when GPUs allow.
