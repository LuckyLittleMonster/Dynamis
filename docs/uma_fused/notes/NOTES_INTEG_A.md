# NOTES_INTEG_A — fused UMA-s edge blocks inside Dynamis' own UMAModel (single GPU)

integ-a agent, 2026-11-24 23:10- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/integ-a` (copy of int2), GPU 0, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/integ-a/wt_env.sh`. Job 237442 ends 01:07 UTC.

## TL;DR (00:05 UTC 11-25)
* Dynamis' own `UMAModel` (DistributedESCNMDBackbone) now runs the fused UMA-s path behind an opt-in switch
  (`fused=True` / `DYNAMIS_UMA_FUSED=1`, optional whole-call CUDA graph `fused_graph=True` / `DYNAMIS_UMA_FUSED_GRAPH=1`).
  Default off; stock path unchanged numerically (but see the compat + host-overhead fixes below, which also apply to it).
* 1 GPU, CH4, TF32 compiled, both models with identical settings, same process / same state, final numbers:
| | 2k stock | 2k fused per-op | 2k fused graph | 16k stock | 16k fused per-op | 16k fused graph |
|---|---|---|---|---|---|---|
| UMAModel.__call__ ms | 24.5-24.8 | 20.0 | **13.0-14.2** | 123.8-124.3 | 58.4 | **55.9** |
| Simulator.step ms (bench) | 24.3-24.9 | 23.5 | **13.6-13.7** | 123.9-125.4 | 58.3 | **55.4** |
| NVE step ms median (MD loop) | 23.80 | 19.77 | **13.24** | 124.22 | — | **56.00** |
| energy diff vs stock | — | 0.077 eV (3.8e-8) | 0.08-0.12 eV (4-6e-8) | — | 1.14 eV (6.9e-8) | 1.18 eV (7.2e-8) |
| forces rel / max abs vs stock | (run-to-run 6.4e-4) | 8.4e-4 / 4.6e-3 | 8.1-8.3e-4 / 4.1-5.4e-3 | (8.3e-4) | 1.05e-3 / 6.5e-3 | 1.06e-3 / 5.4e-3 |
  NVE (Verlet 0.5 fs, nbr list rebuilt every step, 298 K MB start): 2k 2000 steps Etot drift stock +0.097/+0.116 eV,
  fused per-op +0.121/+0.066, fused graph +0.035/+0.089 eV; Etot std 0.042 / 0.044 / 0.044-0.046 eV (|Etot| 2.06e6 eV).
  16k 300 steps: drift stock +1.23, fused graph +1.58 eV; std 0.55 / 0.61 eV. => fused conserves energy like stock.
  No recompiles (dynamo frame counts constant from step 20 on), no op re-allocation / cute recompile (cap gen 0), one
  GPU re-pack per predict; whole-call graph re-captures only when E outgrows E_cap (2k: 2 in 2000 steps, 16k: 1 in 300,
  ~20-40 ms each without warm-up).
* Bugs found on the way: fairchem 2.22 incompatibility of the stock Dynamis backbone (fixed), CH4 xyz velocities read
  10x too large by TrajectoryReader (worked around in the driver), Timer(Where.Device) events inside a CUDA-graph
  capture -> cudaErrorInvalidValue (fixed for W = 1, open for W > 1).

## Files (all in this worktree)
* `dynamis_model/src/dynamis_model/nnp/uma.py` — switch + compat + host-overhead fixes (backup of the original:
  `dynamis_model/src/dynamis_model/nnp/.uma_pre_integ_a_backup.py`; `diff -u` the two to see every change).
* `dynamis_model/src/dynamis_model/nnp/uma_fused/dynamis_fused.py` (new) — `fused_inference_settings`, `new_topology`,
  `enable_fused`, `graphed_uma_call` (GraphedPredict subclass).
* `dynamis_model/tests/test_uma_fused_single_gpu.py` (new) — 1-GPU pytest (I14).
* `benchmarks/uma_fused/dynamis_md.py` (new) — driver: `--compare --bench N [--graph] [--cprof] [--trace]`,
  `--md stock|fused|fused-graph --steps N [--out x.npz]`. `run_integ_a.sh <tag> "<args>" ...` = sequential runs under the
  gpu0 lock, logs `logs/ia_<tag>_<i>.log`.
* Unchanged library files (fused_block*, graphed_predict.py, fairchem_patches.py, ...).

## API (for integ-b; stable — read this first)
* Switch: `UMAModel(..., fused=True)` or env `DYNAMIS_UMA_FUSED=1` (constructor arg wins; default off).
  With fused on, the inference settings are forced to TF32 (`tf32=True`, `merge_mole=True`,
  `activation_checkpointing=False`, `external_graph_gen=True`; compile kept as given, "default" = compiled).
  external_graph_gen=True matters: with Dynamis' default settings (False) fairchem sets otf_graph and the backbone
  regenerates its own neighbour list, ignoring the one UMAModel.__call__ builds (and its edge order is not guaranteed
  grouped by target). All benchmarks here use the same forced settings for the stock model.
  `enable_fused` is idempotent; the fused block objects are in `backbone._dynamis_fused`.
* Patching happens in `UMAModel.predict` right after fairchem's `_lazy_init` (MOLE merge creates a NEW
  backbone instance, so it cannot be done in `__init__`), before the first compiled call:
  `dynamis_model.nnp.uma_fused.dynamis_fused.enable_fused(backbone, ...)` patches in place
  * every `blocks[i].edge_wise.forward` -> `FusedEdgeBlockRad` (radial fc3 folded; env `RAD_FOLD=0` -> `FusedEdgeBlockV3`)
    in `cuda_graph="cap"` mode; `.op` (custom op) while dynamo traces, `.apply` (autograd.Function) in eager.
    The replacement ignores `scatter_target` / `node_offset` / `gp_ctx`: targets are `edge_index[1]`, which must be
    LOCAL row indices of x (Dynamis' backbone already filters edges to local targets) and the edge list must be
    grouped by target (contiguous segments; radius_graph_pbc_cuda output + boolean-mask filtering keeps that).
    Output rows of non-target (ghost) nodes are 0, same as fairchem's scatter.
  * fairchem patches: EDE fused scatter, RMSNorm-SH, SpectralAtomwise 2-D gate GEMM, unified radial MLP -> hidden h.
* Topology epoch: Dynamis rebuilds the neighbour list in EVERY `UMAModel.__call__` (radius_graph_pbc_cuda), so
  `__call__` calls `dynamis_fused.new_topology()` right after building edge_index (bumps
  `fused_block.set_topology_epoch`); all 4 layers of one predict then share one GPU re-pack, no host sync.
  Anyone else building a new edge_index for the fused path must call `new_topology()` too
  (or `set_topology_epoch(None)` = identity/content check per call).
* Compat (fairchem 2.22 installed, Dynamis written for 2.16): DistributedESCNMDBackbone now passes
  `scatter_target` (local edge targets) instead of `node_offset` when the installed fairchem's block signature
  has it; `tf32_context_manager(bool)`.
* Whole-call CUDA graph (stretch goal, works): `UMAModel(..., fused=True, fused_graph=True)` or env
  `DYNAMIS_UMA_FUSED_GRAPH=1` (+ `DYNAMIS_UMA_GRAPH_PAD`, default 1.01). `__call__` then runs
  `dynamis_fused.graphed_uma_call(self)` = `graphed_predict.GraphedPredict` subclass over UMAModel's own
  `_run_inference` (Dynamis backbone + MaskedHeadWrapper + ghost refs): edges padded to E_cap with zero-contribution
  self-loops, new list per step = in-place GPU re-pack + replay; re-capture only if E > E_cap or N / keys change
  (=> for W > 1 every halo change of N re-captures unless atoms are padded too: GraphedPredict(pad_atoms=...) exists
  for fairchem's head but is NOT wired for MaskedHeadWrapper / num_local yet).
* Backbone changes that apply to stock too (exact, no numerical change):
  1. `local_dest_mask` boolean indexing skipped when all targets are already local (edges filtered above, or
     num_local >= N): it was always all-True, cost a nonzero host sync per call and blocked graph capture.
  2. `balance_channels_batched`: all_reduce only if world_size > 1 (a 1-rank NCCL all_reduce inside the compiled
     model per layer: graph break + NCCL launch). 1+2 took stock 2k from 41.8 to 28.4 ms per call.
  (For W > 1 the first filter `edge_index[:, mask]` still syncs; better to filter in __call__ / radius graph.)

## Status / log
* 23:10 start; reading uma.py, simulator.py, e2e_forces.py, fused_block*.py.
* Compat fixes needed even for the STOCK path with the installed fairchem 2.22 (Dynamis targets 2.16):
  `blocks[i](..., node_offset=data["gp_node_offset"])` -> TypeError / KeyError (2.22 blocks take scatter_target,
  data has no gp_node_offset); `edge_degree_embedding(x, x_edge, edge_index, wiv, gp_node_offset)` -> 2.22 takes
  (x, x_edge, scatter_target, wiv); `tf32_context_manager()` -> needs the bool. Fixed version-agnostically in uma.py
  (`_FC_SCATTER_TARGET` = signature check). Backup of the original: `dynamis_model/src/dynamis_model/nnp/.uma_pre_integ_a_backup.py`.
* Driver: `benchmarks/uma_fused/dynamis_md.py` (Simulator from the CH4 xyz, W=1 real singleton process group,
  Verlet, cutoff 6, cell from the xyz lattice; settings for BOTH models: TF32, compile, merge_mole,
  external_graph_gen=True, i.e. both use the neighbour list UMAModel.__call__ builds).

## Experiments
### I1 (23:15-23:22) 2k compare + bench, per-op cap mode (logs/ia_cmp_2k.log; uma.py before the mask/all_reduce edit)
`python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --compare --bench 20`
* first call: stock 49.0 s (compile), fused 53.6 s (compile + K2/K0r cute.compile + captures).
* energy: stock -2060595.2653 eV, fused -2060595.3822, diff 0.117 eV (5.7e-8 rel, 0.059 meV/atom); stock run-to-run 1.5e-3 eV.
* forces fused vs stock rel 8.44e-4, max abs 4.69e-3 eV/A (|F| rms 0.84); run-to-run stock 6.43e-4, fused 8.07e-4
  (= e2e_forces numbers: 8.3e-4 vs fairchem).
* UMAModel.__call__ median: stock 41.79 ms, fused 34.17 ms; Simulator.step (Verlet): stock 45.33, fused 35.33 ms.
  => Dynamis' own call path costs ~20 ms more than fairchem predict (e2e: 21.6 / 14-15 ms): host-side overhead
  (radius graph + syncs + AtomicData validate + boolean masks), to be profiled.
* cap stats after 48 calls: gen 0 (no re-allocation / recompile / recapture), upd 48 (one GPU re-pack per call).

### I2 (23:23-23:30) 2k compare + bench, fused with whole-call graph, uma.py with mask / all_reduce edit (logs/ia_cmp_2k_graph.log)
`... dynamis_md.py --system ch4_2k_splited --compare --bench 20 --graph`
* first call: stock 28.1 s, fused-graph 74.7 s (compile + kernels + 2 warm-ups + capture).
* energy diff fused vs stock 0.094 eV (4.6e-8 rel, 0.047 meV/atom); stock run-to-run 8.8e-3 eV.
* forces rel 8.10e-4, max abs 4.95e-3 eV/A; run-to-run stock 6.40e-4, fused-graph 7.77e-4.
* UMAModel.__call__ median: **stock 28.39 ms, fused-graph 15.28 ms (1.86x)**; Simulator.step: stock 27.66, fused-graph 15.70.
* cap gen 0 (no recapture/recompile), upd 49.

### Data issue: CH4 xyz velocities
The CH4 xyz files carry ASE `momenta` (amu*A/ase_time). Dynamis' `TrajectoryReader` (trajectory_reader.cpp:503) divides by
the mass but does not convert ASE time units (1 ase_time = 10.18 fs) -> velocities 10.18x too large (Ekin 35.8 keV
at 2k; even ASE reads them as 1379 K, not the T_K=298 in the header). The driver now replaces them with Maxwell-Boltzmann
velocities at 298 K (seed 1234, zero net momentum; env MD_TEMP_K). Not fixed in the reader (main checkout's .so).
(The first MD attempt with the bad velocities: logs/ia_md2k_1.log.)

### I3 (23:26-23:33) NVE 2k, Verlet dt 0.5 fs, 2000 steps, 298 K MB start (logs/ia_md2kb_{2,3}.log, npz alongside)
Neighbour list rebuilt EVERY step (UMAModel.__call__); positions start from the xyz (not equilibrated: T rises
288 -> ~508 K as Epot converts).
| | stock (TF32 compiled) | fused per-op cap |
|---|---|---|
| Etot(end) - Etot(0) | +0.116 eV (0.058 meV/atom) | +0.121 eV (0.060 meV/atom) |
| linear slope | +0.013 eV / 1000 steps | -0.011 eV / 1000 steps |
| Etot std (detrended) / max-min | 0.0416 (0.0409) / 0.271 eV | 0.0442 (0.0437) / 0.328 eV |
| Epot std, T mean | 12.0 eV, 438.5 K | 12.2 eV, 439.1 K |
| step ms median / mean / p99 / max (steps 20+) | 28.34 / 28.59 / 32.7 / 36.8 | 27.20 / 27.92 / 37.4 / 42.3 |
| first step (compile) | 26.7 s | 37.1 s |
| dynamo frames step 20 -> end | 94 -> 94 (no recompile) | 60 -> 60 (no recompile) |
| fused cap gen / upd | — | gen 0 -> 0 (no realloc / recapture / cute recompile), upd 22 -> 2001 (1 GPU re-pack per predict) |
=> Energy conservation of the fused path = stock (both at the TF32 noise level: |drift| 0.12 eV / 2000 steps, std
0.04 eV, on |Etot| 2.06e6 eV). Per-op fused is NOT faster per MD step in Dynamis (27.2 vs 28.3 ms): host-bound.

### I4 (23:24-23:42) whole-call graph crashed in MD (cudaErrorInvalidValue at the 3rd call) — found + fixed
In `--compare/--bench` the fused model never got `initialize_buffers` (the Simulator was built with the stock
model) -> backbone `_feature_exchangers` empty -> worked. In MD (Simulator owns the fused model) the backbone ran
`FeaturePushToExchange` per layer INSIDE the CUDA-graph capture; its forward/backward start/stop Dynamis' C++
`Timer` with `Where.Device` (CUDA events) -> events recorded inside a capture, later processed by the Timer ->
`CUDA error: invalid argument` (surfaced at the next host-side FeaturePushToExchange in __call__, also with
CUDA_LAUNCH_BLOCKING=1). Fix (uma.py `_needs_exchange()`): skip the backbone feature exchange on a single rank
(exchangers are identities there anyway). **For W > 1 (integ-b): any FeaturePushToExchange / Timer(Where.Device)
inside a captured region must be made capture-safe (no Timer events while `torch.cuda.is_current_stream_capturing()`).**
The bench driver now calls `fused.initialize_buffers(...)` too.
Also: `UMAModel.__call__` ran `self.predictor.move_to_device()` (walks all modules' `_apply`) EVERY call: ~4 ms host
time per call at 2k (cProfile) -> now once.

### cProfile 2k ungraphed (logs/ia_md2kb_4.log, before the move_to_device fix), 5 calls
stock (31.1 ms/call in that run): top tottime = FeaturePushToExchange.backward 112 ms / 30 calls (= waiting for the GPU:
the dummy backward is the first sync point), torch.mm 13 ms, radius_graph_pbc 9 ms (1.8 ms/call incl. its sync),
module._apply 21 ms cum (move_to_device). fused ungraphed: 24.54 ms/call (vs stock 31.10; was 34 before the mask
edit), Simulator.step 31.1 vs 32.9.

### I5 (23:43-23:46) NVE 2k fused WHOLE-CALL GRAPH, same protocol as I3 (logs/ia_md2kc_1.log, logs/ia_md2k_fg.npz)
`DYNAMIS... python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --md fused-graph --steps 2000`
* Etot(end)-Etot(0) **+0.035 eV** (0.018 meV/atom), slope -0.020 eV/1000 steps, std 0.0455 (detrended 0.0440),
  max-min 0.325 eV; Epot std 12.25 eV; T mean 439.3 K (288.5 -> 510.7) — same as stock / per-op (I3).
* **step time median 13.87 ms** (mean 14.12, p99 16.1) vs stock 28.34 (2.04x) and per-op fused 27.20; first step 37.9 s.
* 2 steps > 2x median (1791, 1903: 37 ms) — presumably whole-graph re-captures when E grew past E_cap = 1.01 E0
  (capture counts logged from the next run on); dynamo frames 30 -> 30 (no recompile), cap gen 0 (no op realloc),
  upd 1 per predict.

### I6 (23:44-23:48) 2k compare + bench after the I4 fixes (logs/ia_md2kc_2.log graph + cProfile, ia_md2kc_3.log per-op)
| 2k, ms (median of 30) | stock TF32 compiled | fused per-op cap | fused whole-call graph |
|---|---|---|---|
| UMAModel.__call__ | 25.81 / 25.72 | 19.99 | **15.14** |
| Simulator.step (Verlet, 1 predict) | 26.25 / 25.75 | 23.53 (mean 24.8, noisy) | **15.24** |
| energy vs stock | — | 0.077 eV (3.8e-8 rel) | 0.084 eV (4.1e-8 rel) |
| forces vs stock rel / max abs | (run-to-run 6.3e-4) | 8.38e-4 / 4.6e-3 eV/A | 8.29e-4 / 5.4e-3 eV/A |
(stock 25.7 ms now, was 41.8 in I1: mask + all_reduce + move_to_device fixes; fairchem's own predict in e2e_forces is
21.6, so Dynamis' call path still adds ~4 ms: radius graph, AtomicData, exchange autograd shell.)
cProfile of the graphed fused call (5 calls, 76 ms): radius_graph_pbc_cuda 31 ms cum (incl. waiting for the previous
replay at its host sync), main_model.eval() -> module.train() 10 ms (2 ms/call -> now only if training), pad_edges 7 ms,
GPU topology update 8 ms, everything else small => ~GPU-bound + ~2-3 ms host. eval fix not yet measured at 2k.

### I7 (23:47-23:52) 16k compare + bench, fused whole-call graph (logs/ia_c16k_1.log; incl. eval-once fix)
* first call: stock 54.5 s, fused-graph 53.9 s.
* energy: stock -16503600.8797, fused -16503602.0594, diff 1.18 eV (7.2e-8 rel, 0.074 meV/atom); stock run-to-run 0.039 eV.
* forces fused vs stock rel 1.06e-3, max abs 5.43e-3 eV/A (|F| rms 0.643); run-to-run stock 8.4e-4, fused 1.0e-3
  (e2e_forces vs fairchem: 1.05e-3).
* **UMAModel.__call__: stock 124.26 ms, fused-graph 55.85 ms (2.22x); Simulator.step: 125.43 vs 55.41 (2.26x)**
  (e2e_forces whole-graph on fairchem's backbone: 48.9 vs 120.2).
* cap gen 0, upd 49; E_cap 667171, N_cap 18403, 5569 tiles.

### I8 (23:52-23:55) 16k compare + bench, fused per-op cap (logs/ia_c16k_2.log)
energy diff 1.135 eV (6.9e-8 rel); forces rel 1.05e-3, max abs 6.46e-3 (run-to-run stock 8.3e-4, fused 1.0e-3).
**UMAModel.__call__ stock 123.84 / fused per-op 58.42 ms (2.12x); Simulator.step 123.85 / 58.31.** First call 30.6 / 26.4 s
(inductor / cute caches warm).

### I9 (23:55-00:00) NVE 16k, 300 steps, dt 0.5 fs, 298 K MB start (logs/ia_c16k_{3,4}.log)
| 16k | stock | fused whole-call graph |
|---|---|---|
| Etot(end)-Etot(0) | +1.23 eV (0.077 meV/atom) | +1.58 eV (0.099 meV/atom) |
| slope | +0.063 eV/1000 steps | +1.04 eV/1000 steps (300 steps only: dominated by the fluctuation) |
| Etot std (detrended) / max-min | 0.550 / 2.07 eV | 0.612 / 2.66 eV |
| Epot std, T mean | 42.98 eV, 253.4 K | 42.99 eV, 253.4 K |
| step ms median / p99 / max | 124.22 / 125.8 / 261.8 (1 slow step) | **56.00** / 57.7 / 104.0 (2.22x) |
| first step | 32.9 s | 41.1 s |
| recompiles / recaptures | dynamo frames 29 -> 29 | dynamo 30 -> 30; op cap gen 0; whole-graph captures 2 (initial + 1 when E > E_cap = 1.01 E0: warm-up 5 ms, capture 41, instantiate 2.4, replay 48.5 ms) |
Both runs: |Etot| 1.65e7 eV, fluctuations 3-4e-8 relative; fused within ~10 % of stock in both drift and std.

### I10 (23:55-23:58) 2k after all fixes (eval-once etc.): NVE fused-graph + bench (logs/ia_md2kd_{1,2}.log)
* NVE 2000 steps fused-graph: drift +0.089 eV, slope -0.013 eV/1000 steps, std 0.0442 (detrended 0.0436), max-min 0.31 eV;
  **step 13.24 ms median** (mean 13.34, p99 14.2); whole-graph captures 3 = initial + 2 re-captures (steps 1774, 1898:
  E grew past E_cap as the unequilibrated system heats up 288 -> 505 K; re-capture without warm-up: capture 17.9 ms,
  instantiate 1.1, replay 8.6 -> one ~35 ms step each); dynamo 30 -> 30, op cap gen 0.
  Use `DYNAMIS_UMA_GRAPH_PAD=1.03` or so for runs that start far from equilibrium (each re-capture costs ~1-2 steps).
* Bench (30 calls): **UMAModel.__call__ stock 24.75 / fused-graph 14.15 ms (1.75x); Simulator.step 24.94 / 13.66 (1.83x)**;
  energy diff 0.116 eV (5.6e-8 rel), forces rel 8.19e-4 (max abs 4.95e-3; run-to-run stock 6.4e-4, fused 7.7e-4).

### I11 (23:59-00:01) 2k bench + torch.profiler traces (logs/ia_tr2k_1.log, logs/ia_trace_{stock,fused}_graph_ch4_2k_splited.json)
* bench (10 calls): UMAModel.__call__ stock 24.54 / fused-graph **13.00 ms**; Simulator.step 24.25 / 13.63.
* GPU busy per call (trace_busy.py, 3 profiled calls): **stock 17.9 ms** (wall 24.5 -> ~6.6 ms host gaps: ungraphed compiled
  model, ~700 launches), **fused-graph 9.8 ms** (wall 13.0 -> ~3.2 ms host gaps outside the graph: radius_graph_pbc_cuda's
  host sync for the edge count, AtomicData construction, pad_edges / GPU re-pack launches, exchange autograd shell).
  GPU work outside the graph per call: GPU tile packer `greedy` 0.27 ms, pad_edges scatter_reduce 0.18 ms, radius-graph
  sort ~0.27 ms. Inside the graph = e2e_forces' gp(data) (9.4 ms).
  => remaining 2k overhead vs e2e (9.0-9.4 ms) is Dynamis' per-call neighbour list + host sync; a Verlet skin
  (rebuild every k steps, positions-only update in between) would remove most of it but changes Dynamis' semantics.

## Open issues / notes for integ-b (multi-GPU)
1. **Timer events in captures**: `FeaturePushToExchange.forward/backward` start/stop `Timer(..., Where.Device)` (CUDA events).
   Inside a CUDA-graph capture this breaks the Timer later (cudaErrorInvalidValue, I4). W = 1 now skips the backbone
   exchange; for W > 1 make the Timer no-op while `torch.cuda.is_current_stream_capturing()` (or keep the exchange
   outside the graph = split graphs per layer), and check the IPC/NCCL push itself is capturable.
2. **N changes**: `graphed_uma_call` keys on N (and tensor shapes) -> every halo rebuild that changes the ghost count
   re-captures (~20-40 ms at 2k without warm-up). `GraphedPredict(pad_atoms=...)` (NOTES_NPAD) pads atoms for
   fairchem's head; for Dynamis it would need the mask in `MaskedHeadWrapper` (energy over `[:num_local]` already
   excludes ghosts, but padded ghost atoms must also be excluded from `balance_channels_batched` sums and the ghost
   element-reference subtraction in `_process_outputs`). Not done.
3. **Edge filter sync**: with num_local < N the backbone still does `edge_index[:, edge_index[1] < num_local]`
   (nonzero = host sync, not capturable). Better: filter once in `UMAModel.__call__` right after radius_graph (outside
   any graph) and pass the local-target list plus a flag (e.g. data["edges_local"]) that makes the backbone skip its
   own filter and set `filtered_to_local = True` (then the second mask is skipped too). Not implemented.
4. `new_topology()` must be called after every rebuild of edge_index that the fused blocks will see (UMAModel.__call__
   does it). Edge lists must be grouped by target (radius_graph_pbc_cuda output + boolean-mask filtering keeps it;
   GraphedPredict asserts it at capture; the per-op path checks lazily at the next rebuild).
5. Fused-op outputs for ghost rows are 0 (same as fairchem's scatter). x passed in may include ghosts (N = local+ghost).
6. `wt_env.sh`'s sitecustomize redirects only `dynamis_model`; `dynamis`, `dynamis_integrator`, `dynamis_state` come from
   the main checkout's editable installs (unchanged here).
7. Whole-graph padding headroom `DYNAMIS_UMA_GRAPH_PAD` (default 1.01): runs starting far from equilibrium grow E and
   re-capture a few times; 1.03 avoids that at ~1-2 % more edge work.
8. No 1-GPU UMA test exists in the repo (`test_uma_model.py`, `test_uma_md.py` need >= 2 GPUs); integ-b can run them
   with `DYNAMIS_UMA_FUSED=1` once the multi-GPU path is capture-safe (per-op mode should already work there).
9. Data: CH4 xyz momenta are ASE units; Dynamis' TrajectoryReader converts by mass only (not ase.units.fs) -> 10.18x
   velocities. Driver uses MB velocities at 298 K instead.

### I12 (00:03-00:06) final 2k NVE re-runs with all fixes (logs/ia_tr2k_2.log stock, logs/ia_md2ke_1.log fused per-op)
| 2k, 2000 steps | stock | fused per-op | fused graph (I10) |
|---|---|---|---|
| drift end-start | +0.097 eV | +0.066 eV | +0.089 eV |
| slope eV/1000 steps | +0.006 | -0.027 | -0.013 |
| Etot std (detrended) | 0.0425 (0.0423) | 0.0469 (0.0441) | 0.0442 (0.0436) |
| step ms median / p99 | **23.80** / 25.9 | 19.77 / 27.4 | **13.24** / 14.2 |
| dynamo frames 20 -> end | 29 -> 29 | 29 -> 29 | 30 -> 30 |
Speedup per MD step at 2k: per-op 1.20x, whole-call graph 1.80x; at 16k (I9): graph 2.22x (per-op bench 2.12x).

### I13 (00:05-00:07) 2k NVE fused graph with DYNAMIS_UMA_GRAPH_PAD=1.03 (logs/ia_md2kf_1.log)
drift +0.080 eV, slope -0.003 eV/1000 steps, std 0.0429 eV; step 13.33 ms median (p99 14.1); captures 2 (initial + 1 at
step 1979: E grew > 3 % over the 288 -> 510 K heat-up; re-capture 4 + 20 + 1.6 + 8.6 ms). Padding 3 % costs ~0.1 ms at 2k.

## Status at 00:08 UTC 11-25
Done: switch + integration + compat fixes, 2k/16k accuracy and timing, 2k NVE (stock / per-op / graph) and 16k NVE
(stock / graph), recompile/recapture accounting. Whole-call graph (stretch goal) works at W = 1.
Not done: multi-GPU (integ-b), atom padding for Dynamis' head (open issue 2), pre-filtered local edges (issue 3),
Timer capture-safety (issue 1), a 1-GPU pytest for the switch.

### I14 (00:10-00:15) 1-GPU pytest for the switch — `dynamis_model/tests/test_uma_fused_single_gpu.py` (new), PASSED (86 s)
`DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines python -m pytest dynamis_model/tests/test_uma_fused_single_gpu.py`
CH4 2k, compiled TF32: fused-graph vs stock energy rel < 1e-6, forces rel < 3e-3, 30 Verlet steps Etot range < 1 eV.
Skips without sm_100 / the xyz. Found on the way (both fixed in dynamis_fused.py):
* cap mode supports only the custom-op path: `enable_fused` now always calls `.op` when cuda_graph="cap" (eager too;
  before, an uncompiled model hit `AssertionError: cap mode: use .op` in FusedEdgeBlockRad.apply).
* the whole-call graph needs `compile=True`: eager fairchem does a CPU->GPU copy (dataset embedding) inside the forward,
  which capture rejects -> `graphed_uma_call` asserts compile with an explanation. (Per-op fused works eager.)
