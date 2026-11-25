# NOTES_INTEG_M — multi-GPU agent on the merged integration worktree

Worktree `/mnt/home/hqin1/git/Dynamis-wt/integ` (shared with the validation agent on GPUs 0,3, which only adds tests).
I own library edits. GPUs 1,2 only: `source wt_env_m.sh`. Runs under flock gpu1/gpu2 locks. Job ends 03:20 UTC.
Logs: `logs/integm/` (batch scripts `batch*.sh`, `*.log`, `*.npz`). Pre-edit copies of every file I changed:
`logs/integm/*.pre_m.py`.

## TL;DR (02:35 UTC, session done; no runs active; 2 GPUs = GPUs 1,2, CH4, TF32 compiled, sfc_morton, W=1 refs = tf32 eager after the sign fix)
* Re-check of the merged code (before my changes): fused whole-call graph W=2 2k **13.9 ms/call** (stock 38.4), 16k
  **41.5** (stock 84.5); forces vs W=1 8.5e-4 / 1.04e-3 = fused error level. Per-op fused 44.1 / 57.1.
* Item 1 Timer: FeaturePushToExchange records host-only spans while the stream is capturing (python, active) + same
  check in C++ Timer::start (source only, needs a dynamis_state rebuild). Graph runs with Timer ON work (no CUDA error).
* Item 2 graph key += num_local, UMAModel._buffers_epoch (bumped by initialize_buffers), SymmMemExchanger.generation;
  re-capture decided collectively (gloo 1-int all_reduce MAX per call) -> all ranks re-capture at the same call, one
  executed predict each. Verified: rank-0-only trigger re-captures both ranks; halo rebuild / repartition re-capture;
  forces after A/B/C = stock.
* Item 3 exit hang = destroy_process_group with a live graph holding captured NCCL all_reduces (reproduced). Fix:
  UMAModel.release_graphs() + automatic wrap of dist.destroy_process_group. Clean exit 1.1-1.3 s.
* Item 4 SymmMemExchanger is the default for fused_graph with known W > 1 on one node; GPUDirect refused under graphs
  (RuntimeError; documented why), kept for eager / per-op and W = 1.
* Item 5 node-side work (residual/norm_2/FFN) on owned rows only (default ON, DYNAMIS_LOCAL_ATOMWISE=0 to disable):
  exact; 16k W=2 -0.55 ms graph, -3..-4 ms stock; nothing at 2k (host-bound).
* Kernel profile (R14) found balance_channels' `corrections[batch]` advanced-indexing backward = 6.2 ms per call at
  16k W=2 (sort-based index_put, 9161 duplicate indices). Single-system broadcast fix: **16k W=2 graph 41.6 -> 35.3
  ms/call, 2k 14.3 -> 13.2, stock 16k 81.4 -> 73.9**; forces unchanged (1.04e-3 / 8.2e-4 vs W=1). In-graph peer waits
  are small (symm barrier + NCCL <= 1.5 ms on the waiting rank).
* Found + fixed on the way (all needed for real distributed MD): MergeMoleConsistencyError on every halo rebuild /
  repartition (pre-existing, stock too); fused-op tile-capacity overflow from padding self-loops on ghost rows
  (crashed MD); SymmMem re-setup 1.3 s per halo rebuild (buffer reuse -> 9 ms).
* Distributed NVE MD now works with graphs: 2k W=2 1000 steps (111 halo rebuilds, 3 repartitions): drift +0.125 eV
  (stock +0.128), step 15.9 ms (stock 43.1). Final (R16, all fixes): step median 2k 14.2 ms / 16k 36.2 ms, mean incl.
  rebuilds 21.0 / 44.2 ms, energy conservation unchanged (W=1 Dynamis fused graph: 13.2 / 56.0 ms).
* Remaining blockers: (a) every halo rebuild re-captures (~45-50 ms; with the default 0.25 A watchdog threshold every
  ~9 steps at 2k -> mean step 24.6 ms; ghost_buffer 1.0 A -> 17.4 ms). Real fix: capacity-padded exchanger + atom
  padding (no re-capture). (b) 16k W=2 35.3 ms (W=1 Dynamis fused graph 55.9 -> 1.58x): 30.7 ms kernels (16 ms edge work + long tail:
  82 memcpy32_post 1.5 ms, packer greedy 1.0, sorts/fills) + ~5 ms host work outside the graph (radius graph on
  N_full, re-pack, pushes, agreement) -> Verlet list next. (c) the eager capacity check costs
  ~0.5 ms at 16k (DYNAMIS_UMA_GRAPH_EAGER_CAPCHECK=0 = lazy). (d) multi-node graph mode has no replay-safe exchanger.
  (e) C++ Timer fix untested (needs rebuild). (f) W >= 3 not tested (2 GPUs).

## Status
* 01:23 start. 01:24 batch1 (re-check of merged code: W=1 eager refs + W=2 stock / fused / fused graph, symm, 2k+16k).
* 02:35 session end: all items done + extra fixes (see TL;DR); GPUs 1,2 idle; logs/integm/batch1..18.
* NOTE: batch1's fused-graph runs started AFTER my item-1/2 library edits (python modules load at process start):
  they include the per-call gloo agreement all_reduce (item 2). The stock / per-op runs are unaffected by my edits.

## Changes (library)
1. Timer capture-aware (item 1)
   * `dynamis_model/comm/feature_push.py`: `_device_timing_where()` -> Where.Host while
     `torch.cuda.is_current_stream_capturing()` (forward and backward push), Where.Device otherwise.
   * `dynamis_state/src/csrc/timing.cpp` Timer::start: same check in C++ (cudaStreamIsCapturing -> degrade to Host;
     clears the non-sticky error of a failed query). NOT BUILT (the import uses the main checkout's dynamis_state .so);
     needs `pip install -e ./dynamis_state` when merged. The python-level fix alone covers the UMA path.
2. Graph cache key / collective re-capture (item 2)
   * `uma.py`: `UMAModel._buffers_epoch` bumped by every `initialize_buffers` (Simulator.setup / sync_and_repartition /
     rebuild_halo all go through it; SymmMemExchanger re-allocates its symm buffers there).
   * `dynamis_fused.graphed_uma_call`: key += (num_local, _buffers_epoch); for W > 1 an `agree(flag)` collective
     (1-int all_reduce MAX on gloo when the default group has a CPU backend, else NCCL) per call.
   * `graphed_predict.GraphedPredict(agree=...)`: the local "must re-capture" flag (key change, E > E_cap, fused-op
     capacity re-allocation in `_update_topology`) is OR-ed over ranks BEFORE deciding; a rank forced by a peer
     re-pads its edges and re-captures too. Every rank then executes exactly one predict that call (fast path:
     capture + 1 replay; slow path: warmup_recapture=1 eager run + capture). warmup_recapture pinned to 1.
   * key also += tuple(SymmMemExchanger.generation) (bumped per setup_exchanger).
   * `GraphedPredict.need_local` = this rank's own verdict (diagnostic; dist_bench prints it as `own`).
3. Exit (item 3): `UMAModel.release_graphs()` (drop graph + pool, gc, sync) + `_register_graph_teardown`: the first
   distributed graphed call wraps `torch.distributed.destroy_process_group` once to release all live graphs first.
4. Default exchanger (item 4): `UMAModel(exchanger=None)` -> SymmMemExchanger if fused_graph and W > 1 known
   (initialized group or env WORLD_SIZE / SLURM_NTASKS) and single node (`_single_node()`: WORLD_SIZE <=
   LOCAL_WORLD_SIZE, else W <= local GPU count); GPUDirectExchanger otherwise (eager, per-op, W = 1).
   `_check_graph_exchangers` raises at the first graphed call if W > 1 and a feature exchanger is not
   SymmMemExchanger (override env DYNAMIS_UNSAFE_GRAPH_EXCHANGER=1). Docstrings (`_default_exchanger`,
   `GPUDirectExchanger`) document why GPUDirect is unsafe under replay.
5. Node-side work on owned rows (item 5): `uma.py::_block_local_atomwise`, `LOCAL_ATOMWISE` (env
   DYNAMIS_LOCAL_ATOMWISE, default 1), used by DistributedESCNMDBackbone.forward when W > 1 and num_local < N_full.
6. Fixes found while testing real distributed MD:
   * `DistributedESCNMDBackbone.on_predict_check` (skip fairchem's per-rank merged-MOLE composition check when W > 1)
     + re-bind on the backbone instance in `UMAModel.predict` after `_lazy_init` (fairchem binds its own method on the
     instance). Without it EVERY halo rebuild / repartition raised MergeMoleConsistencyError (stock too).
   * `GraphedPredict._pad_nodes` hook; `GraphedUMACall._pad_nodes` = num_local: padding self-loops only on owned rows
     (on ghost rows they open new tile segments -> tile-capacity overflow crash in MD).
   * `graphed_predict._update_topology`: immediate tile-capacity check (`EAGER_CAP_CHECK`, env
     DYNAMIS_UMA_GRAPH_EAGER_CAPCHECK, default 1) with re-allocation on overflow; `_realloc` flag forces the
     warm-up path of the following re-capture.
   * `SymmMemExchanger`: keeps symm buffers across re-setups (HEADROOM 1.25 at allocation; decision from all-gathered
     maxima, collective-consistent), `generation`, `_is_single_rank` = no process group or W = 1 (no assert).
7. `uma.py::balance_channels_batched`: single-system broadcast (`channels - corrections`) instead of
   `corrections[batch]` (R14). Same pattern exists in graphed_predict `_balance_masked_batched` (NPAD path, compiled
   there -> probably harmless; not touched).
Pre-edit copies: logs/integm/{uma,graphed_predict,dynamis_fused,symm_exchanger,dist_bench}.pre_m.py
(feature_push.py / exchanger.py / timing.cpp: small additive edits, see `_device_timing_where`, the GPUDirect
docstring, `cudaStreamIsCapturing` block).

## Benchmark tool changes
`benchmarks/uma_fused/dist_bench.py`: `--recapture-test` (A: rank-0-only contraction 2 % -> per-rank E overflow,
B: sim.rebuild_halo(), C: sim.sync_and_repartition(); 2 calls each, per-rank capture counts), `--timer` (keep the
Timer on in graph mode), `--clean-exit` (+ env DIST_BENCH_NO_RELEASE=1 negative control), `--exchanger default`.
NEW `benchmarks/uma_fused/dist_md.py`: distributed NVE MD through Simulator (drift watchdog on, `--rebalance N`,
`--ghost-buffer A`, `--model stock|fused|fused-graph`), logs Etot, step times, rebuild / initialize_buffers ms,
captures per rank; ends with release_graphs + barrier + destroy_process_group.

## Results
(filled below as runs finish)

### R1 (01:24-01:33) re-check of the merged code (sign fix included), batch1, `--exchanger symm`, TF32 compiled
`torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_{2k,16k}_splited --exchanger symm
[--fused [--graph]] --dump x.npz`; W=1 ref = `torchrun --nproc_per_node=1 ... --settings tf32eager` (NEW refs after
the sign fix: logs/integm/eager_{2k,16k}_W1.npz). ms = median per UMAModel call (energy+forces+ghost-force push-back).
| system | stock W=2 | fused per-op W=2 | fused whole-call graph W=2 | W=1 eager ref |
|---|---|---|---|---|
| 2k ms/call | 38.4 | 44.1 | **13.86** | 64.0 |
| 2k forces rel vs W=1 (energy diff) | 6.4e-4 (-0.022 eV) | 8.0e-4 (-0.134) | 8.5e-4 (-0.116) | - |
| 16k ms/call | 84.5 | 57.1 | **41.46** | 280.9 |
| 16k forces rel vs W=1 (energy diff) | 8.2e-4 (+0.128 eV) | 1.04e-3 (-1.06) | 1.04e-3 (-1.07) | - |
=> merged code + sign fix: same numbers as integ-b before (graph 14.0 / 41.4 ms), correct (fused error level).
(fg runs include the item-2 gloo agreement all_reduce per call: no visible cost.)

### R2 (01:33-01:36) batch2 part 1
* item 4 negative control (logs/integm/neg_gpudirect_2k.log): `--fused --graph --exchanger gpudirect` W=2 -> RuntimeError
  from `_check_graph_exchangers` at the first call (as intended). `--exchanger default` + `--graph` -> SymmMemExchanger
  for all slots (printed).
* recapture test (rc_fg_2k.log) FAILED at phase B (after `sim.rebuild_halo()`): fairchem
  `MergeMoleConsistencyError: Compositions differ from merged model` in on_predict_check. PRE-EXISTING Dynamis bug
  (stock path calls the same check in UMAModel.predict every call): with merge_mole=True the per-rank check compares
  the composition of [local | ghost] atoms with the one at merge time -> any halo rebuild / repartition breaks the
  run. Dynamis' MOLE coefficients are the GLOBAL composition (all_reduce), which MD never changes.
  FIX (uma.py): `DistributedESCNMDBackbone.on_predict_check` skips the check when W > 1.
  First attempt (class override only) did not take: fairchem's prepare_for_inference binds
  `eSCNMDMoeBackbone.on_predict_check` onto the merged backbone INSTANCE -> UMAModel.predict now re-binds Dynamis'
  method on the instance right after `_lazy_init` (rc2_* logs = the failed attempt; stock rc_stock_2k.log shows the
  same error = pre-existing).

### R3 (01:37-01:40) item 5: node-side block work on owned rows only (`DYNAMIS_LOCAL_ATOMWISE=1`, now DEFAULT ON)
`uma.py::_block_local_atomwise`: norm_1 + edge-wise on all N_full rows (ghosts are sources), then
residual + norm_2 + FFN + residual on x[:num_local] only, ghost rows passed through (overwritten by the next exchange,
which pushes x[:num_local]; also after the last layer). Active when W > 1 and num_local < N_full (any path).
| W=2 fused whole-call graph | ms/call before -> after | forces vs W=1 | vs before |
|---|---|---|---|
| 2k (ghosts 30-50 % of local) | 13.86 -> 13.89 (host-bound) | 8.3e-4 | 4.7e-4 (noise) |
| 16k (ghosts 14.5 %) | 41.46 -> **40.91** | 1.035e-3 | 5.9e-4 (noise) |
=> atom-wise work on ghost rows cost ~0.55 ms/call at 16k W=2 (=> all-rows atom-wise ~4 ms of the ~35 ms graph body);
small, but free; grows with W (ghost fraction 26-44 % at 16k W=3, 70-120 % at 2k W=3). Disable: DYNAMIS_LOCAL_ATOMWISE=0.

### R4 (01:41-01:44) items 1-4 verified (batch4: logs/integm/rc3_{fg,stock}_2k.log/.npz)
`torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_2k_splited --fused --graph --exchanger default
--timer --recapture-test --clean-exit --dump rc3_fg_2k.npz` vs the same with `--exchanger symm` (stock).
* Exchanger default in graph mode -> SymmMemExchanger. Timer ON (Level.Basic) through captures: no CUDA error
  (item 1; was cudaErrorInvalidValue before). ms/call with Timer on 14.77 (median; min 13.0) vs 13.86 with Timer off.
* Re-capture (item 2), captures per rank: start 1 -> A (rank-0 contraction) 2 -> B (rebuild_halo) 3 ->
  C (sync_and_repartition) 4, identical on both ranks at every call (collective), first call after each 50-59 ms,
  then 15.3-15.7 ms. Forces after A+B+C: graph vs stock (same procedure) 6.7e-4 rel, energy diff -0.043 eV.
* Clean exit (item 3): release_graphs + barrier + destroy_process_group: 1.1 s, no hang (graph and stock).
* Stock W=2 2k with local-row atom-wise (default now): 36.0 ms/call (38.4 before, R1).

### R5 (01:45-01:50) item 3 root cause
* Negative control (logs/integm/exit_norelease_2k.log, `DIST_BENCH_NO_RELEASE=1 ... --graph --clean-exit`): both
  ranks pass `dist.barrier()`, then HANG in `dist.destroy_process_group()` (killed after ~3 min). With
  `model.release_graphs()` first (R4): exit in 1.1 s. => cause = a live CUDA graph that captured NCCL collectives
  (the 8 balance_channels all_reduces) at communicator destruction.
* Fix: `UMAModel.release_graphs()` (drivers should call it) + safety net: the first distributed whole-call graph wraps
  `torch.distributed.destroy_process_group` once (`uma._register_graph_teardown`, WeakSet of graphed models) so it
  releases every live graph before the teardown. dist_bench `--clean-exit`, dist_md.py use it.
* Also: SymmMemExchanger.generation (bumped per setup_exchanger) is part of the graph key, so a direct
  setup_exchanger call (not via initialize_buffers) also forces the collective re-capture.

### R6 (01:47-01:50) distributed NVE MD, 2k W=2 (new driver benchmarks/uma_fused/dist_md.py, drift watchdog ON,
repartition every 250 steps) -- first fused-graph attempt CRASHED at a halo rebuild (logs/integm/md_fg_2k.log):
`OverflowError: tile capacity 363 exceeded (365 tiles)` in the fused op's lazy capacity check. Cause: GraphedPredict
spreads the E_cap - E padding self-loops over ALL N_full rows; whenever E_cap - E > num_local they spill onto
halo-ghost rows, which have no target segment -> every such ghost opens a new segment = a tile slot (<= 7 nodes /
tile) -> +G/7 tiles. FIX: `GraphedPredict._pad_nodes()` hook; GraphedUMACall pads only rows < num_local (all real
targets are local after the pre-filter). Identical to before whenever the padding fits on local rows (R1-R5 runs).
* Also: `_update_topology` (GraphedPredict, graph mode only) now checks the fused op's tile capacity IMMEDIATELY (one
  host sync per new neighbour list) instead of the op's lazy check one call later; on overflow it re-allocates (fresh
  tile-count measurement) and the caller re-captures (with warm-up: `_realloc` flag disables the no-warm-up fast
  path, which would otherwise capture a never-compiled K2 shape).

### R7 (01:50-01:58) distributed NVE MD 2k W=2, 1000 steps, dt 0.5 fs, 298 K MB start, drift watchdog ON
(threshold 0.25 A -> halo rebuild every ~9 steps: 111 rebuilds) + repartition every 250 steps (3).
`torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_md.py --model {stock,fused-graph} --system ch4_2k_splited
--steps 1000 --rebalance 250 --out x.npz` (logs/integm/md_stock_2k.log, md2_fg_2k.log)
| W=2 | Etot drift end-start | slope / 1000 steps | Etot std | step ms median (no rebuild) | rebuild step |
|---|---|---|---|---|---|
| stock (symm exchanger) | +0.128 eV | +0.016 eV | 0.052 eV | 43.1 | ~1.4 s |
| fused whole-call graph | +0.125 eV | +0.011 eV | 0.059 eV | **15.9** | ~1.38 s (1.32 s rebuild_halo + 64 ms re-capture/step) |
* Graph: 115 captures on BOTH ranks (1 + 111 halo rebuilds + 3 repartitions), every re-capture collective, no hang,
  no crash, energy conservation = stock (W=1 2000-step numbers in NOTES_INTEG_A: drift ~0.1 eV, std 0.04).
* NEW BOTTLENECK: a halo rebuild costs ~1.3 s in BOTH paths (rebuild_halo itself), every ~9 steps -> dominates the
  MD wall time (stock: 43 ms x 9 + 1400 = ~1.8 s per 9 steps). Suspect SymmMemExchanger re-setup (6 exchangers x 2
  symm_mem.empty + rendezvous). Change (01:57): SymmMemExchanger keeps its symmetric buffers across re-setups while
  large enough (allocations with 1.25x row headroom; decision on all-gathered maxima -> collective-consistent).
  Measuring (md3_fg_2k).
* RESULT (md3_fg_2k.log, 300 steps, repartition every 150, buffer reuse): rebuild_halo **1318 -> 9.2 ms**
  (initialize_buffers 4.8 ms) -> the 1.3 s was the symm_mem.empty + rendezvous of 6 exchangers x 2 buffers.
  A rebuild step now costs 68 ms total (15.8 step + ~9 rebuild + ~45 collective re-capture). Trajectory identical to
  md2 up to step 250 (Epot -2060625.80 vs -2060625.79), Etot drift +0.129 eV / 300 steps, std 0.083.
  Amortized MD step (rebuild every ~9 steps): ~21 ms vs ~167 ms before the buffer reuse.
  Remaining per-rebuild cost = the re-capture (~45-50 ms). Options: larger ghost_buffer_angstrom (fewer rebuilds:
  watchdog threshold = buffer / 2 = 0.25 A today -> rebuild every ~9 steps for CH4 at 0.5 fs), or capacity-padded
  exchanger + atom padding so halo rebuilds keep the graph (no re-capture).

### 02:00-02:03 robustness edits
* `_default_exchanger`: SymmMem only when W > 1 is known (initialized group, else env WORLD_SIZE / SLURM_NTASKS) AND
  single node; W = 1 keeps GPUDirect (integ-a's single-GPU path unchanged). SymmMemExchanger is an identity without a
  process group too (`_is_single_rank` override; the old `assert dist.is_initialized()` is gone).
* GPUDirectExchanger docstring: why it is unsafe under graph replay. SymmMemExchanger docstring: default role, buffer
  reuse, generation, limits (single node, fp32, drift watchdog falls back to Simulator's "all_reduce" mode).
* fin_fg_2k (all changes, Timer off): 14.31 ms/call (R1: 13.86); forces vs W=1 8.5e-4. The +0.3-0.5 ms is probably the
  immediate capacity check's host sync (run-to-run spread ~0.3 ms); switch: DYNAMIS_UMA_GRAPH_EAGER_CAPCHECK=0
  (lazy check, previous behaviour).

### R8 (02:00-02:06) batch8: final numbers with all changes (2 GPUs, TF32 compiled, sfc_morton)
| | 2k ms/call | 2k forces vs W=1 | 16k ms/call | 16k forces vs W=1 |
|---|---|---|---|---|
| fused whole-call graph, default exchanger (SymmMem), Timer off (fin_fg_*) | 14.31 | 8.5e-4 | 41.56 | 1.04e-3 |
| same, Timer ON + recapture test (rc_fg_16k / rc3_fg_2k) | 14.77 | - | 41.14 | - |
| stock, symm, local-row atom-wise (rc_stock_*) | 36.0 | - | 80.5 | - |
* 16k recapture test (rc_fg_16k.log): A: rank 0 own=True, rank 1 own=False -> BOTH re-capture (ncap 2) = the
  collective agreement at work; B (rebuild_halo), C (repartition): own=True on both. First call after each
  re-capture 80-91 ms, then 42.2-42.4. Forces after A+B+C vs stock same procedure: 1.32e-3 rel (max abs 5.4e-3;
  usual fused 1.04e-3) -> per-op fused reference queued (rc_fused_16k) to see if this is the configuration.
* clean exit 1.2-1.3 s everywhere.

### R9 (02:04-02:07) distributed NVE MD 16k W=2 fused graph, 200 steps, repartition at 100 (logs/integm/md_fg_16k.log)
`torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_md.py --model fused-graph --system ch4_16k_splited --steps 200
--rebalance 100`: 24 halo rebuilds + 1 repartition, 27 captures on both ranks, no crash / hang, clean exit.
Etot drift +0.72 eV / 200 steps, std 0.69 eV (W=1 fused graph 300 steps: +1.58 eV, std 0.61, NOTES_INTEG_A) -> OK.
Step median **43.3 ms** (no rebuild), rebuild step ~97 ms (rebuild_halo 9.2 ms incl. initialize_buffers 4.7 + collective
re-capture ~45 ms). Amortized (rebuild every ~8 steps): ~50 ms/step. (W=1 UMAModel fused graph NVE: 56.0 ms/step.)

### R10 (02:08-02:10) eager vs lazy capacity check (DYNAMIS_UMA_GRAPH_EAGER_CAPCHECK=0 -> lazy; logs lazy_fg_*)
| fused graph W=2 | eager (default) | lazy |
|---|---|---|
| 16k ms/call | 41.56 | 41.08 |
| 2k ms/call | 14.31 | 15.23 |
=> ~0.5 ms at 16k (the host waits for the pack before the gloo agreement + replay: a GPU bubble); at 2k inside the
run-to-run spread (2k graph runs so far: 13.86 / 13.89 / 14.31 / 14.38 / 15.23 -> host jitter ~±0.7 ms). Kept eager
(an overflow otherwise kills the MD step after the fact). A bubble-free variant would need a second agreement round.

### R11 (02:11-02:14) force-difference checks after the recapture test (16k)
* rc_fused_16k (per-op fused, same A/B/C procedure): vs rc_stock 1.11e-3, rc_fg vs rc_fused 1.28e-3. In the
  unperturbed config the same pairs give 8.6e-4 / 9.9e-4 -> the contracted configuration simply has ~30 % higher
  relative noise; graph mode adds nothing. Energies: rc_fg vs rc_fused -0.003 eV.
* Observation for validation: in the contracted config the fused-vs-stock energy offset is -0.03 eV (both fused paths
  agree), vs -1.19 eV in the original 16k config. Forces fine; offset is configuration dependent (FP16 operands).
* Stock + local-row atom-wise (la_stock_16k, default now) vs R1 stock: forces 5.3e-4, energy -0.03 eV (noise),
  81.4 ms/call (84.5) -> item 5 is exact for the stock path too.

### R12 (02:14-02:17) halo-rebuild frequency: ghost_buffer_angstrom 0.5 (default) vs 1.0, 2k W=2 fused graph, 400 steps
`dist_md.py --model fused-graph --system ch4_2k_splited --steps 400 --rebalance 0 --ghost-buffer {0.5,1.0}`
| ghost buffer | halo rebuilds | step median | rebuild step | MEAN step (all) | Etot drift / std |
|---|---|---|---|---|---|
| 0.5 A | 44 (every ~9 steps) | 16.25 ms | 68 ms | **24.6 ms** | +0.032 / 0.075 eV |
| 1.0 A | 17 (every ~24 steps) | 15.2 ms | 65 ms | **17.4 ms** | +0.029 / 0.079 eV |
(first rebuild of the 0.5 run: 937 ms one-off, later 9-10 ms.) => with graphs, a larger ghost buffer is a clear win
at 2k (re-capture per rebuild ~50 ms dominates); recommend ghost_buffer_angstrom ~1.0 for graph mode, or remove the
re-capture (capacity-padded exchanger + atom padding).

### R13 (02:17-02:19) W=1 regression check of my library edits (logs/integm/w1_cmp_graph_2k.log)
`CUDA_VISIBLE_DEVICES=1 python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited --compare --bench 20 --graph`:
fused graph UMAModel.__call__ 12.96 ms (integ-a: 13.0-14.2), stock 24.07; forces fused vs stock 8.40e-4, energy
diff 0.118 eV; cap gen 0 -> single-GPU path unchanged (W = 1 keeps GPUDirect, no agreement, no local-row path).

### R14 (02:19-02:21) kernel-level profile of the 16k W=2 whole-call graph (`dist_bench.py ... --kprof`, kprof_fg_16k.log)
torch.profiler CUDA activity over 5 calls (kernels inside graph replays are listed individually). Per call per rank:
kernel time 36.7 / 36.5 ms (of 42.4 ms wall). Categories (rank 0 / 1): copy+index 14.3 / 14.3, other 9.0 / 9.1,
CuTe fused-op kernels 6.0 / 6.2, GEMM 3.4 / 3.5, Triton 3.0 / 3.3, NCCL 0.62 / 0.15, symm-mem barrier 0.50 / 0.08.
=> in-graph peer waits are SMALL (<= 1.1 ms on the waiting rank). Top kernels per call:
`indexing_backward_kernel_small_stride<float>` 6.26 ms (x4 = once per layer) <- balance_channels_batched's
`corrections[batch]` (advanced-indexing backward = sort-based index_put with 9161 duplicate indices into 1 row),
k0r 3.0, k1c 2.3, s1m 2.2, nvjet hsh GEMM 2.1 (x12), block_fwd 2.0, memcpy32_post 1.5 (x82), ngk 1.5 + 1.5,
**greedy (tile packer) 1.03 ms x1** (the per-call GPU re-pack), _dh_gemm 1.0.
FIX (02:21): single-system broadcast in balance_channels_batched (`channels - corrections`; backward = row sum,
deterministic). Applies to stock and fused, any W (also W = 1 Dynamis path). Testing (batch15: bc_*).
* RESULT (bc_* logs): **16k W=2 fused graph 41.56 -> 35.33 ms/call** (kernel time 36.7 -> 30.5 ms per rank),
  **2k 14.31 -> 13.15**, stock 16k 81.4 -> **73.9**. Forces vs W=1: 1.04e-3 (16k graph), 8.2e-4 (2k graph),
  8.2e-4 (16k stock) = unchanged error levels.
* W=1 check after the fix (w1bc_cmp_graph_2k.log): fused graph 13.49 ms (12.96 before = noise; at W = 1 the
  backbone region is compiled, no eager indexing backward), forces 8.31e-4 vs stock -> unchanged.

### R15 (02:28-02:29) kernel profile after the balance fix (kprof2_fg_16k.log, top 40)
30.7 ms kernel time per call per rank (wall 35.3): CuTe fused-op kernels (k0r 3.0, k1c 2.3, block_fwd 2.0) +
backward (s1m 2.2, ngk 1.5 + 1.5, _dh_gemm 1.0) + nvjet hsh GEMMs 2.1 ~= 16 ms of edge work; then a long tail:
memcpy32_post 1.53 ms (x82 per call, source not identified), tile packer `greedy` 1.03 ms (x1, per-call re-pack),
symm barrier 0.84 (x14) + NCCL all_reduce 0.61 (x8) = peer waits on rank 0 only, tf32 GEMMs (FFN etc.) ~1.3,
radix sort 0.45 (x56), fills 0.33 (x52), EDE bwd 0.48. ~5 ms of the wall is outside kernels (host work outside
the graph: radius graph, pad_edges, agreement, pushes). Next candidates: Verlet list (skip radius graph + re-pack +
greedy on most steps), find the 82 memcpy32_post, fewer fills/sorts in the packer.

### R16 (02:29-02:33) final distributed MD with every change (logs/integm/mdfin_fg_{2k,16k}.log)
| W=2 fused graph NVE, dt 0.5 fs, ghost buffer 0.5 A | 2k, 400 steps, repartition @200 | 16k, 200 steps, repartition @100 |
|---|---|---|
| halo rebuilds + repartitions / captures per rank | 44 + 1 / 46 | 24 + 1 / 27 |
| step median (no rebuild) | **14.2 ms** | **36.2 ms** |
| rebuild step (rebuild_halo ~9 ms + collective re-capture) | 62 ms | 88 ms |
| mean step incl. rebuilds | 21.0 ms | 44.2 ms |
| Etot drift / std | +0.035 eV / 0.080 eV | +0.79 eV / 0.68 eV (before the balance fix: +0.72 / 0.69) |
(W=1 Dynamis fused graph NVE, NOTES_INTEG_A: 2k 13.2 ms, 16k 56.0 ms per step.)

## Open items for the next session
1. Halo rebuild => collective re-capture (~45-50 ms) every ~9 steps with the default 0.25 A watchdog threshold.
   Cheap: ghost_buffer_angstrom ~1.0 in graph mode (R12: mean step 24.6 -> 17.4 ms at 2k). Real fix: capacity-padded
   SymmMemExchanger (fixed index tensors padded with a dump row) + NPAD atom padding [local | halo | pad] with an owned
   mask (design in NOTES_INTEG_B "Design" item 4) -> halo rebuilds without re-capture.
2. Verlet neighbour list (cutoff + skin, rebuilt with the halo): removes radius graph on N_full + pad_edges + packer
   (greedy 1 ms + sorts) from most steps (~4-5 ms of 35 ms at 16k W=2).
3. Identify the 82 memcpy32_post per call (1.5 ms at 16k).
4. Rebuild dynamis_state to activate/test the C++ Timer capture check (timing.cpp); the python check already covers
   FeaturePushToExchange.
5. W >= 3 and multi-node (no replay-safe multi-node exchanger: graph mode refuses GPUDirect / PythonNCCL).
6. Simulator (dynamis/src/dynamis/simulator.py, imported from the MAIN checkout in this env) could call
   model.release_graphs() at the end of run(); today the destroy_process_group wrapper covers it.
