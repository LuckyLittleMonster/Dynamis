# NOTES_INTEG_PAD — capacity padding so halo rebuilds keep the whole-call CUDA graph

Agent session 2026-11-25 02:41-03:20 UTC (job ends 03:20), worktree `/mnt/home/hqin1/git/Dynamis-wt/integ`
(I own library edits), GPUs 1,2: `source wt_env_m.sh`. Data: `DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mb`.
Predecessor: NOTES_INTEG_M.md (remaining blocker: every halo rebuild -> collective re-capture 45-50 ms, every ~9 steps).
Logs: `logs/integpad/` (batch scripts, md_*.log, halo_*_r{0,1}.npz, analyze.py). No commits.

## TL;DR (03:01 UTC)
* Measured (2k/16k W=2, 1000 steps, 0.5 A ghost buffer): **n_local never changes at a halo rebuild** (only the ghost
  lists do; with sfc_morton W=2 it did not change at repartitions either); ghost counts change <= 2 % per rebuild but
  drift up 32-59 % over 1000 steps (also with repartitions every 250); E changes <= 0.3 % per rebuild window.
  -> per-directed-pair ghost capacity, headroom 1.3 (+16 rows), regrow on overflow (simulated: <= 1 re-allocation per
  direction per 1000 steps vs 112-126 re-captures today); E_cap 1.01 as is; local padding only for phase 2.
* Implemented phase 1 behind `DYNAMIS_PAD_HALO=1`: `PaddedSymmMemExchanger` (fixed per-pair ghost slots, static
  dst/slices, padded send index rewritten in place, dummies -> row 0; pad ghost rows inert: Z = 0, never edge
  endpoints because the radius graph runs on real rows and is remapped; zero gradient) + 3 small uma.py hooks.
* Verified: exchanger unit test bitwise (eager + one graph replayed across re-setups); dist_bench recapture test:
  rebuild_halo and repartition no longer re-capture, forces vs unpadded 3.7e-4 rel / energy 7e-3 eV; 16k forces vs
  W=1 1.043e-3 (= unpadded), ms/call +0.15 (noise). 1000-step MD, headroom 1.3 (V7): 2k with repartition every 250:
  captures 115 -> **2**, mean step **15.6 ms** (unpadded 21.0); 16k: captures 129 -> **4**, rebuild step 89 -> 47 ms,
  mean step 45.2 -> **39.3 ms**; energy conservation unchanged.
* Next: make it default for graph mode (after a W=1 regression run),
  speed up initialize_buffers (8 exchangers recompute the same maps: 4.5 -> 6.5-7.2 ms), phase 2 (owned mask) only
  if repartitions change n_local in practice (W > 2, non-SFC partitioners).

## Changes this session
* `benchmarks/uma_fused/dist_md.py`: `--halo-log x.npz` -> per rank `x_r<rank>.npz` with
  `halo` (json: one entry per `initialize_buffers` call incl. setup: step, n_local, n_ghost, per-peer send / recv
  counts), `step_EN` (per step: E after the ghost-target pre-filter, N_full, num_local as seen by GraphedPredict),
  `events`. `sim.setup` moved after the instrumentation (so the setup's halo is logged). Pre-edit copy:
  `logs/integm/dist_md.pre_pad.py`.
  Analysis: `python logs/integpad/analyze.py 2k` (reads `logs/integpad/halo_2k_r{0,1}.npz`).

## Key fact (Simulator.rebuild_halo, read from dynamis/src/dynamis/simulator.py)
A halo rebuild keeps the partition: local atoms, their ORDER and num_local are unchanged; only the ghost lists
(n_ghost, per-peer send/recv lists + index content) change. num_local changes only at sync_and_repartition
(rebalance_interval, rare). => Phase 1 (removes ALL halo-rebuild re-captures) needs only: ghost region padded to a
fixed capacity + exchanger lists padded; the python-int num_local slicing inside the graph can stay (it is constant
between repartitions). Owned-atom masks (local-row padding) are only needed for phase 2 (repartitions w/o re-capture).

## Item 1: measurement (02:42-02:47, batch1: logs/integpad/md_{2k,16k}.log, halo_{2k,16k}_r{0,1}.npz)
`DYNAMIS_DATA_DIR=.../ch4_mb torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_md.py --model fused-graph
--system ch4_{2k,16k}_splited --steps 1000 --rebalance 0 --halo-log logs/integpad/halo_<sys>.npz` (ghost buffer 0.5 A
default, drift watchdog ON, sfc_morton edge-weighted, dt 0.5 fs, MB 298 K file momenta + set_velocities re-draw).
Run summary (unchanged code path, = R16 of NOTES_INTEG_M): 2k: 112 halo rebuilds -> 113 captures/rank, step median
14.86 ms, rebuild step 68 ms, mean step 37.6 ms incl. the first (compile) step; drift +0.09 eV, std 0.059.
16k: 126 rebuilds -> 129 captures, step median 36.45 ms, rebuild step 89 ms, mean 45.2 ms; drift +1.84 eV / 1000
steps, std 0.48 eV.

| per rank (W=2, symmetric) | 2k r0 | 2k r1 | 16k r0 | 16k r1 |
|---|---|---|---|---|
| n_local (constant: no repartition) | 999 | 999 | 8001 | 8001 |
| n_ghost first / min / max | 417 / 411 / 662 | 504 / 497 / 665 | 1160 / 1139 / 1698 | 1153 / 1134 / 1721 |
| n_ghost max / first | 1.59 | 1.32 | 1.46 | 1.49 |
| ghost / local | 0.41-0.66 | 0.50-0.67 | 0.14-0.21 | 0.14-0.22 |
| n_full max / first | 1.17 | 1.11 | 1.06 | 1.06 |
| per-rebuild change of n_ghost (= recv; send is the peer's recv), median / max abs | 3 / 9 | 2 / 9 | 5 / 21 | 5 / 21 |
| per-rebuild rel change max | 1.8 % | 1.8 % | 1.8 % | 1.7 % |
| E (prefiltered, per step) first / min / max | 42004 / 38672 / 42004 | 37738 / 35137 / 37738 | 288697 / 286844 / 291996 | 291589 / 289739 / 295018 |
| E within one rebuild window: max / window start | 1.0021 | 1.0031 | 1.0031 | 1.0024 |
| E per local atom | 38.7-42.1 | 35.2-37.8 | 35.9-36.5 | 36.2-36.9 |

Findings:
* **n_local never changes at a halo rebuild** (only at repartitions). Edge-weighted partitions: E per local atom
  differs by ~10 % between the 2k ranks (42 vs 38 at start), ~1 % at 16k.
* **Ghost counts drift up steadily without repartition: +32..59 % over 1000 steps (500 fs)** (2k and 16k alike),
  while each rebuild changes them by only <= 2 %. The fixed partition (owned set frozen between repartitions)
  gets a rougher boundary as atoms diffuse (CH4 liquid at 298 K). => a capacity fixed at the start (any
  reasonable headroom) is exceeded within a few hundred steps; capacities must regrow. A periodic repartition does
  NOT reset it (run md_2krb below) -> likely physical (the initial lattice-like CH4 structure relaxes; E per atom
  drops 8 % at 2k while ghosts grow), i.e. mostly a start-up transient of this data set; check on longer runs.
* E: the 0.5 A ghost buffer / watchdog windows change E by <= 0.3 % within a window and <= 1.2 % over the run
  (2k E even DROPS 8 % from the initial structure). The existing E_cap padding (1.01 x) handles it; the per-window
  E change never needed an E re-capture at 2k (113 captures = 1 + 112 rebuilds); 16k: 129 = 1 + 126 + 2 (E_cap /
  tile capacity regrowth while the ghost count drifted up).
* Re-allocation count over 1000 steps for a per-directed-pair ghost capacity cap = ceil(count * h) + 16, regrown on
  overflow (simulated on the logged counts, `logs/integpad/simcap.py`; per direction r0->r1, r1->r0, a collective
  re-capture happens at the union of both):
  | h | 2k | 16k |
  |---|---|---|
  | 1.05 (+8) | 4, 6 | 6, 6 |
  | 1.10 | 2, 3 | 3, 3 |
  | 1.20 | 1, 2 | 2, 1 |
  | 1.30 | 0, 1 | 1, 1 |
  | 1.50 | 0, 1 | 0, 0 |
  vs 112 / 126 re-captures today. Cost of headroom: pad ghost rows only go through atom embedding, norm_1 and the
  exchange copies (no edges, no node-side block work with LOCAL_ATOMWISE) -> ~free. **Proposal: ghost capacity
  h = 1.3 (+16 rows) per directed pair, regrow with 1.3 on overflow** (<= 1-2 re-captures per 1000 steps; at 16k
  +30 % of 1450 ghosts = ~450 pad rows = 5 % of N_full of cheap row-wise work). E: keep E_cap = 1.01 x (already
  per window <= 0.3 %); when the ghost capacity regrows, E_cap regrows with it (GraphedPredict already does).
  Local atoms: no padding needed for halo rebuilds; for repartitions see design (phase 2).

## Item 2: design

### What a captured whole-call graph bakes in today (GraphedUMACall key, dynamis_fused.py)
shape keys (N_full, E_cap), `num_local` (python-int slicing: MaskedHeadWrapper energy x[:num_local], balance_channels
x[:num_local] + all_reduce, ghost element refs atomic_numbers_full[num_local:], LOCAL_ATOMWISE x[:n_local]),
`UMAModel._buffers_epoch` (bumped by EVERY initialize_buffers), and each feature exchanger's `generation` (bumped by
every setup_exchanger) because SymmMemExchanger's fwd/bwd lists hold NEW index tensors, slice bounds (n_full,
total_send, per-peer offsets / counts) as python ints. Outside the graph (eager, per call): position + atom-type
pushes, radius graph on N_full positions, ghost-target pre-filter, edge padding to E_cap, fused-op topology re-pack,
ghost-force push-back (position exchanger backward).

### Phase 1 (halo rebuild without re-capture; num_local constant) - IMPLEMENTED this session behind DYNAMIS_PAD_HALO=1
Row layout on rank me: `[local: n_local | ghosts from peer q0: cap[q0,me] | ghosts from q1: cap[q1,me] | ...]`,
fixed while caps hold. Real ghosts from q fill the first count[q,me] rows of q's slot in the unpadded order; the rest
are PAD ghost rows. N_full = n_local + sum_q cap[q,me] = constant.
* Exchanger (`dynamis_model/comm/symm_exchanger_padded.py::PaddedSymmMemExchanger`, subclass of SymmMemExchanger):
  - forward push s -> r: `peer_r.index_copy_(0, dst, x.index_select(0, src_idx))`; dst = arange(slot start in r's
    layout, cap[s,r]) is STATIC (depends on n_local[r] + caps only); src_idx = view of one persistent padded index
    tensor `send_local_indices` [sum_r cap[s,r]] whose CONTENT is rewritten in place (`copy_`) at every re-setup;
    dummy entries point at local row 0 (any valid row) -> pad ghost rows hold a copy of a real row; nothing reads them.
  - reverse (gradient) push r -> s: copy the static slot slice g[slot(s)] (cap[s,r] rows) to s's gbuf at a static
    offset; owner: `grad.index_add_(0, send_local_indices, gbuf[:sum cap])`. Pad ghost rows have exactly 0 gradient
    (no edge touches them, energy/balance only read [:num_local]) -> dummy entries add +0.0 to row 0: exact and
    order independent (deterministic).
  - re-setup: same all_gather of (send offsets, recv offsets, n_local) as before; caps kept iff every pair fits AND
    n_local of every rank is unchanged -> no new tensors, `generation` unchanged (graph stays valid); else caps =
    ceil(count * GHOST_HEADROOM) + GHOST_SLACK for all pairs, symm buffers reused if large enough (1.25x headroom on
    allocation as before), generation += 1 (collective decision: all ranks see the same all-gathered data).
  - exposes `real_rows` (padded row of each row of the unpadded [local | ghosts] layout) and `pad_rows`.
* UMAModel (`uma.py`, env DYNAMIS_PAD_HALO=1 -> `_default_exchanger` returns PaddedSymmMemExchanger for graph mode,
  W > 1, single node; all 8 exchangers of the model then use the same caps/layout since caps are a pure function
  of the all-gathered counts):
  - `initialize_buffers` bumps `_buffers_epoch` only if some exchanger is not padded (padded: the generation tuple in
    the key carries re-allocations).
  - `__call__`: radius graph on `positions.index_select(0, real_rows)` (the real rows only; pad rows sit on top of
    local row 0 and must never become edge endpoints), then `edge_index = real_rows[edge_index]` (local rows map to
    themselves -> target grouping and the ghost-target pre-filter unchanged); atom types of pad rows set to 0
    (`index_fill`): elem_refs[0] = -1.4e-16 eV, so the in-graph ghost-ref subtraction over atomic_numbers_full[num_local:]
    is unchanged to fp precision (alternative if exactness is wanted: a static ghost-valid mask in the graph inputs).
  - forces: graph returns [N_full] forces, pad rows exactly 0 (no edges); the position exchanger's backward (padded)
    pushes ghost forces back exactly like before.
  - GraphedPredict: N = N_full constant -> same key -> replay; edges re-padded per call as before (E_cap 1.01x).
* Inert pad rows - why: (1) no edge has a pad row as source or target (graph built on real rows), so edge-wise work,
  edge-degree embedding, the fused op and its backward never touch them; (2) node-wise work on ghost rows
  (embedding, norm_1; with LOCAL_ATOMWISE nothing else) is row-local; (3) energy head, balance_channels, MoLE
  composition (cached, global) only read rows < num_local; (4) element refs: Z = 0 -> -1.4e-16 eV each (see above).
  Gradients of pad rows are therefore exactly 0 in every backward exchange.

### Phase 2 (repartition without re-capture) - design only
At a repartition n_local changes (edge-weighted partitions: n_local itself differs between ranks; after a
rebalance it moves by the balancing amount). Needs NPAD-style local padding: `[local real: n_local | local pad:
L_cap - n_local | ghost slots ...]`, L_cap = ceil(n_local * 1.02..1.05) per rank (only changes at repartitions,
which are rare -> could also simply re-capture there; with rebalance_interval 250 that is 4 re-captures per 1000
steps = ~0.2 ms/step amortized, i.e. phase 2 is low priority).
Then every python-int `num_local` use inside the graph must become a device mask `owned[N_full]` (1 = real local row):
energy head (NPAD install_atom_mask with mask = owned), balance_channels (masked index_add + the existing cross-rank
all_reduce; natoms_global unchanged), LOCAL_ATOMWISE slicing -> slice [:L_cap] (pad local rows computed, inert),
exchange pushes x[:L_cap] (pad local rows never appear in send lists), element refs -> refs * owned, ghost-target
pre-filter -> `edge_index[1] < n_local` stays outside the graph; padding self-loops (`_pad_nodes`) on local pad rows
first (NPAD's pad_edges(lo=n_local) with N_nodes = L_cap); MoLE coefficients are global (all_reduce) -> unchanged
by a repartition; forces returned [:n_local] (outside the graph). Pad local rows: Z = 1, position far away (or any:
they get only their own far self-loops), never in a send list.

### Graph key / re-capture policy (phase 1)
key = (N_full = n_local + sum caps, E_cap, num_local, feature exchangers' generation). Re-capture (collective, via the
existing gloo agree() in graphed_uma_call) only when: a pair's ghost count exceeds its cap (re-allocation in
setup_exchanger, decided from all-gathered data -> all ranks), a repartition changes n_local (phase 1; phase 2
removes it unless L_cap overflows), E > E_cap or fused-op tile capacity overflow (existing logic). Proposed
headroom: ghost h = 1.3 (+16); E 1.01 (existing). NOTE: with sfc_morton at W=2 a repartition kept n_local = 999
on both ranks (md_2krb) -> phase 1 also keeps the graph across such repartitions (caps fit, n_local unchanged).

### md_2krb (02:47-02:49, batch2): 2k, 1000 steps, --rebalance 250 (unpadded, ran concurrently with md_2kpad -> timings
contaminated): repartitions at 250/500/750; **n_local stays 999 on both ranks at every repartition** (2 ranks, SFC
split of an equal-count system), ghost count keeps growing across repartitions: rank 0 window [0,250) 417->472,
[250,500) 453->529, [500,750) 522->574, [750,1000) 553->599. Captures 115 (1 + 111 rebuilds + 3 repartitions).
Simulated re-allocs (headroom 1.1 / 1.3): 1+2 / 0+1.

## Item 3: implementation (phase 1) + verification
Files (new / changed, pre-edit copy of uma.py: `logs/integpad/uma.pre_pad.py`):
* NEW `dynamis_model/src/dynamis_model/comm/symm_exchanger_padded.py` (`PaddedSymmMemExchanger`, constants
  GHOST_HEADROOM (env DYNAMIS_PAD_HALO_HEADROOM, default 1.3 since 02:53; V1-V4 ran with 1.10), GHOST_SLACK = 16).
* `dynamis_model/src/dynamis_model/nnp/uma.py`: `_default_exchanger` (env DYNAMIS_PAD_HALO=1 -> padded),
  `initialize_buffers` (no epoch bump when all exchangers are padded), `__call__` (radius graph on real rows +
  remap, pad-row Z = 0). Default OFF -> unchanged behaviour without the env var.
* NEW `benchmarks/uma_fused/test_padded_exchanger.py` (2 ranks, synthetic partition infos).

### V1 (02:45) exchanger unit test: `torchrun --nproc_per_node=2 benchmarks/uma_fused/test_padded_exchanger.py`
5 re-setups (counts 500/420 -> 507/415 -> 493/430 -> 540/455 -> 700/420): padded vs unpadded SymmMemExchanger,
forward rows [real_rows] and backward grad_in: **bitwise equal (0.0) eager AND under one CUDA graph captured at setup 0
and replayed after setups 1-3 without re-capture** (generation unchanged, caps [[0,566],[479,0]]); setup 4 overflows
(700 > 566) -> re-allocation (caps 787), generation += 1, re-capture, bitwise again. ALL OK on both ranks.

### V2 (02:47-02:48) 2k MD with DYNAMIS_PAD_HALO=1 (logs/integpad/md_2kpad.log; ran concurrently with md_2krb on the
same GPUs -> step times NOT valid): 400 steps, 44 halo rebuilds -> **captures 2 per rank** (1 initial + 1 capacity
re-allocation as the ghost count drifted past 1.1x+16) instead of 45. Etot drift -0.0017 eV / 400 steps, std 0.075
(unpadded 400-step run, NOTES_INTEG_M R12: +0.032 / 0.075) -> energy conservation unchanged. Step 0 Epot -2060593.9508
vs unpadded -2060593.9531 (1e-9 rel = fused rounding noise). Rebuild step now = rebuild_halo (~10-20 ms incl. the
in-place index rewrite + real_rows/pad_rows host work) instead of rebuild + 45-50 ms re-capture.

### V3 (02:49-02:50) dist_bench 2k with DYNAMIS_PAD_HALO=1 + recapture test (logs/integpad/pad_fg_2k.log, batch4)
`DYNAMIS_PAD_HALO=1 torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_2k_splited --fused
--graph --exchanger default --recapture-test --clean-exit --dump logs/integpad/pad_fg_2k.npz`
* captures per rank: start 1 -> A (rank-0 contraction 2 %: E > E_cap on rank 0) 2 (collective, as before) ->
  **B (sim.rebuild_halo) 2 -> C (sim.sync_and_repartition) 2**: no re-capture for the halo rebuild AND the
  repartition (n_local unchanged = 999, caps fit). Unpadded (logs/integm/rc3_fg_2k.log): ncap 4 after C.
* ms/call median 13.27 (unpadded bc_fg_2k 13.15) -> padding overhead within noise. N_ghost printed 475 / 571 = the
  padded slot counts (417 x 1.1 + 16 ...).
* forces after A+B+C vs the unpadded graph run with the same procedure (rc3_fg_2k.npz): **rel 3.7e-4, max abs
  3.4e-3 eV/A, energy diff 7.3e-3 eV** (fused run-to-run/rounding level; graph vs stock in that config was 6.7e-4).
  (The vs-eager_2k_W1 line in cmp_pad_2k.log is meaningless: the recapture test leaves rank 0's atoms contracted.)

### V4 (02:50-02:52) 2k MD, DYNAMIS_PAD_HALO=1, clean GPUs (logs/integpad/md_2kpad2.log, 400 steps, ghost buffer 0.5 A)
| 2k W=2 NVE 400 steps | unpadded (NOTES_INTEG_M R12 / R16) | **padded halo (phase 1)** |
|---|---|---|
| halo rebuilds / captures per rank | 44 / 45-46 | 44 / **2** |
| step median (no rebuild) | 14.2-16.25 ms | **13.89 ms** |
| rebuild step | 62-68 ms | **24.0 ms** (rebuild_halo 10.4 ms incl. initialize_buffers 6.5) |
| mean step (steps 1+) | 21.0 (R16) - 24.6 (R12) ms | **16.92 ms** (incl. the one-off 670 ms first rebuild) |
| Etot drift / std | +0.032 / 0.075 eV | +0.023 / 0.079 eV |
initialize_buffers went 4.5 -> 6.5 ms (8 exchangers each rebuild real_rows / pad_rows + a per-peer python loop with
host syncs; compute once per partition_info and share -> TODO).

### V5 (02:52-02:54) 16k MD, DYNAMIS_PAD_HALO=1 (logs/integpad/md_16kpad.log, 400 steps; headroom 1.10 or 1.3 -- my
default change landed during this run's start-up, the lazy import time is unknown)
| 16k W=2 NVE | unpadded (md_16k.log this session, 1000 steps) | **padded halo** (400 steps) |
|---|---|---|
| halo rebuilds / captures per rank | 126 / 129 | 49 / **4** (1 + capacity / E regrowths) |
| step median (no rebuild) | 36.45 ms | **36.12 ms** |
| rebuild step | 89 ms | **47.8 ms** (rebuild_halo 11.7 ms incl. initialize_buffers 7.2) |
| mean step (steps 1+) | 45.17 ms | **38.12 ms** |
| Etot drift / std | +1.84 eV per 1000 steps, std 0.48 | +1.22 eV per 400 steps, std 0.63 (W=1 fused graph 300 steps: +1.58 / 0.61) |
Step 0 Epot -16503591.0164 vs unpadded -16503591.0770 (4e-9 rel, fused rounding level at 16k).
Remaining rebuild-step cost at 16k (47.8 - 36 = ~12 ms) = rebuild_halo (C++ halo rebuild + 8 x setup_exchanger with
host syncs) -> next: share real_rows / pad_rows / index rewrite across the 8 exchangers, vectorize the per-peer loop.

### V6 (02:54-02:55) dist_bench 16k, DYNAMIS_PAD_HALO=1, headroom 1.3 (logs/integpad/pad_fg_16k.log, cmp_pad_16k.log)
ms/call median 35.48 (unpadded bc_fg_16k: 35.33; padded N_ghost 1524 / 1515 slots for 1160 / 1153 real ghosts) ->
+0.15 ms = noise. **Forces vs W=1 eager 1.043e-3 rel** (unpadded graph 1.04e-3), energy -1.04 eV (unpadded -1.05:
fused offset); vs the unpadded graph run: forces 6.0e-4, energy 1.1e-2 eV.
Unit test re-run with headroom 1.3: ALL OK (caps 666 / 562, bitwise, graph replay across re-setups).

## Open items / next session
1. Make DYNAMIS_PAD_HALO the default of graph mode (W > 1, single node) after V7 (1000-step runs with headroom 1.3)
   and a W=1 regression run (`CUDA_VISIBLE_DEVICES=1 python benchmarks/uma_fused/dynamis_md.py --system ch4_2k_splited
   --compare --bench 20 --graph`; W = 1 never selects the padded exchanger, the uma.py hooks are no-ops without
   `padded` exchangers -> expected unchanged, not re-run this session).
2. initialize_buffers cost 4.5 -> 6.5-7.2 ms: compute caps / real_rows / pad_rows / padded send index once per
   partition_info and share them across the 8 exchangers (they are identical); vectorize the per-peer python loop.
   The first rebuild_halo of a run still costs 400-840 ms one-off (symm-mem / C++ halo warm-up; present before too).
3. Pad-row element reference: Z = 0 gives -1.4e-16 eV per pad row (bitwise-irrelevant at E ~ 1e6-1e7 eV). If an
   exact form is wanted: a static ghost-valid mask among the graph inputs used in `_run_inference`'s ghost-ref
   subtraction.
4. Ghost-count drift (+30-60 % / 1000 steps, also with repartitions) is unexplained: check whether it is the
   relaxation transient of the generated CH4 structure (longer run, plot n_ghost(t) vs E(t) from the halo npz files)
   or a partition-quality issue (SFC boundary roughness growing as atoms move between repartitions).
5. Phase 2 (owned-row mask, local padding) only if repartitions change n_local in practice (W > 2, METIS / KD-tree);
   design above. With n_local unchanged, phase 1 already keeps the graph across repartitions (V3 phase C).
6. Multi-node: the padded layout is exchanger-agnostic (static slots + in-place index content) -> the same scheme
   applies to a future replay-safe multi-node exchanger.

### V7a (02:56-02:58) 2k MD, padded, headroom 1.3, 1000 steps, --rebalance 250 (logs/integpad/md_2kpad13.log)
110 halo rebuilds + 3 repartitions -> **captures 2 per rank** (unpadded same settings md_2krb: 115). Step median
13.60 ms, rebuild/repartition step 23.8 ms, **mean step (steps 1+) 15.63 ms** (unpadded, NOTES_INTEG_M R16, 400 steps:
21.0 ms; incl. a one-off 703 ms first rebuild here). Etot drift +0.108 eV / 1000 steps, std 0.059 (unpadded
md_2k: +0.091 / 0.059) -> unchanged.

### V7b (02:58-03:00) 16k MD, padded, headroom 1.3, 1000 steps, no rebalance (logs/integpad/md_16kpad13.log)
| 16k W=2 NVE 1000 steps | unpadded (md_16k.log) | **padded halo, h 1.3** |
|---|---|---|
| halo rebuilds / captures per rank | 126 / 129 | 126 / **4** |
| step median | 36.45 ms | 36.23 ms |
| rebuild step | 89.1 ms | **47.2 ms** |
| mean step (steps 1+) | 45.17 ms | **39.33 ms** |
| Etot drift / std | +1.84 eV / 0.48 | +1.88 eV / 0.49 |
(both runs contain one ~1.18 s one-off step; remaining 3 re-captures = ghost-capacity / E_cap / tile-capacity
regrowth while the ghost count drifts up ~50 %.) Remaining rebuild cost at 16k ~11 ms (rebuild_halo incl.
initialize_buffers 7 ms) -> open item 2.

## Status at session end (03:01 UTC)
No runs active, GPUs 1,2 idle. All results above; DYNAMIS_PAD_HALO is OFF by default (opt-in). Logs:
logs/integpad/{md_*.log, halo_*_r?.npz, pad_fg_*.log/.npz, cmp_pad_*.log, batch*.sh, analyze.py, simcap.py}.

## Round 5 follow-up (03:30-04:00 UTC, see NOTES_ROUND5.md)
W=1 regression clean; DYNAMIS_PAD_HALO is now DEFAULT ON (=0 disables); open item 2 (shared set-up across the
exchangers) done: initialize_buffers 7.0 -> 1.6 ms, rebuild step 24.9 -> 19.2 ms at 2k W=2.
