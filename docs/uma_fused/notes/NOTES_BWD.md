# NOTES_BWD — fused UMA-s edge-block backward (bwd agent)

Session 1: 2026-11-24 04:00-05:40 UTC (job ends 05:50). Worktree `/mnt/home/hqin1/git/Dynamis-wt/bwd`, GPU 1.
Always: `source /mnt/home/hqin1/git/Dynamis-wt/bwd/wt_env.sh` first; wrap GPU runs in `timeout`.

## 0. Status (keep current)

* [done] fp64 verification of every identity the fused design needs
  (`benchmarks/uma_fused/check_bwd_fused_math.py`, see section 2).
* [done, correct but slow] interim contract-v2 dDinv in Triton (`dinv_v2.py`): 1.05e-3, reproducible,
  but 2.65 ms at 16k (old saved-v kernel 0.42 ms) -> NOT a replacement; kept as a v2 reference for
  checking the fused kernel's dDinv. dDinv must come from on-chip tensor-core work (section 3).
* [done] 2-CTA rate probe (`probe_2cta_rate.py`): cta_group::2 M = 256 x N = 128 at full rate (2374 TFLOP/s).
* [done] MMA rate probe (`benchmarks/uma_fused/probe_m64_rate.py`): **M = 64 runs at HALF rate** ->
  design changed to the TRANSPOSED form (weights = A operand M = 128, edges = N), section 3b.
* [correct, slow] fused CuTe kernel `cute_block_bwd_fused.py` (= v5), step 1 = transposed dz^T -> dh (SMEM)
  -> da^T, writes dA for the existing node_bwd (correctness-first: scalar epilogue loads/stores,
  dG in a per-CTA global scratch). Harness: `R_ILV=1 python benchmarks/uma_fused/test_bwd_fused.py
  --capture $UMA_CAP2K --layer 1 [--stage dzda|dinv] [--no-ref] [--max-edges N]` (compares dA with the
  old bwd_dz + bwd_da chain, all 4 grads vs fp64 through node_bwd, reproducibility, timing).
  Result: correct + reproducible, but 16k 24.8 ms / 2k 3.3 ms vs 7.1 / 1.07 for the kernels it
  replaces -> NOT wired into fused_block. Diagnosis + plan: sections 4a / 4b. Versions kept:
  `cute_block_bwd_fused_v1_scalar.py` (first correct), `_v2_nocluster.py`, `_v4_cl2.py`, `_v5_cl2_a6.py`.

Files (all new, untracked): `dynamis_model/src/dynamis_model/nnp/uma_fused/{cute_block_bwd_fused*.py,
dinv_v2.py}`, `benchmarks/uma_fused/{test_bwd_fused.py, check_bwd_fused_math.py, probe_m64_rate.py,
probe_bwd_transposed.py, probe_2cta_rate.py}`.

## 1. Baseline (today's backward, 16k layer 1, from DESIGN.md / BRIEF)

bwd_dz 2.73 + bwd_da 4.63 + node_bwd 5.20 (+dDinv kernel inside) + glue ~ 13.6 ms; 2k: 0.42 + 0.68 + 0.88.
Autograd step (test_autograd.py --layer 2): 16k 20.28 ms, 2k 3.25 ms.
Accuracy vs fp64 hand backward: dx 0.9e-3, dD 0.8-1.0e-3, dradial 1.0-1.2e-3, dDinv 1.0-2.5e-3.

## 2. Math verified in fp64 (2k capture, layer 1, all vs `edge_block_backward_reference`)

`python benchmarks/uma_fused/check_bwd_fused_math.py --capture $UMA_CAP2K --layer 1`

| identity | rel err |
|---|---|
| 1a dDinv[e,i,L(R)] = <dOut[tgt,i], v_R>, v_R = z_m V_m[R]^T (+c0_r for m0) recomputed from z = act(zp)*g | 4.2e-16 |
| 1b dDinv = z_m . Wt[tgt,i,R] + dOut[tgt,i].c0_r, Wt[n,i,R,:] = dOut[n,i,:] V_m[R] (per node / per tile) | 7.8e-16 |
| 2  dz_m[e] = sum_{(i,R) block-diag} Dinv[e,i,L(R)] Wt[tgt,i,R]  (dz without the dv rotation) | 8.0e-16 |
| 4  da via 128-col dh chunks, block order m2 -> m1 -> m0, dgate chunks last; dradial / dD from it | 7.7e-16 / 5.0e-16 |
| 3  dx = CSR segment sum over src of per-edge D^T dys  +  tgt side as per-128-tile node reduction (coef = D, two 64-edge halves into one accumulator, each node in exactly one tile) | 6.4e-15 |

Only the 35 block-diagonal (i, L) pairs per edge are formed (l-block of i == l-block of L(R)):
m0 rows -> 1+3+5 = 9 pairs, m1 -> 3+5+3+5 = 16, m2 -> 5+5 = 10.

## 3. Fused kernel design v0 (64-edge half tiles, edges on M = 64) -- SUPERSEDED by 3c (M = 64 is half rate)

Unit of work: one 64-edge half of a forward 128-edge node-aligned tile (same order as save_z / save_g;
CTA processes both halves of a 128-tile back to back so per-tile node state — dOut rows, x[tgt]
rows, the tgt-side dx accumulator — is loaded / written once per 128-tile).

Per m-block, order m2 -> m1 -> m0 (m0 last: dgate is complete only after rows M1..M8):

| step | op | shape (M=64) | operands |
|---|---|---|---|
| dv | producers (CUDA cores) | dv_R = sum_i Dinv[e,i,L(R)] dOut[slot,i,:] | dOut rows of the <= 7 tile nodes staged in SMEM once per 128-tile (fp16, 16 KB); Dinv 35 coeffs/edge in regs |
| dz_m | SS MMA | N = K_m (m0 384, m1 512, m2 256), K = nrows*128 | A = dv k-tiles (A ring), B = V_m (TMA ring) |
| z_m | producers | z = act(zp)*g from save_z/save_g (ilv, coalesced) | A ring k-tiles |
| v_m | SS MMA | N = nrows*128, K = K_m | A = z k-tiles, B = V_m^T tiles (forward conv2 weights) |
| dh epi | TMEM -> regs -> SMEM | dzp = dz*act', dgate partials | dh_m buffer in SMEM (fp16, m0 640 cols = 80 KB max) |
| dDinv epi | TMEM -> regs | 35 dots/edge of 128 with dOut rows in SMEM (+ c0 term) | writes dDinv [E,81] via perm (35 floats/edge) |
| da_R | SS MMA, one unit per M-row R | N = 256 (src C / tgt C), K = dh_m cols (m0 640, m1 512, m2 256) | A = dh_m SMEM, B = W_m column block (TMA ring) |
| geo epi | TMEM -> regs | tgt half: y_t = D x[tgt] (x[tgt] in SMEM), dyt, dradial tgt half, dD_tgt; tgt dx via reduction MMA (coef = D) into a per-128-tile accumulator; src half: write da_src FP16 for the src pass | |

MMA FLOP / edge: dz 0.95 M + v 0.95 M + da 2.29 M (+ tgt reduction ~0.1 M) = 4.3 MFLOP
-> 16k: 2.5 TFLOP. M = 64 MMAs run at (probably) half the M = 128 rate -> ~2.2 ms if MMA-bound
(forward MMA work 2.1 TFLOP at M = 128 ~ 1 ms). This is the biggest risk of the 64-edge design;
alternative that keeps M = 128: see "open choices".

TMEM (per lane-half = 64 edges, 2 x 512 cols, accumulator 1 at lane offset 16 << 16):
* half A: dz_m (<= 512 cols), afterwards da_R ping-pong [0,256) / [256,512)
* half B: v_m (<= 512 cols); dG partial (256 fp32 cols) does NOT fit next to m1's v_m -> dG in a
  per-CTA global scratch (64 KB, L2 resident, fixed-owner thread order -> deterministic) or SMEM.
* tgt-side dx reduction accumulator Y^T [128 ch x 64 (slot,j)] is an M = 128 accumulator = 64 cols
  on BOTH lane halves -> needs cols [448,512) reserved => dz_m1 / v_m1 must be split into two
  N = 256 MMAs per k-tile (one into each lane half, same A k-tile -> no extra A traffic). Alternative:
  CUDA-core per-slot sums in SMEM in fixed order.

SMEM budget (bytes):
| buffer | size |
|---|---|
| A ring (dv / z k-tiles 64 x 64 fp16 = 8 KB) x 4 | 32 KB |
| dh_m (max m0: 64 x 640 fp16) | 80 KB |
| W/V TMA ring 2 x (N=256 x K=32 fp16 = 16 KB) ... 2 x 32 KB for N=512 | 32-64 KB |
| dOut rows of the tile nodes (7 x 9 x 128 fp16) | 16 KB |
| x[tgt] rows of the tile nodes (7 x 9 x 128 fp16) | 16 KB |
| tgt reduction operands (dyt^T 64 x 128 fp16 + coef 64 x 64) | 24 KB |
| barriers etc. | < 1 KB |
| total | 200-232 KB (227 KB max) -> W ring must be 32 KB (N=256 stages) |

Registers / warp roles (16 warps, 512 threads, entry 128):
0-3 dh epilogue (16x64b TMEM loads at lane base 32w: 2 threads/edge, 64 cols each) |
4-7 geometry + dDinv epilogue (16x64b at lane base 32w+16 for the half-B accumulators) |
8-11 producers (dv + z k-tiles) | 12 MMA | 13 TMA | 14-15 spare (dOut / x[tgt] staging, perm-indexed
outputs). Budgets e.g. 168/168/104/48 -> 128*(40+40-24-80) < 0 balanced (check rule in BRIEF).

MMA instructions per 64-edge half (K = 16 per instruction): dz 3712*... = sum_m K_m/16 * (N_m/256)
~ 232 x2 (N-split) ; v similar ; da 9 units x (K_m/16) = 3*40 + 4*32 + 2*16 = 280 -> ~750 MMAs
per half-tile (forward: ~600 per 128-tile; MMA-warp issue + handshake was the forward's critical
path -> expect the same here; use K = 32/64 TMA stages).

HBM bytes per edge (16k, fp16 unless noted): read save_z/g 2.8 KB, radial tgt half 1.5 KB, D + Dinv
0.65 KB; write dradial tgt half fp32 3 KB, da_src 2.3 KB, dDinv/dD partial 0.3 KB.
src pass: read da_src 2.3 KB + radial src half 1.5 KB + D; write dradial src half 3 KB, dD.
Total ~10 GB at 16k (today ~20 GB) -> ~2.5 ms bandwidth floor. dradial fp32 (3.6 GB) is the
largest single item (contract output; folding the radial-MLP backward in would remove it).

Expected: fused kernel ~3.5-4 ms + src pass (node-parallel, x[src] loaded once per node, no gathers)
~1.5-2 ms -> ~5.5 ms at 16k vs 13.6 today.

### Why a src pass instead of x[src] in the fused kernel
Geometry needs y_src = D x[src] (35 MAC/ch) per unit R; l=2 rows appear in all three m-blocks, so
x[src] would be gathered per unit (9 KB/edge from L2, 3.5 ms in the old part-2 attempt) or staged
(64 x 9 x 128 fp16 = 147 KB, does not fit), and the per-edge D^T dys must be accumulated across units
of different m-blocks (fp32 64 x 9 x 128 = 295 KB). Writing da_src (2.3 KB/edge) and doing the src
side node-parallel (x[n] once per node, dx in registers -> deterministic, no CSR segment sum) is
simpler and its bytes are modest. The tgt side needs only the <= 7 tile nodes: fully on chip.

### Open choices (decide when implementing)
* M = 64 MMA rate. If MMA-bound: 2-CTA cta_group::2 with M = 128 (64 rows per CTA) — check rate.
* dDinv: v recompute (above, +0.95 MFLOP/edge MMA, needs z k-tiles) vs Wt per tile (1b: per-tile GEMM
  dOut_tile[64 x 128] x V_m, 0.47 MFLOP/edge, but Wt as B operand is 114 KB for m1 -> does not fit).
* dz via 2 (coef . Wt) would remove the dv producers but Wt again does not fit SMEM; keep producers.

## 3b. MMA rate probe -> transposed formulation (2026-11-24 04:15)

`python benchmarks/uma_fused/probe_m64_rate.py [first cfg index]`: one CTA per SM, operands resident in
SMEM, back-to-back SS MMAs (K = 16 each), 148 SMs:

| M x N | ns / MMA / SM | TFLOP/s |
|---|---|---|
| 128 x 256 | 66.9 | 2384 |
| 128 x 128 | 33.5 | 2378 |
| 128 x 64 | 25.5 | 1565 |
| 128 x 32 | 21.2 | 939 |
| 64 x 256 | 66.6 | 1197 |
| 64 x 256, two accumulators (lane offset 16 << 16) alternating | 66.1 | 1205 (no overlap) |
| 64 x 128 | 33.6 | 1186 |
| 64 x 64 | 17.3 | 1152 |

=> an M = 64 MMA costs the same time as M = 128 (half the FLOP rate), and two M = 64 accumulators in
the two lane halves do not run concurrently. Per-instruction floor ~17-21 ns.
With edges on M (64-edge tiles) the backward's ~2.5 TFLOP (dz + v recompute + da) needs >= 2.1 ms of
tensor time. **Transposed formulation** (weights are the A operand, M = 128 weight rows; edges are N):

    dz_m^T [K_m x E]   = V_m^T [K_m x nrows*C]   . dv_m^T          A = V_m^T  (= bwd_dz's B tensors)
    v_R^T  [C x E]     = V_m[R rows] [C x K_m]   . z_m^T           A = V_m    (= forward conv2 B)
    da_R^T [2C x E]    = W_m[:, R]^T [2C x Kdh]  . dh_m^T          A = W_m^T  (= bwd_da's B tensors), 2 M-tiles

* B operands = edge data [N = edges x K]: dv / z from producers (lane = edge, K-major rows, as today);
  dh from the dh epilogue whose lane = hidden channel -> written MN-major (64 edges contiguous per channel).
* Rate at N = 64 (64-edge halves): 1565 TFLOP/s -> ~1.6 ms of tensor time at 16k; N = 128 (full
  128-edge tiles) 2378 -> ~1.05 ms but TMEM gets tight (dz_m1^T = 4 x 128 = 512 cols).
* TMEM is small in this form (lanes = channels, cols = edges): dz_m^T m0/m1/m2 = 192/256/128 cols,
  v_m^T same, da_R^T 128 cols per R, dG^T (gate grad, lane = h, cols = (gate, e)) 128 cols -> dG lives in
  TMEM, owned by one thread per lane: deterministic, no scratch.
* Epilogues with lane = channel: dradial rows (e, rr, side) are 128 contiguous floats -> one coalesced
  512 B store per (e, rr, side) by a warpgroup; x[tgt] / dOut rows from SMEM indexed by channel (no bank
  conflicts), D[e] scalars are warp-uniform (SMEM broadcast). Reductions over channels (dD = dy . x^T,
  dDinv = dOut . v) become small MMAs: [(slot, j) 64 x C] . [C x E] with the tile's x[tgt] / dOut rows as A
  (64 rows = <= 7 slots x 9) and dy^T / v^T (written MN-major to SMEM by the epilogue) as B; each edge
  then picks its own slot's rows. tgt-side dx: per-slot sums over the edge columns (lane = channel holds
  the running sums of the current slot in registers; edges are grouped by slot) -> deterministic.
* saved zp / g are edge-interleaved (lane = edge friendly); a lane = channel epilogue reads them with
  2-byte strided loads -> stage the tile's 16 B ilv chunks through SMEM (bulk copy) or ask for a
  channel-major save layout (possible contract request, not yet needed).

### Weight redundancy (coordinator, 04:15): W1, W2, V1, V2 are [[A, B], [-B, A]] in out/in halves
In the transposed form the weights are the A operand: the second output half (M-tile) = rows [-B | A] =
the first half's rows [A | B] with the two K halves swapped and the first negated -> stream only [A | B]
and issue the second M-tile's MMAs with the B-operand k-tiles of the other K half and
`tcgen05.Field.NEGATE_A` on the k-steps of the negated half. Same MMA count, ~30 % fewer weight bytes
(W/V ring sized for the unique half: m1 da^T A-tile 256 rows x 512 K -> 128 x 1024 unique, etc.).
Applies to dz (V1, V2), v recompute (V1, V2) and da (W1, W2); W0 / V0 (m0) have no such structure.
Checked on the captured weights (04:55): W1, W2, V1, V2 = [[A, B], [-B, A]] (out rows x in cols) exactly
(max deviation 0.0); the transposes used as A operands have the same form [[P, Q], [-Q, P]].
Scheduling consequence: A tile (mt, kt) of the first M half serves M-tile mt + M/2 with the B k-tile of
the OTHER K half (kt +- K/2), negated when that B k-tile is in the first K half -> produce B k-tiles in
pairs (kt, kt + K/2) and keep both resident; for da, units R and R + 2 of m1 (rows 0-511 vs 512-1023
of W1^T, i.e. M-rows M3/M4 with M5/M6) and M7 with M8 of m2 are issued together (two da accumulators).

## 3c. Transposed fused backward, per 64-edge half tile (N = 64) — budget (implemented as step 1; its 1-CTA weight stream is too slow -> move to the 2-CTA variant of 4a.1, which keeps this per-CTA SMEM layout but halves per-SM weight bytes)

Building blocks verified on HW (`python benchmarks/uma_fused/probe_bwd_transposed.py`, 04:25):
dz^T = V2^T . dv^T (A = weights K-major M = 128, B = thread-written dv K-major N = 64) 4.3e-7;
lane = channel epilogue (32x32b TMEM loads, thread = hidden channel, 64 edge cols) writing dh MN-major
into SMEM; da^T = W2[:, R]^T . dh^T (B MN-major) 1.3e-5 (= fp16 rounding of dh); and the SO(2)
redundancy trick (second M-tile issued from the first M-tile's SMEM rows with K halves swapped and
`tcgen05.Field.NEGATE_A` on the first half) exact. SMEM layouts: A ((128,16),1,(4,4),stages) K-major
128B-swizzle, B K-major ((64,16),1,(4,4),1), B MN-major ((64,16),1,16,1):((1,64),0,1024,0); thread
writes as `s[((row, k % 16), 0, k // 16, stage)]` (row = m or edge).

Per 128-edge forward tile: stage dOut rows (<= 7 nodes x 9 x 128, fp16 16 KB) and x[tgt] rows (16 KB)
once; then two 64-edge halves h = 0, 1. Per half, m-blocks m2 -> m1 -> m0:

| unit | MMA (M = 128 weight rows, N = 64 edges, K = 16) | count / half |
|---|---|---|
| dz_m^T, K-outer: every dv k-tile feeds all K_m/128 M-tiles | V_m^T tiles x dv | 232 (m0 72, m1 128, m2 32) |
| v_R^T (dDinv), two R per pass (z k-tiles produced <= 2x) | V_m[R] x z | 232 |
| da_R^T, 2 M-tiles (src C, tgt C) per R | W_m[:, R]^T x dh_m | 560 |
| total | | ~1024 MMAs x 25.5 ns = 26 us / half -> 63 halves per SM at 16k = 1.6 ms |

TMEM (lanes = output channels, cols = edges):
| cols | use |
|---|---|
| [0, 256) | dz_m^T (192 / 256 / 128 cols), then da_R^T ping-pong 2 x 128 once dh_m is in SMEM |
| [256, 384) | dG^T: lane = gate channel h, cols = (gate 0/1, edge): accumulated over all 8 gated rows by the dh epilogue (owner thread fixed -> deterministic) |
| [384, 512) | v_R^T ping-pong 2 x 64 |

SMEM:
| buffer | bytes |
|---|---|
| weight A ring 4 x (128 rows x 64 K fp16) | 64 KB (unique SO(2) halves only for m1 / m2) |
| B ring (dv / z k-tiles, 64 e x 64 K fp16) x 4 | 32 KB |
| dh_m (MN-major, m0 = 640 K x 64 e fp16) | 80 KB |
| dOut rows + x[tgt] rows of the tile nodes (fp16) | 32 KB |
| total | 208 KB + barriers |

Warp roles (16 warps): 0-3 dh epilogue (lane = hidden channel: dzp, dgate, dh -> SMEM, dG in TMEM),
4-7 geometry + dDinv epilogue (lane = channel: da^T -> tgt side y_t = D x[tgt] (x from SMEM, D warp-
uniform), dyt, dradial tgt half (coalesced 512 B rows), dD_tgt + dDinv via cross-lane reductions or small
MMAs (open), tgt-side dx running per-slot sums in registers (edges grouped by slot) flushed per slot;
src side: write da_src FP16 per edge (lane = channel -> 256 B coalesced rows) for the src pass),
8-11 producers (dv from dOut SMEM rows x Dinv coefs, z = act(zp)*g from save_z / save_g), 12 MMA,
13 TMA, 14-15 staging (dOut / x[tgt] rows, zp / g chunk staging for the lane = channel epilogue).
src pass (Triton, node-parallel over src CSR, = node_bwd side 0 with da_src only): y_s = D x[n],
dradial src half, dD_src, dx[n] in registers.

## 4. Experiments log

| time | experiment | result |
|---|---|---|
| 04:05 | fp64 identities (section 2) | all 1e-15 |
| 04:10 | dinv_v2 Triton (per 128-tile, Wt = dOut_tile.V_R then z.Wt^T, nw 8) 2k | 1.05e-3 vs fp64, reproducible, 0.40 ms (old saved-v kernel 0.11) |
| 04:12 | same 16k --no-ref, nw 4 / 8 | 6.95 / 2.65 ms (old 0.42): ~570 GFLOP of tl.dot at ~215 TFLOP/s; not viable as interim |
| 04:15 | probe_m64_rate.py | table in 3b: M = 64 half rate -> transposed design |
| 04:30 | cute_block_bwd_fused.py step 1 v1 (scalar epilogues; copy `cute_block_bwd_fused_v1_scalar.py`), 2k layer 1 | **correct**: dA vs old chain 1.6e-6 rel; through node_bwd dx 9.4e-4, dD 1.0e-3, dradial 1.16e-3, dDinv 1.10e-3 (saved-v kernel) vs fp64; bitwise reproducible; 4.06 ms (old dz+da 0.41 + 0.66): dh epilogue serialised on global dG RMW (load-after-store, no batching). Compile ~105 s. |
| 04:33 | v2: dh epilogue loads batched before stores (`cute_block_bwd_fused_v2_nocluster.py`) | 4.05 ms (no change) |
| 04:41 | ablation 2k (`--probe`): 1 no dh-epilogue work 2.40, 2 no dA stores 3.68, 7 skeleton (no epilogues, producers without loads) 1.08 ms | skeleton alone = old dz+da time |
|  | **diagnosis**: weight stream. Every 64-edge half re-streams ALL weights (dz V^T 0.95 MB + da W^T 2.3 MB = 3.2 MB per 64 edges, 2x the forward's 3.4 MB per 128 edges) -> 16k: 9064 halves x 3.2 MB = 29 GB L2->SMEM ~ 3 ms floor at ~10 TB/s; per SM ~43 us/half at the forward's measured ~75 GB/s per SM ring rate. Fixes: (a) cluster TMA multicast of the weight (A) tiles across CLN CTAs (all halves run the identical unit sequence -> lockstep is natural, unlike the forward); (b) SO(2) redundancy (-30 % bytes); (c) N = 128. | |
| 04:45 | v3: CLN = 2 cluster, weight A tiles TMA-multicast (PipelineTmaUmma with cta_layout_vmnk (1, CLN, 1), mcast_mode = 2, loops over half-tile groups `hf = hg * CLN + rank`), 2k | correct (same errors), reproducible, 3.66 ms (was 4.05) |
| 04:49 | v4: dh epilogue vectorised (32 edges of one channel -> one autovec_copy into MN-major sDh), CLN 2, 2k | correct, reproducible, 3.66 ms (no change); skeleton (probe 7) 1.10 ms = unchanged by multicast -> skeleton is NOT weight-bandwidth bound but latency / handshake bound (~120 us per half-tile group at 2k) |
| 04:56 | v4 at 16k layer 1 (--no-ref) | dA vs old chain 2.0e-6 rel (== the fp64-verified old chain, full 580k edges); **24.8 ms** (old bwd_dz 2.66 + bwd_da 4.47); skeleton (probe 7) 6.3 ms |
| 04:56 | v5 = v4 + A_STAGES 6 (`cute_block_bwd_fused_v5_cl2_a6.py`, current file), 2k | correct, 3.31 ms (v4 3.66): deeper weight ring helps -> the skeleton is bytes-in-flight bound |
| 05:00 | v5 16k ablations (other jobs on the GPU during part of the timing -> +-10 %): probe 1 (no dh epilogue work) 12.8 ms, probe 2 (no dA stores) 21.2 ms, full 24.8, skeleton 6.3 | dh epilogue ~12 ms, dA scalar stores ~3.6 ms, producers + rest ~6 ms on top of the skeleton |
| 05:02 | v5 2k layer 0: dA 2.4e-6; dx 8.9e-4, dD 8.1e-4, dradial 1.06e-3, dDinv 1.95e-3; reproducible -> all 4 layers verified |
| 05:01 | v5 2k correctness layers 2 / 3 (layer 1 above) | dA vs old 1.9e-6 / 2.1e-6; dx 9.7e-4 / 9.2e-4, dD 1.04e-3 / 8.8e-4, dradial 1.17e-3 / 1.03e-3, dDinv (saved-v) 1.48e-3 / 1.28e-3; reproducible |
| 05:05 | v5 16k layer 1 `--max-edges 200000` vs fp64 | dA vs old 2.9e-6; dx 9.4e-4, dD 1.01e-3, dradial 1.17e-3, dDinv 1.24e-3; reproducible |
| 05:03 | `probe_2cta_rate.py`: cta_group::2, M = 256 over the pair, operands in SMEM | N = 128: 33.6 ns / MMA per pair = 2374 TFLOP/s (full rate); N = 64: 1764; N = 256: 2408 -> the 2-CTA plan (4a.1) runs its MMAs at full rate |
| 04:25 | probe_bwd_transposed.py (dz^T -> lane = channel epilogue -> dh MN-major -> da^T; + NEGATE_A redundancy) | 4.3e-7 / 1.3e-5, redundancy trick exact |

## 4a. Session-1 conclusion (05:00): where the transposed N = 64 kernel stands and why

The fused dz -> dh (on chip) -> da kernel is CORRECT (dA = old chain to 2e-6 at 2k and 16k; all four
grads through node_bwd at today's accuracy vs fp64; bitwise reproducible) but SLOW: 16k 24.8 ms vs
7.1 ms for the two kernels it replaces; 2k 3.3 ms vs 1.07.
1. Skeleton (MMA + weight TMA + handshakes, no epilogue work) = 6.3 ms at 16k: every 64-edge half
   streams 3.2 MB of weights into its SM (~50 KB of weight bytes per edge, 2x the forward's per-edge
   bytes); delivery is bytes-in-flight / latency bound per SM (A_STAGES 4 -> 6: 3.66 -> 3.31 ms at 2k;
   cluster multicast did not change the skeleton: multicast cuts L2 reads, not the per-SM ring
   latency). => per-SM weight bytes per edge must drop >= 2x: **2-CTA cta_group::2 MMAs** (M = 256 =
   both CTAs' 128 weight rows, N = 128 = 64 edges per CTA's B): each CTA loads HALF of every weight
   tile, MMAs at full rate (M = 256 x N = 128). Consequence: CTA v receives output rows [128 v, 128 v +
   128) for all 128 edges (for da^T: CTA 0 = src half, CTA 1 = tgt half -> geometry splits naturally by
   side!), so dh (needed by each CTA as B for ITS 64 edges, all K) must be exchanged over DSMEM: each
   CTA writes the peer's 64 edges of the dh channels it produced into the peer's dh buffer
   (st.shared::cluster + cluster barrier). TMEM per CTA: dz pairs 256 cols (m1: 2 x 128), da 128 per
   R (ping-pong 256): fits. Plus the SO(2) redundancy (-30 % bytes) and >= 6 A stages.
   (Alternative without 2-CTA: N = 128 in one CTA does NOT fit: dh_m0 for 128 edges = 160 KB SMEM,
   and K-chunked da would need 1024 TMEM cols for m1.)
2. Epilogue = 24.8 - 6.3 = 18.5 ms at 16k, mostly the dh epilogue: with lane = channel each thread
   loads saved zp / g as 2-byte scalars at 16-byte stride (the save layout is edge-interleaved for
   lane = edge consumers) -> ~1150 scalar loads per thread per half tile (LSU bound), plus the global
   dG RMW. Fix: stage the tile's zp / g ilv blocks into SMEM with bulk copies (warps 14-15) and read
   them transposed; dG in TMEM. (Or a contract change: save zp / g column-major per 128-edge tile,
   (E/128, ncols, 128) -- costs the forward its 16-byte vector stores; prefer SMEM staging.)
   Vectorising the dh SMEM writes (v4) gave nothing; batching the loads (v2) gave nothing.

## 4b. Next steps (in order) for the fused kernel

1. Restructure to 2-CTA pairs (cta_group::2, M = 256, N = 128; see 4a.1). Build it as a probe first
   (extend `probe_bwd_transposed.py`: 2-CTA dz^T -> dh exchange over DSMEM -> da^T; `probe_2cta.py`
   has the verified 2-CTA allocation / pipeline / TMA patterns), then port the kernel.
2. dh epilogue: zp / g staged through SMEM (bulk copy of the ilv blocks), dG in TMEM (4a.2).
3. Weight ring: >= 6 stages, SO(2) redundancy (NEGATE_A, verified), K = 128 stages if handshakes show up
   (instrument the MMA warp's waits with clock64 like the forward's `--probe 128`).
4. Overlap across m-blocks: dz(m+1) MMAs before da(m) (dz acc released before dh commit; TMA order
   changed accordingly).
5. Then the remaining design (3c): v^T MMAs + dDinv (contract v2), tgt-side geometry in the da
   epilogue (with 2-CTA: the tgt half lives on CTA 1, src half on CTA 0), da_src out + node-parallel src
   pass, and finally the wrapper flag in fused_block._bwd_impl + test_autograd.py.

Commands (always `source /mnt/home/hqin1/git/Dynamis-wt/bwd/wt_env.sh` first):
* correctness 2k: `R_ILV=1 timeout 900 python benchmarks/uma_fused/test_bwd_fused.py --capture $UMA_CAP2K --layer 1`
  (prints dA vs old chain, the 4 grads vs fp64 through node_bwd, reproducibility, timings). Compile ~100 s.
* ablation: add `--no-ref --probe N` (1 no dh epilogue, 2 no dA stores, 4 producers without loads).
* 16k: `--capture $UMA_CAP16K --no-ref`.
* Pitfall: do not wait with `until ! pgrep -f "test_bwd_fused.py --capture"` -- pgrep matches the
  waiting shell's own command line (never ends).

## 5. Contract requests

none so far (contract v2 is sufficient: zp + g suffice for dDinv, verified in fp64).


---------------------------------------------------------------------------------------------------
# Round 2 (2026-11-24 05:18-07:16 UTC, new node; same worktree / GPU 1)

## R2.0 STATUS (read first) -- updated 06:05 (final for this job)

**Best backward = split chain `FusedEdgeBlockSplit` (`fused_block_split.py`), contract v2 (no saved v):**
S0 per-node Wt = dOut . V (3 cuBLAS GEMMs by l-block, `split_s1.s0_wt_lb`) -> S1 generated CUDA
(`split_s1_cu.py`: dz, dh, dgate, dDinv per edge from its target's Wt) -> S2 3 cuBLAS FP16 GEMMs da = dh . W ->
S3 generated CUDA node kernel (`node_geo_cu.py`: dx, dD, dradial; one warp per node and side).
16k layer 1 through autograd (final kernels, 06:10): fwd+bwd **20.26 -> 12.26-12.28 ms** (backward 13.3 -> **5.3**;
fwd 6.94 unchanged); 2k: 3.24 -> 2.06 (backward 2.13 -> **0.95**). Round 1's fused-kernel plan (2-CTA, projected ~5.5 ms
incl. a node pass) was NOT pursued: the split chain already beats that, is verified, and every stage is replaceable.
Stage times 16k (harness, +-0.3 ms run-to-run): S1 2.2 (incl. S0 0.22) | S2 1.09 | S3 2.16-2.33 (row-major radial = the
library path) / 2.6 (ilv). 2k: S1 0.41 | S2 0.16 | S3 0.44 | total 1.02.
Accuracy ~1.5-2x BETTER than today on every gradient (fp32 CUDA-core math), bitwise reproducible, 2k all 4 layers +
16k --max-edges verified (tables R2.4 / R2.6).
Commands:
* stage harness: `R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP2K --layer 1 --s1 cuda --s3 5 [--no-ref] [--max-edges N]`
* library / autograd: `python benchmarks/uma_fused/test_autograd_split.py --capture $UMA_CAP2K --layer 1 --split [--no-ref]`
CUDA kernels are generated Python -> .cu -> `nvcc -O3 -arch sm_100a -shared` (~10 s, cached in /tmp/uma_*_cu_<uid>/ by
source hash) and called via ctypes on torch's current stream (needs nvcc at runtime: PACKAGING QUESTION for the
coordinator -- they could live in dynamis_model's (empty) C++ extension, or be ported to CuTe DSL).

New node check: `test_autograd.py --capture $UMA_CAP2K --layer 1` = round-1 numbers (out 4.18e-4, dx 9.39e-4,
dD 1.00e-3, dDinv 1.10e-3, dradial 1.16e-3, reproducible, 3.24 ms).

## R2.1 Split vs fused decision (05:40)

Stand-in timings, 16k layer 1 (E = 580148, Ep = 619776, N = 16002), random operands, real graph:
`R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/probe_split_bwd.py --capture $UMA_CAP16K`

| stand-in | ms |
|---|---|
| copy 2.86 GB (r+w) | 0.84 (6.8 TB/s) |
| fp32 fill 3.8 GB (= dradial size) | 0.50 (7.7 TB/s) |
| da = dh . W, 3 cuBLAS fp16 GEMMs (dh [Ep,1408] row-major, strided A slices -> da0/1/2 [Ep,768/1024/512]) | **1.13** (1255 TFLOP/s; m0 0.46, m1 0.61, m2 0.24) |
| dense dz = dv . V (3 GEMMs, separate outputs) | 0.56 (0.68 with strided out = extra copies) |
| per-node Wt = dOut . V (see below; batched matmul stand-in, untuned) | 1.11 (should be ~0.1: 0.45 GB; bmm with M = 1/3/5 is the wrong call) |
| today's node_bwd: `_node_bwd_kernel` / `_dinv_kernel` (saved v) / `ddp.sum(1)` | **4.93** / 0.42 / 0.29 |

Key observation (new): **dz and dDinv do not need a dense GEMM at all.** With the per-node
Wt[n, i, R, :] = dOut[n, i, :] . V_m[R] (identity 1b/2 of section 2, fp64-verified in round 1):
  dz_m[e]          = sum_{(i,R) block-diag} Dinv[e, i, L(R)] Wt[tgt, i, R]       (35 pairs, no dv rotation)
  dDinv[e, i, L(R)] = z_m[e] . Wt[tgt, i, R] + <dOut[tgt, i], c0_R> (m0)
Per 128-edge tile (<= 7 tgt nodes) both are tile GEMMs against the SAME B tile Wt_tile[(slot, pair) <= 7 x 16, 128 h]
per M-row r: dz_r = Coef [128 e, 7*16] . B_r and P += z_r . B_r^T, Coef[e, (s,p)] = Dinv[e, pair p] * (slot(e) == s).
MACs per edge: 2 x 7 x 16 x 1152 (padded) = 258k vs 950k for dense dz + v recompute -> and no dv / z / v
materialisation. Wt for all nodes: 14208 fp16 values per node = 0.45 GB at 16k, each node read by exactly one tile.

Per-stage floors of the split chain at 16k (bytes at ~6.8 TB/s, measured GEMM rates):
| stage | what | bytes / FLOP | floor | realistic |
|---|---|---|---|---|
| S0 | Wt = dOut . V per node (3 GEMMs by l-block) | 0.45 GB, 0.14 TFLOP | 0.07 | 0.1 |
| S1 | per tile: dz via Coef . Wt, dzp / dgate epilogue, dDinv via z . Wt^T -> dh [Ep, 1408] fp16 row-major + dDinv [E, 81] | read zp/g 1.74 GB + Wt 0.45 + Dinv 0.2; write dh 1.74 + dDinv 0.19 = 4.3 GB; 0.32 TFLOP padded | 0.65 | 1.0-1.5 (Triton) |
| S2 | da = dh . W (3 cuBLAS GEMMs) | 1.42 TFLOP, read 1.74 GB, write 2.85 GB | 1.13 measured | 1.13 |
| S3 | node / geometry (dx, dD, dradial) | read da 2.85 + radial 1.9 + D 0.2; write dradial 3.56 + dD 0.2 (+ re-read) = 8.9 GB | 1.3 | 1.8-2.2 |
| total | | | ~3.2 | **~4.1-5.0 ms** (today 13.6; 2-CTA fused plan ~5.5 projected, not built, high risk) |

Why today's node_bwd is 4x off its 1.3 ms floor: one program per (node, 64-channel half), ONE warp, a serial
per-edge loop (latency chain gather -> 16x16 dots -> stores; 9 of 16 rows padding), D loaded 4x per edge,
dD written as [E, 4, 81] fp32 partials (0.75 GB) + a sum pass (0.29 ms) + torch.where passes.
Fix (S3 below): batch 8 edges x 16 L-rows = 128-row tiles per iteration (M = 128 tensor-core dots), all 128
channels per program (no channel partials), 4 warps, one launch per side (tgt pass writes dx / dD, src pass
adds in a fixed order -> deterministic, no partial buffers).

Saved y = D x (fwd agent offer): NOT useful for this path: S3 is node-parallel with x[n] loaded once per node,
y = D x costs 35 MAC / channel on chip (a tensor-core dot with K = 16), while reading saved y would add a
2.7 GB read per layer (> 0.4 ms) and dD still needs x. Decline.

**Decision: split pipeline** (S0 torch, S1 Triton, S2 cuBLAS, S3 Triton). Every stage is independently testable,
everything is Triton / cuBLAS (no 100 s CuTe compiles), expected ~4-5 ms vs ~5.5 for the risky 2-CTA kernel.
Order of work: S3 first (biggest single piece, plugs into today's chain directly), then S1 + S2 (replace
bwd_dz + bwd_da + the saved-v dDinv kernel), then wire into fused_block behind a flag.
Later (CuTe): fuse S2 -> S3 tgt side (da never in HBM, -0.8 ms) and S1 into one kernel.

## R2.2 S3 (node / geometry) experiments — harness `benchmarks/uma_fused/test_split_bwd.py`

`R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP2K --layer 1 --s1 torch --s3 {1,2,3} [--be B --nw W] [--no-ref] [--old]`
(save_z / save_g produced by torch fp32 -> FP16 ilv, no CuTe compile; `--s1 torch` = fp32 torch stand-in for S1
(slow, ~9 ms at 2k, timing irrelevant); S2 = 3 cuBLAS GEMMs into da0/da1/da2 row-major; S3 selectable.)
The torch S1 stand-in writes unmasked dDinv (off-block garbage; only block-diag is compared).

| # | S3 variant | 2k ms | 16k ms | errors 2k L1 (dx / dD / dradial) | notes |
|---|---|---|---|---|---|
| old | node_bwd (`_node_bwd_kernel` + saved-v dinv) | 0.91 | 4.93 + 0.42 + sum 0.29 | 8.4e-4 / 9.3e-4 / 1.06e-3 (round-1 chain) | config sweep (cb 32/64/128, nw 1-8, nst 2/3): 4.92 best = default |
| 1 | `node_geo.py`: 8 edges x 16 L-rows = 128-row tiles, tf32 dots (y, S-sum for dradial, dD, dx^T) | 2.3-3.0 | - | 8.4e-4 / 9.3e-4 / 1.06e-3, reproducible | 255 regs + spills, 221-352 KB SMEM (fp32 dot operands) -> 1 CTA / SM |
| 2 | `node_geo2.py`: generated, every (L, j) pair unrolled, CUDA-core FMA on [BE, 128] tiles, tl.sum for dD (axis 1) / dx (axis 0) | 1.15 (be 4 nw 1) | 7.0 | **5.1e-4 / 4.7e-4 / 6.4e-4** (fp32 math: better than today), reproducible | ablation 16k (`NG2_ABL`): no dD reductions 4.4, no dx reductions 4.7, neither **1.86** -> the 70 cross-lane tl.sum per iteration cost ~5 ms; loads + y + dradial alone run at ~4.5 TB/s |
| 3 | `node_geo3.py`: per M-row small dots (BE = 16 edges: y = Dr.x, dD = dy.x^T, dx^T += dy^T.Dr) | 1.9-2.4 | 12-14 | 8.4e-4 / 9.3e-4 / 8.1e-4 | Triton small-M dots + layout conversions: worst |

Conclusion so far: Triton cannot express the two per-edge reductions (35 dots over channels for dD, the
edge-sum for dx) cheaply; the memory part alone is 1.86 ms. Next: S3 as a raw CUDA kernel (load_inline):
one warp per (node, side), lane = 4 channels, x / dx in registers, dD via a warp reduce-scatter
(35 values -> ~46 shuffles per edge instead of 175), no cross-warp traffic, fixed order.
| 4 | `node_geo_cuda.py` (CUDA via torch load_inline, constexpr-array loops) | 1.65 | 7.0 | 5.1e-4 / 4.7e-4 / 6.4e-4 | 5 min build (torch headers); cuobjdump: STACK 448 B -> x / dx / partial arrays in LOCAL memory. Dead end, use 5 |
| **5** | **`node_geo_cu.py`: GENERATED straight-line CUDA (named scalar registers), plain nvcc -> .so via ctypes (~10 s build, cached by source hash in /tmp)**; one warp per (node, side), lane = 4 ch, D broadcast by shuffles, dD by warp reduce-scatter (31 + 15 shuffles / edge) | **0.475** | **2.74** (radial ilv) / **2.35** (radial row-major) | 5.1e-4 / 4.7e-4 / 6.4e-4 with torch S1; reproducible | 156 regs, no spills; edge ids / orig fetched 32 at a time per warp (2.99 -> 2.74). `__launch_bounds__` min-blocks 4 (128 regs, small spill) 2.91, 5: 4.2, 6: 6.0. Copy `node_geo_cu_best_2.99.py` (before id batching) |

S3 = `node_geo_cu` replaces node_bwd + ddp.sum + torch.where (16k: 4.93 + 0.29 + ~0.1 -> 2.74; 2k 0.91 -> 0.475,
both incl. the two launches) with BETTER accuracy (fp32 CUDA-core math instead of tf32 dots).
Radial ilv costs S3 0.39 ms at 16k (src-side gathers read 16 B pieces at 2 KB stride = half-used 32 B sectors)
-> possible contract request: radial row-major (or a 64 B-chunk interleave) for the backward.

## R2.3 S1 (dz / dh / dDinv from per-node Wt) experiments

| # | S1 variant | 2k ms | 16k ms | notes |
|---|---|---|---|---|
| 1 | `split_s1.py` Triton, per 64-edge half tile, tensor-core dots Coef[64, 7x16] . B and z . B^T against the tile nodes' Wt rows | 1.27-1.42 | **9.1** | correct (2k L1 with CUDA S3: dx 6.3e-4, dD 5.8e-4, dDinv 6.3e-4, dradial 7.4e-4; reproducible) but 255 regs + 262-998 B spills for every BE / nw tried (dsg0 / dsg1 / acc / dz [64,128] fp32 live together); also 7x padded work (all 7 slots) |
| **2** | **`split_s1_cu.py`: generated straight-line CUDA, one warp per edge (lane = 4 h), only the edge's own 35 pairs (no slot padding: 2 x 14208 MAC / edge), Wt rows of the tgt node read through L1 (<= 7 nodes per 128-edge block), dDinv by warp reduce-scatter** | (1.25 incl. S0; host-bound) | **2.90 incl. S0** | 128 regs, no spills; 2k L1: dx 6.1e-4, dD 5.6e-4, dDinv 6.2e-4, dradial 7.3e-4; reproducible. Copy `split_s1_cu_best_2.90.py` |

## R2.4 End-to-end split backward, 16k layer 1 (first complete measurement, 05:48)

`R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP16K --layer 1 --s1 cuda --s3 5 --no-ref`
S1 (S0 Wt + CUDA) 2.90 | S2 cuBLAS 1.09 | S3 CUDA 2.68 | **total 6.62 ms** (today's chain ~13.6: bwd_dz 2.7 + bwd_da 4.6
+ node_bwd 5.2 + glue). 2k: total 1.35 ms (today 0.42 + 0.68 + 0.88 + glue ~2.1). Contract v2 (no saved v).

Correctness of the split chain (`--s1 cuda --s3 5`; save_z / save_g from torch fp32 -> FP16 ilv), vs fp64 hand backward,
block-diag entries for dD / dDinv (off-block written as exact 0), all bitwise reproducible:

| case | dx | dD | dDinv | dradial | round-1 / today (same case) |
|---|---|---|---|---|---|
| 2k layer 0 | 5.80e-4 | 4.13e-4 | 1.03e-3 | 5.98e-4 | 8.9e-4 / 8.1e-4 / 1.95e-3 / 1.06e-3 |
| 2k layer 1 | 6.10e-4 | 5.56e-4 | 6.16e-4 | 7.28e-4 | 9.4e-4 / 1.0e-3 / 1.10e-3 / 1.16e-3 |
| 2k layer 2 | 5.90e-4 | 5.46e-4 | 8.31e-4 | 6.14e-4 | 9.7e-4 / 1.04e-3 / 1.48e-3 / 1.17e-3 |
| 2k layer 3 | 5.60e-4 | 4.24e-4 | 7.35e-4 | 5.32e-4 | 9.2e-4 / 8.8e-4 / 1.28e-3 / 1.03e-3 |
| 16k layer 1, --max-edges 200000 | 6.13e-4 | 5.46e-4 | 6.24e-4 | 7.22e-4 | 9.4e-4 / 1.01e-3 / 1.24e-3 / 1.17e-3 |

=> ~1.5-2x MORE accurate than today's chain on every gradient (fp32 CUDA-core math in S1 / S3 instead of
FP16 dv / tf32 dots); the remaining error is FP16 storage of zp / g / Wt / dh / da.

Library wrapper (new file, original untouched): `fused_block_split.py` -> `FusedEdgeBlockSplit` (same forward,
`_bwd_split` = S0..S3; reads the library's row-major packed radial, so S3 runs its faster r_layout 0 path).
Test: `python benchmarks/uma_fused/test_autograd_split.py --capture $UMA_CAP2K --layer 1 --split` (without --split:
today's FusedEdgeBlock; --no-ref for 16k timing; prints forward-only time too).

## R2.5 END-TO-END through the library autograd path (real fused forward), 05:51

`python benchmarks/uma_fused/test_autograd_split.py --capture <cap> --layer 1 [--split] [--no-ref]`

| | 16k fwd only (with save) | 16k fwd+bwd | => bwd | 2k fwd+bwd | => bwd (fwd 1.11) |
|---|---|---|---|---|---|
| today (FusedEdgeBlock) | 6.93 | 20.26 | 13.33 | 3.24 | 2.13 |
| **split (FusedEdgeBlockSplit)** | 6.93 | **12.62** | **5.69** | **2.34** | **1.23** |

2k layer 1 through autograd vs fp64 autograd (split): out 4.18e-4, dx 6.61e-4, dwigner 5.89e-4, dwigner_inv 1.03e-3,
dradial 8.11e-4; bitwise reproducible (today: dx 9.39e-4, dD 1.00e-3, dDinv 1.10e-3, dradial 1.16e-3).
(16k split run used S1 v2 = segment-major Wt + batched tgt/orig loads; v2 re-verified at 2k L1: identical errors.)

S1 v2 (05:52): `s0_wt_seg` = Wt segment-major (one [N, nb, K_m] region per M-row R) so each of the 9 S0 GEMMs
writes in place (old: strided slice copies), + tgt / orig of a warp's 16 edges loaded once by lanes.
16k: S1 2.81 -> 2.35 ms (of which S0 0.44 -- launch / host bound: same 0.44 at 2k); split total 6.12 (radial ilv).
`S1_SEG=0` selects the old record layout.

## R2.6 Final verification (05:55-06:00, S1 v3 = l-block S0 `s0_wt_lb` (3 GEMMs + 1 ct GEMM), `split_s1_cu.py` default S1_SEG=2)

S1 v3: S0 = 3 cuBLAS GEMMs dOut[:, l-block] . Vcat_l (+ one fp32 GEMM for the c0 term) -> S0 0.24-0.28 ms (launch bound,
same at 2k and 16k), S1 16k 2.19 ms (v2 2.35, v1 2.81). Copy `split_s1_cu_best_2.19.py`.

Stage harness (`test_split_bwd.py --s1 cuda --s3 5`, radial ilv):
| case | dx | dD | dDinv | dradial | repro | S1 / S2 / S3 / total ms |
|---|---|---|---|---|---|---|
| 2k L0 | 5.80e-4 | 4.13e-4 | 1.03e-3 | 5.98e-4 | yes | 0.40 / 0.16 / 0.48 / 1.04 |
| 2k L1 | 6.10e-4 | 5.56e-4 | 6.16e-4 | 7.28e-4 | yes | 0.39 / 0.16 / 0.48 / 1.04 |
| 2k L2 | 5.90e-4 | 5.46e-4 | 8.31e-4 | 6.14e-4 | yes | 0.39 / 0.16 / 0.48 / 1.03 |
| 2k L3 | 5.60e-4 | 4.24e-4 | 7.35e-4 | 5.32e-4 | yes | 0.43 / 0.16 / 0.47 / 1.04 |
| 16k L1 --max-edges 200000 | 6.13e-4 | 5.46e-4 | 6.24e-4 | 7.22e-4 (S1 v2 run) | yes | 0.95 / 0.39 / 1.13 / 2.49 |
| 16k L1 full (timing) | | | | | yes | **2.19 / 1.09 / 2.81 / 5.94** |

Library autograd path (`test_autograd_split.py --split`, real CuTe forward incl. its FP16 zp / g; vs fp64 autograd):
| case | out | dx | dwigner | dwigner_inv | dradial | repro | fwd / fwd+bwd ms |
|---|---|---|---|---|---|---|---|
| 2k L0 | 2.89e-4 | 6.24e-4 | 4.33e-4 | 1.99e-3 | 6.51e-4 | yes | 1.12 / 2.14 |
| 2k L1 | 4.18e-4 | 6.61e-4 | 5.89e-4 | 1.03e-3 | 8.11e-4 | yes | 1.12 / 2.14 |
| 2k L2 | 5.08e-4 | 6.93e-4 | 6.69e-4 | 1.42e-3 | 7.62e-4 | yes | 1.12 / 2.12 |
| 2k L3 | 2.46e-4 | 6.09e-4 | 4.60e-4 | 1.19e-3 | 6.15e-4 | yes | 1.11 / 2.13 |
| 16k L1 (--no-ref) | | | | | | yes | 6.95 / **12.49** (one noisy run 13.95) |
Today's FusedEdgeBlock (same harness): 2k fwd+bwd 3.24, 16k 20.26. => **backward 16k 13.3 -> 5.5 ms, 2k 2.13 -> 1.02 ms.**
dwigner_inv at layer 0 through the real forward (1.99e-3) equals today's chain (1.95e-3, round 1): it is set by the
forward's FP16 zp (the torch-saved harness gives 1.03e-3); all other grads are 1.4-1.8x better than today.

Dead end (06:00): `node_geo_cu2.py` (S3 with two edges per iteration, all loads of both issued first): 192 regs ->
16k 3.25 ms (ilv) / 2.96 (row-major) vs 2.72 / 2.35 for one edge per iteration. Occupancy beats the extra ILP.

## R2.7 Next steps (for the successor), in order of expected gain per hour
1. Forward: with this backward the forward need not write save_v at all (1.3 GB / ~0.6 ms of the 6.93 ms forward
   in the library path): switch `_fwd_impl` to the fwd agent's no-save_v forward (cute_block_fwd_v3 / B+C3).
2. S3 (2.35-2.8 ms vs ~1.3 ms bytes floor): instruction / latency bound at 12 warps / SM (156 regs). Ideas: x and dx in
   SMEM for half the rows to cut registers to <= 128 (16 warps); stage D rows of a 32-edge batch in SMEM (one
   coalesced load) instead of 2 dependent loads per edge; drop dD's second pass RMW by writing tgt/src partials into
   two halves of a [E, 2, 35] buffer only if the RMW shows up. Radial row-major saves 0.39 ms here (library already
   passes row-major; contract says ilv -> see contract request).
3. S2 + S3 fusion (CuTe): da (2.85 GB written + read) never in HBM if the da GEMM epilogue does the tgt side and
   writes only da_src; saves ~0.6-0.8 ms. Or S2 with the SO(2) weight structure (W1/W2 = [[A,B],[-B,A]]) as one
   custom GEMM (cuBLAS can't): minor.
4. S1 (2.19 incl. S0 0.24): instruction bound (888 FMA + 111 L1 loads per edge per lane). Ideas: tensor-core form
   grouped per node (M = edges of a node, padded to 16; B = that node's Wt) instead of per tile (7x padded);
   CUDA graph / one Triton kernel for S0 (launch bound: 0.24 ms is ~25 % of the 2k backward).
5. Packaging: the generated CUDA kernels need nvcc at runtime (ctypes .so in /tmp). Put them in dynamis_model's
   C++ extension (CMake) or port to CuTe DSL (straight-line code + warp shuffles map 1:1).

## R2.8 Contract requests / notes for the coordinator
* save_v: confirmed NOT needed (split backward is contract v2 complete, dDinv = z . Wt + c0 term, fp64-identity 1b).
* Saved y = D x[src|tgt] (fwd agent's offer): DECLINE -- S3 is node-parallel, x[n] is loaded once per node and
  y = D x costs ~35 FMA / channel in registers; reading y would add 2.7 GB / layer (~0.4 ms) and dD still needs x.
* Radial layout: the backward S3 is 0.39 ms faster at 16k with ROW-MAJOR packed radial than with the contract's ilv
  (src-side gathers of 16 B pieces at 2 KB stride waste half of every 32 B sector). Request: keep a row-major packed
  radial available to the backward (the library's prepare_graph already builds exactly that), or an interleave with
  >= 64 B contiguous per edge.
* dOut is used in fp32 for the c0 term and FP16 for Wt (as today: FP16 dOut for tensor-core work).

## R2.9 Last measurements (06:00-06:05)
* 16k --max-edges 200000 with final S1 v3: dx 6.13e-4, dD 5.46e-4, dDinv 6.24e-4, dradial 7.22e-4, reproducible.
* Run-to-run noise at 16k is +-0.3 ms on S3 (2.23-2.78 for the same binary): compare medians of >= 2 runs.
* S1 `S1_MINB=3` (`__launch_bounds__(256, 3)`: 80 regs, 196 B spills): 4.1 ms -> keep default (128 regs, 2.19).
* S3 `NGCU_MINB=4` (128 regs): 2.23-2.78 vs default 2.44-2.55 -> no clear gain, default kept.
* S3 per pass (`NGCU_SIDES`, timing only): tgt pass 1.14 (row-major radial) / 1.24 (ilv); src pass 1.38 / 1.75.
  Each pass moves ~4.2 GB -> 3.7 TB/s (tgt) / 3.0 TB/s (src, scattered da rows): about half of the copy bandwidth.

## R2.10 Files (round 2, all new / untracked)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/fused_block_split.py` -- FusedEdgeBlockSplit (library entry point).
* `.../split_s1.py` -- S0 variants (`s0_wt` records, `s0_wt_seg`, **`s0_wt_lb`** default), pair tables, Triton S1 (slow, kept).
* `.../split_s1_cu.py` -- **S1 generated CUDA** (env S1_SEG 0/1/2 Wt layout, S1_MINB); copies `split_s1_cu_best_2.90.py`
  (records layout), `split_s1_cu_best_2.19.py` (current).
* `.../node_geo_cu.py` -- **S3 generated CUDA** (env NGCU_MINB, NGCU_SIDES ablation); copies `node_geo_cu_best_2.99.py`,
  `node_geo_cu_best_2.74.py` (= current algorithm).
* dead ends kept for reference: `node_geo.py` (Triton dots), `node_geo2.py` (+ `_v1_regs`, Triton CUDA-core; NG2_ABL
  ablations), `node_geo3.py` (Triton small dots), `node_geo_cuda.py` (load_inline, local-memory arrays), `node_geo_cu2.py`
  (2 edges / iteration).
* `benchmarks/uma_fused/probe_split_bwd.py` (stand-in timings), `test_split_bwd.py` (stage harness: --s1 torch|triton|cuda,
  --s3 1..6, --old), `test_autograd_split.py` (library autograd path, --split, --no-ref).
* logs: `logs/r2_*.log`.

## R2.11 Design for the next S1 (not started: needs ~1.5-2 h incl. fragment debugging) -- mma.sync per node run
S1 today is instruction bound (per edge and lane: 111 x (LDG.64 + 2-4 cvt + 4 FMA dz + 4 FMA dDinv) ~ 1400 instr).
Tensor-core form WITHOUT the 7x slot padding: a warp takes 16 consecutive packed edges (block = 8 warps = one
128-edge tile); edges of one target are contiguous, so the 16 rows form 1-3 "runs" of equal tgt (find with ballot).
Per run (node nd), mask the A rows of other runs to zero and issue `mma.sync.m16n8k16.row.col.f32.f16.f16.f32`:
* dz_r' [16 e x 128 ch] += Coef_m [16 e x 16 pairs] . WtT[nd, r', ch, pair]  (16 n-tiles; k = pairs, P_m <= 16 = ONE
  k-step). Needs a second, transposed Wt copy from S0 (pairs contiguous per channel: [n, r', 128, 16] FP16, 36 KB/node)
  so each B fragment is 2 x LDG.32.
* P_m [16 e x 16 pairs] += z_r' [16 e x 128 h] . Wt[nd, pair, r', h]^T  (8 k-steps x 2 n-tiles; B = 2 x LDG.32 from the
  existing Wt). dDinv = P (C fragments: each (edge, pair) owned by one lane) + ct (m0).
* Fragment geometry (g = lane >> 2, t = lane & 3): A rows g / g+8, k 2t,2t+1 / +8; B k 2t,2t+1 / +8, n g;
  C rows g / g+8, n 2t, 2t+1. The z A fragment of k-chunk kc covers h = 16 kc + {2t, 2t+1, 2t+8, 2t+9} = exactly the
  C-fragment channels of dz n-tiles 2kc and 2kc+1 -> one zp / g load (LDG.32 from the ilv save: h, h+1 adjacent) serves
  both the z operand and the dzp / dgate epilogue.
* dsg (gate grads, 2 x 16 x 128 fp32 per warp) in SMEM (16 KB / warp, each element owned by one lane -> no syncs);
  process 64 channels (8 n-tiles) at a time to keep dz + zp + g fragments ~110 regs.
* Expected: ~30 mma per row per run instead of ~1400 FMA-class instr per edge-lane -> S1 memory bound (~0.6-0.8 ms
  at 16k vs 1.95 now) -> backward ~4.3 ms at 16k.

## R2.12 Last S3 / S1 tweaks (06:05-06:10)
* S3: `start` / `end` read through a lane-0 `__shfl_sync` -> provably warp-uniform loop -> the 166 WARPSYNC +
  ENDCOLLECTIVE fix-up pairs around the shuffles disappear (SASS). 16k row-major S3 2.44-2.55 -> 2.21-2.33.
  Copy `node_geo_cu_best_2.27.py`.
* S3: Blackwell packed fp32 FMA (`__ffma2_rn` / `__fmul2_rn`) for y, dx and the dD partials (`NGCU_FF2=1`, default):
  FFMA 1444 -> FFMA2 700, 162 regs; 16k row-major 2.16-2.17, ilv 2.57-2.65; 2k 0.444. Errors identical (2k L1 dx 6.10e-4 ...).
  Copy `node_geo_cu_best_2.16.py` (= current).
* S1 with `__ffma2_rn` (`S1_FF2=1`): 140 regs -> 1 block / SM -> 4.4 ms; forced to 128 regs (S1_MINB=2, small spill)
  3.6 ms -> worse than scalar FFMA (2.19). Default S1_FF2=0. (S1 SASS: FFMA 824, HADD2 488 = the half->float
  conversions of the Wt / zp loads are ~25 % of its instructions -> another reason for the mma.sync design of R2.11.)
* S1 with fp32 Wt (`S1_SEG=3`, `s0_wt_lb32`, TF32 S0 GEMM: removes the half->float conversions): 135 regs -> 3.65 ms;
  capped to 128 regs (S1_MINB=2) 5.5 ms -> worse (and 2x the L1 footprint). Default S1_SEG=2 (FP16 Wt).

## R2.13 Final verification of the final kernels (06:07-06:11, `logs/r2_final_verify2.log`)
Stage harness, radial ilv: 2k L0 / L1 / L2 / L3 errors identical to R2.6 (dx 5.6-6.1e-4, dD 4.1-5.6e-4, dDinv 6.2e-4-1.03e-3,
dradial 5.3-7.3e-4), all bitwise reproducible, total 1.01-1.03 ms; 16k --max-edges 200000: dx 6.13e-4, dD 5.46e-4,
dDinv 6.24e-4, dradial 7.22e-4, reproducible. 16k full, row-major radial: S1 2.22 | S2 1.09 | S3 2.33 | total 5.44.
Autograd (library path): 2k L1 dx 6.61e-4, dwigner 5.89e-4, dwigner_inv 1.03e-3, dradial 8.11e-4, reproducible,
fwd 1.11 / fwd+bwd 2.06; 16k split 12.26 / 12.28 (two runs), old FusedEdgeBlock 20.26, fwd 6.94; all reproducible.
* Wiring note: `FusedEdgeBlockSplit` overrides only `apply()` (autograd Function path). The torch.library custom-op
  path (`blk.op(...)`, used under torch.compile) still calls `fused_block._bwd_impl`; to switch it, add at the top of
  `_bwd_impl`: `if hasattr(blk, "s1w"): from ...fused_block_split import _bwd_split; return _bwd_split(blk, state, dOut)`
  (not done: fused_block.py left untouched this round).

---------------------------------------------------------------------------------------------------
# Round 3 (2026-11-24 06:14-07:16 UTC; same worktree / GPU 1)

Goal: S1 with mma.sync tensor cores (R2.11 design), keep interfaces of split_s1_cu / node_geo_cu / fused_block_split.
New file `split_s1_mma.py` -> `s1_mma(s1w, sz, sg, dinv, tgt, dOut, orig, E)` (same signature / outputs as `s1_cu`).
Harness: `--s1 mma` added to `test_split_bwd.py`.
Design as R2.11 with one simplification: the dz B fragment (k = pairs, n = h) is NOT loaded from a transposed Wt copy:
it is `movmatrix.sync.aligned.m8n8.trans.b16` of the P GEMM's B fragment (k = h, n = pairs), which is loaded with
LDG.32 from the existing l-block Wt. So per (32-ch chunk, z-row, run): 8 LDG.32 + 8 movmatrix + 4 mma (P) + 4 mma (dz).
Runs = `__match_any_sync` on the 16 tgt ids (padding tgt 0 that re-appears is merged into one row mask -> no double count).

| # | variant | regs | 2k S1 / total ms | 16k S1 / total ms | 2k L1 errors dx / dD / dDinv / dradial | repro |
|---|---|---|---|---|---|---|
| m1 | first version (q loop, rows in gate order) | 255 + 16 B spill | 0.425 / 1.033 | 2.50 / 6.11 | 6.29e-4 / 5.81e-4 / 6.34e-4 / 7.35e-4 | yes |
| m2 | `S1M_KK=1` (16-ch chunks, 8 q iterations), zp / g kept packed FP16 | 128, no spill | 0.456 / 1.066 | 2.38 / 6.00 | same as m1 | yes |
| m3 | + software prefetch: loads of z-row k+1 (zp, g, B of the warp's first run nd0) issued before row k's MMAs (`S1M_PF=1`) | 146 (1 block/SM) | | 2.89 | | yes |
| m4 | m3 + `S1M_MINB=2` (128 regs, 88 B spill) | 128 | | 2.08 | | yes |
| m5 | m4 + 64-bit row bases folded (row g+8 = +64 / +8*1408 from row g's pointer) | 128, 48 B spill | | **2.03** (S0 0.24 -> kernel ~1.79) | | yes |
| m5' | m5 with `S1M_MINB=3` (80 regs) | 1.1 KB spill | | 3.26 | | |
(S1 column = S1 incl. S0 as in round 2; round-2 CUDA S1 = 2.19-2.22 at 16k.) Copies: `split_s1_mma_v1_2.50.py`, `split_s1_mma_kk1_2.38.py`,
`split_s1_mma_pf_2.08.py`, `split_s1_mma_best_2.03.py` (= m5; needs env S1M_KK=1 S1M_MINB=2 -- defaults being changed to these).
Observation: occupancy (128 regs -> 16 warps / SM) dominates; the kernel is load-latency bound (each row: dependent
LDG (Wt via nd) -> movmatrix -> mma), not instruction bound any more.
| m6 | m5 + streamed zp / g loads `ld.global.nc.L1::no_allocate.L2::cache_hint` with `createpolicy.fractional.L2::evict_first` + dh stores `__stcs` (`S1M_EF=1`, default) | 128, 20 B spill | 0.389-0.396 / 0.99-1.00 | **1.91** (S0 0.24) | 6.29e-4 / 5.81e-4 / 6.34e-4 / 7.35e-4 | yes |
| m6b | `S1M_EF=2` (`__ldcs`, no policy) | | | 2.01 | | |
| m6c | `ld...L2::evict_first.b32` direct: ptxas rejects (evict_first qualifier needs .v8.b32 / .v4.b64 on sm_100) -> use createpolicy + cache_hint | | | | | |
| m7 | zp / g staged in SMEM per 16-ch chunk by `cp.async.cg ... L2::cache_hint` (double buffer, 90 KB / block; `S1M_CPA=1`) | 128 | 0.406 | 2.10 (PF=0: 2.08) | same | yes |
| m8 | `S1M_PF=0` (no register prefetch; EF on) | 128, no spill | | 1.91 (same as PF=1) | | |
| m9 | KK=2, PF=0: MINB=2 (848 B spill) 1.96; MINB=0 (254 regs, 1 block/SM) 2.07; KK=4 (3 KB spill) 2.51 | | | | | |

Ablation (16k, S1 incl. S0 0.24 ms, `S1M_ABL` bits: 1 no Wt loads, 2 no zp/g loads, 4 no dh stores, 8 no mma, 16 no movmatrix,
32 no dDinv stores, 64 no coef (dinv) loads; timing only, results garbage):
| ABL | 0 | 1 | 2 | 4 | 7 | 15 | 23 | 31 | 39 | 71 | 103 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 ms | 1.91 | 1.58 | 1.49 | 1.60 | 1.01 | 0.98 | 0.99 | 0.97 | 0.99 | 0.98 | 0.96 |
=> each memory stream costs ~0.3-0.4 ms, but the SKELETON (no memory traffic, no mma) is still ~0.72 ms of kernel time:
mma / movmatrix are free; the cost is the per-step instruction stream (8 q x 9 rows = 72 steps per warp, ~150-200
instr / step: address math, masks, cvt/pack, epilogue, loop) at only 16 warps / SM (128 regs) -> issue / latency bound.
SASS (m6): 36 HMMA + 36 MOVM static, 208 FMUL, 181 IMAD, 110 ISETP, 104 HADD2, 92 F2FP, 74 SEL, 54 LDG, 45 STG.

## R3 final verification (06:32, defaults KK=1 MINB=2 EF=1 PF=0 CPA=0; `logs/r3_final_verify.log`)
`R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture <cap> --layer L --s1 mma --s3 5 [--no-ref] [--max-edges N]`
| case | dx | dD | dDinv | dradial | repro | S1 / S2 / S3 / total ms | (round-2 CUDA S1 errors) |
|---|---|---|---|---|---|---|---|
| 2k L0 | 5.98e-4 | 4.38e-4 | 1.06e-3 | 6.11e-4 | yes | 0.384 / 0.160 / 0.445 / 0.995 | 5.80e-4 / 4.13e-4 / 1.03e-3 / 5.98e-4 |
| 2k L1 | 6.29e-4 | 5.81e-4 | 6.34e-4 | 7.35e-4 | yes | 0.386 / 0.159 / 0.443 / 0.993 | 6.10e-4 / 5.56e-4 / 6.16e-4 / 7.28e-4 |
| 2k L2 | 6.12e-4 | 5.72e-4 | 8.41e-4 | 6.26e-4 | yes | 0.385 / 0.157 / 0.445 / 0.996 | 5.90e-4 / 5.46e-4 / 8.31e-4 / 6.14e-4 |
| 2k L3 | 5.87e-4 | 4.55e-4 | 7.53e-4 | 5.51e-4 | yes | 0.383 / 0.159 / 0.443 / 0.994 | 5.60e-4 / 4.24e-4 / 7.35e-4 / 5.32e-4 |
| 16k L1 --max-edges 200000 | 6.32e-4 | 5.70e-4 | 6.36e-4 | 7.27e-4 | yes | 0.85 / 0.39 / 1.07 / 2.31 | 6.13e-4 / 5.46e-4 / 6.24e-4 / 7.22e-4 |
| 16k L1 full | | | | | yes | **1.91** / 1.10 / 2.61 / **5.53** | same run, `--s1 cuda`: 2.21 / 1.09 / 2.62 / 5.86 |
FP16 Coef (Dinv) and FP16 z as mma operands cost ~2-5 % relative accuracy vs the fp32 CUDA-core S1 (still 1.4-1.8x better than
round 1's chain), bitwise reproducible. S1 at 2k = 0.385 of which S0 0.24 is HOST bound (python + ~8 small torch launches;
the S1 kernel itself is ~0.14 ms at 2k) -> CUDA graph or one fused S0 kernel would make the 2k backward ~0.75 ms.
(S3 measured 2.6 at 16k in this session for both R_ILV settings; round 2 measured 2.16-2.33 for row-major -- node noise.)

## R3 later experiments (06:33-06:40)
| # | variant | 16k S1 (incl. S0) | notes |
|---|---|---|---|
| m10 | `S1M_H2=1` (default): z = zp * g as one HMUL2 (bitwise equal: fp16 x fp16 product is exact in fp32, one rn) | 1.89 | errors identical |
| m11 | `S1M_SR=1`: separate code path for warps with ONE target (no row masks) | 1.96 (spills) | default off |
| m12 | per-q base pointers (all zp / g / dh / Wt offsets become immediates) + padding pairs point to a zeroed 1024-elt Wt tail (`_s0_wt_lb_pad`; removes the wb >= 0 selects) | **1.85-1.86** | default; copy `split_s1_mma_best_1.86.py`; KK=2 now 1.84 (380 B spill), MINB=0 1.85 |
Skeleton ablation (`S1M_ABL=127`: no memory, no mma): 0.91 incl. S0 for KK=1 AND KK=2 -> per-step loop overhead is not
the issue; the elementwise epilogue / operand prep (cvt, mul, pack per element) at 16 warps/SM is ~0.6 ms of the ~1.6 ms kernel,
the three memory streams (Wt, zp/g, dh) ~0.3 ms each on top.

Library path: `fused_block_split.py` got an env switch `SPLIT_S1=mma` (default `cu` = round-2 S1, unchanged interface;
copy of the previous file `fused_block_split_r2.py`).
| m13 | `S1M_BT=128` (default): 4 warps / block = 64 edges (warps are independent; tiles not needed) | **1.82** (two runs 1.820 / 1.819) | 256: 1.86, 64: 1.84; copy `split_s1_mma_best_1.82.py` (= current file) |

## R3.0 STATUS (read first) -- final for this job (06:46)
**S1 = `split_s1_mma.s1_mma`** (mma.sync m16n8k16 FP16 -> fp32, B for dz via movmatrix.trans of the P-GEMM B fragment,
row masks per target run, EF loads, zero-tail Wt). Defaults: KK=1 MINB=2 EF=1 PF=0 CPA=0 SR=0 H2=1 BT=128.
16k layer 1 (stage harness, radial ilv): S1 2.21 -> **1.82 ms** (incl. S0 0.24-0.26 + ddinv memset) | S2 1.10 | S3 2.60 |
total **5.86 -> 5.43 ms**. 2k: S1 0.39 -> 0.365, total 1.00 -> 0.97 (2k S1 is host bound: S0 python ~0.24; kernel ~0.12).
Library autograd (`SPLIT_S1=mma python benchmarks/uma_fused/test_autograd_split.py --capture $UMA_CAP16K --layer 1 --split --no-ref`):
16k fwd+bwd 12.27 -> **11.92 ms** (backward 5.32 -> **4.96**), fwd 6.95; 2k 2.06 -> 2.05.
Accuracy (stage harness vs fp64, 2k L0-L3 + 16k --max-edges 200000): dx 5.9-6.3e-4, dD 4.4-5.8e-4, dDinv 6.3e-4-1.06e-3,
dradial 5.5-7.4e-4 (2-5 % worse than the fp32 CUDA-core S1, from FP16 Coef / z operands; still 1.4-1.8x better than round 1).
Autograd 2k L1: out 4.18e-4, dx 6.80e-4, dwigner 6.15e-4, dwigner_inv 1.05e-3, dradial 8.17e-4. All bitwise reproducible.
Target 0.7 ms NOT reached: kernel ~1.55 ms. Ablation: skeleton without any memory / mma = ~0.65 ms (elementwise operand prep +
epilogue at 16 warps/SM, 128 regs), each of Wt / zp+g / dh streams adds ~0.3 ms. mma + movmatrix are free.
Commands: `R_ILV=1 TILE_LOCAL=1 python benchmarks/uma_fused/test_split_bwd.py --capture $UMA_CAP2K --layer 1 --s1 mma --s3 5 [--no-ref] [--max-edges N]`
Env knobs: S1M_KK / MINB / EF (0,1,2) / PF / CPA / SR / H2 / BT / ABL (ablation bits, timing only).
Files (new): `split_s1_mma.py` + copies `split_s1_mma_{v1_2.50,kk1_2.38,pf_2.08,cpa_2.10,best_2.03,best_1.91,best_1.89,best_1.86,best_1.82}.py`;
`fused_block_split.py` env switch `SPLIT_S1=mma` (default unchanged = round-2 `s1_cu`; previous file kept as `fused_block_split_r2.py`);
`test_split_bwd.py --s1 mma`. Logs `logs/r3_*.log`.

## R3 next steps
1. S1 register pressure is the limiter (128 regs -> 16 warps/SM; MINB=3 spills 1 KB). Fixed per-warp state = P accum 24 + coef 12 +
   Wt bases 12 + pointers. Options: keep P (dDinv partial) in SMEM per warp (owned elements, no sync), recompute coef per m-block
   from SMEM-staged dinv rows -> ~90 regs -> 24 warps/SM. Or move the dsg / dgate epilogue into S2's A-operand prologue.
2. Elementwise cost: dh written as FP16 pairs per lane (4 B stores, 2 per 32 B sector); an 8-row x 16-B shuffle to 16 B stores
   costs shuffles -- try stmatrix to SMEM + one 16 B store per lane per 2 n-tiles.
3. S0 (0.24 ms, host bound at 2k): one fused kernel or CUDA graph capture of the whole backward (the 2k backward would drop ~0.25 ms).
4. torch.zeros for dDinv (0.19 GB memset, ~0.04 ms at 16k): contract item 4 allows leaving off-block entries unwritten if the wrapper
   masks -- coordinate with the integration agent before switching to torch.empty.
5. Evict-first hint: helps S1's streamed zp/g (-0.1 ms). TRIED on S3 (06:47, `node_geo_cu_ef.py`, harness `--s3 7`): evict_first
   on the da / radial loads makes S3 MUCH slower at 16k: 3.78 ms with L1::no_allocate, 3.47 with L1 allocate, vs 2.57-2.63 --
   da is read by BOTH the tgt and the src pass (and src-side gathers re-use sectors), so its L2 residency is what S3 lives on.
   Dead end; S3 default unchanged (`--s3 5`). The file now holds the L1-allocate variant.
