# NOTES_K01 — fuse K0r into K1 (remove the A round trip). Worktree k01, GPU 1 (flock gpu1.lock)

Agent started 19:51 UTC 2026-11-24 (job 237372 ends 21:43, stop runs ~21:30); stopped 20:33. No commits.
`source wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu1.lock`.

## STATUS / TL;DR (final for session 1, 20:32 UTC)
* Budget + bound measurements done; fused kernel (design FR) BUILT and CORRECT but SLOWER: `k01_cute.py`
  (CuTe, persistent: R chunks by TMA + x / D gathers + rotation -> A k-tiles in SMEM -> conv1 SS MMAs into TMEM ->
  bias / sigmoid -> zp / g ilv stores). zp vs K0r+K1 rel 8.4e-6 (bitwise equal with the v1 k-order: only MMA
  accumulation order differs), g rel 2.4-2.6e-6 (exp sigmoid vs Triton's), bitwise reproducible, 2k all 4 layers + 16k.
* **Best K01 (v4, plan 1) 4.67-4.69 ms at 16k (+ K0r-lite 0.625) vs K0r + K1 = 2.62 ms; 2k 0.72 + 0.14 vs 0.436.**
  NOT wired into the library (no env switch): it would be a regression.
* Why (probe ablations, 16k): every role is ~1-2 ms on its own and they do not overlap:
  MMA + W stream alone (probe 17) 1.13-1.24 ms (= the W-stream floor that K1 also sits on);
  + epilogue with 4 warps: +1.0 (plan 0, acc double-buffered) / +1.5 ms (plan 1, N=512 passes serialise);
  + R TMA ring: +0.9 ms (R re-read per pass: 4.4 GB plan 0 / 2.8 GB plan 1 vs 1.9 GB unique);
  producers (8 warps, x / D from global, per-M k-tile production) ~1.9 ms on their own and latency-bound
  (load-batch size IB 1/2/4 and ring depths change nothing; ptxas caps at 128 regs, 584 B spills).
  The budget assumption "A production is cheap (K0r probe: 0.16 ms)" holds only in K0r's structure (radial from TMEM,
  one x-load set feeds all 9 M rows, 16 warps busy); per conv1 pass K01 needs 2-3.4x the x / D / R loads.
* Measured upper bound for "A never touches HBM" with today's kernels (16k, layer 2): K0r 1.360 -> 0.750 ms
  (A stores L2-only, probe 2), K1 1.276 -> 1.101 ms (A L2-resident, K1_AMOD=152) => K0r+K1 2.64 -> 1.85 ms.
  Reaching it needs A to stay on chip at ~zero production cost -- the TMEM limit (m0 acc 640 cols > 512, m1 = 512)
  forces per-pass re-production, which is what costs.
* **K1 is weight-stream bound**: 4842 tiles x 2.3 MB of W re-streamed per 128-edge tile = 11 GB -> ~1.1 ms
  (= K1 with A hot 1.10 = K01 skeleton 1.13-1.24). Recommendation to the coordinator: drop the K0r+K1 fusion line;
  instead cut K1's weight bytes per SM (2-CTA cta_group::2 M=256, SO(2) W1 dedup) -- K01's skeleton (Wflat TMA stream
  in consumption order, multi-region N=512 passes, ilv epilogue) is a ready CuTe-K1 base if A comes by TMA instead of
  producers; the epilogue then needs 2 warpgroups (4 warps cost ~1 ms).

## Measurements (16k, layer 2, synthetic h; `benchmarks/uma_fused/bench_k01_bounds.py`)
| what | save R | no save R |
|---|---|---|
| K0r probe 0 (today, A + R to HBM) | 1.360 | 1.132 |
| K0r probe 2 (A stores to one row per tile -> L2 only, same instr count) | **0.750** | 0.501 |
| K0r probe 1 (x loads replaced by SMEM loads) | 1.252 | 1.037 |
| K0r probe 3 (1+2) | 0.717 | 0.461 |
| K0r probe 4 (no phase 2: radial MMA + phase 1 only) | 0.341 | 0.337 |
| **K0r probe 8 (new: R only, no x / rotation / A)** | **0.625** | 0.340 |
=> on chip, producing ALL of A (x gathers + rotation, radial already in SMEM) costs only ~0.16 ms of SM time
(0.501 - 0.340), x gathers ~0.04 ms of it; K0r today is write-bandwidth bound (A 2.86 GB costs 0.61 ms, R 0.25-0.29).
So duplicating A production (several conv1 N passes per tile) is cheap; TMEM / weight stream are the real limits.
CAVEAT (learned at 21:00 from K01): that is cheap only in K0r's structure (radial already in SMEM, one x load feeds all
9 M rows, 8 edges x 32 ch per unit). K01's per-k-tile production with R / x / D read synchronously from global is
latency bound (5.67 ms) -> the producers need async staging (TMA R ring, bulk-copy D, cp.async x) to approach it.

| K1 (Triton, 4 launches) | total | gate | z0 | m1 | m2 |
|---|---|---|---|---|---|
| A cold (today) | 1.276 | 0.323 | 0.484 | 0.602 | 0.213 |
| A L2-resident (`K1_AMOD=152`: tile t reads A tile t % 152) | 1.101 | 0.278 | 0.391 | 0.488 | 0.166 |
(per-segment = separate launches, they sum > total.) MMA roofline of conv1 (FP16 ~2.25 PF): ~0.63 ms.

## Budget (per layer, 16k: 4842 tiles of 128 edges, 152 SMs -> ~32 tiles / SM)
Shapes per edge: A = 2304 cols (M-row order: m0 = M0-2 [0,768), m1 = M3,M4 | M5,M6 [768,1792) (re | im),
m2 = M7,M8 [1792,2304)); conv1 out: m0 640 (gate 256 + z0 384, bias b0), m1 512 (W1 = [[Wa,-Wb],[Wb,Wa]],
Wa/Wb [256,512] -> SO(2) dedup possible), m2 256 (W2 same structure). Radial 1536 = 6 rows q x 256 (q0-2 m0, q3-4 m1 shared
by +-m, q5 m2).
* HBM: zp+g writes 1.75 GB (~0.46 ms @3.8 TB/s), R write 1.9 GB (0.5 ms, in K0r-lite), R read 1.9 GB (~0.3 ms).
* Tensor: conv1 0.63 ms @peak (+8 % if z0 padded to 3 x 256), radial 0.09 ms.
* L2 -> SMEM weights: 2.3 MB / tile (W0 0.98 MB + W1 1 MB + W2 0.26 MB) x 4842 = 11 GB -> ~1.1 ms. **Floor of every
  128-edge, 1-CTA design** (K1 already sits on it). Latency-bound (NOTES_FWD "L2 bandwidth vs latency"): more bytes in
  flight (3-4 W stages) or fewer bytes (2-CTA M=256: each SM loads half of B; dedup W1) are the levers.
* TMEM (128 lanes x 512 fp32 cols = 256 KB): conv1 acc m0 = 640 cols > 512 even alone; m1 = 512 = all of TMEM.
  => K0r's radial-in-TMEM cannot coexist with the conv1 accumulators: with radial on chip (design FT) every pass is
  N <= 256 with a 256-col radial ring, A_m0 produced 3x and A_m1 2x and the radial MMA redone per pass (3584 instead
  of 1536 radial cols per tile: +40 % tensor work). With the radial from global (FR), all 512 cols go to acc
  (2 x 256 double-buffered: MMA of pass p+1 overlaps the zp/g epilogue of pass p).
* SMEM (227 KB, shared with L1 that the x / R / D gathers need): A ring 4 x 16 KB (128 x 64 FP16) + W ring
  2-3 x 32 KB (256 x 64) = 128-160 KB. No x staging (gathers are L1/L2 hits: ~0.04 ms).
* What killed the round-1 monolithic kernel and why this is different: producers were thread=edge (latency-bound,
  4.1 ms alone) and conv2 + reductions shared the single TMEM tile. Here: production uses K0r's coalesced phase-2
  layout (8 edges x 4 lanes x 8 ch per warp instruction, measured ~0.16 ms for all of A), no conv2 / reduction, the
  conv1 epilogue is a pure TMEM -> FP16 -> coalesced ilv store, and acc is double-buffered.

## Design FR (built as k01_cute.py; slower than K0r + K1, see STATUS)
Kernel 1 = K0r with `probe=8` (R only; rename to a real flag when integrating): radial MMA -> R FP16 [Ep,1536]
row-major (contract v3, what S3 reads). 0.625 ms (rad_gemm 0.627 is equivalent; the K0r variant lets the radial
MLP feed h directly).
Kernel 2 = K01 (new, CuTe, persistent, 1 CTA / SM, 512 threads):
* Passes per tile, all N = 256 (W0 padded with 128 zero rows -> 768): P0 gate (A_m0, W0[0:256], +b0, sigmoid -> g),
  P1 z0a (A_m0, W0[256:512], +b0 -> z cols 0-255), P2 z0b (A_m0, W0[512:640]+pad -> z 256-383), P3 m1re (A_m1,
  W1[0:256] -> z 384-639), P4 m1im (W1[256:512] -> z 640-895), P5 m2 (A_m2, W2 -> z 896-1151). k-tiles (64 wide):
  12+12+12+16+16+8 = 76 per tile; A production 4864 cols (2.1x; ~0.35 ms of SM time by the probes above).
  Option later: m1 as one N=512 pass with SO(2) dedup (acc_re / acc_im both live, tcgen05 negate for -Wb) -> W1 bytes
  halve, A_m1 once, but no acc double buffer during m1.
* Weights pre-arranged on the host in consumption order: Wflat [76*256, 64] FP16 (tile i = rows i*256..), TMA box
  (256, 64), index = running k-tile counter (no per-pass descriptor logic). Biases likewise per pass (fp32 [6*256]).
* Warps: 0-3 epilogue (lane = edge; acc ld 32x32b in 16/32-col chunks, +bias, sigmoid for P0, FP16, ilv stores:
  16 B per lane contiguous across lanes -> 512 B per warp instruction; save_g / save_z layout (Ep/128, ncols/8, 128, 8)),
  4-11 producers (A k-tile: lane = (edge, 8 ch) as K0r phase 2 CPL=8; per k-tile (M, side, c64): x[node_side, L(M), c]
  gathers (2l+1 x 16 B), D row (L1), radial 16 B from R global (coalesced 128 B row segments), y = sum d*x (fp32, same
  order as K0r for bitwise-equal A), * r, FP16 -> sA[((edge, None), 0, kb, stage)] 16 B (SW128 K-major via
  make_smem_layout_a), fence_proxy async.shared, commit), 12 MMA (per pass: acquire acc buffer p%2, 76 k-tile loop:
  wait A + W, 4 x K=16 MMAs, release both; commit), 13 TMA (Wflat), 14-15 idle.
  setmaxnreg: producers 168, epilogue 128, ctrl/idle 48 (256*40 = 128*80 balanced).
* TMEM: acc buffers at cols 0 / 256 (2-stage PipelineUmmaAsync, consumer = 128 epilogue threads).
* Expected: W stream ~1.1 ms (2 stages) -> 0.8 (3-4 stages) -> ~0.6 (2-CTA); MMA 0.68; writes 0.46; R read 0.3.
* Verification: A k-tiles are bit-identical to K0r's A if the fp32 rotation is done in the same order (debug flag:
  dump sA stages to a global [Ep,2304] buffer and compare to K0r A bitwise); zp/g vs K1 (accumulation order only)
  and vs fp64 at 2k all layers + 16k `--max-edges 200000` (test_block_fwd_b4.py / test_rad_fold.py harnesses).

## Design FT (single kernel, radial on chip) — fallback / later
TMEM: acc 256 (single buffer) + radial ring 2 x 128; every pass N = 256; radial unit (q-set of the pass, side, c64)
-> phase 1 to sR (SMEM) -> producers. Saves the R read (0.3 ms) and a launch, costs +40 % tensor work, no acc double
buffer, three TMEM clients (radial MMA, conv1 MMA, epilogue) -> more serial per tile. Only if FR's K01 ends up
bandwidth-bound on the R read.

## Partial variants evaluated (on paper)
* Tile groups with A in L2 (K0r(g) -> K1(g) launches): L2 holds only ~100 tiles of A (590 KB each) < 1 wave of 152
  SMs -> every launch under-fills the GPU. Dead.
* K0r || K1 co-scheduled on two streams with an L2 ring + flags: needs K1 as one launch with spin-waits, SM split
  between the kernels, ring ~60-75 MB vs 129 MB L2 shared with x / R / zp streams; gain <= 0.78 ms (bound above)
  and fragile. Not pursued.
* Per m-block A through a per-CTA global scratch (L2): same CuTe work as FR, strictly worse. Not pursued.

## Independent lever found (applies to today's K1 too)
K1 = weight-stream bound (A hot 1.10 ms ~ 11 GB of W at ~10 TB/s). 2-CTA (cta_group::2, M = 256) conv1 or SO(2)
dedup of W1/W2 should cut K1 itself by up to ~0.3-0.5 ms, independent of the fusion.

## Files (this session)
* `benchmarks/uma_fused/bench_k01_bounds.py` — the bound probes (`--probes 0,2,8 --skip-k1`, `--amod G`).
* `k1_conv1.py`: env `K1_AMOD` (default 0 = off; probe only). Backup `.k1_conv1_pre_k01_backup.py`.
* `k01_cute.py` (new, = v4; copies v1_6.2, v2_5.67, v3_5.13, v3b (v3 + IB knob), v4_4.69); env knobs K01_PLAN,
  K01_WST / K01_AST / K01_RST, K01_IB, K01_SUBW, K01_RPROD; probes 1 / 2 / 4 / 16 (see code), `benchmarks/uma_fused/test_k01.py` (new).
* `k0r_cute.py`: `probe & 8` = R only (no x loads / rotation / A stores). Backup `.k0r_cute_pre_k01_backup.py`.

## K01 build (session 1, real clock ~19:58-20:08 UTC)
File `dynamis_model/src/dynamis_model/nnp/uma_fused/k01_cute.py` (copies: `k01_cute_v1_6.2.py`, `k01_cute_v2_5.67.py`),
test `benchmarks/uma_fused/test_k01.py --capture $UMA_CAP2K|$UMA_CAP16K --layer L [--probe P] [--ctas N] [--no-time]`
(runs K0r (A + R) and K1 as reference, then K01 on K0r's R; prints z / g diffs, repro, timing of both pipelines).
* Host: `arrange_w(W0, b0, W1, W2)` -> Wflat [76*256, 64] FP16 in exact k-tile consumption order (W0 padded to 768
  rows) + bias [6*256]; TMA warp just streams tile i = 0..75 per tile.
* Warps 0-3 epilogue (128 regs), 4-11 producers (168), 12 MMA, 13 TMA, 14-15 idle (48). SMEM 128 KB (W 2 x 32 KB,
  A 4 x 16 KB). Producer lane = (edge, 8 ch): c8 = lane % 8, 4 edges per warp instruction (128 B row segments),
  4 edges per thread per k-tile; writes 16 B into sA[((edge, None), 0, kb, stage)] (SW128 K-major from
  make_smem_layout_a) -- this worked first try.
* v2: node indices cached per tile, loads issued before the math, M rows that share x and radial row q produced
  together (m1: (M3,M5), (M4,M6); m2: (M7,M8); k-tile order inside the pass changed accordingly in arrange_w).
| version / probe (16k L2) | K01 ms | note |
|---|---|---|
| v1 | 6.201 | z bitwise == K0r+K1 |
| v1 probe 1 (producers write zeros, no loads) | **1.225** | skeleton = W-stream floor |
| v2 (node cache, loads first, M pairs) | 5.673 | z rel 8.4e-6 (k-order), repro |
| v2 probe 2 (x from one row / tile) | 4.029 | |
| v2 probe 4 (D from one row / tile) | 4.954 | |
| v2 probe 6 (no x, no D latency) | 3.157 | |
| v2 probe 8 (R from one row / tile) | 3.197 | R from HBM is the biggest latency |
| v2 probe 14 (no R / x / D latency; math + st.shared kept) | 1.599 | math + SMEM stores ~0.37 over skeleton |
2k (L1): K0r 0.227 + K1 0.208 = 0.435 vs K0r-lite 0.148 + K01 (v1) 0.925.

## K01 v3 / v4 (session 1, after 20:05 UTC; NB: the clock times written before this point in the log are ~1 h too late)
* v3 (`k01_cute_v3_5.13.py`): R via TMA ring (warp 14, PipelineTmaAsync, consumer = 8 warps (arrive per warp),
  box (128, 64) unswizzled, producers read 16 B per lane from SMEM). 16k 5.13 ms (RST 3), 5.65 (RST 4: less L1).
  Probes: zeros-producers (1) 2.085 (vs 1.225 without the R ring), no x/D (6) 3.26, x only (2) 4.09, D only (4) 4.95.
* IB (edges per load batch 1/2/4): 5.10 / 5.14 / 5.13 -> not register-batch limited.
* v4 = `K01_PLAN=1` (default; `k01_cute_v4_4.69.py`): 4 passes, m0 N=512 (gate + z0a, two N=256 MMAs per k-block
  into TMEM regions 0 / 1, two W tiles per A k-tile), m0 N=256 (z0b + 128 zero rows), m1 N=512, m2 N=256: A k-tiles
  48 / tile (was 76), R chunks 36 (was 57). Generic pass table (regions, outputs, bias offset, W row) supports both plans.
| v4 16k | ms |
|---|---|
| plan 1 full (WST 2, AST 4, RST 3 / 2) | **4.686 / 4.669** |
| plan 1 probe 1 (zeros producers) / 16 (no epilogue) / 17 (both) | 2.79 / 3.11 / 1.244 |
| plan 0 probe 16 / 17 | 4.29 / 1.128 |
| plan 1 WST/AST/RST 3/3/3, 4/2/2, 3/4/2, 2/3/2 | 5.08 / 5.37 / 4.75 / 5.07 |
| epilogue SUBW 32 (64 does not fit 128 regs) | 5.24 (worse; default 16) |
| bias staged in SMEM (+6 KB SMEM) | plan 0 5.16, plan 1 4.58; skeletons worse (L1) -> reverted |
2k (v4): K01 0.721 + K0r-lite 0.141 = 0.862 vs K0r + K1 0.436.

## Next steps (only if the fusion line is continued; see STATUS for the recommendation)
1. R via TMA: R [Ep,1536] row-major, box (128 rows, 64 cols) = 16 KB per (q, side, c64) chunk, issued by the TMA
   warp (or a second TMA warp, 14) 2-3 steps ahead into an R ring (PipelineTmaAsync, consumer = 256 producer
   threads); producers read R from SMEM. Expected ~-2.5 ms (probe 8). SMEM +32-48 KB.
2. D per tile via one 1D bulk copy (tile's D block = 128 x 81 x 4 = 41472 B, contiguous and 16 B aligned) into SMEM
   (or keep L1 but prefetch). x: cp.async (16 B per lane, no registers) one step ahead into a small SMEM ring, or a
   register prefetch of the next step (needs regs: producers > 168 -> epilogue warps must drop below 128).
   Expected ~-2.5 ms (probe 6). Then the target is ~probe 14 = 1.6 ms -> math/st.shared (0.37) overlap next.
3. Avoid the 3x R / x / D re-reads of the m0 passes (P0-P2): order P2 (128 cols) with spare TMEM? Or N=384+256
   split ... (TMEM: 2 x 256 double buffer is what lets the epilogue overlap; keep it).
4. W stream: 3 W stages if SMEM allows, then 2-CTA (cta_group::2, M=256, probe_2cta.py has the pieces).
5. Integration (only when K0r-lite + K01 < K0r + K1): env switch in `fused_block_rad._fwd_rad` / cap-mode `k0_fill`
   (K0r with probe 8 writes R only; K01 replaces K1); verification as in the design section; canonical e2e.

## Build plan (original, for reference)
1. K01 skeleton from k0r_cute.py: copy SharedStorage / pipelines / setmaxnreg; tiled_mma (128, 256, 16) SS, A layout
   make_smem_layout_a(mma, (128, 256, 64), 4 stages), W via make_tiled_tma_atom_B on Wflat; MMA + TMA warps first
   with producers writing zeros and the epilogue storing acc -> check zp == bias (2k, 1 CTA, timeout 120).
2. Producers (k-tile list as a constexpr table of (M, side, c64)); debug dump of A vs K0r A (bitwise).
3. Epilogue ilv stores + sigmoid; compare zp/g with K1 (rel ~1e-6 expected), fp64 node messages via K2.
4. Time vs K0r+K1 at 16k; then W stages 3, 2-CTA, m1 dedup.
5. Wire behind env (e.g. `DYNAMIS_UMA_K01=1`) in `fused_block_rad._fwd_rad` and the cap-mode hooks
   (`k0_fill` in fused_block_v3._fwd_graph_body), same call interface; canonical e2e.

## Experiment log
| time | what | result |
|---|---|---|
| 20:05 | bench_k01_bounds 16k L2: K0r probe 0/2, K1 AMOD 0/152 | see tables |
| 20:12 | K0r probe matrix 0,2,1,3,4 x save | see table |
| 20:18 | K0r probe 8 (R only) | 0.625 / 0.340 ms |
| 20:38 | K01 v1 first run 2k / 16k | correct (z bitwise), 0.925 / 6.201 ms |
| 20:42 | K01 v1 probe 1 (skeleton) 16k | 1.225 ms |
| 20:50 | K01 v2 16k | 5.673 ms, z rel 8.4e-6 |
| 20:55-21:00 | K01 v2 probes 2/4/6/8/14 | 4.03 / 4.95 / 3.16 / 3.20 / 1.60 ms |
| (real clock 20:08-20:30) | K01 v3 (R TMA), v4 (plan 1), ring / IB / SUBW / bias sweeps | best 4.67 ms (see K01 v3 / v4) |
| 20:08 | K01 v2 2k all 4 layers vs K0r+K1 (logs/k01_2k_layers.log) | z rel 7.0-8.4e-6, g 2.4-2.6e-6, all repro |
