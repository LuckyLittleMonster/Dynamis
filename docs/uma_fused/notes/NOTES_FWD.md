# NOTES_FWD — forward agent (new forward structures), job ending 05:50 UTC 2026-11-24

Worktree `/mnt/home/hqin1/git/Dynamis-wt/fwd`, GPU 0. All commands:
`source /mnt/home/hqin1/git/Dynamis-wt/fwd/wt_env.sh; export R_ILV=1 TILE_LOCAL=1`
(TILE_LOCAL=1 = locality-preserving packing, 4842 tiles at 16k: this is what gives the
5.47 ms; the default bin-packing (4662 tiles) is 5.84 ms no-save / 6.17 save.)

## STATUS (05:05 UTC) -- read this first
**Best: three-kernel forward "B+C3" (K0 rotate -> K1 conv1 GEMMs -> K2 conv2+reduce), working
end to end with contract-v2 saving: 16k layer 1 5.17-5.48 ms with save (today's single kernel
without v: 6.10), 2k 0.82-0.86 ms (0.944). Correct on all 4 layers at 2k (node messages
2.6-5.4e-4 vs fp64, zp 3.9-4.8e-4, g 5.2-7.6e-4), bitwise reproducible.**
Command (NO R_ILV: K0 reads radial row-major):
`source wt_env.sh; export TILE_LOCAL=1; unset R_ILV; timeout 600 python benchmarks/uma_fused/test_block_fwd_b3.py --capture $UMA_CAP16K --no-ref`
(`--capture $UMA_CAP2K --layer 0..3` for correctness). Stage times at 16k: K0 1.25-1.37,
K1 (cuBLAS 1.07 + Triton ilv/sigmoid glue -> 1.64-1.94), K2 2.35-2.68 (run-to-run noise ~5 %).
Remaining work (in order of gain), each with a measured bound:
1. K1 as one CuTe GEMM whose epilogue does bias + sigmoid + the ilv store directly (cuBLAS
   GEMM time alone 1.07 ms incl. the 1.6 GB zp/g write) -> saves ~0.6-0.8 ms of glue.
2. K2 zp/g staging: K2s 2.47 ms vs 1.72 with L2-hot staged rows vs 1.51 with no zp/g reads
   at all -> ~0.75 ms is DRAM latency of the staging; try TMA (tensor map over the ilv buffer
   viewed as [rows, 256] with a (16, 256) box = one 8 KB sub-tile; the TMA warp is idle in K2)
   instead of thread loads (attempted in `cute_block_fwd_k2t.py`: compiles, but deadlocks -- see exp. 22);
   deeper SMEM ring did not help (ST 6 via aliasing the unused A ring:
   2.62), cp.async 2.62, L2 prefetch 3.05.
3. D (SO(2) dedup) in K2's conv2: V1/V2 2x redundant; K2 has TMEM room once z_m1 is in SMEM?
   (not evaluated); K1 is a plain GEMM where D halves W1/W2 bytes (cuBLAS cannot use it).
4. K0: 1.14-1.37 ms at ~4 TB/s for 4.64 GB; writing unscaled y (0.61 ms) and scaling by radial
   in K1's A path would also give the backward y = D x for free (contract request below).
Expected with 1+2: 1.25 + ~1.1 + ~1.8 = **~4.1-4.3 ms with save at 16k**, ~0.6-0.65 ms at 2k.

## Files (new)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/cute_block_fwd_v3.py` — copy of
  cute_block_fwd.py with contract-v2 saving: save_z + save_g (ilv), NO save_v
  (`SAVE_V = False`). Env `SAVE_PROBE` bits (diagnostics only): 1 = zp/g stores go to tile 0
  (L2-hot addresses), 2 = no zp stores, 4 = no g stores.
* `benchmarks/uma_fused/test_block_fwd_v3.py` — test_block_fwd.py importing v3, checks only
  zp / gate of the saved set (its prepare() is reused by all new tests; reads NCTAS env).
  `timeout 600 python benchmarks/uma_fused/test_block_fwd_v3.py --capture $UMA_CAP16K --no-ref --save`
* `cute_block_fwd_v3d.py` + `benchmarks/uma_fused/test_block_fwd_v3d.py` — direction D on the m1
  conv1 (W1 deduplicated to [T;B] 512x512, NEGATE_B). Correct, not faster (exp. 8/9).
* `cute_block_fwd_k1probe.py` + `probe_k1_fwd.py`, `cute_block_fwd_k2probe.py` + `probe_k2_fwd.py`
  — timing probes for direction B (K1 = today's kernel w/o conv2; K2 skeleton). Not correct outputs.
* `cute_block_fwd_k2.py` — K2 v1 (epilogue reads zp/g from global). Correct.
* **`cute_block_fwd_k2s.py`** — K2 with zp/g staged into an SMEM ring by warps 4-11 (current
  best K2; env K2_ST (4), K2_PPF (2), K2_CPASYNC (0), K2_L2PF (0), K2_ALIAS_A (1: ring aliases
  the unused A ring), K2_NOLOAD (probe)). Copy: `cute_block_fwd_k2s_best_2.47.py` (before alias).
  `benchmarks/uma_fused/test_block_fwd_k2.py` tests a K2 alone on zp/g saved by v3 (env K2_MOD).
* `benchmarks/uma_fused/probe_k0_rotate.py` (generates `_k0_gen.py`, the Triton K0),
  `probe_k1_cublas.py` (K1 GEMM timing), **`test_block_fwd_b3.py`** (full B+C3 pipeline).

## Baseline (real v2 baseline = today's kernel without the v stores), layer 1

| | 16k save zp+g | 16k no save | 2k save | 2k no save |
|---|---|---|---|---|
| cute_block_fwd_v3 (TILE_LOCAL=1, R_ILV=1) | **6.10 ms** | 5.47 | 0.944 | 0.847 |
| same, default bin-pack tiles | 6.17 | 5.84 | | |
| probe 1 (producers write constants: "free A") | 4.76 | 4.05 | | |

Errors (2k, layer 1): node messages 4.18e-4 vs fp64, saved zp 4.78e-4, g 5.04e-4 (16k: zp
4.32e-4, g 4.96e-4); bitwise reproducible. => saving zp+g costs 0.63 ms at 16k (1.6 GB).

## Feasibility estimates (per 128-edge tile; 16k = 4842 tiles, ~33 tiles per SM)

Work today per edge: conv1 2.29 MFLOP, conv2 0.95, reduction 0.15 (3.39 total; ~28 us of
tensor time per tile, ~0.95 ms at 16k). MMA instructions per tile: conv1 ~300, conv2 232
(9 M-rows x K/16), reduction 72. Weights streamed per tile: W 2.3 MB + V 0.95 MB.

### A. reduce before conv2 (linearity) — NOT a win (analysis)
The brief's form P[(slot,i),k] = sum_e coef[e,(slot,i),L] z_e[L,k], out = P.V conflates
the conv2 OUTPUT row R (which selects the coefficient Dinv[e,i,L(R)]) with the conv2 INPUT
row R' of z: conv2 mixes all rows of an m-block (m1: M3..M6 all mix; m0: M0..M2; m2: M7/M8),
    out[(s,i),c] = sum_R sum_R' (sum_e coef_R[e,(s,i)] z_e[R',:]) . V[R,R']^T
so P needs both indices: P_{R,R'}[(s,i),k], rows (s, i in l(R)) only:
* stage 1 (P^T_{R'} = z_{R'}^T coef, N = sum_R pad16(7(2l_R+1)) = m0 96, m1 160, m2 96):
  0.287 MFLOP/edge, 72 MMA instr / tile (= today's reduction count);
* stage 2 (out^T += V_R . P^T, per (R,R') K-chunk): 0.287 MFLOP/edge, **232 instr / tile =
  exactly today's conv2 count** (count = n_R x K/16 regardless of N; M <= 128 caps merging).
* total 0.57 vs 1.10 MFLOP/edge -> saves ~16 % of tensor work (~0.15 ms at 16k), but the
  tensor work is not the bound. Epilogue: P^T readback 1120 TMEM cols/tile vs Q 1152 today;
  SMEM operand writes P^T 287 KB vs G^T 295 KB today, PLUS z must go to SMEM (B / MN-major A
  operand, 295 KB/tile) instead of in-place TMEM. Same handshake count.
* With the real ~3.3 targets/tile (mean in-degree 36) and a dynamic N it would be ~2x less
  tensor work in stage 1/2, still the same instruction / handshake / epilogue counts.
=> expected gain <= 0.1-0.2 ms for a full rewrite. Dropped.

### B. two-kernel split (K1 producers+conv1+gate -> zp,g; K2 zp,g -> conv2 -> reduce)
* K1: producers alone measured ~3.6 ms (load-latency bound) -> K1 >= 3.6-3.8 ms incl.
  the zp/g stores (which are needed anyway). K1 TMEM: conv1 accs 1408 cols/tile vs 512,
  m1 alone needs 512 -> still single-buffered for m1.
* K2: read zp/g 1.6 GB (~0.4 ms of DRAM, TMA, hidable), z on CUDA cores, conv2 +
  reduction (232+72 instr, 0.95 MB weights/tile ~15 us/tile weight stream), epilogue Q
  row phases as today (~0.9 ms of critical path today). Estimate K2 1.2-1.6 ms.
=> 4.8-5.4 ms with save: at best marginally below 5; producer floor dominates K1.

### C. producer floor
* measured: probe 1 (producers emit constants, pipelines intact) 4.76 ms save / 4.05 no
  save => producers cost only ~1.35-1.4 ms of the critical path; the rest (4.05) is the
  MMA-warp / epilogue chain. Even free producers do not reach < 5 ms with save by much.
* bytes: x loads per edge 7.9 KB fp16 src (3.4x the 2.3 KB minimum: rows 4..8 loaded 4x,
  rows 1..3 3x, A0 produced twice) + same for tgt (L1-hot: ~3 targets/tile); radial 4.5
  KB/edge loaded vs 3 KB (A0 twice).
* C3 (pre-kernel writes rotated, radial-scaled A [E, 2304] FP16 = 4.6 KB/edge; main kernel
  TMA-loads A): pre-kernel ~4.6 GB of DRAM traffic ~0.9-1.0 ms; main kernel >= free-A
  4.76 ms -> worse, UNLESS the freed 8 producer warps become a 2nd epilogue warpgroup
  (512 threads: 2 epi WGs @208 + ctrl WG @48 + A-TMA WG @48 = balanced) -- that is the
  only way found to give the epilogue two warpgroups at full register budget.
* radial-MLP last layer fold-in (estimate only): radial 3 KB -> ~256 B/edge, +17 % tensor
  work (K=128 -> N=1536 per tile), +0.4 MB weights/tile on the critical MMA warp; radial
  loads are ~1.1 ms of producer time but producers are only ~1.4 ms of critical path:
  gain <= 0.5 ms, adds MMA-warp work. Not recommended before the epilogue is fixed.

### D. SO(2) weight redundancy (coordinator, 04:20)
W1p (w_col_perm order) per 64-K A tile = [x_top 32 | x_bot 32] (M3|M5 or M4|M6 of one
channel chunk) and W1p = [[T, B], [-B, T]] EXACTLY (checked all 4 layers: |Wbb-Wtt| = 0,
|Wbt+Wtb| = 0). So one 512 x 32 W stage [T slab; B slab] serves a whole A k-tile:
acc_top += x_t.T + x_b.B, acc_bot += x_t.(-B) + x_b.T (Field.NEGATE_B works for SS MMA,
verified). Estimate: W1 bytes/tile 1.05 -> 0.52 MB, m1 W stages 32 -> 16 per tile, same MMA
count. V1 / V2 dedup needs two conv2 output rows (M3 & M5 share the V blocks) resident at
once = two Q accumulators (256 cols) -- no TMEM room in this design. Measured: skeleton only
-3 %, full kernel +0.1 ms (exp. 8/9): the m1 conv1 phase is not weight-byte bound once
producers / epilogue run; the skeleton is round-trip / handshake bound, not byte bound
(consistent with round 4's probe 256). Keep D for a design where weights ARE the bound
(e.g. B's K2 with V1 dedup, or a 2-Q-accumulator conv2).

### B measured (exp. 11/12): K1 4.30 + K2 ~1.5-1.8 = ~5.8-6.1 ms with save vs 6.10 today ->
no gain by itself. K1 is producer-bound (1.91 ms with free producers). B only pays together
with a producer fix (C3): K0 (A pre-kernel) + K1(free A, 1.9) + K2 (1.8) -> see C3 numbers.

### B + C3 (three kernels) -- THE PROMISING DIRECTION (pieces 04:30, end to end 05:00: see STATUS)
* K0 = gather + rotate + radial scale -> A [Ep, 2304] FP16 (Triton,
  `benchmarks/uma_fused/probe_k0_rotate.py`, BE=8 nw=4): **1.14 ms** 16k / 0.164 ms 2k
  (4.64 GB, 4.1 TB/s; unscaled y only: 0.61 / 0.088 ms). rel err vs fp32 2.1e-4 (FP16 rounding,
  same as today's producers).
* K1 = conv1 GEMMs on A (cuBLAS stand-in, `probe_k1_cublas.py`): **1.00 ms** 16k / 0.16 ms 2k
  (+ sigmoid / copy glue in torch 1.83 / 0.29: a custom epilogue (bias + sigmoid + ilv store)
  should stay ~1.0-1.1). K1 writes exactly the contract-v2 saved zp / g.
* K2 = `cute_block_fwd_k2.py` (WORKING): node messages from saved zp / g, z recomputed,
  conv2 + reduction + Y as today. 2k: 4.39e-4 vs fp64 (v3: 4.18e-4; extra FP16 rounding of zp),
  3.2e-4 vs v3, bitwise reproducible; **2.87 ms 16k / 0.43-0.45 ms 2k**. Its skeleton with the
  zp/g loads replaced by TMEM reads is 1.51 / 0.233 ms -> the epilogue-thread global loads of
  zp / g cost ~1.35 ms (latency-bound in the serial epilogue; prefetching 2-4 sub-tiles inside
  gate_z did not help: 2.86 ms).
* Sum today: 1.14 + ~1.05 + 2.87 = **~5.05 ms with save** (vs 6.10), 2k ~0.78 (vs 0.944).
  With K2's zp/g staged into SMEM by the idle producer warps (next step) K2 -> ~1.6-1.8 ms:
  **~3.9-4.0 ms with save at 16k**, ~0.6 ms at 2k.

## Experiments log
| # | what | 16k save | 16k no-save | 2k | notes |
|---|---|---|---|---|---|
| 1 | v3 = no save_v (baseline v2) | 6.10 | 5.47 | 0.944 / 0.847 | errors above, reproducible |
| 2 | probe 1 (free producers) | 4.76 | 4.05 | | upper bound for any producer fix |
| 3 | save decomposition (SAVE_PROBE) | 1: L2-hot addrs 5.84; 2: no zp 5.54; 6: no zp, no g 5.48 | | | zp stores 0.56 ms (0.37 of it even L2-hot), g 0.07 |
| 4 | no proxy fence in reduce_row (SAVE_PROBE=8) | 6.10 | 5.47 | | fence is not what the stores wait on |
| 5 | zp via r16 (no rS regs) | 6.105 | | | no change (kept) |
| 6 | SAVE_LATE=1 (zp STG after the z TMEM store) | 6.12 | | | no change |
| 7 | probe decomposition (free producers): 3 = no transforms 3.13, 5 = no red. writes 3.28, 7 = neither 2.72, 71 = skeleton w/o MMAs 1.475; probe 6 + save 4.55 | | | | epilogue work ~1.3 ms, MMA execution chain ~1.25 ms over the TMA/handshake skeleton |
| 8 | **D on m1 conv1** (`cute_block_fwd_v3d.py`, W1 [512,1024] -> [T;B] [512,512], NEGATE_B) order 0 (top/bot per K16) | 6.21 | 5.57 | 0.971 save | correct (2k: 4.18e-4, zp 4.78e-4, g 5.04e-4, reproducible); skeleton 71: 1.435 (vs 1.475), probe 7: 2.695 (vs 2.72) -> full kernel 0.1 ms SLOWER |
| 9 | D, DEDUP_ORDER=1 (4 top then 4 bottom MMAs per stage) | 6.31 | 5.73 | 0.984 save | worse |
| 10 | SAVE_LATE=1 retimed | 6.12 | | | no change |
| 11 | **B estimate, K1 probe** (`cute_block_fwd_k1probe.py`, `benchmarks/uma_fused/probe_k1_fwd.py`): today's kernel minus conv2 / reduction / Y / V loads, epilogue only bias+sigmoid+zp/g stores (no z) | **4.30** | 3.83 | 0.653 save | zp/g correct (4.78e-4 / 5.04e-4 at 2k); K1 with free producers (probe 1) 1.91 ms -> K1 is PRODUCER-bound |
| 13 | K2 (`cute_block_fwd_k2.py`) zp/g read by the epilogue threads, prefetch 2/4 sub-tiles (K2_PF) | | 2.87 / 2.86 | 0.448 / 0.429 | correct 4.39e-4 vs fp64, reproducible |
| 14 | **K2s** (`cute_block_fwd_k2s.py`): producer warps 4-11 stage zp/g 8 KB sub-tiles into an SMEM ring (2 x K2_ST stages, PipelineAsync, register prefetch K2_PPF), epilogue reads SMEM | | **2.47** (ST 4, PPF 2); PPF 1: 2.73, 3: 2.67, 4: 2.79; ST 3: 2.76; ST 5: SMEM overflow | **0.396** | correct (4.39e-4), reproducible; copy `cute_block_fwd_k2s_best_2.47.py` |
| 15 | K2s staging via cp.async (K2_CPASYNC=1, PipelineCpAsync) | | 2.62 | 0.379 | correct |
| 16 | K2s + L2 prefetch of the next tile's zp/g (K2_L2PF=1) | | 3.05 | 0.449 | worse (defaults now CPASYNC=0, L2PF=0) |
| 17 | K2s with L2-hot staged rows (K2_NOLOAD=1, timing only) | | 1.72 | | => DRAM latency of the staged zp/g reads still costs ~0.75 ms |
| 18 | K2s ST=6 (A ring aliased), PPF 2 / 3 | | 2.62 / 2.70 | 0.382 | ring depth is not the limit |
| 19 | **B+C3 end to end** (`test_block_fwd_b3.py`): K0 Triton + K1 cuBLAS & torch glue + K2s | 8.05 (torch glue 4.4) | | 1.21 | correct, reproducible |
| 20 | same, K1 glue = Triton to_ilv (+sigmoid) per GEMM output | **5.17-5.48** (K0 1.25-1.37, K1 1.64-1.94, K2 2.35-2.68) | | **0.82-0.86** | 2k layers 0/1/2/3 node 3.1/4.4/5.4/2.6e-4, zp 3.9/4.8/4.5/4.6e-4, g 7.3/5.2/7.6/6.8e-4 vs fp64; reproducible. (g slightly worse than v3's 5.0e-4: sigmoid of the FP16-rounded pre-activation; a fused K1 epilogue on the fp32 accumulator fixes it) |
| 21 | K1 gate+s0 as one N=640 GEMM (K1_N640=1) | 5.39 | | 0.818 | within noise; default off |
| 22 | K2t (`cute_block_fwd_k2t.py`): zp/g staged by TMA (warp 14, PipelineTmaAsync, ilv viewed as [rows,256], box (16,256)) | | HANGS (2k) | | UNFINISHED: deadlocks even with a single issuing thread (first attempt: whole warp 14 called acquire -> 32x arrive_expect_tx). Suspects: PipelineTmaAsync consumer release arrive count (consumer_group = 128 threads -- check `_get_thread_arrive_count` / consumer_mask semantics in pipeline/sm90.py PipelineTmaAsync), z0_prod.tail(), or the TMA atom on the flat 2D view. Debug at 2k with a single tile (`NCTAS=1`) and clock probes. |
| 12 | **B estimate, K2 skeleton** (`cute_block_fwd_k2probe.py`, `probe_k2_fwd.py`): no producers, no conv1 MMAs/W; epilogue gate/z transforms + conv2 + reduction + Y | | **1.51** | 0.233 | output garbage (timing only); real K2 adds the zp/g reads (1.6 GB, ~+0.3 ms if TMA-staged) |

## L2 bandwidth vs latency (coordinator question, 04:50) -- v3, 16k, 4842 tiles
per-tile time = t x NCTAS / 4842 (148 SMs on this GB200, not 152):

| kernel | NCTAS 148 | 74 | 37 |
|---|---|---|---|
| skeleton probe 71 (TMA weight stream + handshakes, no MMA / producers / epilogue) | 1.498 ms -> 45.8 us/tile | 2.735 -> 41.8 | 5.404 -> 41.3 |
| full kernel (no save) | 5.625 -> 171.9 us/tile | 10.370 -> 158.5 | 18.023 -> 137.7 |

Weight stream: -9 % per tile at half occupancy, then flat -> mostly LATENCY (round-trip) bound,
with a ~10 % shared-L2 contention component at full occupancy. Fewer weight bytes (D) can buy
at most ~10 % of the skeleton; deeper rings / fewer round trips are the lever (matches exp. 8:
D on W1 cut the skeleton only 3 %). Full kernel: -20 % per tile at 37 CTAs -> the memory system
(producer gathers / radial under load) contributes ~20 % at full occupancy.

## Contract requests
* (optional, for the backward) K0 can write y = D x[src|tgt] unscaled (M-row order FP16,
  [Ep, 2304], 0.61 ms at 16k) instead of / besides the radial-scaled A: the backward needs y
  for dradial = dA . y and could skip all its x gathers / rotations. Costs 2.7 GB per layer of
  memory if kept for the backward. Coordinator to decide with the bwd agent.
* The B+C3 forward produces zp in FP16 before z is formed (K2 recomputes z from FP16 zp):
  node messages 4.4e-4 vs 4.2e-4 today at layer 1 -- within the accuracy budget.

---------------------------------------------------------------------------------------------------
# ROUND 2 (forward agent round 2, new node, started 05:18 UTC; job ends 07:16)

## R2 STATUS (06:10 UTC) -- read this first
**Best: "B4" = K0 (Triton rotate, BE=2 nw=2) -> K1 (fused persistent Triton GEMMs: bias + sigmoid on
the fp32 accumulator + direct contract-v2 ilv stores, `benchmarks/uma_fused/k1_triton3.py`) -> K2t
(`cute_block_fwd_k2t.py`: zp/g staged by TMA with an L2 EVICT_FIRST cache hint, ring 2x2 stages,
blocked tile order).
16k layer 1 WITH save: 3.95-4.06 ms (round 1 B3 on this node 5.51; single-kernel v3 6.10 with
save / 5.47 without). 2k: 0.660-0.675 ms (B3 0.84, v3 0.944).**
Per kernel 16k (in-pipeline): K0 1.12-1.19, K1 1.26-1.34, K2 1.82-1.96. 2k: K0 0.161, K1 0.208, K2 0.254.
Errors (2k, layers 0/1/2/3): node messages 3.07/4.39/5.29/2.54e-4 vs fp64, zp 3.89/4.78/4.47/4.62e-4,
g 7.05/5.04/7.47/6.66e-4; 16k subset (--max-edges 200000): node 4.37e-4, zp 4.31e-4, g 5.04e-4;
bitwise reproducible everywhere.
Command:
`source wt_env.sh; export TILE_LOCAL=1; unset R_ILV; timeout 900 python benchmarks/uma_fused/test_block_fwd_b4.py --capture $UMA_CAP16K --no-ref`
(2k: `--capture $UMA_CAP2K --layer 0..3`). Options: K1T=3|1|0, K1_MOD, K2_MOD (k2t default | k2s | k2d),
K0_BE/K0_NW, in-process A/B harnesses: AB_K0=1, AB_K2ENV=<flag> AB_VALS=a,b,..., AB_K2MOD=m1,m2,
TIMELINE=1 (K2 epilogue phase stamps). Stand-alone per-kernel timings vary ~5-10 % process to
process: decide with the in-process A/B harnesses.
**SM count: 152 SMs, all usable** (R2): launch 152 persistent CTAs (v3: 148 -> 5.62, 152 -> 5.47).

KEY FINDING (R19/R20, relevant to EVERY kernel incl. the backward): K2's per-tile chain was ~2x
slower in every phase (also phases that read no zp/g) while 1.6 GB of zp/g streamed through L2.
An EVICT_FIRST L2 cache-policy on the streamed TMA loads (`cute.copy(..., cache_policy=
cutlass.Int64(0x12F0000000000000))`) removed it: K2 -0.8 ms at 16k, -0.13 ms at 2k. EVICT_LAST on
the weights alone did nothing. Thread loads (ld.global) of the same data have no such hint in
CuTe DSL here -> stream big per-edge inputs by TMA with EVICT_FIRST.

Next steps:
1. Apply EVICT_FIRST-TMA streaming to the backward kernels (dOut / saved zp,g / radial streams) and
   anywhere a kernel streams per-edge data while re-reading weights from L2.
2. K1 (now ~1/3 of the total): Triton descriptor loads cannot take an eviction hint and pointer
   loads are slower (R21). A CuTe persistent GEMM (example dense_gemm_persistent, 2-CTA 256x256)
   with EVICT_FIRST on A and this epilogue (ilv STG straight from the TMEM->register fragment: per
   warp 512 B contiguous) is the next candidate; plain example = ~10 % faster than Triton (R15),
   the hint may add more.
3. K0 (1.05-1.19): fuse into K1's A producer is not attractive (L2 gather volume); hints did not help.
4. K2: remaining gap to the L2-hot probe ~0.3 ms (dinv loads ~0.03-0.15: K2d).

## R2 experiments
| # | what | 16k save | 2k | notes |
|---|---|---|---|---|
| R1 | re-baseline B3 on new node (`test_block_fwd_b3.py`) | 5.51 (K0 1.33, K1 cuBLAS+Triton glue 1.67, K2 2.68) | 0.840 | errors as round 1 (node 4.42e-4, zp 4.78e-4, g 5.19e-4), reproducible |
| R2 | SM count: `benchmarks/uma_fused/probe_smid.py` (records %smid over 4096 CTAs) | | | **152 distinct SMs, all usable** (max smid+1 = 152). v3 forward NCTAS=148: 5.618 ms, NCTAS=152: 5.472 -> use 152 (= torch's count; round 1's "148" was wrong). B3/B4 K2 already uses 152 (multi_processor_count). |
| R3 | K1 fused Triton, non-persistent, 11 jobs/tile of BN=128 (`k1_triton.py`) / BN=256 job table (`k1_triton2.py`) | K1 alone 1.50-2.4 / 1.59-2.1 | | correct; per-program epilogue not overlapped -> slow. Ptr ilv stores via reshape/permute (store mode 2) beat direct scattered stores (1.50 vs 1.68) |
| R4 | **K1 fused persistent warp-specialised Triton** (`k1_triton3.py`, one launch per segment gate/s0/m1/m2, static K, `tl.range(flatten, warp_specialize)`, epilogue bias+sigmoid on fp32 acc + reshape/permute ilv store) | K1 alone (random data) nw4 1.48, **nw8 st4 1.21**, nw8 1.30-1.32, TMA-3D ilv store 1.80, BN128 1.63-1.72, BK128 1.29, BK32 1.38, WS=0 1.68 | | defaults BN 256, BK 64, ST 4, NW 8, WS 1, FL 1 |
| R5 | **B4 = K0 + fused K1 (R4) + K2s** (`test_block_fwd_b4.py`) | **4.99-5.02** (K0 1.30, K1 1.26, K2 2.66) | **0.785** (K0 0.175, K1 0.207, K2 0.391) | 2k layers 0/1/2/3: node 3.07/4.39/5.29/2.54e-4, zp 3.89/4.78/4.47/4.61e-4, g 7.05/**5.04**/7.47/6.66e-4 (layer 1 g now = v3's 5.04e-4; other layers' g only slightly better than B3 -> the rest is A's FP16 rounding); bitwise reproducible |
| R6 | **K2t deadlock FIXED** (`cute_block_fwd_k2t.py`): two bugs. (a) `PipelineTmaAsync.consumer_release` arrives only from lane 0 of each consumer warp (`is_signaling_thread` = lane < cluster size), so the empty barrier needs consumer_group = 4 (warps), not 128 threads. (b) `producer_acquire` -> `arrive_and_expect_tx` uses `elect_one()` (elect.sync, full mask): issuing from a single thread (`tidx == 448`) hangs; the whole warp 14 must run the TMA loop (as in the CUTLASS examples; only one lane arrives / issues). | | | correct (2k node 4.39e-4), reproducible |
| R7 | K2t timing (B4 with `K2_MOD=cute_block_fwd_k2t`), ring 2*K2_ST stages of 8 KB | K2 ST1 2.79, ST2 2.61, ST3 2.76, ST4 2.84, ST6 2.79 (K2s: 2.66) | K2 0.372 (K2s 0.391) | **no gain at 16k; ring depth irrelevant** |
| R8 | K2t probes: K2T_HOT=1 (TMA sources = tile 0, L2-hot) / K2T_DINVHOT=1 (dinv rows of tile 0) / both | K2 1.74 / 2.51 / 1.65 | | the ~0.9 ms is real but NOT staging latency: depth-insensitive (R7), and L2 prefetch of a later tile's zp/g by TMA (`K2T_PF`=1/2, cp.async.bulk.prefetch.tensor) makes it WORSE: 3.15 / 3.01 (round 1's thread L2 prefetch: same). Hypothesis: extra DRAM->L2 fill traffic slows the latency-bound critical chain (V weight stream from L2 / dinv loads), not the zp/g loads themselves. dinv contributes ~0.15. K2T_PF default now 0? -> see below |
| R9 | K2 at small sizes (zp/g L2-resident, `--max-edges`): 150 tiles (1/CTA) 0.078 ms, 300 0.177, 604 0.331; K1 150 tiles 0.129 (launch-bound), K0 0.049 | | | single-tile K2 latency ~78 us ~= steady-state per-round time (83 us real / 54 HOT): K2 is a per-CTA latency chain with little inter-tile overlap. => chunked K0/K1/K2 pipelining for L2 residency is a dead end (fill/drain + K1 launch costs eat the gain) |
| R10 | K2T_HOT=1 + K2T_PF=1 (L2-hot data consumed, plus a useless 1.6 GB DRAM->L2 prefetch stream of real tiles) | K2 2.06 (HOT alone 1.74, real 2.6) | | => ~0.3 ms of K2's zp/g cost is DRAM-traffic contention slowing the critical chain, ~0.6 is waiting on the data itself |
| R11 | K1 per segment (`probe_k1_segs.py`, random data): fused vs cuBLAS same GEMM (row-major out, no epilogue) | gate 0.229/0.186, s0 0.340/0.316, m1 0.492/0.419, m2 0.168/0.137 | | Triton +10-20 % per segment |
| R12 | `k1_triton4.py`: gate + s0 in ONE launch (A0 read once; branch-free epilogue: tl.where on the pointer, the warp-specialise pass rejects divergent stores) | K1 alone 1.229 (v3 1.21); in B4 1.31-1.38 | | no gain; kept as option K1_MOD=k1_triton4 |
| R13 | K0 cache hints (`probe_k0_v2.py`: rad/D evict_first, x evict_last, .cs stores) x BE/nw | best still base BE=8 nw=4 1.138 standalone (1.22-1.33 inside B4) | | all hints slower |
| R14 | B4 repeat matrix 16k (K1 v3/v4 x K2s/K2t-ST2, separate processes) | 4.80, 5.09 / 5.01, 5.09 / 4.98, 5.11 / 4.92 | | all within the process-to-process K2 spread (2.44-2.76) |

## Contract requests (round 2)
* None new. The fused K1 writes exactly contract-v2 save_z / save_g (ilv, FP16, bias included, g =
  sigmoid of the fp32 pre-activation). Round 1's optional request (K0 also writing unscaled y for
  the backward) still stands.
| R15 | CuTe example `dense_gemm_persistent.py` (cutlass-v4.8.1 examples) on the m1 GEMM shape (M 619776, N 512, K 1024, FP16 in/out, TMA store): 2-CTA 256x256 0.460 ms, 1-CTA 128x256 0.501, 2-CTA 256x128 0.835 | | | per row ~= cuBLAS (0.419 at M 580k) and only ~10 % below fused Triton m1 (0.492 at 580k) => **a CuTe K1 would buy <= ~0.1-0.15 ms**; not pursued (goal 1 met with Triton). Also k1_triton5 (BM=256 per job, 2 tiles): BN128 ST4 1.199 vs v3 1.21 -> nothing |
| R16 | **K0 BE=2 nw=2** (was BE=8 nw=4); sweep BE 1/2/4/8 x nw 1/2/4 | K0 alone 1.049 (BE8: 1.138); in-process A/B of the full B4: **4.93-4.95 vs 5.01-5.06** | 0.161 (0.175) | same values up to FMA contraction (1.7e-6 rel), deterministic; now default in test_block_fwd_b4 (env K0_BE / K0_NW) |
| R17 | **K2_BLOCKED=1**: CTA c processes a contiguous block of tiles instead of c, c+152, ... (k2s and k2t; same per-CTA counts) | in-process A/B (AB_K2ENV=K2_BLOCKED, 5x50 iters): K2s **4.80-4.84 vs 4.97-5.00**; K2t 4.84-4.85 vs 4.93-4.96 | 0.760 (= same) | correct, reproducible; now DEFAULT (env K2_BLOCKED=1) in k2s/k2t. Same for K1 (K1_BLOCKED in k1_triton3): 1.24 vs 1.215, off |
| R18 | K2d (`cute_block_fwd_k2d.py`): dinv passed tile-transposed ([tile, 81, 128], coalesced coefficient loads) | in-process A/B vs K2s: 4.78-4.80 vs 4.80-4.83 | 0.761 | correct; -0.03 ms only. Would need a contract change (packed dinv layout) -> not adopted |
| R19 | K2 epilogue phase timeline (TIMELINE=1, CTA 0 rounds 2/3), K2t real vs K2T_HOT=1 | per tile 84 us vs 44 us; **EVERY phase ~2x slower incl. the reductions that read no zp/g** | | => not waiting on zp/g: the zp/g stream degrades the whole memory-latency chain |
| R20 | **K2t + L2 cache hint EVICT_FIRST on the zp/g TMA loads** (`cache_policy=cutlass.Int64(0x12F0000000000000)` on cute.copy, env K2T_CP=1, now DEFAULT) | in-process A/B: **3.95-3.99 vs 4.75-4.79** (CP 2 = + V weights EVICT_LAST: same as 1; CP 3 = only V EVICT_LAST: 4.73-4.78 = no effect) | **0.660** (K2 0.254 vs 0.38) | correct (2k node 4.39e-4, zp/g same), reproducible. Ring depth with the hint (AB K2_ST): 2 -> 3.94-3.98, 4 -> 4.02-4.05, 6 -> 4.12-4.18 => K2_ST default 2 in k2t. Best copies: `cute_block_fwd_k2t_best_3.95.py`, `test_block_fwd_b4_best_3.95.py`, `k1_triton3_best.py`. b4 default K2_MOD is now cute_block_fwd_k2t |
| R21 | K1 hints: K1_SEV (store eviction) "" / evict_first / evict_last in B4: 3.98 / 4.02 / 4.44; k1_triton6 (A by pointer loads + evict_first instead of TMA): 1.50-1.51 alone (TMA v3 1.21) | | | nothing; Triton descriptor loads have no eviction-policy parameter (3.7.1) |
| R22 | final: 2k all layers + 16k subset with the new default (see STATUS) | 3.95-4.06 | 0.660-0.675 | K2_BLOCKED still -0.04 with the hint (AB) |
| R23 | `probe_cute_gemm_hint.py` (= CUTLASS example dense_gemm_persistent + GEMM_A_EF=1: EVICT_FIRST on the A TMA loads), m1 shape, 2-CTA 256x256 | m1 GEMM 0.461 -> 0.513 ms (worse) | | the hint helps latency-bound chains that re-read weights (K2), not a plain GEMM; a CuTe K1 stays a ~10 % (~0.1 ms) item |

| R24 | K2td (`cute_block_fwd_k2td.py` = K2t + tile-transposed dinv) | in-process A/B: 3.995-4.03 vs K2t 3.96-3.97 | 0.670 | correct; no gain once the zp/g stream is EVICT_FIRST -> dinv layout is not worth a contract change |
| R25 | robustness: 16k capture --max-edges 5000 (44 tiles < 152 CTAs) / 30000 (252 tiles) | | | correct (node 4.27/4.28e-4), reproducible |

Round 2 ended 06:15 UTC (all files in place; no runs pending).
Files added in round 2: `benchmarks/uma_fused/{k1_triton.py, k1_triton2.py, k1_triton3.py (USED), k1_triton3_best.py,
k1_triton4.py, k1_triton5.py, k1_triton6.py, probe_k1_segs.py, probe_k0_v2.py (+ generated _k0_gen_*.py), probe_smid.py,
probe_cute_gemm_hint.py, test_block_fwd_b4.py (MAIN TEST), test_block_fwd_b4_best_3.95.py}`;
`dynamis_model/src/dynamis_model/nnp/uma_fused/{cute_block_fwd_k2t.py (fixed + hint, USED), cute_block_fwd_k2t_best_3.95.py,
cute_block_fwd_k2d.py}`; `cute_block_fwd_k2s.py` gained env K2_BLOCKED (default 1).
