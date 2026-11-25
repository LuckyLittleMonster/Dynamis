# NOTES_S23 — remove the da HBM round trip (S2 cuBLAS -> S3) of the split backward

s23 agent, 2026-11-24 18:05- UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/s23` (copy of int2), GPU 2, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/s23/wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu2.lock`.

## Byte / FLOP budget (16k, L1: Ep = 4842*128 = 620k packed rows, N = 16k)
* S2 = dh [Ep,1408] fp16 . W (3 block GEMMs): 2*Ep*(640*768 + 512*1024 + 256*512) = 1.42 TFLOP; reads dh 1.75 GB,
  writes da [Ep,2304] fp16 = 2.86 GB (write alone at ~3.8 TB/s = 0.75 ms) -> 1.10 ms measured (write-bound-ish).
* S3 tgt pass reads da_tgt half 1.43 GB + radial_tgt 0.95 GB, writes drad_tgt 1.9 GB fp32 (0.95 fp16 rad16), dD 0.2 GB;
  src pass same + dD RMW. ~8.4 GB, 1.56 ms.
* The da round trip = 2.86 GB write + 2.86 GB read = 5.7 GB of the ~12.6 GB S2+S3 traffic.
* (a) GEMM + tgt epilogue (node-aligned 128-edge tiles: dx[tgt] complete inside the tile): kills the tgt half
  (2.86 GB = write 1.43 + read 1.43) -> ideal saving ~0.6 ms at ~4.7 TB/s; src half still round-trips
  (da_src [Ep,1152] fp16). Making the src side local too would need dx[src] partials g_e = D^T dy [Ep,1152]
  (same bytes as da_src) -> no gain over writing da_src. Cost: full-FLOP GEMM at M=128 tiles (W re-read from L2
  per tile: 2.3 MB/tile -> 11 GB L2->SM, measured harmless, see the W-stream table) + an epilogue that must overlap the MMAs.
* (b) da on the fly in S3 with mma.sync: needs the whole 1.42 TFLOP inside the latency-bound per-node warp
  kernel; legacy mma.sync on sm_100 is far below tcgen05 peak and S3 is per-warp latency bound -> >= 2 ms extra.
  Dead on FLOPs.
* (c) chunk S2/S3 over tile ranges so da stays in L2 (<= ~50 MB da per chunk = ~10k edges = ~280 tgt nodes):
  ~60 chunks x (3 GEMM + 2 S3 launches); each S3 launch then has ~280 warps (vs 1824 resident) and a ~36-edge
  serial chain per warp -> ~60 x 2 x ~0.09 ms; plus the src side is not chunk-local (src CSR spans tiles).
  Dead on occupancy / launch count.
=> implement (a): Triton kernel `s23_tgt.py` per tile: for every M-row R: [acc_s | acc_t] = dh_tile . W_m[:, R]
   (fp16, fp32 acc), acc_s -> da_src FP16 [Ep, 9*128]; tgt epilogue with tiny tensor-core dots against one-hot-D
   matrices A[e, slot*nj+j] = D[e,L,j]*[slot(e)==slot] (bf16x3 hi/lo split; Triton did not honour tf32x3/ieee on these dots):
   y = A.X (X = x[tile_nodes, j-block]), dx_slot += A^T.dy, dD_tgt = diag-select(dy.X^T), drad_q = sum_pair acc_t*y.
   Then S3 src pass only (`node_geo_src.py`, da_src layout, FIRST=false, adds into dx/dD).

## Status (keep current) — 18:32 UTC (final for this session; job ends 19:57)
* (a) implemented as a Triton PROTOTYPE (`s23_tgt.py` + `node_geo_src.py`): math verified on all 2k layers, rad16,
  16k --max-edges 200000 (more accurate than today on every output, bitwise reproducible), but **5-100x too slow**:
  Triton materialises the [128,128] fp32 acc / r / dy / y / drad tiles in registers (ptxas: alloc failure at 255 or
  massive spills) and its GEMM alone (no epilogue) is 3.1 ms vs cuBLAS 1.08 at 16k. NOT wired into the library
  (no env switch in fused_block_v3 / no change to any library file) -> library step and e2e are unchanged = int2
  (not re-measured: nothing adoptable). Harness: `test_split_bwd.py --s23 [--rad16]` (old copy `_pre_s23.py`).
* Measured floors (scratchpad `floor_s23.py`, real tiles, random dh; 16k / 2k ms): cuBLAS S2 1.109 / 0.158;
  S2 src half only (N = 1152, W columns pre-split) 0.655 / 0.097; S3 both passes 1.797 / 0.262 (this run; A/B tool
  says 1.56 at 16k); **S3 src pass alone on da_src (`node_geo_src`) 0.786 / 0.128**.
  => a fused GEMM + tgt-epilogue kernel K must beat S2 + S3 - S3src = ~1.9-2.1 ms at 16k (0.29 ms at 2k).
  K's floors: 1.42 TFLOP (0.65-0.95 ms at 1.5-2.2 PF) overlapped with ~6.2 GB HBM (dh 1.75 + da_src 1.43 + r_tgt 0.95
  + drad_tgt 1.9 fp32 + dD 0.2; 5.3 GB with rad16) ~1.3 ms at 4.7 TB/s -> best case K ~1.3-1.5 ms
  => **realistic saving ~0.5 (best 0.8) ms per layer at 16k, ~3 % of the 16k e2e step**.
* W stream: W is block-diagonal by m, 2.3 MB FP16 per 128-edge tile -> 11 GB L2->SMEM per layer if every tile
  streams all of it. **Measured not to be a problem** (CUTLASS 4.8.1 dense_gemm_persistent via
  `benchmarks/uma_fused/probe_cute_gemm_hint.py`, FP16 in/out, fp32 acc, b_major n, M = 619776, 16k):
  | GEMM | cuBLAS (S2 today) | CuTe 1-CTA 128x256 | CuTe 1-CTA 128x256 cluster 4x1 (B multicast) | CuTe 2-CTA 256x256 |
  |---|---|---|---|---|
  | m0 (K 640, N 768) | 452 us | 518 | 536 | 533 |
  | m1 (K 512, N 1024) | 496 us | 584 | | 623 |
  | m2 (K 256, N 512) | 198 us | | | |
  => node-aligned 128-row tiles cost nothing vs 256x256 tiles; these GEMMs are output-write / pipeline bound
  (~1.2 PF, m1 writes 1.27 GB in 0.5 ms), so a fused K that writes only da_src should run its GEMM part in
  ~0.8-1.0 ms. The risk is the per-tile serial epilogue (the forward K2t, same structure, is a per-CTA latency chain:
  NOTES_FWD R9), not the weights.
* Accuracy finding for the CuTe design (`S23_PREC`, 2k L1 vs fp64, base 6.29e-4 / 5.81e-4 / 7.35e-4):
  single FP16-operand reduction dots (dy, one-hot-D coef, x all FP16) 6.41e-4 / 5.91e-4 / 7.35e-4 (+2 %, slightly
  worse than today); `fp16x2` (dy and coef FP16, x split hi/lo FP16) **6.23e-4 / 5.81e-4 / 7.22e-4 = no worse than
  today**; bf16x3 6.10e-4 / 5.72e-4 / 7.20e-4. => K2-style FP16 reduction MMA for dx is fine; keep x exact (fp32 in
  SMEM, y / dD on CUDA cores per edge) or split it.

## Recommended CuTe design for (a) (next session; derive from `cute_block_fwd_k2t.py` or from the CUTLASS
## dense_gemm_persistent example with a custom epilogue)
* Simplest variant (from the example): 3 launches (m0, m1, m2), 1-CTA 128x256/512 tiles over the node-aligned tile
  rows, W columns reordered so radial pairs share one N tile ([R3,R5],[R4,R6] in m1 with N = 512, [R7,R8] in m2;
  m0 N = 256 per R). dx contributions per (M tile, N tile) go to fixed partial slots [T, 154 rows (slot, j), 128] fp32
  (382 MB at 16k, ~0.15 ms W+R) summed by node in fixed order (fold into node_geo_src's dx init) -> deterministic.
* Single-kernel variant: one CTA per node-aligned tile (no cluster needed, see the W-stream table); dh tile
  [128 x K] by TMA per CTA. For each M-row R (order 0 | 1,3,5 | 2,4,6,7,8 = l-blocks, radial pairs adjacent):
  tcgen05 MMA acc[128, 256] = dh[:, K_m] . W_m[:, R*256 : R*256+256] in TMEM (cols 0-255; second buffer 256-383 if the
  pair partner must coexist), dx reduction accumulators = two M=64 accumulators at TMEM cols 384-511 (offset 16<<16
  trick, rows (slot, j): l0+l1 = 28 rows in one, l2 = 35 rows in the other).
* Epilogue warps (4 warps = 128 lanes = 128 edges, one edge per thread, tcgen05.ld 32 columns at a time):
  src half -> FP16 -> da_src[e, R*128 + c] (or SMEM + TMA store); tgt half: dy = acc * r_tgt (r via TMA into SMEM),
  y = sum_j D[e,L,j] X[slot(e), j, c] with X = x[tile_nodes] (7 x 9 x 128 fp32 = 32 KB SMEM, warp-broadcast reads),
  dD[e,L,j] = sum_c dy X (per-thread sums, no cross-thread reduction), drad[e,q,c] (+)= acc * y (fp32 row stores at
  orig[e] or FP16 at e for rad16); write dy (FP16) as the MN-major A operand and the one-hot-D coef^T (FP16, N = 64)
  into SMEM and issue the K2-style reduction MMA dxacc[(slot,j), c] += coef^T . dy (exactly K2t's
  `reduce_row` with Dinv -> D, G -> dy). After each l-block: tcgen05.ld dxacc -> dx[tile_nodes[slot], j, :].
* Then `node_geo_src` (src pass, adds into dx / dD / drad). dx zero-init needed for nodes without in-edges.
* No atomics anywhere; fixed order -> deterministic. Padding rows: mask by orig < 0 (dh rows beyond `cnt` are
  garbage in cap mode: select, never multiply-by-zero, before the reduction MMA).

## Option (c) re-check (L2 residency by chunking) — dead
Besides the launch count, the L2 is write-back: chunked da writes still reach HBM when evicted under the ~8 GB of
other S3 streaming, so (c) saves at most the read; and the S3 tgt pass per chunk has only ~N/chunks warps with a
serial ~36-edge chain each (fwd NOTES R9 found the same for K0/K1/K2 chunking).

## Experiments
| # | variant | 2k L1 S2+S3 ms | 16k L1 ms | accuracy 2k L1 vs fp64 (dx / dD / dradial) | notes |
|---|---|---|---|---|---|
| base | S2 cuBLAS + S3 node_geo_cu (PF2 CG1) | 0.155 + 0.263 | 1.08 + 1.67 | 6.29e-4 / 5.81e-4 / 7.35e-4 | |
| t1 | s23_tgt Triton, 8 warps, BK 64, 2 stages, dots `input_precision=tf32` | 1.955 (incl. src pass) | 12.9 | 8.01e-4 / 8.44e-4 / 7.92e-4 | tf32x3 / 3 stages: SMEM 263-280 KB > 227 KB |
| t2 | same, `ieee` dots | 4.5 | | 7.07e-4 / 8.44e-4 / 7.20e-4 | dD did not improve -> Triton does not honour ieee/tf32x3 on the transposed-operand dots |
| t3 | ABL=1: GEMM + da stores only (no epilogue) | 0.618 (incl. src 0.13) | 4.0 (incl. src 0.79) | - | Triton GEMM alone 3.1 ms vs cuBLAS 1.08 (two N=128 dots per R, pointer loads, 1 CTA/SM) |
| t4 | ABL=2: epilogue loads/stores without the small dots | 1.39 | 8.8 | - | spills: acc_s/acc_t/r/dy/y/dr/X/dxacc all live |
| t5 | explicit bf16x3 hi/lo split dots (`S23_PREC=bf16x3`, default) 8 warps | ptxas: register allocation failed at 255 | | | |
| t7 | `S23_PREC=fp16` (single FP16 dots), 8 / 16 warps | 2.52 / 36.7 | | 6.41e-4 / 5.91e-4 / 7.35e-4 | |
| t8 | `S23_PREC=fp16x2` (x hi/lo), 16 warps (8: ptxas fails) | 43.2 | | 6.23e-4 / 5.81e-4 / 7.22e-4 | |
| t6 | bf16x3, 16 warps | 47.6 | 342 | **6.10e-4 / 5.72e-4 / 7.20e-4** (better than base) | all 2k layers + rad16 below; repro |
S3-level check vs an fp64 S3 reference given the same dh (scratchpad `cmp_s23.py`, 2k): old dx 2.07e-4 dD 1.88e-4
drad 2.07e-4; s23 (bf16x3) dx 1.67e-4 dD 1.59e-4 drad 1.56e-4 (the remaining error is the FP16 da_src half).
Full stage verification `logs/s23_verify.log` (S23_NW=16, s1 cuda->mma, TILE_LOCAL=1, row-major radial):
| case | dx | dD | dDinv | dradial | repro |
|---|---|---|---|---|---|
| 2k L0 | 5.78e-4 (base 5.98) | 4.31e-4 (4.38) | 1.06e-3 | 5.94e-4 (6.11) | yes |
| 2k L1 | 6.10e-4 (6.29) | 5.72e-4 (5.81) | 6.34e-4 | 7.20e-4 (7.35) | yes |
| 2k L2 | 5.94e-4 (6.12) | 5.59e-4 (5.72) | 8.41e-4 | 6.10e-4 (6.26) | yes |
| 2k L3 | 5.68e-4 (5.87) | 4.43e-4 (4.55) | 7.53e-4 | 5.28e-4 (5.51) | yes |
| 2k L1 rad16 (fold, FP16 packed dradial) | 6.10e-4 | 5.72e-4 | 6.34e-4 | 7.48e-4 (base rad16 7.63) | yes |
| 16k L1 --max-edges 200000 | 6.13e-4 (base 6.32) | 5.62e-4 (5.70) | 6.36e-4 | 7.13e-4 (7.27) | yes |

## Files (all untracked, s23 worktree; no library file modified)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/s23_tgt.py` — Triton prototype `s23_tgt(W16, dh, x, d, r, slot,
  tile_nodes, orig, num_out, cnt=None, rad16=False) -> dx, dD, drad, da_src`. Knobs S23_BK / S23_NW / S23_NST /
  S23_PREC (bf16x3 default, fp16, fp16x2, tf32, ieee) / S23_ABL (1 GEMM only, 2 no small dots). Needs S23_NST=2
  (3 stages exceed SMEM) and S23_NW=16 for bf16x3 (8 warps: ptxas register allocation failure). Reference value only.
* `.../node_geo_src.py` — S3 src pass only on da_src [Ep, 1152] FP16 (M-row R at cols R*128), adds into given
  dx / dD / drad (rad16 supported, split mode: ngsum adds the src partials onto dx). Copy of node_geo_cu.py.
  Verified through the full chain above; reusable as-is by a CuTe K.
* `benchmarks/uma_fused/test_split_bwd.py` — `--s23`, `--rad16` (FP16 packed dradial compared after unpacking);
  pre-change copy `test_split_bwd_pre_s23.py`. Log `logs/s23_verify.log`.
* Scratchpad scripts (not durable): `cmp_s23.py` (old vs new vs an fp64 S3 reference given dh), `floor_s23.py`.

## Commands
`source wt_env.sh; S23_NW=16 S23_NST=2 TILE_LOCAL=1 timeout 900 python benchmarks/uma_fused/test_split_bwd.py
 --capture $UMA_CAP2K --layer 1 --s1 cuda --s3 5 --s23 [--rad16]` (base: drop --s23).

## For the coordinator
* Nothing to merge into the library this round (the prototype is a slow reference only). `node_geo_src.py` and
  the harness `--s23/--rad16` options are additive.
* Decision needed: the CuTe version of (a) is a multi-session kernel (K2t-sized) for ~0.5 ms/layer at 16k
  (~2 ms of a 64 ms 16k e2e step, ~3 %); at 2k the same ratio (~0.13 ms/layer).
