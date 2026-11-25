# NOTES_S12 — fuse S1 (dz / dh / dgate / dDinv) with S2 (da = dh . W): budget + go / no-go

s12 agent, 2026-11-24 21:42-22:05 UTC, worktree `/mnt/home/hqin1/git/Dynamis-wt/s12`, GPU 0, no commits.
`source /mnt/home/hqin1/git/Dynamis-wt/s12/wt_env.sh`; timing under `flock /mnt/home/hqin1/data/uma_fused/gpu0.lock`
(every timing run below was taken with `nvidia-smi` showing no process on GPU 0). History: NOTES_S1B.md, NOTES_KERN.md,
s23/NOTES_S23.md, k01/NOTES_K01.md, bwd/NOTES_BWD.md.

## Status (keep current) — 22:05 UTC
* **Decision: NO-GO** (not built). Reason in one line: the HBM bytes the fusion removes are worth only **0.32 ms/layer
  at 16k (0.07 at 2k)** (measured); any larger gain must come from overlapping S1 production with the GEMM side on the
  same SM, and the on-chip budget only allows one m-block of dh + accumulators at a time, so the realistic fused kernel
  is ~1.9-2.1 ms vs 2.39 today (graph): <= 0.3-0.5 ms/layer at 16k (~2.5-4 % of the 49.9 ms e2e step), ~0.1 at 2k,
  for a 2-3 session kernel with the K01 / bwd-R1 risk profile (both "overlapping roles" designs ended 1.8-3.5x slower).
* No library file changed. `split_s1_mma.py` got probe-only knobs (default off; generated source verified identical
  to the session start for DHP 0 / 1 -> same .so hash, nothing to merge).

## Byte / FLOP / SMEM / TMEM budget (16k L1: Ep = 619776 = 4842 tiles of 128 edges, 152 SMs -> ~32 tiles / SM)
* Shapes per edge: dh 1408 FP16 = m0 640 (dgate 256 + dz0 384) | m1 512 | m2 256; da 2304 FP16 = m0 768 | m1 1024 | m2 512
  (9 M-rows R x (src 128 | tgt 128)). W0 [640,768], W1 [512,1024], W2 [256,512] FP16 = 2.29 MB per tile.
* HBM today S1+S2: zp+g read 1.75 GB, **dh write 1.75 + dh read 1.75**, da write 2.86, Dinv / dDinv 0.4 -> 8.5 GB.
  Fused: 5.0 GB (-3.5 GB). But neither kernel is bandwidth-bound on dh (measured, table below):
  S1 loses 0.23 ms without dh stores (graph 1.156 -> 0.924), S2 loses 0.09 ms with dh L2-hot (1.103 -> 1.013, same cuBLAS
  nvjet 2-CTA 128x256 kernel) -> **byte ceiling 0.32 ms/layer** (16k), 0.07 (2k).
* FLOP: S2 1.42 TFLOP = 293 MFLOP / tile -> 0.6 ms at 2.38 PF (18 us / tile / SM). S1 mma.sync work is "free" (NOTES_BWD R3).
* L2 -> SMEM weights: 2.29 MB / tile x 4842 = 11.1 GB (1-CTA, 128-edge tiles); SO(2) dedup of W1/W2 -> 7.9 GB; 2-CTA halves per SM.
  Measured here (G-warps probe): 11 GB by cp.async.bulk with 2 x 4 x 16 KB in flight per SM + the 2.86 GB da write = 0.65 ms
  alone -> the W stream itself is not the limit when nothing else needs the SM.
* TMEM (512 cols): da accumulators of all m-blocks = 2304 cols -> m-block-outer order with N <= 256 passes is forced, and
  each pass needs the m-block's FULL K of dh on chip (m0 640, m1 512, m2 256). Accumulators 2 x 256 = all of TMEM.
  dh as TS-MMA A operand in TMEM (FP16 packed): m0 320 / m1 256 / m2 128 cols -> leaves 192 / 256 / 384 cols for accumulators
  (m0: 2 x 96 or 1 x 192) and NO room for the next m-block's dh.
* SMEM (227 KB): dh in SMEM = m0 160 KB / m1 128 / m2 64 + W ring >= 2 x 32 KB = 224 KB for m0 -> nothing left for S1's
  cp.async staging (6 KB / warp today) or a second dh buffer. dgate partials: m-block-outer order (forced by TMEM) breaks S1's
  q-outer loop in which dgate (= m0's first 256 dh cols) completes only after all gated rows of m1, m2, m0 -> partial dgate
  128 edges x 256 x fp32 = 128 KB per tile must be parked (does not fit next to anything; per-CTA L2 scratch would work).
* Registers (64K / SM): today S1 = 16 warps x 128 = all of it. Fused: 8 producer warps x 128 + 4-8 epilogue warps (2.86 GB
  da out of TMEM; K01: a 4-warp epilogue costs ~+1 ms) + MMA / TMA -> **production gets 8 warps / SM**: measured
  1.231 ms (graph, no dh stores) vs 0.924 at 16 warps (+0.31 ms).
* Formulation considered: persistent 1 CTA / SM, 128-edge node-aligned tiles, per tile m1 -> m2 -> m0 (dgate last),
  producers (S1 mma.sync code, 8 warps, 16 edges each) write dh_m into TMEM by tcgen05.st (16x128b shape = mma C fragment
  as fp16x2), MMA warp: 9 N-passes (TS MMA, A = dh_m in TMEM, B = W k-tiles 64 x 256 by bulk copy), pass 0 of each m-block
  follows production k-tile by k-tile, passes 1.. after; epilogue warps tcgen05.ld -> FP16 -> da. dh never leaves the SM.
  Per tile (16k): production 35 us (8 warps) + exposed passes ~13-15 us (2/3 of the 9 passes cannot overlap production:
  TMEM holds one m-block) + 3 exposed drains ~8 us -> ~57 us x 32 tiles = **~1.8 ms + S0 0.1 = ~1.9-2.1 ms** before any
  K01-style inefficiency. Upper bound if production could fully overlap the GEMM side (needs 2 dh buffers: impossible on chip):
  1.50 ms (measured co-run below) + MMA.
* Variants rejected: dh in SMEM (no S1 staging, no double buffer, 224 KB for m0); 64-edge tiles (M = 64 MMA half rate ->
  1.2 ms tensor time, W bytes per edge x2 = the bwd-R1 killer); 2 CTAs / SM (TMEM 256 cols each < dh_m0 320);
  S1 -> S2 pipelined over tile chunks on two streams (measured p1: dead); FP8 dh (accuracy).

## Measurements (16k layer 1 unless noted; "graph" = CUDA-graph replay, GPU time incl. S0 ~0.1 ms for S1)
| # | what | ms | log |
|---|---|---|---|
| o1 | S1 today (DHP=1, 16 warps/SM), A/B tool / graph | 1.211 / **1.156** | logs/s12_occ.log, logs/s12_gwarps.log |
| o2 | S1 no dh stores (`S1M_ABL=4`, compute kept), 16 warps/SM, A/B / graph | 1.023 / **0.924** | " |
| o3 | same, 12 warps/SM (`S1M_SMPAD=40960` -> 3 blocks/SM), A/B | 1.147 | logs/s12_occ.log |
| o4 | same, 8 warps/SM (`S1M_SMPAD=61440` -> 2 blocks/SM), A/B / graph | 1.333 / **1.231** | " |
| o5 | S1 with dh stores, 8 / 12 warps/SM (A/B); 8 warps graph | 1.452 / 1.303; 1.401 | " |
| g1 | S2 cuBLAS GPU time (profiler), dh cold from HBM: m0 447 + m1 494 + m2 161 us | **1.103** | logs/s12_s2hot.log + scratch prof_cold.py |
| g2 | S2 same GEMMs, dh L2-hot (stride-0 batched A, same nvjet 2-CTA 128x256 kernel, verified no copy): 403 + 462 + 147 | **1.013** | " |
| g3 | da write-only floor (fill 2.86 GB) | 0.737 | " |
| p1 | S1 -> S2 pipelined over tile chunks on 2 streams (dh ring of 3 chunk buffers), graph: C = 32 / 76 / 152 / 304 / 608 tiles | 10.6 / 6.42 / 3.83 / 2.86 / 2.80 vs plain **2.386** | logs/s12_overlap_graph.log |
| c1 | in-kernel co-run (`probe_s12_gwarps.py`): S1 block (4 warps, no dh stores) + 2 G warps (W 1.15 MB L2->SMEM bulk-copy ring 4 x 16 KB + 295 KB da HBM writes per half tile), 2 blocks/SM; GMODE 1 (S1 only) / 2 (G only) / 3 (both) | 1.231 / 0.756 / **1.500** (ring 2 x 16 KB: 1.568) | logs/s12_gwarps.log |
| c2 | same at 2k | 0.203 / 0.132 / 0.247 | logs/s12_2k.log |
| 2k | S1 graph today / no dh / 8 warps no dh: 0.226 / 0.173 / 0.203; S2 cold / hot (Ep 81920): 0.156 / 0.139 | | logs/s12_2k.log |
p1: bitwise identical to plain (dDinv, da) but dead: an S1 block is a ~56 us latency chain (16 waves), so every chunk costs
>= one S1 wave whatever its size; S1 fills the register file so S2 blocks cannot co-reside anyway.
c1: independent S1 and G work on the same SM overlap only partly (1.50 vs max 1.23 / sum 1.99): even the optimistic
fully-decoupled fused kernel is ~1.5 ms + MMA issue + dependencies.
(The Triton LSU-based co-run attempt `probe_s12_corun.py` is not meaningful: its stream kernel alone took 6.4 ms and did not
co-reside with S1 -> superseded by c1.)

## Go / no-go numbers (16k, graph GPU time)
| | ms |
|---|---|
| today S1 ; S2 | 2.39 |
| fused, bytes-only ceiling (o2 + g2 + 0.13 interplay) | ~2.07 (-0.32) |
| fused, realistic (8-warp production + exposed passes / drains, see formulation) | ~1.9-2.1 (-0.3..-0.5), before K01-style losses |
| fused, impossible-on-chip full overlap | >= 1.5 |
| 2k: today 0.38; realistic fused ~0.28-0.30 | -0.08..-0.1 |
=> at most ~1.2-2 ms per 16k e2e step (49.9 ms) and ~0.3-0.4 ms at 2k (9.21 ms), for 2-3 sessions of a new
tcgen05 kernel that also has to re-host S1's generated mma.sync / cp.async / match_any code. NO-GO unless the
coordinator wants ~3 % at that price; comparable or better levers: S2+S3 fusion (NOTES_S23, ~0.5 ms/layer), K1 2-CTA /
SO(2) W dedup (NOTES_K01, 0.3-0.5 ms).
What would flip it: a way to keep two m-blocks of dh on chip (e.g. dh_m0 in TMEM + dh_m1/m2 in SMEM with the S1 staging
shrunk to ~32 KB: 128 + 64 + 32 = 224 KB, no slack) so production of block m+1 overlaps the passes of block m -> toward 1.5-1.6 ms.

## Files (all untracked, s12 worktree)
* `dynamis_model/src/dynamis_model/nnp/uma_fused/split_s1_mma.py`: probe-only knobs, all default off: `S1M_SMPAD` (extra
  dynamic SMEM per block -> limits blocks/SM), `S1M_GW` / `S1M_GMODE` / `S1M_GNST` (G warps: W bulk-copy ring + da writes,
  pointers via exported `s1m_gset`). Start copy `split_s1_mma_s12_start.py`.
* `benchmarks/uma_fused/probe_s12_bounds.py` (S2 cold / hot / write floor; `--ep`), `probe_s12_overlap.py` (chunked
  2-stream S1 -> S2, `--chunk C --nb 3 --graph`), `probe_s12_gwarps.py` (c1/c2 co-run; env selects the config),
  `probe_s12_corun.py` (superseded). Logs `logs/s12_*.log`.

## Commands
* `source wt_env.sh; TILE_LOCAL=1 timeout 1200 python benchmarks/uma_fused/bench_kern_stages.py --capture $UMA_CAP16K --stage s1 --cfg "S1M_DHP=1" --cfg "S1M_DHP=1 S1M_ABL=4 S1M_SMPAD=61440"`
* `TILE_LOCAL=1 S1M_DHP=1 S1M_ABL=4 S1M_GW=2 S1M_MAXREG=128 S1M_GMODE=1|2|3 python benchmarks/uma_fused/probe_s12_gwarps.py --capture $UMA_CAP16K`
* `python benchmarks/uma_fused/probe_s12_bounds.py [--ep 81920 --chunk 4096]`
