"""CuTe DSL (sm100): fused forward of one UMA-s edge-wise block (lmax = mmax = 2).

    node messages[N, 9, C] = scatter_tgt( Dinv_env . conv2( gate( conv1( radial * D . x[src|tgt] ))))

for all three SO(2) m-chains in a single persistent kernel; no per-edge tensor
ever goes to DRAM. Matches dynamis_model.nnp.uma_fused.reference.edge_block_reference
(FP16 operands, fp32 accumulation).

Per 128-edge tile (tiles cut at target-node boundaries on the host, <= 14
targets per tile, padded to 128 edges):

  1. gate GEMM     A0 (K=768) x W0[:256]            -> TMEM [0,256)  -> sigmoid -> registers (FP16)
  2. m=1 conv1     A1 (K=1024) x W1 (N=512)          -> TMEM [0,512)  -> gate -> z1 (FP16, in place)
     m=1 conv2     4 M-rows x (z1 x V1 row block)    -> TMEM [256,384) -> reduction MMA -> Y
  3. m=2 conv1     A2 (K=512) x W2 (N=256)           -> TMEM [0,256)  -> gate -> z2
     m=2 conv2     2 M-rows                          -> reduction -> Y
  4. m=0 conv1     A0 (K=768) x W0[256:640] (N=384)  -> TMEM [0,384)  -> SiLU / gate -> z0
     m=0 conv2     3 M-rows (+ bias c0)              -> reduction -> Y
  5. Y (TMEM [384,512), rows = (slot, i), cols = channels) -> node messages.

Reduction ("inverse rotation + scatter") on tensor cores:
  Y[(slot, i), c] += sum_e Dinv_env[e, i, Lrow(R)] * G_R[e, c]   for every M-row R
with the coefficient matrix and G_R^T written to SMEM (MN-major) by the edge
threads. Deterministic (no atomics), bitwise reproducible.

Warp roles: 0-3 transform/epilogue (lane = edge), 4-7 / 8-11 A producers
(even / odd k-tiles, lane = edge), 12 MMA, 13 TMA. Clusters of 2 CTAs share
(multicast) every weight tile.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
TILE_M, TILE_K, TILE_KB = 128, 64, 16
NTHREADS = 512  # 16 warps = 4 warpgroups (warps 14-15 idle; needed for setmaxnreg)
W_STAGES, A_STAGES, V_STAGES = 2, 3, 0  # unified W/V ring of W_STAGES x 32 KB; tuned (SMEM ~224 KB)
W_KB = 32  # K per W stage (512 x 32 FP16 = 32 KB): one handshake per 2-4 MMAs instead of 1-2
SUB_COLS = 32
VP_KB = 64  # K per paired-row V stage (256 x 64 FP16 = 32 KB)
P2_COL, P0_COL = 128, 192  # TMEM columns of the paired conv2 outputs (m2: after z2, m0: after z0)
V_KB = 128  # K per V stage (128 x 128 FP16 = 32 KB = one W stage)
Q_COL, Y_COL = 256, 448  # conv2 / 3rd s0 block accumulator, node accumulator Y^T (64 cols)
MAX_SLOTS = 7  # 7 targets x 9 rows <= 64 = N of the reduction MMA
CLUSTER = (1, 1, 1)  # no multicast: packed tiles differ, cluster lockstep cost more than it saved
CLN = CLUSTER[0]  # CTAs per cluster (weight multicast group)
MMA_WARP, TMA_WARP = 12, 13
REGS_EPI, REGS_PROD, REGS_CTRL = 208, 128, 48  # per-warpgroup register budgets (setmaxnreg)
REGS_ENTRY = 512 * 128 // NTHREADS  # per-thread registers at kernel entry (needs min_blocks_per_mp=1,
                                    # otherwise ptxas ignores setmaxnreg: C7508)


def set_regs(n):
    """setmaxnreg: .dec must not exceed and .inc must not go below the current count"""
    if n < REGS_ENTRY:
        cute.arch.setmaxregister_decrease(n)
    elif n > REGS_ENTRY:
        cute.arch.setmaxregister_increase(n)

# M-row bookkeeping: (L row of the M-row, l-block rows i it rotates into)
L1_ROWS, L2_ROWS = (1, 2, 3), (4, 5, 6, 7, 8)
M1_ROWS = ((3, L1_ROWS), (7, L2_ROWS), (1, L1_ROWS), (5, L2_ROWS))  # M3..M6
M2_ROWS = ((8, L2_ROWS), (4, L2_ROWS))                              # M7, M8
M0_ROWS = ((0, (0,)), (2, L1_ROWS), (6, L2_ROWS))                   # M0..M2
WIGNER_NEEDED = [(0, (0,)), (2, (1, 2, 3)), (6, (4, 5, 6, 7, 8)),
                 (3, (1, 2, 3)), (1, (1, 2, 3)),
                 (7, (4, 5, 6, 7, 8)), (5, (4, 5, 6, 7, 8)),
                 (8, (4, 5, 6, 7, 8)), (4, (4, 5, 6, 7, 8))]


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, W_STAGES * 2]
    a0_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    a1_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    ab3_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    y_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def block_fwd_kernel(
    mma: cute.TiledMma, mma128: cute.TiledMma, mma2: cute.TiledMma, mma3: cute.TiledMma, mma2p: cute.TiledMma,
    tma_v2p: cute.CopyAtom, mV2p: cute.Tensor, tma_v0p: cute.CopyAtom, mV0p: cute.Tensor,
    tma_wg: cute.CopyAtom, mWG: cute.Tensor,
    tma_w1: cute.CopyAtom, mW1: cute.Tensor,
    tma_w2: cute.CopyAtom, mW2: cute.Tensor,
    tma_ws: cute.CopyAtom, mWS: cute.Tensor,
    tma_v1: cute.CopyAtom, mV1: cute.Tensor,
    tma_v2: cute.CopyAtom, mV2: cute.Tensor,
    tma_v0: cute.CopyAtom, mV0: cute.Tensor,
    mB0: cute.Tensor, mC0: cute.Tensor,
    mX: cute.Tensor, mSrc: cute.Tensor, mTgt: cute.Tensor, mD: cute.Tensor, mR: cute.Tensor,
    mDinv: cute.Tensor, mSlot: cute.Tensor, mTileNodes: cute.Tensor, mNodeOut: cute.Tensor, mDbg: cute.Tensor,
    mSaveZ: cute.Tensor, mSaveG: cute.Tensor, mSaveV: cute.Tensor,
    w_smem_layout: cute.ComposedLayout, w128_smem_layout: cute.ComposedLayout,
    v_smem_layout: cute.ComposedLayout, vp_smem_layout: cute.ComposedLayout, zp_tmem_layout: cute.ComposedLayout,
    a_smem_layout: cute.ComposedLayout, z_tmem_layout: cute.ComposedLayout,
    r_smem_layout: cute.ComposedLayout, rb_smem_layout: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
    probe: cutlass.Constexpr = 0,
    save_act: cutlass.Constexpr = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    cta_rank = cute.arch.block_idx_in_cluster()
    cl_coord = cta_layout_vmnk.get_flat_coord(cta_rank)
    n_mcast = cute.size(cta_layout_vmnk, mode=[1])
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=1)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    # V tiles share the W ring: same 16 KB stages, viewed with the conv2 B layout
    sV = cute.make_tensor(cute.recast_ptr(cute.recast_ptr(sW.iterator, dtype=io_dtype), v_smem_layout.inner),
                          v_smem_layout.outer)
    # paired-row conv2 (two M-rows of m2 / of m0 at once, N = 256, K = 64 per stage: also 32 KB)
    sVp = cute.make_tensor(cute.recast_ptr(cute.recast_ptr(sW.iterator, dtype=io_dtype), vp_smem_layout.inner),
                           vp_smem_layout.outer)
    sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)
    # reduction Y^T[c, (slot,i)] += G^T[c, e] coef^T[e, (slot,i)]:  A = G^T (MN-major), B = coef^T (N = 64)
    sB3 = smem.allocate_tensor(io_dtype, r_smem_layout.outer, 128, r_smem_layout.inner)    # G^T  (A operand)
    sA3 = smem.allocate_tensor(io_dtype, rb_smem_layout.outer, 128, rb_smem_layout.inner)  # coef (B operand)
    sBias = smem.allocate_tensor(acc_dtype, cute.make_layout(1024), 16)  # b0 [0,640) | c0 [640,1024)
    for i_ in cutlass.range(tidx, 640, NTHREADS):
        sBias[i_] = mB0[i_]
    for i_ in cutlass.range(tidx, 384, NTHREADS):
        sBias[640 + i_] = mC0[i_]  # visible after the TMEM-allocation barrier below

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)

    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    mc_cons = pipeline.CooperativeGroup(pipeline.Agent.Thread, n_mcast)
    w_bytes = cute.size_in_bytes(io_dtype, cute.select(w_smem_layout, mode=[0, 1, 2]))
    w_prod, w_cons = pipeline.PipelineTmaUmma.create(
        num_stages=W_STAGES, producer_group=one, consumer_group=mc_cons, tx_count=w_bytes,
        barrier_storage=storage.w_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    a0_prod, a0_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a0_mbar.data_ptr()).make_participants()
    a1_prod, a1_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a1_mbar.data_ptr()).make_participants()
    ab3_prod, ab3_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1, producer_group=g128, consumer_group=one,
        barrier_storage=storage.ab3_mbar.data_ptr()).make_participants()
    y_prod, y_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=storage.y_mbar.data_ptr()).make_participants()
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    # ---------------- weight TMA partitions ----------------
    thr = mma.get_slice(0)
    thr2 = mma2.get_slice(0)

    def w_part(tma, mW):
        g = cute.local_tile(mW, (TILE_M, 512, W_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(thr.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3])

    def v_part(tma, mV):
        g = cute.local_tile(mV, (TILE_M, 128, V_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sV, 0, 3), cute.group_modes(thr2.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3]), cute.size(g, mode=[2])

    tWG = w_part(tma_wg, mWG)
    tW1 = w_part(tma_w1, mW1)
    tW2 = w_part(tma_w2, mW2)
    tWS = w_part(tma_ws, mWS)
    tV1 = v_part(tma_v1, mV1)
    tV2 = v_part(tma_v2, mV2)
    tV0 = v_part(tma_v0, mV0)
    thr2p = mma2p.get_slice(0)

    def vp_part(tma, mV):
        g = cute.local_tile(mV, (TILE_M, 256, VP_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(n_mcast),
                                       cute.group_modes(sVp, 0, 3), cute.group_modes(thr2p.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3])

    tV2p = vp_part(tma_v2p, mV2p)
    tV0p = vp_part(tma_v0p, mV0p)

    tCrW = mma.make_fragment_B(sW)       # (1, 2 N-blocks of 256, 1, stages)
    # same SMEM viewed with N=128 MMA atoms (for the third 128-row block of the s0 GEMM)
    sW128 = cute.make_tensor(cute.recast_ptr(cute.recast_ptr(sW.iterator, dtype=io_dtype),
                                             w128_smem_layout.inner), w128_smem_layout.outer)
    tCrW128 = mma128.make_fragment_B(sW128)  # (1, 4 N-blocks of 128, 1, stages)
    tCrV = mma2.make_fragment_B(sV)
    tCrVp = mma2p.make_fragment_B(sVp)
    tCrA = mma.make_fragment_A(sA)
    tCrA3 = mma3.make_fragment_A(sB3)  # G^T
    tCrB3 = mma3.make_fragment_B(sA3)  # coefficients

    # ---------------- TMEM ----------------
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    l256 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 256))).layout
    l512 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 512))).layout
    l128 = mma2.make_fragment_C(mma2.partition_shape_C((TILE_M, 128))).layout
    tAcc512 = cute.make_tensor(tmem_ptr, l512)          # [0, 512)
    tAcc256 = cute.make_tensor(tmem_ptr, l256)          # [0, 256)
    tAccQ = cute.make_tensor(tmem_ptr + Q_COL, l128)    # [256, 384)
    l64 = mma3.make_fragment_C(mma3.partition_shape_C((TILE_M, 64))).layout
    tY = cute.make_tensor(tmem_ptr + Y_COL, l64)        # Y^T [448, 512): lane = channel
    fz = mma2.make_fragment_A(cute.make_tensor(tmem_ptr, z_tmem_layout.outer))[None, None, None, 0]
    tCrZ = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=fz.element_type), fz.layout)
    fzp = mma2p.make_fragment_A(cute.make_tensor(tmem_ptr, zp_tmem_layout.outer))[None, None, None, 0]
    tCrZp = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=fzp.element_type), fzp.layout)
    lp = mma2p.make_fragment_C(mma2p.partition_shape_C((TILE_M, 256))).layout
    tAccP2 = cute.make_tensor(tmem_ptr + P2_COL, lp)    # m2 rows M7 | M8:  [128, 384)
    tAccP0 = cute.make_tensor(tmem_ptr + P0_COL, lp)    # m0 rows M0 | M1:  [192, 448)

    epi_tiler = ((TILE_M, SUB_COLS),)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(SUB_COLS)), acc_dtype),
        cute.zipped_divide(tAcc256, epi_tiler)[None, 0])
    p32 = SUB_COLS // 2
    zf32 = cute.zipped_divide(tAcc256, ((TILE_M, p32),))   # fp32 view of [0,256) in 16-col pieces
    st_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(p32)), acc_dtype), zf32[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    st_thr = st_copy.get_slice(lane)
    tD512 = ld_thr.partition_S(cute.zipped_divide(tAcc512, epi_tiler))  # 16 sub-tiles
    tDQ = ld_thr.partition_S(cute.zipped_divide(tAccQ, epi_tiler))      # 4 sub-tiles
    def q_view(col):
        return ld_thr.partition_S(cute.zipped_divide(cute.make_tensor(tmem_ptr + col, l128), epi_tiler))
    tDQ_P2a, tDQ_P0a, tDQ_P0b = q_view(P2_COL), q_view(P0_COL), q_view(P0_COL + 128)   # (P2 b = Q_COL)
    tDY = ld_thr.partition_S(cute.zipped_divide(tY, epi_tiler))         # 4 sub-tiles
    tDZ = st_thr.partition_D(zf32)                                     # 16 packed z pieces
    frag_shape = ld_thr.partition_D(cute.zipped_divide(tAcc256, epi_tiler))[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    r16 = cute.make_rmem_tensor(frag_shape, io_dtype)
    r16_32 = cute.recast_tensor(r16, acc_dtype)
    r16_flat = cute.make_tensor(r16.iterator, cute.make_layout(SUB_COLS))
    r16h = cute.make_rmem_tensor(cute.make_layout(16), io_dtype)
    rS = cute.make_rmem_tensor(cute.make_layout(SUB_COLS), io_dtype)  # staging for saved activations
    rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(SUB_COLS))
    rQ = cute.make_rmem_tensor(cute.make_layout(4 * SUB_COLS), io_dtype)   # one conv2 row (FP16)

    num_pairs = cute.size(mSlot, mode=[0]) // (TILE_M * CLN)  # tile groups (one tile per CTA of a cluster)
    nctas, _, _ = cute.arch.grid_dim()
    nclusters = nctas // CLN
    cluster_id = bidx // CLN

    # ======================= helpers (trace-time inlined; all staged values passed in) =======================
    def wt(c, slot, t0):
        """probe 128: accumulate wait cycles into mDbg[slot] (one lane of CTA 0 per role)"""
        if cutlass.const_expr(c.probe & 128):
            dbg_t = c.mDbg
            flag = c.wdbg
            dt = cute.arch.clock64() - t0
            if flag:
                dbg_t[slot] = dbg_t[slot] + dt

    def now(c):
        return cute.arch.clock64() if cutlass.const_expr(c.probe & 128) else cutlass.Int64(0)

    def rows_vec(c, dw, node, lr, jrows, cch):
        if cutlass.const_expr(c.probe & 1):      # probe: no gathers / rotation math
            return cute.full((SUB_COLS,), 0.0, acc_dtype) + dw[lr][0]
        acc = None
        for jj, j in enumerate(jrows):
            if cutlass.const_expr(c.probe & 8):   # probe: keep the math, drop the x gathers
                xv = cute.full((SUB_COLS,), 0.5, acc_dtype) + dw[lr][jj]
            else:
                xv = cute.local_tile(c.mX[node, j, None], (SUB_COLS,), (cch,)).load().to(acc_dtype)
            acc = dw[lr][jj] * xv if acc is None else acc + dw[lr][jj] * xv
        return acc

    def rows_vec2(c, dw, node, la, lb, jrows, cch):
        """two M-rows of the same l-block from ONE load of the x rows"""
        acc_a, acc_b = None, None
        for jj, j in enumerate(jrows):
            xv = cute.local_tile(c.mX[node, j, None], (SUB_COLS,), (cch,)).load().to(acc_dtype)
            acc_a = dw[la][jj] * xv if acc_a is None else acc_a + dw[la][jj] * xv
            acc_b = dw[lb][jj] * xv if acc_b is None else acc_b + dw[lb][jj] * xv
        return acc_a, acc_b

    def rad(c, e, col0):
        if cutlass.const_expr(c.probe & 33):     # 1: no producer work, 32: radial loads only
            return cute.full((SUB_COLS,), 1.0, io_dtype)
        # kept in FP16 while prefetched (16 instead of 32 registers per chunk), widened at use
        return cute.local_tile(c.mR[e, None], (SUB_COLS,), (col0 // SUB_COLS,)).load().reshape((SUB_COLS,))

    def push(c, a_prod, grp, va, vb):
        """write 64 K values (two 32-chunks) of this edge into the next ring slot"""
        t0 = c.now(c)
        a_empty = a_prod.acquire_and_advance()
        c.wt(c, 60, t0)
        slot = grp * A_STAGES + a_empty.index
        for h in cutlass.range_constexpr(2):
            c.r16_flat.store((va if h == 0 else vb).to(io_dtype))
            if cutlass.const_expr(c.probe & 16):   # probe 16: stores behind a runtime-false guard (keeps the math)
                if c.lane > 1000:
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(c.r16_flat, (16,), (q16,)),
                                          c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
            else:
                for q16 in cutlass.range_constexpr(2):
                    cute.autovec_copy(cute.local_tile(c.r16_flat, (16,), (q16,)),
                                      c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
        cute.arch.fence_proxy("async.shared", space="cta")
        a_empty.commit()
        return a_prod

    def produce_m0(c, a_prod, grp, dw, e, n_src, n_tgt):
        # k-tile kt: row = kt // 4 (M0, M1, M2), half = (kt % 4) // 2, 64-ch block kt % 2
        def cols(kt_):
            return (kt_ // 4) * 256 + ((kt_ % 4) // 2) * 128 + (kt_ % 2) * 64
        ra_n = c.rad(c, e, cols(grp))
        rb_n = c.rad(c, e, cols(grp) + SUB_COLS)
        for kt2 in cutlass.range_constexpr(6):
            kt = 2 * kt2 + grp
            row, half, c64 = kt // 4, (kt % 4) // 2, kt % 2
            lr, jrows = M0_ROWS[row][0], ((0,), L1_ROWS, L2_ROWS)[row]
            node = n_src if half == 0 else n_tgt
            ra, rb = ra_n, rb_n
            if cutlass.const_expr(kt2 < 5):
                ra_n = c.rad(c, e, cols(kt + 2))
                rb_n = c.rad(c, e, cols(kt + 2) + SUB_COLS)
            va = c.rows_vec(c, dw, node, lr, jrows, 2 * c64) * ra.to(acc_dtype)
            vb = c.rows_vec(c, dw, node, lr, jrows, 2 * c64 + 1) * rb.to(acc_dtype)
            a_prod = c.push(c, a_prod, grp, va, vb)
        return a_prod

    def block0(c, idx, kk=0):
        b = c.tCrW[(None, None, kk, idx)]
        return cute.make_tensor(b.iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def block1(c, idx, kk=0):
        b = c.tCrW[(None, None, kk, idx)]
        return cute.make_tensor(b[(None, 1)].iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def block128_2(c, idx, kk=0):
        b = c.tCrW128[(None, None, kk, idx)]
        return cute.make_tensor(b[(None, 2)].iterator, cute.make_layout((1, 1), stride=(0, 0)))

    def conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, n_kt, kind):
        t0 = c.now(c)
        acc_empty = acc_prod.acquire_and_advance()
        c.wt(c, 42, t0)
        mma.set(tcgen05.Field.ACCUMULATE, False)
        mma128.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range_constexpr(n_kt):
            t0 = c.now(c)
            a_full = a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance()
            c.wt(c, 40, t0)
            slot = (kt % 2) * A_STAGES + a_full.index
            KPS = W_KB // TILE_KB                      # 16-K MMAs per weight slab
            if cutlass.const_expr(kind == "gate" or kind == "m2"):
                # 256-row weights packed two K-slabs per stage (rows 0-255: slab 2i, 256-511: slab 2i+1)
                for sp in cutlass.range_constexpr(TILE_K // (2 * W_KB)):
                    t0 = c.now(c)
                    w_full = w_cons.wait_and_advance()
                    c.wt(c, 41, t0)
                    for kl in cutlass.range_constexpr(2 * KPS):
                        kb = sp * 2 * KPS + kl
                        bw = c.block0(c, w_full.index, kl % KPS) if kl < KPS else c.block1(c, w_full.index, kl % KPS)
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc256, c.tCrA[(None, None, kb, slot)], bw, c.tAcc256)
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    w_full.release()
            for sp in cutlass.range_constexpr(TILE_K // W_KB if (kind != "gate" and kind != "m2") else 0):
                t0 = c.now(c)
                w_full = w_cons.wait_and_advance()
                c.wt(c, 41, t0)
                for kk in cutlass.range_constexpr(KPS):
                    a_op = c.tCrA[(None, None, sp * KPS + kk, slot)]
                    if cutlass.const_expr(kind == "m1"):
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc512, a_op, c.tCrW[(None, None, kk, w_full.index)], c.tAcc512)
                    else:
                        if cutlass.const_expr((c.probe & 64) == 0):
                            cute.gemm(mma, c.tAcc256, a_op, c.block0(c, w_full.index, kk), c.tAcc256)
                        if cutlass.const_expr(kind == "s0"):
                            if cutlass.const_expr((c.probe & 64) == 0):
                                cute.gemm(mma128, c.tAccQ, a_op, c.block128_2(c, w_full.index, kk), c.tAccQ)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    mma128.set(tcgen05.Field.ACCUMULATE, True)
                w_full.release()
            a_full.release()
        acc_empty.commit()
        return acc_prod, a0_cons, a1_cons, w_cons, mma, mma128

    def conv2_only(c, acc_prod, v_cons, mma2, n_kv):
        t0 = c.now(c)
        acc_empty = acc_prod.acquire_and_advance()
        c.wt(c, 43, t0)
        mma2.set(tcgen05.Field.ACCUMULATE, False)
        for kv in cutlass.range_constexpr(n_kv):
            tv = c.now(c)
            v_full = v_cons.wait_and_advance()
            c.wt(c, 44, tv)
            for kb in cutlass.range_constexpr(V_KB // TILE_KB):
                if cutlass.const_expr((c.probe & 64) == 0):   # probe 64: no MMAs (pipelines intact)
                    cute.gemm(mma2, c.tAccQ, c.tCrZ[(None, None, kv * (V_KB // TILE_KB) + kb)],
                              c.tCrV[(None, None, kb, v_full.index)], c.tAccQ)
                mma2.set(tcgen05.Field.ACCUMULATE, True)
            v_full.release()
        acc_empty.commit()
        return acc_prod, v_cons, mma2

    def conv2_pair(c, acc_prod, v_cons, mma2p, n_kv, acc):
        """two M-rows of one m-block in one N = 256 TS GEMM (same A = z of the block)"""
        acc_empty = acc_prod.acquire_and_advance()
        mma2p.set(tcgen05.Field.ACCUMULATE, False)
        for kv in cutlass.range_constexpr(n_kv):
            v_full = v_cons.wait_and_advance()
            for kb in cutlass.range_constexpr(VP_KB // TILE_KB):
                if cutlass.const_expr((c.probe & 64) == 0):
                    cute.gemm(mma2p, acc, c.tCrZp[(None, None, kv * (VP_KB // TILE_KB) + kb)],
                              c.tCrVp[(None, None, kb, v_full.index)], acc)
                mma2p.set(tcgen05.Field.ACCUMULATE, True)
            v_full.release()
        acc_empty.commit()
        return acc_prod, v_cons, mma2p

    def red_only(c, ab3_cons, mma3, first_red):
        t0 = c.now(c)
        ab3_full = ab3_cons.wait_and_advance()
        c.wt(c, 45, t0)
        mma3.set(tcgen05.Field.ACCUMULATE, not first_red)
        for kb in cutlass.range_constexpr(cute.size(c.tCrA3, mode=[2])):
            if cutlass.const_expr((c.probe & 64) == 0):   # probe 64: no MMAs (pipelines intact)
                cute.gemm(mma3, c.tY, c.tCrA3[(None, None, kb, 0)], c.tCrB3[(None, None, kb, 0)], c.tY)
            mma3.set(tcgen05.Field.ACCUMULATE, True)
        ab3_full.release()
        return ab3_cons, mma3

    def conv2_rows(c, acc_prod, v_cons, ab3_cons, mma2, mma3, n_kv, n_rows, first_chain, defer_last=False):
        """conv2(R+1) is issued before reduction(R) so its weight stream and MMAs
        overlap the epilogue's coefficient writes for row R"""
        acc_prod, v_cons, mma2 = c.conv2_only(c, acc_prod, v_cons, mma2, n_kv)
        for r in cutlass.range_constexpr(n_rows):
            if cutlass.const_expr(r + 1 < n_rows):
                acc_prod, v_cons, mma2 = c.conv2_only(c, acc_prod, v_cons, mma2, n_kv)
            if cutlass.const_expr(not (defer_last and r == n_rows - 1)):
                ab3_cons, mma3 = c.red_only(c, ab3_cons, mma3, first_chain and r == 0)
        return acc_prod, v_cons, ab3_cons, mma2, mma3

    kk = lane % 16
    kb_ = lane // 16
    r16c = cute.make_rmem_tensor(cute.make_layout(16), io_dtype)
    rGate = cute.make_rmem_tensor(cute.make_layout(256), io_dtype)
    zero16 = cutlass.Float16(0.0)

    def bias_vec(c, mb, col0):
        """mb: 0 -> b0, 1 -> c0 (both staged in SMEM)"""
        return cute.local_tile(c.sBias, (SUB_COLS,), ((col0 + 640 * mb) // SUB_COLS,)).load()

    def gate_z(c, acc_cons, n_sub, mode, e):
        """z = act(acc [+ bias]) (FP16) written in place to TMEM cols [0, n_sub*16).
        mode: 'm1' gate idx (0,1,0,1) per 128 cols; 'm2' gate idx 1; 's0' SiLU|gate0|gate1 + b0[256:]"""
        t0 = c.now(c)
        acc_full = acc_cons.wait_and_advance()
        c.wt(c, 50, t0)
        for sb in cutlass.range_constexpr(n_sub if (c.probe & 2) == 0 else 0):   # probe 2: no transform
            if cutlass.const_expr(mode == "s0" and sb >= 8):
                cute.copy(c.ld_copy, c.tDQ[None, None, sb - 8], c.rAcc)
            else:
                cute.copy(c.ld_copy, c.tD512[None, None, sb], c.rAcc)
            if cutlass.const_expr(mode == "s0"):
                c.rAccf.store(c.rAccf.load() + c.bias_vec(c, 0, 256 + sb * SUB_COLS))
            if cutlass.const_expr(c.save_act):
                mrow = (3 if mode == "m1" else (7 if mode == "m2" else 0)) + sb // 4
                c.rS.store(c.rAccf.load().to(io_dtype))  # pre-activation (incl. bias) for the backward
                cute.autovec_copy(cute.make_tensor(c.rS.iterator, cute.make_layout((8, SUB_COLS // 8))), cute.local_tile(c.mSaveZ[e, None], (SUB_COLS,), ((mrow * 128 + (sb % 4) * SUB_COLS) // SUB_COLS,)))
            if cutlass.const_expr(mode == "s0" and sb < 4):
                vf = c.rAccf.load()
                c.r16_flat.store((vf * (0.5 + 0.5 * cute.math.tanh(0.5 * vf, fastmath=True))).to(io_dtype))  # SiLU
            else:
                if cutlass.const_expr(mode == "m1"):
                    go = ((sb // 4) % 2) * 128 + (sb % 4) * SUB_COLS
                elif cutlass.const_expr(mode == "m2"):
                    go = 128 + (sb % 4) * SUB_COLS
                else:
                    go = ((sb // 4) - 1) * 128 + (sb % 4) * SUB_COLS
                gv = cute.local_tile(c.rGate, (SUB_COLS,), (go // SUB_COLS,)).load().to(acc_dtype)
                c.r16_flat.store((c.rAccf.load() * gv).to(io_dtype))
            cute.copy(c.st_copy, c.r16_32, c.tDZ[None, None, sb])
        cute.arch.fence_view_async_tmem_store()
        acc_full.release()
        return acc_cons

    def reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, lr, rows, bias_col0, zero_first, mrow, e,
                   qsrc=None, do_wait=True, do_release=True, acc_full=None):
        coef = {i_: c.mDinv[dinv, i_ * 9 + lr].to(io_dtype) for i_ in rows}
        tq = c.tDQ if qsrc is None else qsrc
        if cutlass.const_expr(do_wait):
            t0 = c.now(c)
            acc_full = acc_cons.wait_and_advance()
            c.wt(c, 51, t0)
        # read the whole conv2 row out of TMEM first and give the accumulator back to the MMA
        # warp right away (conv2(R+1) overlaps the G^T / coefficient SMEM writes of row R).
        # The reduction buffers (ab3) are only needed for the SMEM writes below, so the Q read
        # does not wait for reduction(R-1) to finish.
        for sb in cutlass.range_constexpr(4 if (c.probe & 4) == 0 else 0):
            cute.copy(c.ld_copy, tq[None, None, sb], c.rAcc)
            if cutlass.const_expr(bias_col0 >= 0):
                c.rAccf.store(c.rAccf.load() + c.bias_vec(c, 1, bias_col0 + sb * SUB_COLS))
            cute.local_tile(c.rQ, (SUB_COLS,), (sb,)).store(c.rAcc.load().to(io_dtype))
        if cutlass.const_expr(do_release):
            acc_full.release()
        t0 = c.now(c)
        ab3_empty = ab3_prod.acquire_and_advance()
        c.wt(c, 52, t0)
        if cutlass.const_expr(zero_first):
            for j in cutlass.range_constexpr(16):
                c.r16c[j] = c.zero16
            for h in cutlass.range_constexpr(4):
                cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        for sb in cutlass.range_constexpr(4 if (c.probe & 4) == 0 else 0):
            qv = cute.local_tile(c.rQ, (SUB_COLS,), (sb,))
            if cutlass.const_expr(c.save_act):  # conv2 output (incl. bias), M-row order
                cute.autovec_copy(qv, cute.local_tile(c.mSaveV[e, None], (SUB_COLS,), (mrow * 4 + sb,)))
            for h in cutlass.range_constexpr(2):
                c0 = sb * SUB_COLS + h * 16
                cute.autovec_copy(cute.local_tile(qv, (16,), (h,)),
                                  cute.local_tile(c.sB3[(((None, c0 // 64), c.kk), 0, c.kb_, 0)], (16,), ((c0 % 64) // 16,)))
        for hh in cutlass.range_constexpr(2 if (c.probe & 4) == 0 else 0):
            h = slot_base // 16 + hh * ((slot_base + 8) // 16 - slot_base // 16)
            for j in cutlass.range_constexpr(16):
                v16 = c.zero16
                for i_ in rows:
                    v16 = cutlass.select_(slot_base + i_ == h * 16 + j, coef[i_], v16)
                c.r16c[j] = v16
            cute.autovec_copy(c.r16c, cute.local_tile(c.sA3[((None, c.kk), 0, c.kb_, 0)], (16,), (h,)))
        cute.arch.fence_proxy("async.shared", space="cta")
        ab3_empty.commit()
        if cutlass.const_expr(not do_release):
            return acc_cons, ab3_prod, acc_full
        return acc_cons, ab3_prod

    def load_w(c, w_prod, tw, tma):
        sW_, gW_, n = tw
        for kw in cutlass.range(n):
            w_empty = w_prod.acquire_and_advance()
            cute.copy(tma, gW_[(None, 0, kw)], sW_[(None, w_empty.index)],
                      tma_bar_ptr=w_empty.barrier, mcast_mask=c.mcast_mask)
        return w_prod

    def load_vp(c, v_prod, tv, tma):
        sV_, gV_, n = tv
        for kv in cutlass.range(n):
            v_empty = v_prod.acquire_and_advance()
            cute.copy(tma, gV_[(None, 0, kv)], sV_[(None, v_empty.index)],
                      tma_bar_ptr=v_empty.barrier, mcast_mask=c.mcast_mask)
        return v_prod

    def load_v(c, v_prod, tv, tma, qs=None):
        sV_, gV_, n, nrow = tv
        for q in (range(nrow) if qs is None else qs):
            for kv in cutlass.range(n):
                v_empty = v_prod.acquire_and_advance()
                cute.copy(tma, gV_[(None, q, kv)], sV_[(None, v_empty.index)],
                          tma_bar_ptr=v_empty.barrier, mcast_mask=c.mcast_mask)
        return v_prod

    import types as _types
    c = _types.SimpleNamespace()
    c.save_act = save_act
    c.mSaveZ = mSaveZ
    c.mSaveV = mSaveV
    c.rS = rS
    c.rQ = rQ
    c.probe = probe
    c.mDbg = mDbg
    # one timing lane per role in CTA 0: epilogue tidx 0, producer group 0 tidx 128, MMA warp tidx 384
    c.wdbg = bidx == 0 and (tidx == 0 or tidx == 128 or tidx == MMA_WARP * 32)
    c.wt = wt
    c.now = now
    c.mX = mX
    c.sBias = sBias
    c.r16h = r16h
    c.mD = mD
    c.mDinv = mDinv
    c.mR = mR
    c.r16_flat = r16_flat
    c.sA = sA
    c.lane = lane
    c.tCrW128 = tCrW128
    c.tCrW = tCrW
    acc_prod = acc_prod
    acc_cons = acc_cons
    mma128 = mma128
    mma3 = mma3
    mma2 = mma2
    mma = mma
    a0_cons = a0_cons
    a1_cons = a1_cons
    w_cons = w_cons
    c.tCrA3 = tCrA3
    c.tCrB3 = tCrB3
    c.tCrA = tCrA
    c.tAcc512 = tAcc512
    c.tAcc256 = tAcc256
    c.tAccQ = tAccQ
    c.tCrZ = tCrZ
    c.tCrV = tCrV
    c.tCrVp = tCrVp
    c.tCrZp = tCrZp
    ab3_cons = ab3_cons
    ab3_prod = ab3_prod
    c.tY = tY
    c.ld_copy = ld_copy
    c.tDQ = tDQ
    c.tD512 = tD512
    c.rAcc = rAcc
    c.rAccf = rAccf
    c.mB0 = mB0
    c.mC0 = mC0
    c.rGate = rGate
    c.st_copy = st_copy
    c.r16_32 = r16_32
    c.tDZ = tDZ
    c.r16c = r16c
    c.zero16 = zero16
    c.sA3 = sA3
    c.sB3 = sB3
    c.kk = kk
    c.kb_ = kb_
    w_prod = w_prod
    c.mcast_mask = mcast_mask
    c.produce_m0 = produce_m0
    c.rows_vec = rows_vec
    c.rad = rad
    c.push = push
    c.block0 = block0
    c.block128_2 = block128_2
    c.block1 = block1
    c.conv1 = conv1
    c.conv2_only = conv2_only
    c.red_only = red_only
    c.conv2_rows = conv2_rows
    c.bias_vec = bias_vec
    c.gate_z = gate_z
    c.reduce_row = reduce_row
    c.load_w = load_w
    c.load_v = load_v

    # ======================= A producers (warps 4-11) =======================
    for grp in cutlass.range_constexpr(2):
        if warp_idx >= 4 + 4 * grp and warp_idx < 8 + 4 * grp:
            set_regs(REGS_PROD)
            a_prod = a0_prod if grp == 0 else a1_prod
            for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
                tile = CLN * it + cta_rank
                e = tile * TILE_M + lane
                n_src = mSrc[e]
                n_tgt = mTgt[e]
                dw = {}
                for lr, rows in WIGNER_NEEDED:
                    dw[lr] = [mD[e, lr * 9 + j] for j in rows]
                a_prod = produce_m0(c, a_prod, grp, dw, e, n_src, n_tgt)  # gate GEMM input
                def m1col(kt_):
                    return (3 + kt_ % 2) * 256 + (kt_ // 8) * 128 + ((kt_ % 8) // 2) * SUB_COLS
                rv_n = rad(c, e, m1col(grp))
                for kt2 in cutlass.range_constexpr(8):                    # m=1
                    kt = 2 * kt2 + grp
                    half, cch, pair = kt // 8, (kt % 8) // 2, kt % 2
                    jrows = L1_ROWS if pair == 0 else L2_ROWS
                    la, lb = (3, 1) if pair == 0 else (7, 5)
                    node = n_src if half == 0 else n_tgt
                    rv = rv_n
                    if cutlass.const_expr(kt2 < 7):
                        rv_n = rad(c, e, m1col(kt + 2))
                    rvf = rv.to(acc_dtype)
                    ya, yb = rows_vec2(c, dw, node, la, lb, jrows, cch)
                    a_prod = push(c, a_prod, grp, ya * rvf, yb * rvf)
                def m2col(kt_):
                    return 5 * 256 + (kt_ // 4) * 128 + (kt_ % 4) * SUB_COLS
                rv_n = rad(c, e, m2col(grp))
                for kt2 in cutlass.range_constexpr(4):                    # m=2
                    kt = 2 * kt2 + grp
                    half, cch = kt // 4, kt % 4
                    node = n_src if half == 0 else n_tgt
                    rv = rv_n
                    if cutlass.const_expr(kt2 < 3):
                        rv_n = rad(c, e, m2col(kt + 2))
                    rvf = rv.to(acc_dtype)
                    ya, yb = rows_vec2(c, dw, node, 8, 4, L2_ROWS, cch)
                    a_prod = push(c, a_prod, grp, ya * rvf, yb * rvf)
                a_prod = produce_m0(c, a_prod, grp, dw, e, n_src, n_tgt)  # s0 GEMM input

    # ======================= TMA (warp 13) =======================
    if warp_idx >= 12:
        set_regs(REGS_CTRL)
    if warp_idx == TMA_WARP:
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            w_prod = load_w(c, w_prod, tWG, tma_wg)
            w_prod = load_w(c, w_prod, tW1, tma_w1)
            w_prod = load_v(c, w_prod, tV1, tma_v1)
            w_prod = load_w(c, w_prod, tW2, tma_w2)
            w_prod = load_vp(c, w_prod, tV2p, tma_v2p)          # m2 rows M7|M8 (N = 256)
            w_prod = load_w(c, w_prod, tWS, tma_ws)
            w_prod = load_vp(c, w_prod, tV0p, tma_v0p)          # m0 rows M0|M1 (N = 256)
            w_prod = load_v(c, w_prod, tV0, tma_v0, (2,))         # m0 row M2 (N = 128)
        w_prod.tail()

    # ======================= MMA (warp 12) =======================
    if warp_idx == MMA_WARP:
        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            ti = (it - cluster_id) // nclusters
            dbg = bidx == 0 and (ti == 2 or ti == 3) and tidx % 32 == 0
            dbase = (ti - 2) * 64 + 32
            if dbg:
                mDbg[dbase + 0] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 12, "gate")                      # 1. gate GEMM -> [0,256)

            if dbg:

                mDbg[dbase + 1] = cute.arch.clock64()
            y_empty = y_prod.acquire_and_advance()  # m=1 conv1 needs all 512 cols
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 16, "m1")                        # 2. m=1

            if dbg:

                mDbg[dbase + 2] = cute.arch.clock64()
            acc_prod, w_cons, ab3_cons, mma2, mma3 = conv2_rows(c, acc_prod, w_cons, ab3_cons, mma2, mma3, tV1[2], 4, True, True)
            if dbg:
                mDbg[dbase + 5] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 8, "m2")                         # 3. m=2
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)   # deferred last m1 reduction (overlaps m2 conv1)

            if dbg:

                mDbg[dbase + 3] = cute.arch.clock64()
            acc_prod, w_cons, mma2p = conv2_pair(c, acc_prod, w_cons, mma2p, tV2p[2], tAccP2)
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)        # M7 (M8 deferred behind s0 conv1)
            if dbg:
                mDbg[dbase + 6] = cute.arch.clock64()
            acc_prod, a0_cons, a1_cons, w_cons, mma, mma128 = conv1(c, acc_prod, a0_cons, a1_cons, w_cons, mma, mma128, 12, "s0")                        # 4. m=0 s0 -> [0,384)
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)   # deferred last m2 reduction (overlaps s0 conv1)

            if dbg:

                mDbg[dbase + 4] = cute.arch.clock64()
            acc_prod, w_cons, mma2p = conv2_pair(c, acc_prod, w_cons, mma2p, tV0p[2], tAccP0)
            ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)        # M0 (its G^T is written before M1's Q is read)
            acc_prod, w_cons, mma2 = conv2_only(c, acc_prod, w_cons, mma2, tV0[2])   # M2 -> Q (after the pair is read)
            for r in cutlass.range_constexpr(2):
                ab3_cons, mma3 = red_only(c, ab3_cons, mma3, False)
            if dbg:
                mDbg[dbase + 7] = cute.arch.clock64()
            y_empty.commit()

    # ======================= transform / epilogue (warps 0-3) =======================
    if warp_idx < 4:
        set_regs(REGS_EPI)

        for it in cutlass.range(cluster_id, num_pairs, nclusters, unroll=1):
            tile = CLN * it + cta_rank
            e = tile * TILE_M + lane
            slot_base = mSlot[e] * 9
            ti = (it - cluster_id) // nclusters
            dbg = bidx == 0 and (ti == 2 or ti == 3) and lane == 0
            dbase = (ti - 2) * 64
            if dbg:
                mDbg[dbase + 0] = cute.arch.clock64()
            dinv = e  # inverse-Wigner entries are read per M-row in reduce_row
            # 1. gate = sigmoid(acc + b0[:256]) -> registers (FP16)
            acc_full = acc_cons.wait_and_advance()
            if dbg:
                mDbg[dbase + 22] = cute.arch.clock64()
            for sb in cutlass.range_constexpr(8 if (probe & 2) == 0 else 0):
                cute.copy(ld_copy, tD512[None, None, sb], rAcc)
                vg = rAccf.load() + bias_vec(c, 0, sb * SUB_COLS)
                r16_flat.store((0.5 + 0.5 * cute.math.tanh(0.5 * vg, fastmath=True)).to(io_dtype))  # sigmoid
                cute.autovec_copy(r16_flat, cute.local_tile(rGate, (SUB_COLS,), (sb,)))
                if cutlass.const_expr(save_act):
                    cute.autovec_copy(cute.make_tensor(r16_flat.iterator, cute.make_layout((8, SUB_COLS // 8))),
                                      cute.local_tile(mSaveG[e, None], (SUB_COLS,), (sb,)))
            acc_full.release()
            if dbg:
                mDbg[dbase + 20] = cute.arch.clock64()
            # 2. m=1 (rows M3..M6)
            acc_cons = gate_z(c, acc_cons, 16, "m1", e)

            if dbg:

                mDbg[dbase + 1] = cute.arch.clock64()
            for q in cutlass.range_constexpr(4):
                acc_cons, ab3_prod = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M1_ROWS[q][0], M1_ROWS[q][1], -1, q == 0, 3 + q, e)

                if dbg:

                    mDbg[dbase + 4] = cute.arch.clock64()
            # 3. m=2 (rows M7, M8)
            acc_cons = gate_z(c, acc_cons, 8, "m2", e)

            if dbg:

                mDbg[dbase + 2] = cute.arch.clock64()
            acc_cons, ab3_prod, accf = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M2_ROWS[0][0], M2_ROWS[0][1],
                                                  -1, False, 7, e, tDQ_P2a, True, False)
            acc_cons, ab3_prod = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M2_ROWS[1][0], M2_ROWS[1][1],
                                            -1, False, 8, e, tDQ, False, True, accf)

            # 4. m=0 (rows M0..M2), conv2 bias c0
            acc_cons = gate_z(c, acc_cons, 12, "s0", e)

            if dbg:

                mDbg[dbase + 3] = cute.arch.clock64()
            acc_cons, ab3_prod, accf = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M0_ROWS[0][0], M0_ROWS[0][1],
                                                  0, False, 0, e, tDQ_P0a, True, False)
            acc_cons, ab3_prod = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M0_ROWS[1][0], M0_ROWS[1][1],
                                            128, False, 1, e, tDQ_P0b, False, True, accf)
            acc_cons, ab3_prod = reduce_row(c, acc_cons, ab3_prod, slot_base, dinv, M0_ROWS[2][0], M0_ROWS[2][1],
                                            256, False, 2, e)

            # 5. node messages
            y_full = y_cons.wait_and_advance()
            for sb in cutlass.range_constexpr(2):
                cute.copy(ld_copy, tDY[None, None, sb], rAcc)
                for k in cutlass.range_constexpr(SUB_COLS):
                    n = sb * SUB_COLS + k
                    if cutlass.const_expr(n < 9 * MAX_SLOTS):
                        node = mTileNodes[tile, n // 9]
                        if node >= 0:
                            mNodeOut[node, n % 9, lane] = rAcc[k]
            y_full.release()
            if dbg:
                mDbg[dbase + 21] = cute.arch.clock64()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


def ilv(t: cute.Tensor):
    """tile-blocked edge interleave: (E/128, ncols/v, 128, v) contiguous -> logical (E, ncols)
    view; edge e = 128 * tile + el, column c at tile*128*ncols + (c // v)*128*v + el*v + c % v.
    A warp's 16-byte accesses to one column group are contiguous across edges (coalesced),
    each thread still sees 16-byte vectors, and one tile's data is one contiguous block
    (a plain (ncols/v, E, v) interleave spreads a tile over ncols/v regions E*16 B apart and
    thrashes the TLB: dh stores were 2.5x slower)."""
    return cute.make_tensor(t.iterator, cute.make_layout(
        ((t.shape[2], t.shape[0]), (t.shape[3], t.shape[1])),
        stride=((t.stride[2], t.stride[0]), (t.stride[3], t.stride[1]))))


@cute.jit
def block_fwd_host(wg: cute.Tensor, w1: cute.Tensor, w2: cute.Tensor, ws: cute.Tensor,
                   v1: cute.Tensor, v2: cute.Tensor, v0: cute.Tensor, b0: cute.Tensor, c0: cute.Tensor,
                   x: cute.Tensor, src: cute.Tensor, tgt: cute.Tensor, d: cute.Tensor, r: cute.Tensor,
                   dinv: cute.Tensor, slot: cute.Tensor, tile_nodes: cute.Tensor, node_out: cute.Tensor, dbg: cute.Tensor,
                   save_z: cute.Tensor, save_g: cute.Tensor, save_v: cute.Tensor,
                   num_ctas: cutlass.Int32, probe: cutlass.Constexpr = 0, save_act: cutlass.Constexpr = False):
    K, MN = tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.MN

    def make(a_src, n, am=K, bm=K):
        return cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            io_dtype, acc_dtype, (128, n, 16), tcgen05.CtaGroup.ONE, a_src, am, bm))

    mma = make(tcgen05.OperandSource.SMEM, 256)
    mma128 = make(tcgen05.OperandSource.SMEM, 128)
    mma2 = make(tcgen05.OperandSource.TMEM, 128)
    mma2p = make(tcgen05.OperandSource.TMEM, 256)
    mma3 = make(tcgen05.OperandSource.SMEM, 64, MN, MN)
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, 512, W_KB), io_dtype, W_STAGES)
    w128_l = sm100_utils.make_smem_layout_b(mma128, (TILE_M, 512, W_KB), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, 512, TILE_K), io_dtype, 2 * A_STAGES)
    v_l = sm100_utils.make_smem_layout_b(mma2, (TILE_M, 128, V_KB), io_dtype, W_STAGES)
    z_l = sm100_utils.make_smem_layout_a(mma2, (TILE_M, 128, 512), io_dtype, 1)
    vp_l = sm100_utils.make_smem_layout_b(mma2p, (TILE_M, 256, VP_KB), io_dtype, W_STAGES)
    zp_l = sm100_utils.make_smem_layout_a(mma2p, (TILE_M, 256, 512), io_dtype, 1)
    r_l = sm100_utils.make_smem_layout_a(mma3, (TILE_M, 64, 128), io_dtype, 1)
    rb_l = sm100_utils.make_smem_layout_b(mma3, (TILE_M, 64, 128), io_dtype, 1)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)

    def tma_w(t):
        return cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(w_l, mode=[0, 1, 2]),
                                                (TILE_M, 512, W_KB), mma, cta_layout_vmnk.shape)

    def tma_v(t):
        return cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(v_l, mode=[0, 1, 2]),
                                                (TILE_M, 128, V_KB), mma2, cta_layout_vmnk.shape)

    a_wg, t_wg = tma_w(wg)
    a_w1, t_w1 = tma_w(w1)
    a_w2, t_w2 = tma_w(w2)
    a_ws, t_ws = tma_w(ws)
    a_v1, t_v1 = tma_v(v1)
    a_v2, t_v2 = tma_v(v2)
    a_v0, t_v0 = tma_v(v0)

    def tma_vp(t):
        return cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(vp_l, mode=[0, 1, 2]),
                                                (TILE_M, 256, VP_KB), mma2p, cta_layout_vmnk.shape)

    a_v2p, t_v2p = tma_vp(v2)
    a_v0p, t_v0p = tma_vp(v0)
    block_fwd_kernel(mma, mma128, mma2, mma3, mma2p, a_v2p, t_v2p, a_v0p, t_v0p,
                     a_wg, t_wg, a_w1, t_w1, a_w2, t_w2, a_ws, t_ws,
                     a_v1, t_v1, a_v2, t_v2, a_v0, t_v0, b0, c0,
                     x, src, tgt, d, ilv(r) if cutlass.const_expr(len(r.shape) == 4) else r, dinv, slot,
                     tile_nodes, node_out, dbg, ilv(save_z), ilv(save_g), save_v,
                     w_l, w128_l, v_l, vp_l, zp_l, a_l, z_l, r_l, rb_l, cta_layout_vmnk, probe, save_act).launch(
        grid=(num_ctas // CLN * CLN, 1, 1), block=(NTHREADS, 1, 1), cluster=CLUSTER, min_blocks_per_mp=1)
