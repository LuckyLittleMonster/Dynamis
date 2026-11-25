"""CuTe DSL (sm100): backward part 1 of one UMA-s edge-wise block -- dOut -> dh.

For every edge (packed node-aligned tiles of 128 edges, same order as the forward):

    dv_R  = sum_i Dinv_env[e, i, Lrow(R)] * dOut[tgt(e), i, :]          (producers, CUDA cores)
    dz_m  = dv_m . V_m                                                  (tcgen05, SS, fp32 acc in TMEM)
    dzp   = dz * act'(zp)       (SiLU' for M0, gate g for M1..M8)       (epilogue, saved zp / g)
    dgate = (sum of dz * zp over the rows sharing a gate) * g (1 - g)

Output dH [E, 256 + 9*128] FP16 = [dgate(2H) | dzp rows M0..M8], i.e. the A operands
of the second backward kernel (da = dh . W, then the geometry / dx parts).

Same warp roles as cute_block_fwd: 0-3 epilogue (lane = edge), 4-7 / 8-11 A producers
(even / odd k-tiles), 12 MMA, 13 TMA. The gate gradient is accumulated in fp32 by the
owning thread in a scratch buffer dG [E, 2H] in a fixed order -> deterministic.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from dynamis_model.nnp.uma_fused.cute_block_fwd import (
    ilv, M0_ROWS, M1_ROWS, M2_ROWS, WIGNER_NEEDED, TILE_M, TILE_K, TILE_KB, SUB_COLS, Q_COL,
    MMA_WARP, TMA_WARP, NTHREADS, io_dtype, acc_dtype, set_regs,
)
from dynamis_model.nnp.uma_fused.reference import GATE_IDX

W_STAGES, A_STAGES = 8, 4  # W tiles are 256 x 16 (8 KB); 2 x 4 A stages hold all of m1's K
UNITS = (("m1", 8, (3, 4)), ("m1", 8, (5, 6)), ("m2", 4, (7,)), ("m2", 4, (8,)), ("m0", 6, (0, 1)), ("m0", 6, (2,)))
# 6 N=256 accumulation units per tile, alternating TMEM halves [0,256) / [256,512):
# the epilogue of unit u overlaps the MMAs of unit u+1. Units of one m-block reuse the
# A k-tiles (released after the block's last unit).
REGS_EPI, REGS_PROD, REGS_CTRL = 152, 136, 64  # 8 epilogue warps, 4 producer warps, MMA/TMA
PREFETCH = 0  # epilogue global-load lookahead (32-col pieces)
DH_COLS = 256 + 9 * 128


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, W_STAGES * 2]
    a0_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    a1_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def bwd_dz_kernel(
    mma: cute.TiledMma,
    tma_b: list, mB: list,
    mDout: cute.Tensor, mTgt: cute.Tensor, mDinv: cute.Tensor,
    mSaveZ: cute.Tensor, mSaveG: cute.Tensor, mDH: cute.Tensor, mDG: cute.Tensor,
    w_smem_layout: cute.ComposedLayout,
    a_smem_layout: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
    probe: cutlass.Constexpr = 0,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    cl_coord = cta_layout_vmnk.get_flat_coord(0)
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=1)

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sW = smem.allocate_tensor(io_dtype, w_smem_layout.outer, 128, w_smem_layout.inner)
    sA = smem.allocate_tensor(io_dtype, a_smem_layout.outer, 128, a_smem_layout.inner)

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)

    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    w_bytes = cute.size_in_bytes(io_dtype, cute.select(w_smem_layout, mode=[0, 1, 2]))
    w_prod, w_cons = pipeline.PipelineTmaUmma.create(
        num_stages=W_STAGES, producer_group=one, consumer_group=one, tx_count=w_bytes,
        barrier_storage=storage.w_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    a0_prod, a0_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a0_mbar.data_ptr()).make_participants()
    a1_prod, a1_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=A_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.a1_mbar.data_ptr()).make_participants()
    g256 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 256)
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=2, producer_group=one, consumer_group=g256,
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    thr = mma.get_slice(0)

    def w_part(tma, mW):
        g = cute.local_tile(mW, (TILE_M, 256, TILE_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(1),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(thr.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3])

    tB = [w_part(tma_b[u], mB[u]) for u in range(len(UNITS))]

    tCrW = mma.make_fragment_B(sW)
    tCrA = mma.make_fragment_A(sA)

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    l256 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 256))).layout
    l512 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 512))).layout
    tAcc512 = cute.make_tensor(tmem_ptr, l512)
    tAcc256 = cute.make_tensor(tmem_ptr, l256)
    tAccH = [tAcc256, cute.make_tensor(tmem_ptr + 256, l256)]

    epi_tiler = ((TILE_M, SUB_COLS),)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(SUB_COLS)), acc_dtype),
        cute.zipped_divide(tAcc256, epi_tiler)[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    tD512 = ld_thr.partition_S(cute.zipped_divide(tAcc512, epi_tiler))
    frag_shape = ld_thr.partition_D(cute.zipped_divide(tAcc256, epi_tiler))[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(SUB_COLS))
    r16 = cute.make_rmem_tensor(cute.make_layout(SUB_COLS), io_dtype)
    rF = cute.make_rmem_tensor(cute.make_layout(SUB_COLS), acc_dtype)
    r16v = cute.make_tensor(r16.iterator, cute.make_layout((8, SUB_COLS // 8)))  # views matching ilv chunks
    rFv = cute.make_tensor(rF.iterator, cute.make_layout((4, SUB_COLS // 4)))

    num_tiles = cute.size(mTgt, mode=[0]) // TILE_M
    nctas, _, _ = cute.arch.grid_dim()

    # ======================= helpers =======================
    def rows_vec(c, dw, node, lr, irows, cch):
        if cutlass.const_expr(c.probe & 1):
            return cute.full((SUB_COLS,), 0.0, acc_dtype) + dw[lr][0]
        acc = None
        for ii, i_ in enumerate(irows):
            v = cute.local_tile(c.mDout[node, i_, None], (SUB_COLS,), (cch,)).load().to(acc_dtype)
            acc = dw[lr][ii] * v if acc is None else acc + dw[lr][ii] * v
        return acc

    def push(c, a_prod, grp, va, vb):
        a_empty = a_prod.acquire_and_advance()
        slot = grp * A_STAGES + a_empty.index
        for h in cutlass.range_constexpr(2):
            c.r16.store((va if h == 0 else vb).to(io_dtype))
            for q16 in cutlass.range_constexpr(2):
                cute.autovec_copy(cute.local_tile(c.r16, (16,), (q16,)),
                                  c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
        cute.arch.fence_proxy("async.shared", space="cta")
        a_empty.commit()
        return a_prod

    def gemm_block(c, acc_prod, a0_cons, a1_cons, w_cons, mma, n_kt, units):
        """all units (N = 256 each) of one m-block; unit u -> TMEM half u % 2"""
        hs = []
        for ui, u in enumerate(units):
            tacc = c.tAccH[u % 2]
            acc_empty = acc_prod.acquire_and_advance()
            mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(n_kt):
                if cutlass.const_expr(ui == 0):
                    hs.append(a0_cons.wait_and_advance() if kt % 2 == 0 else a1_cons.wait_and_advance())
                slot = (kt % 2) * A_STAGES + hs[kt].index
                for kb in cutlass.range_constexpr(TILE_K // TILE_KB):
                    w_full = w_cons.wait_and_advance()
                    cute.gemm(mma, tacc, c.tCrA[(None, None, kb, slot)], c.tCrW[(None, None, 0, w_full.index)], tacc)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    w_full.release()
            acc_empty.commit()
        for h in hs:
            h.release()
        return acc_prod, a0_cons, a1_cons, w_cons, mma

    def load_w(c, w_prod, tw, tma):
        sW_, gW_, n = tw
        for kw in cutlass.range(n):
            w_empty = w_prod.acquire_and_advance()
            cute.copy(tma, gW_[(None, 0, kw)], sW_[(None, w_empty.index)],
                      tma_bar_ptr=w_empty.barrier, mcast_mask=c.mcast_mask)
        return w_prod

    def chunk(t, col0):
        return cute.local_tile(t, (SUB_COLS,), (col0 // SUB_COLS,))

    def epi_loads(c, e, M, cc):
        """global loads of one 32-col piece (issued PREFETCH pieces ahead)"""
        if cutlass.const_expr(c.probe & 8):
            z16 = cute.full((SUB_COLS,), 0.5, io_dtype)
            return (z16, z16, cute.full((SUB_COLS,), 0.5, acc_dtype))
        zp = chunk(c.mSaveZ[e, None], M * 128 + cc * SUB_COLS).load().reshape((SUB_COLS,))
        if cutlass.const_expr(M == 0):
            return (zp, None, None)
        gi = GATE_IDX[M - 1]
        g = chunk(c.mSaveG[e, None], gi * 128 + cc * SUB_COLS).load().reshape((SUB_COLS,))
        if cutlass.const_expr(M == 3 or M == 4 or (c.probe & 4)):
            return (zp, g, cute.full((SUB_COLS,), 0.5, acc_dtype))
        return (zp, g, chunk(c.mDG[e, None], gi * 128 + cc * SUB_COLS).load().reshape((SUB_COLS,)))

    def st_dh(c, dst):
        if cutlass.const_expr((c.probe & 16) == 0):
            cute.autovec_copy(c.r16v, dst)

    def st_dg(c, dst):
        if cutlass.const_expr((c.probe & 4) == 0):
            cute.autovec_copy(c.rFv, dst)

    def epi(c, acc_cons, e, rows, half, par):
        """dz sub-tiles (32 cols) of one m-block -> dzp / gate-gradient pieces;
        this warpgroup handles the sub-tiles sb with sb % 2 == par (so every (gate, cc)
        piece of dG is always owned by the same thread -> fixed accumulation order)"""
        n_sub = 4 * len(rows)
        mine = [sb for sb in range(n_sub) if sb % 2 == par]
        pend = [c.epi_loads(c, e, rows[sb // 4], sb % 4) for sb in mine[:PREFETCH]]
        acc_full = acc_cons.wait_and_advance()
        for j, sb in enumerate(mine if (c.probe & 2) == 0 else []):
            cute.copy(c.ld_copy, c.tD512[None, None, 8 * half + sb], c.rAcc)
            M, cc = rows[sb // 4], sb % 4
            if cutlass.const_expr(PREFETCH == 0):
                zp16, g16, dg_old = c.epi_loads(c, e, M, cc)
            else:
                zp16, g16, dg_old = pend[0]
                pend = pend[1:]
            if cutlass.const_expr(PREFETCH > 0 and j + PREFETCH < len(mine)):
                nx = mine[j + PREFETCH]
                pend.append(c.epi_loads(c, e, rows[nx // 4], nx % 4))
            dz = c.rAccf.load()
            zp = zp16.to(acc_dtype)
            if cutlass.const_expr(M == 0):
                s = 0.5 + 0.5 * cute.math.tanh(0.5 * zp, fastmath=True)
                c.r16.store((dz * (s * (1.0 + zp * (1.0 - s)))).to(io_dtype))
                c.st_dh(c, chunk(c.mDH[e, None], 256 + cc * SUB_COLS))
            else:
                gi = GATE_IDX[M - 1]
                g = g16.to(acc_dtype)
                c.r16.store((dz * g).to(io_dtype))
                c.st_dh(c, chunk(c.mDH[e, None], 256 + M * 128 + cc * SUB_COLS))
                dgt = chunk(c.mDG[e, None], gi * 128 + cc * SUB_COLS)
                if cutlass.const_expr(M == 3 or M == 4):      # first contribution to this gate
                    c.rF.store(dz * zp)
                    c.st_dg(c, dgt)
                elif cutlass.const_expr(M == 1 or M == 2):    # last contribution -> final dgate
                    tot = dg_old + dz * zp
                    c.r16.store((tot * g * (1.0 - g)).to(io_dtype))
                    c.st_dh(c, chunk(c.mDH[e, None], gi * 128 + cc * SUB_COLS))
                else:
                    c.rF.store(dg_old + dz * zp)
                    c.st_dg(c, dgt)
        acc_full.release()
        return acc_cons

    import types as _types
    c = _types.SimpleNamespace(
        mDout=mDout, r16=r16, rF=rF, r16v=r16v, rFv=rFv, sA=sA, lane=lane, tCrW=tCrW, tCrA=tCrA,
        tAcc512=tAcc512, tAccH=tAccH,
        mcast_mask=mcast_mask, ld_copy=ld_copy, tD512=tD512, rAcc=rAcc, rAccf=rAccf,
        mSaveZ=mSaveZ, mSaveG=mSaveG, mDH=mDH, mDG=mDG, probe=probe, epi_loads=epi_loads, st_dh=st_dh, st_dg=st_dg)

    # ======================= A producers (warps 8-11): dv rows =======================
    if warp_idx >= 8 and warp_idx < 12:
        set_regs(REGS_PROD)
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            e = tile * TILE_M + lane
            t = mTgt[e]
            dw = {}
            for lr, irows in WIGNER_NEEDED:
                dw[lr] = [mDinv[e, i_ * 9 + lr] for i_ in irows]
            for rows in (M1_ROWS, M2_ROWS, M0_ROWS):
                for kt in cutlass.range_constexpr(2 * len(rows)):
                    lr, irows = rows[kt // 2]
                    va = rows_vec(c, dw, t, lr, irows, 2 * (kt % 2))
                    vb = rows_vec(c, dw, t, lr, irows, 2 * (kt % 2) + 1)
                    if cutlass.const_expr(kt % 2 == 0):
                        a0_prod = push(c, a0_prod, 0, va, vb)
                    else:
                        a1_prod = push(c, a1_prod, 1, va, vb)

    # ======================= TMA (warp 13) / MMA (warp 12) =======================
    if warp_idx >= 12:
        set_regs(REGS_CTRL)
    if warp_idx == TMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for u in cutlass.range_constexpr(len(UNITS)):
                w_prod = load_w(c, w_prod, tB[u], tma_b[u])
        w_prod.tail()
    if warp_idx == MMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            acc_prod, a0_cons, a1_cons, w_cons, mma = gemm_block(c, acc_prod, a0_cons, a1_cons, w_cons, mma, 8, (0, 1))
            acc_prod, a0_cons, a1_cons, w_cons, mma = gemm_block(c, acc_prod, a0_cons, a1_cons, w_cons, mma, 4, (2, 3))
            acc_prod, a0_cons, a1_cons, w_cons, mma = gemm_block(c, acc_prod, a0_cons, a1_cons, w_cons, mma, 6, (4, 5))

    # ======================= epilogue (warps 0-7) =======================
    for par in cutlass.range_constexpr(2):
        if warp_idx >= 4 * par and warp_idx < 4 * par + 4:
            set_regs(REGS_EPI)
            for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
                e = tile * TILE_M + lane
                for u in cutlass.range_constexpr(len(UNITS)):       # M0..M2 last: finalises dgate
                    acc_cons = epi(c, acc_cons, e, UNITS[u][2], u % 2, par)

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


@cute.jit
def bwd_dz_host(b1a: cute.Tensor, b1b: cute.Tensor, b2a: cute.Tensor, b2b: cute.Tensor, b0a: cute.Tensor,
                b0b: cute.Tensor, dout: cute.Tensor, tgt: cute.Tensor,
                dinv: cute.Tensor, save_z: cute.Tensor, save_g: cute.Tensor, dh: cute.Tensor, dg: cute.Tensor,
                num_ctas: cutlass.Int32, probe: cutlass.Constexpr = 0):
    """b* = row blocks of V^T for the 6 units (N = 256 rows each, zero padded; K = the block's K)"""
    K = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
        io_dtype, acc_dtype, (128, 256, 16), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, K, K))
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, 256, TILE_KB), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, 256, TILE_K), io_dtype, 2 * A_STAGES)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
    atoms, tens = [], []
    for t in (b1a, b1b, b2a, b2b, b0a, b0b):
        a_, t_ = cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(w_l, mode=[0, 1, 2]),
                                                  (TILE_M, 256, TILE_KB), mma, cta_layout_vmnk.shape)
        atoms.append(a_)
        tens.append(t_)
    bwd_dz_kernel(mma, atoms, tens, dout, tgt, dinv, ilv(save_z), ilv(save_g), ilv(dh), ilv(dg),
                  w_l, a_l, cta_layout_vmnk, probe).launch(
        grid=(num_ctas, 1, 1), block=(NTHREADS, 1, 1), min_blocks_per_mp=1)
