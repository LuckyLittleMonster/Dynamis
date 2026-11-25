"""CuTe DSL (sm100): backward part 2 of one UMA-s edge-wise block -- dh -> da.

Per edge (packed node-aligned tiles of 128 edges, same order as the forward / part 1):

    da_m = dh_m . W_m      (tcgen05 SS; one N=256 unit per M-row R: cols = [src C | tgt C])
    -> dA [E, 9(L) * 2C] FP16, tile-blocked edge interleave with 32-byte vectors (DA_VEC = 16)

The geometry part (y = D x, dy = da * radial, dradial, dD, dx) runs in node_bwd.py (Triton,
one program per node, deterministic). An earlier version did it in this epilogue (x gathers
per edge): 10.2 ms vs 4.6 ms + 4.8 ms now (backup in the session scratchpad).

Warp roles: 0-3 epilogue (TMEM -> FP16 -> global), 4-7 / 8-11 producers (even / odd k-tiles,
copy dh rows into the A ring), 12 MMA, 13 TMA. 9 units + 1 empty unit per tile keep the
TMEM-half parity static; the units of one m-block reuse the A k-tiles.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from dynamis_model.nnp.uma_fused.cute_block_fwd import (
    ilv, WIGNER_NEEDED, TILE_M, TILE_K, TILE_KB, SUB_COLS,
    MMA_WARP, TMA_WARP, NTHREADS, io_dtype, acc_dtype, set_regs,
)
from dynamis_model.nnp.uma_fused.reference import M_PERM, RAD_ROW

W_STAGES, A_STAGES = 6, 5  # 2 x 5 A stages hold all 10 k-tiles of the m0 block (K = 640)
REGS_EPI, REGS_PROD, REGS_CTRL = 128, 128, 128  # 4 epilogue / 8 producer warps: no setmaxnreg
BLOCKS = ((0, 10, (0, 1, 2)), (640, 8, (3, 4, 5, 6)), (1152, 4, (7, 8)))  # (dh col0, k-tiles, M-rows)
UNIT_R = tuple(R for _, _, rows in BLOCKS for R in rows)                 # unit u -> M-row
BLOCK_U0 = (0, 3, 7)
NUNITS = len(UNIT_R) + 1                                                 # + 1 empty unit
L_BLOCK = {0: (0,), 1: (1, 2, 3), 2: (1, 2, 3), 3: (1, 2, 3)}
for _l in range(4, 9):
    L_BLOCK[_l] = (4, 5, 6, 7, 8)
DY_COLS, DRAD_COLS = 9 * 256, 6 * 256
EPI_COLS = 64  # TMEM load width per epilogue step (fewer tcgen05.ld waits)
DA_VEC = 16  # da interleave: 32-byte vectors (full sectors for the node kernel's channel reads)


@cute.struct
class SharedStorage:
    w_mbar: cute.struct.MemRange[cutlass.Int64, W_STAGES * 2]
    a0_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    a1_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def bwd_da_kernel(
    mma: cute.TiledMma, tma_b: list, mB: list,
    mDH: cute.Tensor, mTgt: cute.Tensor, mDA: cute.Tensor,
    w_smem_layout: cute.ComposedLayout, a_smem_layout: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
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
    g256 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 256)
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
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=2, producer_group=one, consumer_group=g128,
        barrier_storage=storage.acc_mbar.data_ptr()).make_participants()

    thr = mma.get_slice(0)

    def w_part(tma, mW):
        g = cute.local_tile(mW, (TILE_M, 256, TILE_KB), (None, None, None), proj=(None, 1, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[1], cute.make_layout(1),
                                       cute.group_modes(sW, 0, 3), cute.group_modes(thr.partition_B(g), 0, 3))
        return s_, g_, cute.size(g, mode=[3])

    tB = [w_part(tma_b[u], mB[u]) for u in range(len(UNIT_R))]
    tCrW = mma.make_fragment_B(sW)
    tCrA = mma.make_fragment_A(sA)

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    l256 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 256))).layout
    l512 = mma.make_fragment_C(mma.partition_shape_C((TILE_M, 512))).layout
    tAcc512 = cute.make_tensor(tmem_ptr, l512)
    tAcc256 = cute.make_tensor(tmem_ptr, l256)
    tAccH = [tAcc256, cute.make_tensor(tmem_ptr + 256, l256)]

    epi_tiler = ((TILE_M, EPI_COLS),)
    ld_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI_COLS)), acc_dtype),
        cute.zipped_divide(tAcc256, epi_tiler)[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    tD512 = ld_thr.partition_S(cute.zipped_divide(tAcc512, epi_tiler))
    frag_shape = ld_thr.partition_D(cute.zipped_divide(tAcc256, epi_tiler))[None, None, 0].shape
    rAcc = cute.make_rmem_tensor(frag_shape, acc_dtype)
    rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(EPI_COLS))
    r16 = cute.make_rmem_tensor(cute.make_layout(EPI_COLS), io_dtype)
    r16p = cute.make_tensor(r16.iterator, cute.make_layout(SUB_COLS))  # producer view (32)
    r16v = cute.make_tensor(r16.iterator, cute.make_layout((DA_VEC, EPI_COLS // DA_VEC)))  # matches the da ilv chunks

    num_tiles = cute.size(mTgt, mode=[0]) // TILE_M
    nctas, _, _ = cute.arch.grid_dim()

    def chunk(t, col0):
        return cute.local_tile(t, (SUB_COLS,), (col0 // SUB_COLS,))

    # ---------------- producers: dh rows -> A ring ----------------
    def push(c, a_prod, grp, va, vb):
        a_empty = a_prod.acquire_and_advance()
        slot = grp * A_STAGES + a_empty.index
        for h in cutlass.range_constexpr(2):
            c.r16p.store(va if h == 0 else vb)
            for q16 in cutlass.range_constexpr(2):
                cute.autovec_copy(cute.local_tile(c.r16p, (16,), (q16,)), c.sA[((c.lane, None), 0, 2 * h + q16, slot)])
        cute.arch.fence_proxy("async.shared", space="cta")
        a_empty.commit()
        return a_prod

    def gemm_block(c, acc_prod, a0_cons, a1_cons, w_cons, mma, n_kt, u0, n_units):
        hs = []
        for ui in cutlass.range_constexpr(n_units):
            tacc = c.tAccH[(u0 + ui) % 2]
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

    def epi_unit(c, acc_cons, e, u):
        """da of M-row R -> mDA[e, L(R)*256 + side*128 + c] (FP16)"""
        L = M_PERM[UNIT_R[u]]
        acc_full = acc_cons.wait_and_advance()
        nsb = 256 // EPI_COLS
        for sb in cutlass.range_constexpr(nsb):
            if cutlass.const_expr((c.probe & 2) == 0):
                cute.copy(c.ld_copy, c.tD512[None, None, nsb * (u % 2) + sb], c.rAcc)
                c.r16.store(c.rAccf.load().to(io_dtype))
                if cutlass.const_expr((c.probe & 8) == 0):
                    cute.autovec_copy(c.r16v, cute.local_tile(c.mDA[e, None], (EPI_COLS,), ((L * 256) // EPI_COLS + sb,)))
                else:
                    cute.autovec_copy(c.r16v, cute.local_tile(c.mDA[e, None], (EPI_COLS,), (0,)))  # same address
        acc_full.release()
        return acc_cons

    import types as _types
    c = _types.SimpleNamespace(probe=probe, lane=lane, sA=sA, r16=r16, r16p=r16p, tAccH=tAccH, tCrA=tCrA, tCrW=tCrW,
        ld_copy=ld_copy, tD512=tD512, rAcc=rAcc, rAccf=rAccf, r16v=r16v, mDA=mDA)

    # ======================= producers (warps 4-7: even k-tiles, 8-11: odd) =======================
    for grp in cutlass.range_constexpr(2):
        if warp_idx >= 4 + 4 * grp and warp_idx < 8 + 4 * grp:
            set_regs(REGS_PROD)
            for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
                e = tile * TILE_M + lane
                for col0, n_kt, _rows in BLOCKS:
                    for kt in cutlass.range_constexpr(n_kt):
                        if cutlass.const_expr(kt % 2 == grp):
                            k0 = col0 + kt * TILE_K
                            if cutlass.const_expr(probe & 1):
                                va = cute.full((SUB_COLS,), 0.0, io_dtype)
                                vb = va
                            else:
                                va = chunk(mDH[e, None], k0).load().reshape((SUB_COLS,))
                                vb = chunk(mDH[e, None], k0 + SUB_COLS).load().reshape((SUB_COLS,))
                            if cutlass.const_expr(grp == 0):
                                a0_prod = push(c, a0_prod, 0, va, vb)
                            else:
                                a1_prod = push(c, a1_prod, 1, va, vb)

    # ======================= TMA (13) / MMA (12) =======================
    if warp_idx >= 12:
        set_regs(REGS_CTRL)
    if warp_idx == TMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for u in cutlass.range_constexpr(len(UNIT_R)):
                sW_, gW_, n = tB[u]
                for kw in cutlass.range(n):
                    w_empty = w_prod.acquire_and_advance()
                    cute.copy(tma_b[u], gW_[(None, 0, kw)], sW_[(None, w_empty.index)],
                              tma_bar_ptr=w_empty.barrier, mcast_mask=mcast_mask)
        w_prod.tail()
    if warp_idx == MMA_WARP:
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            for bi in cutlass.range_constexpr(len(BLOCKS)):
                acc_prod, a0_cons, a1_cons, w_cons, mma = gemm_block(
                    c, acc_prod, a0_cons, a1_cons, w_cons, mma, BLOCKS[bi][1], BLOCK_U0[bi], len(BLOCKS[bi][2]))
            acc_empty = acc_prod.acquire_and_advance()   # empty unit: keeps the half parity per tile
            acc_empty.commit()

    # ======================= epilogue (warps 0-7) =======================
    if warp_idx < 4:
        set_regs(REGS_EPI)
        for tile in cutlass.range(bidx, num_tiles, nctas, unroll=1):
            e = tile * TILE_M + lane
            for u in cutlass.range_constexpr(len(UNIT_R)):
                acc_cons = epi_unit(c, acc_cons, e, u)
            acc_full = acc_cons.wait_and_advance()      # empty unit
            acc_full.release()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr)


@cute.jit
def bwd_da_host(b0: cute.Tensor, b1: cute.Tensor, b2: cute.Tensor, b3: cute.Tensor, b4: cute.Tensor,
                b5: cute.Tensor, b6: cute.Tensor, b7: cute.Tensor, b8: cute.Tensor,
                dh: cute.Tensor, tgt: cute.Tensor, da: cute.Tensor, num_ctas: cutlass.Int32,
                probe: cutlass.Constexpr = 0):
    """b{R} = rows [256 r, 256 r + 256) of W_m^T for M-row R (N = 256, K = the block's K)"""
    K = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
        io_dtype, acc_dtype, (128, 256, 16), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, K, K))
    w_l = sm100_utils.make_smem_layout_b(mma, (TILE_M, 256, TILE_KB), io_dtype, W_STAGES)
    a_l = sm100_utils.make_smem_layout_a(mma, (TILE_M, 256, TILE_K), io_dtype, 2 * A_STAGES)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
    atoms, tens = [], []
    for t in (b0, b1, b2, b3, b4, b5, b6, b7, b8):
        a_, t_ = cute.nvgpu.make_tiled_tma_atom_B(op, t, cute.select(w_l, mode=[0, 1, 2]),
                                                  (TILE_M, 256, TILE_KB), mma, cta_layout_vmnk.shape)
        atoms.append(a_)
        tens.append(t_)
    bwd_da_kernel(mma, atoms, tens, ilv(dh), tgt, ilv(da),
                  w_l, a_l, cta_layout_vmnk, probe).launch(
        grid=(num_ctas, 1, 1), block=(NTHREADS, 1, 1), min_blocks_per_mp=1)
