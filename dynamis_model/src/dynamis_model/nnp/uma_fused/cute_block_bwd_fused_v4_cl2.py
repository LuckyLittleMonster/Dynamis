"""CuTe DSL (sm100): fused UMA-s edge-block backward, TRANSPOSED form (see NOTES_BWD.md 3c).

Step 1 (this file): dOut -> dz^T -> dh (SMEM, never leaves the SM) -> da^T, written as dA in the
layout node_bwd reads (so the rest of the chain is unchanged). Per 64-edge half tile (N = 64):

    dz_m^T [K_m x 64]  = V_m^T . dv_m^T      A = V_m^T (TMA, K-major, M = 128 tiles), B = dv (producers)
    dh_m   (lane = hidden channel epilogue: dzp = dz * act', dgate from dG (per-CTA scratch))
    da_R^T [2C x 64]   = W_m[:, R]^T . dh_m^T   A = W_m^T (TMA), B = dh_m (SMEM, MN-major)

m-blocks m2 -> m1 -> m0 (dgate final after all gated rows). Warp roles: 0-3 dh epilogue,
4-7 da epilogue (writes dA), 8-11 dv producers, 12 MMA, 13 TMA, 14-15 idle.
Correctness-first: scalar epilogue loads / stores (to be vectorised / staged next).
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode

from dynamis_model.nnp.uma_fused.cute_block_fwd import (
    ilv, M0_ROWS, M1_ROWS, M2_ROWS, WIGNER_NEEDED, io_dtype, acc_dtype,
)
from dynamis_model.nnp.uma_fused.reference import M_PERM

NE, KT = 64, 64                 # edges per half tile (MMA N), K per pipeline stage
A_STAGES, B_STAGES = 4, 4       # weight tiles 128 x 64 (16 KB), dv tiles 64 x 64 (8 KB)
KDH_MAX = 640
NTHREADS = 512
MMA_WARP, TMA_WARP = 12, 13
CLN = 2                         # CTAs per cluster: weight (A) tiles TMA-multicast to all of them (same unit
                                # sequence in every half tile -> natural lockstep); cluster = consecutive halves
# (m, first M-row, M-row table, dh width): order m2 -> m1 -> m0
BLOCKS = ((2, 7, M2_ROWS, 256), (1, 3, M1_ROWS, 512), (0, 0, M0_ROWS, 640))
GATE_OF = {1: 0, 2: 1, 3: 0, 4: 1, 5: 0, 6: 1, 7: 1, 8: 1}
FIRST_G = {3: 0, 7: 1}          # M-row giving the first dG contribution of gate gi
LAST_G = {1: 0, 2: 1}           # M-row giving the last (-> dgate final)


@cute.struct
class SharedStorage:
    a_mbar: cute.struct.MemRange[cutlass.Int64, A_STAGES * 2]
    b_mbar: cute.struct.MemRange[cutlass.Int64, B_STAGES * 2]
    dz_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    dh_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    da_mbar: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def bwd_fused_kernel(
    mma: cute.TiledMma, mma_t: cute.TiledMma, tma_a: list, mAw: list,
    mDout: cute.Tensor, mTgt: cute.Tensor, mDinv: cute.Tensor,
    mSaveZ: cute.Tensor, mSaveG: cute.Tensor, mDA: cute.Tensor, mDG: cute.Tensor,
    a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, dh_layout: cute.ComposedLayout,
    cta_layout_vmnk: cute.Layout, probe: cutlass.Constexpr = 0,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx0, _, _ = cute.arch.block_idx()
    nctas0, _, _ = cute.arch.grid_dim()
    cta_rank = cute.arch.block_idx_in_cluster()
    cl_coord = cta_layout_vmnk.get_flat_coord(cta_rank)
    mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cl_coord, mcast_mode=2)
    bidx = bidx0 // CLN            # cluster id: the loops below run over half-tile GROUPS of CLN
    nctas = nctas0 // CLN

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sA = smem.allocate_tensor(io_dtype, a_layout.outer, 128, a_layout.inner)
    sB = smem.allocate_tensor(io_dtype, b_layout.outer, 128, b_layout.inner)
    sDh = smem.allocate_tensor(io_dtype, dh_layout.outer, 128, dh_layout.inner)

    all_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NTHREADS)
    tmem = utils.TmemAllocator(storage.tmem_holding_buf.ptr, barrier_for_retrieve=all_bar)
    tmem.allocate(512)

    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    a_bytes = cute.size_in_bytes(io_dtype, cute.select(a_layout, mode=[0, 1, 2]))
    mc_cons = pipeline.CooperativeGroup(pipeline.Agent.Thread, CLN)
    a_prod, a_cons = pipeline.PipelineTmaUmma.create(
        num_stages=A_STAGES, producer_group=one, consumer_group=mc_cons, tx_count=a_bytes,
        barrier_storage=storage.a_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    b_prod, b_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=B_STAGES, producer_group=g128, consumer_group=one,
        barrier_storage=storage.b_mbar.data_ptr()).make_participants()
    dz_prod, dz_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=storage.dz_mbar.data_ptr()).make_participants()
    dh_prod, dh_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1, producer_group=g128, consumer_group=one,
        barrier_storage=storage.dh_mbar.data_ptr()).make_participants()
    da_prod, da_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=2, producer_group=one, consumer_group=g128,
        barrier_storage=storage.da_mbar.data_ptr()).make_participants()

    thr = mma.get_slice(0)

    def a_part(tma, mW):
        g = cute.local_tile(mW, (128, NE, KT), (None, None, None), proj=(1, None, 1))
        s_, g_ = cpasync.tma_partition(tma, cl_coord[2], cute.make_layout(CLN),
                                       cute.group_modes(sA, 0, 3), cute.group_modes(thr.partition_A(g), 0, 3))
        return s_, g_

    tAw = [a_part(tma_a[i], mAw[i]) for i in range(6)]   # 0-2: V_m^T (m = 2, 1, 0); 3-5: W_m^T
    tCrA = mma.make_fragment_A(sA)
    tCrB = mma.make_fragment_B(sB)
    tCrDh = mma_t.make_fragment_B(sDh)

    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    lC = mma.make_fragment_C(mma.partition_shape_C((128, NE))).layout
    accDz = [cute.make_tensor(tmem_ptr + 64 * i, lC) for i in range(4)]
    accDa = [[cute.make_tensor(tmem_ptr + 256 + 128 * st + 64 * sd, lC) for sd in range(2)] for st in range(2)]

    tiler = ((128, 32),)
    ld_copy = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), acc_dtype),
                                     cute.zipped_divide(accDz[0], tiler)[None, 0])
    lane = tidx % 128
    ld_thr = ld_copy.get_slice(lane)
    rAcc = cute.make_rmem_tensor(ld_thr.partition_D(cute.zipped_divide(accDz[0], tiler))[None, None, 0].shape,
                                 acc_dtype)
    rAccf = cute.make_tensor(rAcc.iterator, cute.make_layout(32))
    r16 = cute.make_rmem_tensor(cute.make_layout(32), io_dtype)
    rZ = cute.make_rmem_tensor(cute.make_layout(32), io_dtype)
    rG = cute.make_rmem_tensor(cute.make_layout(32), io_dtype)
    rDG = cute.make_rmem_tensor(cute.make_layout(32), acc_dtype)

    num_groups = cute.size(mTgt, mode=[0]) // (NE * CLN)

    # ======================= dv producers (warps 8-11) =======================
    if warp_idx >= 8 and warp_idx < 12:
        p = tidx - 256
        el, part = p % NE, p // NE
        for hg in cutlass.range(bidx, num_groups, nctas, unroll=1):
            hf = hg * CLN + cta_rank
            e = hf * NE + el
            t = mTgt[e]
            dw = {}
            for lr, irows in WIGNER_NEEDED:
                dw[lr] = [mDinv[e, i_ * 9 + lr] for i_ in irows]
            for _m, _first, rows, _kdh in BLOCKS:
                for kt in cutlass.range_constexpr(2 * len(rows)):
                    lr, irows = rows[kt // 2]
                    cch = 2 * (kt % 2) + part
                    acc = None
                    if cutlass.const_expr(probe & 4):
                        acc = cute.full((32,), 0.0, acc_dtype) + dw[lr][0]
                    for ii, i_ in enumerate(irows if (probe & 4) == 0 else []):
                        v = cute.local_tile(mDout[t, i_, None], (32,), (cch,)).load().to(acc_dtype)
                        acc = dw[lr][ii] * v if acc is None else acc + dw[lr][ii] * v
                    b_empty = b_prod.acquire_and_advance()
                    r16.store(acc.to(io_dtype))
                    for q16 in cutlass.range_constexpr(2):
                        cute.autovec_copy(cute.local_tile(r16, (16,), (q16,)),
                                          sB[((el, None), 0, 2 * part + q16, b_empty.index)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    b_empty.commit()

    # ======================= TMA (warp 13) =======================
    if warp_idx == TMA_WARP:
        for hg in cutlass.range(bidx, num_groups, nctas, unroll=1):
            hf = hg * CLN + cta_rank
            for bi, (_m, _first, rows, kdh) in enumerate(BLOCKS):
                nr = len(rows)
                sV, gV = tAw[bi]
                for kt in cutlass.range_constexpr(2 * nr):
                    for mt in cutlass.range_constexpr(nr):
                        a_empty = a_prod.acquire_and_advance()
                        cute.copy(tma_a[bi], gV[(None, mt, kt)], sV[(None, a_empty.index)], tma_bar_ptr=a_empty.barrier, mcast_mask=mcast_mask)
                sW, gW = tAw[3 + bi]
                for r in cutlass.range_constexpr(nr):
                    for sd in cutlass.range_constexpr(2):
                        for kt in cutlass.range_constexpr(kdh // KT):
                            a_empty = a_prod.acquire_and_advance()
                            cute.copy(tma_a[3 + bi], gW[(None, 2 * r + sd, kt)], sW[(None, a_empty.index)],
                                      tma_bar_ptr=a_empty.barrier, mcast_mask=mcast_mask)
        a_prod.tail()

    # ======================= MMA (warp 12) =======================
    if warp_idx == MMA_WARP:
        for hg in cutlass.range(bidx, num_groups, nctas, unroll=1):
            hf = hg * CLN + cta_rank
            for bi, (_m, _first, rows, kdh) in enumerate(BLOCKS):
                nr = len(rows)
                dz_empty = dz_prod.acquire_and_advance()
                for kt in cutlass.range_constexpr(2 * nr):
                    b_full = b_cons.wait_and_advance()
                    for mt in cutlass.range_constexpr(nr):
                        a_full = a_cons.wait_and_advance()
                        for kb in cutlass.range_constexpr(KT // 16):
                            mma.set(tcgen05.Field.ACCUMULATE, kt > 0 or kb > 0)
                            cute.gemm(mma, accDz[mt], tCrA[(None, None, kb, a_full.index)],
                                      tCrB[(None, None, kb, b_full.index)], accDz[mt])
                        a_full.release()
                    b_full.release()
                dz_empty.commit()
                dh_full = dh_cons.wait_and_advance()
                for r in cutlass.range_constexpr(nr):
                    da_empty = da_prod.acquire_and_advance()
                    for sd in cutlass.range_constexpr(2):
                        for kt in cutlass.range_constexpr(kdh // KT):
                            a_full = a_cons.wait_and_advance()
                            for kb in cutlass.range_constexpr(KT // 16):
                                mma_t.set(tcgen05.Field.ACCUMULATE, kt > 0 or kb > 0)
                                if da_empty.index == 0:
                                    cute.gemm(mma_t, accDa[0][sd], tCrA[(None, None, kb, a_full.index)],
                                              tCrDh[(None, None, (KT // 16) * kt + kb, 0)], accDa[0][sd])
                                else:
                                    cute.gemm(mma_t, accDa[1][sd], tCrA[(None, None, kb, a_full.index)],
                                              tCrDh[(None, None, (KT // 16) * kt + kb, 0)], accDa[1][sd])
                            a_full.release()
                    da_empty.commit()
                dh_full.release()

    # ======================= dh epilogue (warps 0-3): lane = hidden channel =======================
    if warp_idx < 4:
        h = lane
        dgbase = bidx0 * (2 * NE * 128)
        for hg in cutlass.range(bidx, num_groups, nctas, unroll=1):
            hf = hg * CLN + cta_rank
            for bi, (m, first, rows, kdh) in enumerate(BLOCKS):
                nr = len(rows)
                dh_empty = dh_prod.acquire_and_advance()
                dz_full = dz_cons.wait_and_advance()
                for mt in cutlass.range_constexpr(nr):
                    Mz = first + mt
                    tD = ld_thr.partition_S(cute.zipped_divide(accDz[mt], tiler))
                    for sb in cutlass.range_constexpr(NE // 32 if (probe & 1) == 0 else 0):
                        cute.copy(ld_copy, tD[None, None, sb], rAcc)
                        e0 = hf * NE + 32 * sb
                        # all global loads of the 32 edges first (no store in between -> issued together)
                        for j in cutlass.range_constexpr(32):
                            rZ[j] = mSaveZ[e0 + j, Mz * 128 + h]
                        if cutlass.const_expr(Mz != 0):
                            gi = GATE_OF[Mz]
                            for j in cutlass.range_constexpr(32):
                                rG[j] = mSaveG[e0 + j, gi * 128 + h]
                            if cutlass.const_expr(Mz not in FIRST_G):
                                for j in cutlass.range_constexpr(32):
                                    rDG[j] = mDG[dgbase + (gi * NE + 32 * sb + j) * 128 + h]
                        # vectorised: 32 edges of one hidden channel -> 32 contiguous MN-major dh entries
                        dz = rAccf.load()
                        zp = rZ.load().to(acc_dtype)
                        if cutlass.const_expr(Mz == 0):
                            sg0 = 0.5 + 0.5 * cute.math.tanh(0.5 * zp, fastmath=True)
                            r16.store((dz * (sg0 * (1.0 + zp * (1.0 - sg0)))).to(io_dtype))
                            k = 256 + h
                            cute.autovec_copy(r16, cute.local_tile(sDh[((None, k % 16), 0, k // 16, 0)], (32,), (sb,)))
                        else:
                            g = rG.load().to(acc_dtype)
                            r16.store((dz * g).to(io_dtype))
                            k = (256 + Mz * 128 + h) if cutlass.const_expr(m == 0) else (mt * 128 + h)
                            cute.autovec_copy(r16, cute.local_tile(sDh[((None, k % 16), 0, k // 16, 0)], (32,), (sb,)))
                            if cutlass.const_expr(Mz in LAST_G):
                                r16.store(((rDG.load() + dz * zp) * g * (1.0 - g)).to(io_dtype))
                                kg = gi * 128 + h
                                cute.autovec_copy(r16, cute.local_tile(sDh[((None, kg % 16), 0, kg // 16, 0)], (32,), (sb,)))
                            else:
                                if cutlass.const_expr(Mz in FIRST_G):
                                    rDG.store(dz * zp)
                                else:
                                    rDG.store(rDG.load() + dz * zp)
                                for j in cutlass.range_constexpr(32):
                                    mDG[dgbase + (gi * NE + 32 * sb + j) * 128 + h] = rDG[j]
                cute.arch.fence_proxy("async.shared", space="cta")
                dh_empty.commit()
                dz_full.release()

    # ======================= da epilogue (warps 4-7): lane = output channel =======================
    if warp_idx >= 4 and warp_idx < 8:
        c = lane
        for hg in cutlass.range(bidx, num_groups, nctas, unroll=1):
            hf = hg * CLN + cta_rank
            for bi, (m, first, rows, kdh) in enumerate(BLOCKS):
                for r in cutlass.range_constexpr(len(rows)):
                    L = M_PERM[first + r]
                    da_full = da_cons.wait_and_advance()
                    for sd in cutlass.range_constexpr(2):
                        col = L * 256 + sd * 128 + c
                        for sb in cutlass.range_constexpr(NE // 32 if (probe & 2) == 0 else 0):
                            if da_full.index == 0:
                                tD = ld_thr.partition_S(cute.zipped_divide(accDa[0][sd], tiler))
                                cute.copy(ld_copy, tD[None, None, sb], rAcc)
                            else:
                                tD = ld_thr.partition_S(cute.zipped_divide(accDa[1][sd], tiler))
                                cute.copy(ld_copy, tD[None, None, sb], rAcc)
                            for j in cutlass.range_constexpr(32):
                                mDA[hf * NE + 32 * sb + j, col] = rAccf[j].to(io_dtype)
                    da_full.release()

    tmem.relinquish_alloc_permit()
    all_bar.arrive_and_wait()
    tmem.free(tmem_ptr, 512)


@cute.jit
def bwd_fused_host(v2t: cute.Tensor, v1t: cute.Tensor, v0t: cute.Tensor,
                   w2t: cute.Tensor, w1t: cute.Tensor, w0t: cute.Tensor,
                   dout: cute.Tensor, tgt: cute.Tensor, dinv: cute.Tensor, save_z: cute.Tensor,
                   save_g: cute.Tensor, da: cute.Tensor, dg: cute.Tensor, num_ctas: cutlass.Int32,
                   probe: cutlass.Constexpr = 0):
    """v{m}t = V_m^T [K_m, nrows*C], w{m}t = W_m^T [nrows*2C, Kdh] (FP16, K contiguous); dout [N, 9, C]
    FP16; save_z / save_g / da tile-blocked ilv (da with 16-element vectors); dg fp32 [num_ctas*2*64*128]"""
    Km, MN = OperandMajorMode.K, OperandMajorMode.MN
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(io_dtype, acc_dtype, (128, NE, 16), tcgen05.CtaGroup.ONE,
                                                   tcgen05.OperandSource.SMEM, Km, Km))
    mma_t = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(io_dtype, acc_dtype, (128, NE, 16), tcgen05.CtaGroup.ONE,
                                                     tcgen05.OperandSource.SMEM, Km, MN))
    a_l = sm100_utils.make_smem_layout_a(mma, (128, NE, KT), io_dtype, A_STAGES)
    b_l = sm100_utils.make_smem_layout_b(mma, (128, NE, KT), io_dtype, B_STAGES)
    dh_l = sm100_utils.make_smem_layout_b(mma_t, (128, NE, KDH_MAX), io_dtype, 1)
    cl = cute.tiled_divide(cute.make_layout((1, CLN, 1)), (mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
    atoms, tens = [], []
    for t in (v2t, v1t, v0t, w2t, w1t, w0t):
        a_, t_ = cute.nvgpu.make_tiled_tma_atom_A(op, t, cute.slice_(a_l, (None, None, None, 0)),
                                                  (128, NE, KT), mma, cl.shape)
        atoms.append(a_)
        tens.append(t_)
    bwd_fused_kernel(mma, mma_t, atoms, tens, dout, tgt, dinv, ilv(save_z), ilv(save_g), ilv(da), dg,
                     a_l, b_l, dh_l, cl, probe).launch(grid=(num_ctas // CLN * CLN, 1, 1), block=(NTHREADS, 1, 1),
                                                       cluster=(CLN, 1, 1), min_blocks_per_mp=1)
