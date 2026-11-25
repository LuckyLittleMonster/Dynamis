"""Prototype: 2-CTA (cta_group::2) tcgen05 MMA with a THREAD-PRODUCED A operand.

D[256, N] = A[256, K] B[N, K]^T on a 2-CTA cluster: CTA v holds A rows [128 v, 128 v + 128)
(written to SMEM by its own producer warps, arriving on the leader's barrier through
PipelineAsyncUmma), B is loaded by 2SM TMA (each CTA half of N), the leader CTA issues the
MMAs, each CTA reads back its own 128 accumulator rows. Checks the pieces the 2-CTA
rewrite of cute_block_fwd needs.

    python benchmarks/uma_fused/probe_2cta.py
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32
M, N, K = 256, 256, 256
KT = 64            # K per stage
STAGES = 2
TILER = (M, N, KT)


@cute.struct
class Storage:
    a_mbar: cute.struct.MemRange[cutlass.Int64, STAGES * 2]
    b_mbar: cute.struct.MemRange[cutlass.Int64, STAGES * 2]
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    z_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    acc2_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    acc3_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_dealloc_mbar: cutlass.Int64
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def k2(tiled_mma: cute.TiledMma, mma_ts: cute.TiledMma, mma128: cute.TiledMma, tma_b: cute.CopyAtom, mB: cute.Tensor,
       tma_b2: cute.CopyAtom, mB2: cute.Tensor,
       mA: cute.Tensor, mOut: cute.Tensor, mOut2: cute.Tensor, mOut3: cute.Tensor,
       a_l: cute.ComposedLayout, b_l: cute.ComposedLayout, z_l: cute.ComposedLayout,
       cta_layout_vmnk: cute.Layout):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    v = bidx % 2
    is_leader = v == 0
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    coord = cta_layout_vmnk.get_flat_coord(cta_rank)

    smem = utils.SmemAllocator()
    st = smem.allocate(Storage)
    sA = smem.allocate_tensor(F16, a_l.outer, 128, a_l.inner)
    sB = smem.allocate_tensor(F16, b_l.outer, 128, b_l.inner)

    a_prod, a_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=STAGES, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 128),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        barrier_storage=st.a_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    b_bytes = cute.size_in_bytes(F16, cute.select(b_l, mode=[0, 1, 2])) * 2
    b_prod, b_cons = pipeline.PipelineTmaUmma.create(
        num_stages=STAGES, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=b_bytes,
        barrier_storage=st.b_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 4),
        barrier_storage=st.acc_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()

    z_prod, z_cons = pipeline.PipelineAsyncUmma.create(
        num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 128),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        barrier_storage=st.z_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    acc2_prod, acc2_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 4),
        barrier_storage=st.acc2_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    # per-CTA (cta_group::1) pipeline for the mixing test
    acc3_prod, acc3_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
        barrier_storage=st.acc3_mbar.data_ptr()).make_participants()
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=5 * 32)
    bar2 = pipeline.NamedBarrier(barrier_id=2, num_threads=5 * 32)   # epilogue warps 0-3 + MMA warp 4
    tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, barrier_for_retrieve=bar, allocator_warp_id=0,
                               is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=st.tmem_dealloc_mbar.ptr)

    thr_mma = tiled_mma.get_slice(v)
    gB = cute.local_tile(mB, cute.slice_(TILER, (0, None, None)), (None, None))
    tCgB = thr_mma.partition_B(gB)
    tBsB, tBgB = cpasync.tma_partition(tma_b, coord[1], cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                       cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))
    b_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, coord, mcast_mode=1)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_l = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((M, N))).layout

    if warp_idx < 4:
        tmem.allocate(512)
    if warp_idx < 5:
        tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)
    tAcc = cute.make_tensor(tptr, acc_l)
    tAcc2 = cute.make_tensor(tptr + 256, acc_l)
    fz = mma_ts.make_fragment_A(cute.make_tensor(tptr, z_l.outer))[None, None, None, 0]
    tCrZ = cute.make_tensor(cute.recast_ptr(tptr, dtype=fz.element_type), fz.layout)
    l128b = mma128.make_fragment_C(mma128.partition_shape_C((128, 128))).layout
    tAcc3 = cute.make_tensor(tptr + 128, l128b)
    tCrA1 = mma128.make_fragment_A(sA)
    tCrB1 = mma128.make_fragment_B(sB)

    # ---- producers (warps 0-3): this CTA's 128 rows of A ----
    if warp_idx < 4:
        row = v * 128 + tidx
        r16 = cute.make_rmem_tensor(cute.make_layout(16), F16)
        for kt in cutlass.range_constexpr(K // KT):
            a_empty = a_prod.acquire_and_advance()
            for kb in cutlass.range_constexpr(KT // 16):
                for i in cutlass.range_constexpr(16):
                    r16[i] = mA[row, kt * KT + kb * 16 + i]
                cute.autovec_copy(r16, sA[((tidx, None), 0, kb, a_empty.index)])
            cute.arch.fence_proxy("async.shared", space="cta")
            a_empty.commit()
    # ---- TMA (warp 5): this CTA's half of B ----
    gB2 = cute.local_tile(mB2, cute.slice_(TILER, (0, None, None)), (None, None))
    tB2sB, tB2gB = cpasync.tma_partition(tma_b2, coord[1], cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                                         cute.group_modes(sB, 0, 3), cute.group_modes(thr_mma.partition_B(gB2), 0, 3))
    if warp_idx == 5:
        for kt in cutlass.range_constexpr(K // KT):
            b_empty = b_prod.acquire_and_advance()
            cute.copy(tma_b, tBgB[(None, 0, kt)], tBsB[(None, b_empty.index)],
                      tma_bar_ptr=b_empty.barrier, mcast_mask=b_mask)
        for kt in cutlass.range_constexpr(K // KT):            # B2 through the same ring
            b_empty = b_prod.acquire_and_advance()
            cute.copy(tma_b2, tB2gB[(None, 0, kt)], tB2sB[(None, b_empty.index)],
                      tma_bar_ptr=b_empty.barrier, mcast_mask=b_mask)
        b_prod.tail()
    # ---- MMA (warp 4, leader only) ----
    if warp_idx == 4:
        if is_leader:
            acc_empty = acc_prod.acquire_and_advance()
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(K // KT):
                a_full = a_cons.wait_and_advance()
                b_full = b_cons.wait_and_advance()
                for kb in cutlass.range_constexpr(KT // 16):
                    cute.gemm(tiled_mma, tAcc, tCrA[(None, None, kb, a_full.index)],
                              tCrB[(None, None, kb, b_full.index)], tAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                a_full.release()
                b_full.release()
            acc_empty.commit()
            # TS MMA: D2 = Z (FP16 in TMEM, written by the epilogues) x B2^T
            acc2_empty = acc2_prod.acquire_and_advance()
            z_full = z_cons.wait_and_advance()
            mma_ts.set(tcgen05.Field.ACCUMULATE, False)
            for kt in cutlass.range_constexpr(K // KT):
                b_full = b_cons.wait_and_advance()
                for kb in cutlass.range_constexpr(KT // 16):
                    cute.gemm(mma_ts, tAcc2, tCrZ[(None, None, kt * (KT // 16) + kb)],
                              tCrB[(None, None, kb, b_full.index)], tAcc2)
                    mma_ts.set(tcgen05.Field.ACCUMULATE, True)
                b_full.release()
            z_full.release()
            acc2_empty.commit()
        # mixing test: every CTA issues a cta_group::1 MMA on its own SMEM stage 0
        bar2.arrive_and_wait()        # epilogue has read D2 (and z is no longer needed)
        acc3_empty = acc3_prod.acquire_and_advance()
        mma128.set(tcgen05.Field.ACCUMULATE, False)
        for kb in cutlass.range_constexpr(KT // 16):
            cute.gemm(mma128, tAcc3, tCrA1[(None, None, kb, 0)], tCrB1[(None, None, kb, 0)], tAcc3)
            mma128.set(tcgen05.Field.ACCUMULATE, True)
        acc3_empty.commit()
    # ---- epilogue (warps 0-3): read back this CTA's 128 rows (lane = thread) ----
    if warp_idx < 4:
        l128 = mma128.make_fragment_C(mma128.partition_shape_C((128, N))).layout
        t128 = cute.make_tensor(tptr, l128)
        tiler = ((128, 32),)
        ld = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), F32),
                                    cute.zipped_divide(t128, tiler)[None, 0])
        thr = ld.get_slice(tidx)
        tD = thr.partition_S(cute.zipped_divide(t128, tiler))
        r = cute.make_rmem_tensor(thr.partition_D(cute.zipped_divide(t128, tiler))[None, None, 0].shape, F32)
        rf = cute.make_tensor(r.iterator, cute.make_layout(32))
        p16 = 16
        zf = cute.zipped_divide(t128, ((128, p16),))
        stc = tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(p16)), F32), zf[None, 0])
        tZ = stc.get_slice(tidx).partition_D(zf)
        r16 = cute.make_rmem_tensor(r.shape, F16)
        r16_32 = cute.recast_tensor(r16, F32)
        r16f = cute.make_tensor(r16.iterator, cute.make_layout(32))
        acc_full = acc_cons.wait_and_advance()
        z_empty = z_prod.acquire_and_advance()
        for sb in cutlass.range_constexpr(N // 32):
            cute.copy(ld, tD[None, None, sb], r)
            cute.autovec_copy(rf, cute.local_tile(mOut[v * 128 + tidx, None], (32,), (sb,)))
            r16f.store(rf.load().to(F16))
            cute.copy(stc, r16_32, tZ[None, None, sb])          # z in place: cols [16 sb, 16 sb + 16)
        cute.arch.fence_view_async_tmem_store()
        z_empty.commit()
        with cute.arch.elect_one():
            acc_full.release()
        # D2 (cols 256..511)
        t128b = cute.make_tensor(tptr + 256, l128)
        tD2 = thr.partition_S(cute.zipped_divide(t128b, tiler))
        acc2_full = acc2_cons.wait_and_advance()
        for sb in cutlass.range_constexpr(N // 32):
            cute.copy(ld, tD2[None, None, sb], r)
            cute.autovec_copy(rf, cute.local_tile(mOut2[v * 128 + tidx, None], (32,), (sb,)))
        with cute.arch.elect_one():
            acc2_full.release()
        bar2.arrive_and_wait()
        # D3 (cols 128..255, cta_group::1)
        t128c = cute.make_tensor(tptr + 128, l128)
        tD3 = thr.partition_S(cute.zipped_divide(t128c, tiler))
        acc3_full = acc3_cons.wait_and_advance()
        for sb in cutlass.range_constexpr(4):
            cute.copy(ld, tD3[None, None, sb], r)
            cute.autovec_copy(rf, cute.local_tile(mOut3[v * 128 + tidx, None], (32,), (sb,)))
        with cute.arch.elect_one():
            acc3_full.release()
        tmem.relinquish_alloc_permit()
        tmem.free(tptr, 512)


@cute.jit
def host(a: cute.Tensor, b: cute.Tensor, b2: cute.Tensor, out: cute.Tensor, out2: cute.Tensor, out3: cute.Tensor):
    Km = tcgen05.OperandMajorMode.K
    tiled_mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (M, N, 16), tcgen05.CtaGroup.TWO,
                                                         tcgen05.OperandSource.SMEM, Km, Km))
    mma_ts = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (M, N, 16), tcgen05.CtaGroup.TWO,
                                                      tcgen05.OperandSource.TMEM, Km, Km))
    z_l = sm100_utils.make_smem_layout_a(mma_ts, (M, N, K), F16, 1)
    mma128 = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (128, 128, 16), tcgen05.CtaGroup.ONE,
                                                      tcgen05.OperandSource.SMEM, Km, Km))
    a_l = sm100_utils.make_smem_layout_a(tiled_mma, TILER, F16, STAGES)
    b_l = sm100_utils.make_smem_layout_b(tiled_mma, TILER, F16, STAGES)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
    tma_b, mB = cute.nvgpu.make_tiled_tma_atom_B(op, b, cute.select(b_l, mode=[0, 1, 2]), TILER, tiled_mma,
                                                 cta_layout_vmnk.shape)
    tma_b2, mB2 = cute.nvgpu.make_tiled_tma_atom_B(op, b2, cute.select(b_l, mode=[0, 1, 2]), TILER, tiled_mma,
                                                   cta_layout_vmnk.shape)
    k2(tiled_mma, mma_ts, mma128, tma_b, mB, tma_b2, mB2, a, out, out2, out3, a_l, b_l, z_l, cta_layout_vmnk).launch(
        grid=(2, 1, 1), block=(192, 1, 1), cluster=(2, 1, 1))


def main():
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda").half()
    b = torch.randn(N, K, device="cuda").half()
    b2 = torch.randn(N, K, device="cuda").half()
    out, out2, out3 = (torch.zeros(M, N, device="cuda") for _ in range(3))
    args = [from_dlpack(t, assumed_align=16) for t in (a, b, b2, out, out2, out3)]
    fn = cute.compile(host, *args)
    fn(*args)
    torch.cuda.synchronize()
    ref = a.float() @ b.float().T
    print(f"[1] 2-CTA SS MMA, thread-produced A: max err {(out - ref).abs().max().item():.3e}")
    ref2 = out.half().float() @ b2.float().T
    print(f"[2] 2-CTA TS MMA (A = FP16 z in TMEM): max rel err {((out2 - ref2).abs().max() / ref2.abs().max()).item():.3e}")
    # [3] each CTA: its A rows of the last k-tile in stage 0 (kt = 2) x its SMEM half of B2 (stage 0 = kt 2)
    kt = 2
    for v in range(2):
        a_rows = a[v * 128:(v + 1) * 128, kt * KT:(kt + 1) * KT].float()
        got = out3[v * 128:(v + 1) * 128, :128]
        cands = {h: a_rows @ b2[h * 128:(h + 1) * 128, kt * KT:(kt + 1) * KT].float().T for h in (0, 1)}
        errs = {h: (got - c).abs().max().item() for h, c in cands.items()}
        print(f"[3] CTA {v}: cta_group::1 MMA in a 2-CTA kernel: max err vs B2 half 0 {errs[0]:.3e}, half 1 {errs[1]:.3e}")


if __name__ == "__main__":
    main()
