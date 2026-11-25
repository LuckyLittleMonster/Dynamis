"""Rate of cta_group::2 tcgen05 SS MMAs (M = 256 over a CTA pair, N = 128 / 64), operands resident in SMEM,
back-to-back on the leader CTA, 74 clusters x 2 CTAs. Compare with probe_m64_rate.py (cta_group::1).

    python benchmarks/uma_fused/probe_2cta_rate.py
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack

F16, F32 = cutlass.Float16, cutlass.Float32
K = 64


@cute.struct
class Storage:
    acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_dealloc_mbar: cutlass.Int64
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def k2(tiled_mma: cute.TiledMma, a_l: cute.ComposedLayout, b_l: cute.ComposedLayout, cta_layout_vmnk: cute.Layout,
       N: cutlass.Constexpr, iters: cutlass.Int32):
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx, _, _ = cute.arch.block_idx()
    is_leader = bidx % 2 == 0
    smem = utils.SmemAllocator()
    st = smem.allocate(Storage)
    sA = smem.allocate_tensor(F16, a_l.outer, 128, a_l.inner)
    sB = smem.allocate_tensor(F16, b_l.outer, 128, b_l.inner)
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 4),
        barrier_storage=st.acc_mbar.data_ptr(), cta_layout_vmnk=cta_layout_vmnk).make_participants()
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=5 * 32)
    tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, barrier_for_retrieve=bar, allocator_warp_id=0,
                               is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=st.tmem_dealloc_mbar.ptr)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_l = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((256, N))).layout
    if warp_idx < 4:
        tmem.allocate(512)
    if warp_idx < 5:
        tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)
    tAcc = cute.make_tensor(tptr, acc_l)
    if warp_idx == 4:
        if is_leader:
            acc_empty = acc_prod.acquire_and_advance()
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for it in cutlass.range(iters, unroll=1):
                for kb in cutlass.range_constexpr(K // 16):
                    cute.gemm(tiled_mma, tAcc, tCrA[(None, None, kb, 0)], tCrB[(None, None, kb, 0)], tAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            acc_empty.commit()
    if warp_idx < 4:
        acc_full = acc_cons.wait_and_advance()
        with cute.arch.elect_one():
            acc_full.release()
        tmem.relinquish_alloc_permit()
        tmem.free(tptr, 512)


@cute.jit
def host(out: cute.Tensor, N: cutlass.Constexpr, iters: cutlass.Int32, nctas: cutlass.Int32):
    Km = tcgen05.OperandMajorMode.K
    tiled_mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (256, N, 16), tcgen05.CtaGroup.TWO,
                                                         tcgen05.OperandSource.SMEM, Km, Km))
    a_l = sm100_utils.make_smem_layout_a(tiled_mma, (256, N, K), F16, 1)
    b_l = sm100_utils.make_smem_layout_b(tiled_mma, (256, N, K), F16, 1)
    cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
    k2(tiled_mma, a_l, b_l, cta_layout_vmnk, N, iters).launch(grid=(nctas, 1, 1), block=(160, 1, 1), cluster=(2, 1, 1))


def main():
    out = torch.zeros(1, device="cuda")
    o = from_dlpack(out)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    iters = 20000
    for N in (128, 64, 256):
        fn = cute.compile(host, o, N, iters, nsm)
        fn(o, iters, nsm)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(o, iters, nsm)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e)
        n_mma = iters * (K // 16)
        flop = 2.0 * 256 * N * 16 * n_mma * nsm / 2
        print(f"cta_group::2 M=256 N={N}: {ms:.3f} ms, {ms * 1e6 / n_mma:.2f} ns/MMA (per pair), {flop / ms / 1e9:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
