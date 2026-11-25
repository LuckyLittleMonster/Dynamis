"""(k2b) TS variant: A from TMEM (FP16 z at cols [0,32)), D at column DCOL. Rate of M=128 TS MMAs N=64/128/256.
Original: Tensor-core rate of M=64 vs M=128 tcgen05 SS MMAs (cta_group::1), one CTA per SM, operands
resident in SMEM (no TMA), back-to-back MMAs into TMEM. Answers: does a 64-edge tile pay 2x MMA time?

    python benchmarks/uma_fused/probe_m64_rate.py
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
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def rate_kernel(mma: cute.TiledMma, mOut: cute.Tensor, a_l: cute.ComposedLayout, b_l: cute.ComposedLayout,
                M: cutlass.Constexpr, N: cutlass.Constexpr, iters: cutlass.Int32, two_acc: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    st = smem.allocate(Storage)
    sB = smem.allocate_tensor(F16, b_l.outer, 128, b_l.inner)
    bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
    tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, barrier_for_retrieve=bar)
    tmem.allocate(512)
    one = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    g128 = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
    acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=g128,
        barrier_storage=st.acc_mbar.data_ptr()).make_participants()
    tmem.wait_for_alloc()
    tptr = tmem.retrieve_ptr(F32)
    lC = mma.make_fragment_C(mma.partition_shape_C((M, N))).layout
    acc0 = cute.make_tensor(tptr + 192, lC)
    fz = mma.make_fragment_A(cute.make_tensor(tptr, a_l.outer))[None, None, None, 0]
    tA = cute.make_tensor(cute.recast_ptr(tptr, dtype=fz.element_type), fz.layout)
    acc1 = cute.make_tensor(tptr + (16 << 16), lC)
    tB = mma.make_fragment_B(sB)
    if warp_idx == 0:
        acc_empty = acc_prod.acquire_and_advance()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        for it in cutlass.range(iters, unroll=1):
            for kb in cutlass.range_constexpr(K // 16):
                cute.gemm(mma, acc0, tA[(None, None, kb)], tB[(None, None, kb, 0)], acc0)
                mma.set(tcgen05.Field.ACCUMULATE, True)
                if cutlass.const_expr(two_acc):
                    cute.gemm(mma, acc1, tA[(None, None, kb)], tB[(None, None, kb, 0)], acc1)
        acc_empty.commit()
    acc_full = acc_cons.wait_and_advance()
    acc_full.release()
    tmem.relinquish_alloc_permit()
    bar.arrive_and_wait()
    tmem.free(tptr, 512)


@cute.jit
def rate_host(out: cute.Tensor, M: cutlass.Constexpr, N: cutlass.Constexpr, iters: cutlass.Int32,
              two_acc: cutlass.Constexpr, nctas: cutlass.Int32):
    Km = tcgen05.OperandMajorMode.K
    mma = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(F16, F32, (M, N, 16), tcgen05.CtaGroup.ONE,
                                                   tcgen05.OperandSource.TMEM, Km, Km))
    a_l = sm100_utils.make_smem_layout_a(mma, (M, N, K), F16, 1)
    b_l = sm100_utils.make_smem_layout_b(mma, (M, N, K), F16, 1)
    rate_kernel(mma, out, a_l, b_l, M, N, iters, two_acc).launch(grid=(nctas, 1, 1), block=(128, 1, 1))


def main():
    out = torch.zeros(1, device="cuda")
    o = from_dlpack(out)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    iters = 20000
    import sys
    cfgs = ((128, 256, False), (128, 128, False), (128, 64, False))
    for M, N, two in cfgs[int(sys.argv[1]) if len(sys.argv) > 1 else 0:]:
        fn = cute.compile(rate_host, o, M, N, iters, two, nsm)
        fn(o, iters, nsm)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(o, iters, nsm)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e)
        n_mma = iters * (K // 16) * (2 if two else 1)
        flop = 2.0 * M * N * 16 * n_mma * nsm
        print(f"M={M:3d} N={N} two_acc={two}: {ms:.3f} ms, {ms * 1e6 / n_mma:.2f} ns/MMA (per SM), "
              f"{flop / ms / 1e9:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
