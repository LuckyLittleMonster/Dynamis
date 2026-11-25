"""s12: S1 -> S2 software pipelining over tile chunks on two streams (no new kernel): S1 of chunk c+1 runs
concurrently with the S2 GEMMs of chunk c; dh lives in a ring of NB chunk buffers (L2-sized) instead of [Ep, 1408].
Compares with the plain S1 ; S2 sequence (timing, bitwise of dDinv / da vs plain).
    TILE_LOCAL=1 python benchmarks/uma_fused/probe_s12_overlap.py --capture $UMA_CAP16K --chunk 64 --nb 3
"""
import argparse
import ctypes
import os
import statistics
import sys

import torch

os.environ.setdefault("S1M_DHP", "1")
sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import prepare  # noqa: E402
from test_split_bwd import forward_saves, timeit  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
import dynamis_model.nnp.uma_fused.split_s1_mma as s1m  # noqa: E402
from dynamis_model.nnp.uma_fused.split_s1 import S1Weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--chunk", type=int, action="append", default=[])   # tiles per chunk
    ap.add_argument("--nb", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True, save=False)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    x = L["x"].to(dev).float().contiguous()
    N = x.shape[0]
    torch.manual_seed(0)
    dOut = torch.randn(N, 9, w.C, device=dev)
    perm = inp["_perm"].to(dev)
    orig = perm.to(torch.int32).contiguous()
    sz, sg = forward_saves(inp, x, w, Ep)
    W16 = s1m.dh_perm_weights([w.W0.half().contiguous(), w.W1.half().contiguous(), w.W2.half().contiguous()])
    s1w = S1Weights(w, dev)
    dinv, tgt = inp["dinv"].contiguous(), inp["tgt"].contiguous()
    assert dinv.shape[0] == Ep and tgt.numel() == Ep, (dinv.shape, Ep)
    lib = s1m._lib(True)
    T = Ep // 128
    da = [torch.empty(Ep, n, device=dev, dtype=torch.float16) for n in (768, 1024, 512)]

    def s2(dhx, r0, r1):
        torch.mm(dhx[:, :640], W16[0], out=da[0][r0:r1])
        torch.mm(dhx[:, 640:1152], W16[1], out=da[1][r0:r1])
        torch.mm(dhx[:, 1152:], W16[2], out=da[2][r0:r1])

    def plain():
        dh, dd = s1m.s1_mma(s1w, sz, sg, dinv, tgt, dOut, orig, E)
        s2(dh, 0, Ep)
        return dd

    def launch(t0, t1, dhbuf, ddinv, Wt, ct):
        r0, r1 = t0 * 128, t1 * 128
        ptr = lambda t, off: ctypes.c_void_p(t.data_ptr() + off * t.element_size())
        lib.s1m_launch(ptr(sz, t0 * 128 * 1152), ptr(sg, t0 * 128 * 256), ptr(dinv, r0 * 81), ptr(tgt, r0),
                       ptr(orig, r0), ptr(Wt, 0), ptr(ct, 0), ptr(dhbuf, 0), ptr(ddinv, 0),
                       ctypes.c_int(r1 - r0), ctypes.c_int(N), ctypes.c_void_p(None),
                       ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))

    side = torch.cuda.Stream()

    def make_piped(C, NB):
        ring = [torch.empty(C * 128, 1408, device=dev, dtype=torch.float16) for _ in range(NB)]
        chunks = [(t, min(T, t + C)) for t in range(0, T, C)]

        def piped():
            main = torch.cuda.current_stream()
            Wt, ct = s1m._s0_wt_lb_pad_p(s1w, dOut)
            ddinv = torch.zeros(E, 81, device=dev, dtype=torch.float32)
            ready = [torch.cuda.Event() for _ in chunks]
            free = [torch.cuda.Event() for _ in chunks]
            side.wait_stream(main)
            for c, (t0, t1) in enumerate(chunks):
                if c >= NB:
                    main.wait_event(free[c - NB])
                launch(t0, t1, ring[c % NB], ddinv, Wt, ct)
                ready[c].record(main)
                with torch.cuda.stream(side):
                    side.wait_event(ready[c])
                    s2(ring[c % NB][: (t1 - t0) * 128], t0 * 128, t1 * 128)
                    free[c].record(side)
            main.wait_stream(side)
            return ddinv
        return piped

    dd0 = plain().clone()
    da0 = [d.clone() for d in da]
    cfgs = [("plain", plain)] + [(f"piped C={C} NB={args.nb}", make_piped(C, args.nb)) for C in args.chunk]
    for name, f in cfgs[1:]:
        for d in da:
            d.zero_()
        dd = f()
        torch.cuda.synchronize()
        dd2 = f().clone()
        torch.cuda.synchronize()
        ok_dd = torch.equal(dd, dd0) and torch.equal(dd2, dd0)
        ok_da = [torch.equal(a, b) for a, b in zip(da, da0)]
        rel = max(((a.float() - b.float()).norm() / b.float().norm()).item() for a, b in zip(da, da0))
        print(f"[{name}] dDinv bitwise == plain: {ok_dd}; da bitwise == plain: {ok_da} (max rel {rel:.2e})", flush=True)
    if args.graph:
        gcfgs = []
        for n, f in cfgs:
            f(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            g.replay(); torch.cuda.synchronize()
            gcfgs.append((n + " [graph]", g.replay))
        cfgs = cfgs + gcfgs
    ts = {n: [] for n, _ in cfgs}
    for _ in range(args.rounds):
        for n, f in cfgs:
            ts[n].append(timeit(f))
    for n, _ in cfgs:
        print(f"[{n}] S1+S2 median {statistics.median(ts[n]):.3f} (min {min(ts[n]):.3f})", flush=True)


if __name__ == "__main__":
    main()
