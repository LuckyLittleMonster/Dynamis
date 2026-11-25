"""s12: interference probe for a fused S1+S2 kernel. Runs S1 production restricted to 8 (or 12) warps/SM
(`S1M_SMPAD`, `S1M_ABL=4` = no dh stores, compute kept) CONCURRENTLY with a persistent 'GEMM-side stream' kernel
that per 128-edge tile reads the 2.3 MB weight set from L2 (the per-tile W re-stream of a 1-CTA fused design) and
writes the tile's 590 KB of da to HBM (Triton, 1 program / SM, LSU loads -> pessimistic issue cost).
If S1(8w) || stream ~= max(S1(8w), stream) the fused kernel's roles can overlap; if ~= sum they cannot.
    TILE_LOCAL=1 S1M_DHP=1 S1M_ABL=4 S1M_SMPAD=61440 python benchmarks/uma_fused/probe_s12_corun.py --capture $UMA_CAP16K
"""
import argparse
import os
import statistics
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import prepare  # noqa: E402
from test_split_bwd import forward_saves, timeit  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
import dynamis_model.nnp.uma_fused.split_s1_mma as s1m  # noqa: E402
from dynamis_model.nnp.uma_fused.split_s1 import S1Weights  # noqa: E402


@triton.jit
def gstream(W, DA, n_tiles, WN: tl.constexpr, DAN: tl.constexpr, BLK: tl.constexpr, WFRAC: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLK)
    for t in range(pid, n_tiles, nprog):
        acc = tl.zeros([BLK], dtype=tl.float32)
        for k in range(0, WN // WFRAC, BLK):
            acc += tl.load(W + k + offs).to(tl.float32)
        v = acc.to(tl.float16)
        base = DA + t.to(tl.int64) * DAN
        for k in range(0, DAN, BLK):
            tl.store(base + k + offs, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--nprog", type=int, default=152)
    ap.add_argument("--nw", type=int, default=4)
    ap.add_argument("--wfrac", type=int, default=1)   # 2: half the W bytes (2-CTA / SO(2) dedup)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, 0, no_ref=True, save=False)
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    x = L["x"].to(dev).float().contiguous()
    N = x.shape[0]
    torch.manual_seed(0)
    dOut = torch.randn(N, 9, w.C, device=dev)
    orig = inp["_perm"].to(dev).to(torch.int32).contiguous()
    sz, sg = forward_saves(inp, x, w, Ep)
    s1w = S1Weights(w, dev)
    s1w.dh_perm = True
    T = Ep // 128
    WN = 640 * 768 + 512 * 1024 + 256 * 512          # 2.29 MB FP16 per tile
    DAN = 128 * 2304
    Wb = torch.randn(WN, device=dev).half()
    da = torch.empty(T * DAN, device=dev, dtype=torch.float16)
    BLK = 4096

    def s1():
        return s1m.s1_mma(s1w, sz, sg, inp["dinv"], inp["tgt"], dOut, orig, E)

    def gs():
        gstream[(args.nprog,)](Wb, da, T, WN=WN, DAN=DAN, BLK=BLK, WFRAC=args.wfrac, num_warps=args.nw)

    side = torch.cuda.Stream()

    def both():
        main = torch.cuda.current_stream()
        Wt, ct = s1m._s0_wt_lb_pad_p(s1w, dOut)      # S0 first (as in the fused design: separate)
        side.wait_stream(main)
        s1()
        with torch.cuda.stream(side):
            gs()
        main.wait_stream(side)

    def seq():
        s1(); gs()

    for f in (s1, gs, both, seq):
        f()
    torch.cuda.synchronize()
    graphs = {}
    for n, f in (("S1 (env cfg)", s1), ("G-stream", gs), ("S1 || G-stream", both), ("S1 ; G-stream", seq)):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        graphs[n] = g
    ts = {n: [] for n in graphs}
    for _ in range(args.rounds):
        for n, g in graphs.items():
            ts[n].append(timeit(g.replay))
    env = " ".join(f"{k}={v}" for k, v in os.environ.items() if k.startswith("S1M_"))
    for n in graphs:
        print(f"[{env} nprog {args.nprog} nw {args.nw} wfrac {args.wfrac}] {n}: median {statistics.median(ts[n]):.3f} "
              f"(min {min(ts[n]):.3f})", flush=True)


if __name__ == "__main__":
    main()
