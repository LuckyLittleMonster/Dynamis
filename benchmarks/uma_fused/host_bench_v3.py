"""Host-overhead microbenchmark of FusedEdgeBlockV3 (agent B, NOTES_B.md).

    python benchmarks/uma_fused/host_bench_v3.py --capture $UMA_CAP2K [--layer 1] [--prof] [--new-ei]

Times blk.fwd_impl / blk.bwd_impl host time (perf_counter, no sync inside the loop) vs GPU time
(CUDA events) over --iters calls. --new-ei: a fresh edge_index tensor per call (as fairchem predict
does with data.clone()), which exercises the topology cache path. --prof: cProfile top entries.
"""
import argparse
import cProfile
import os
import pstats
import time

import torch

import dynamis_model.nnp.uma_fused.reference as R
from dynamis_model.nnp.uma_fused.fused_block_v3 import FusedEdgeBlockV3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--new-ei", action="store_true")
    ap.add_argument("--graph", default="none", choices=("none", "static", "cap"))
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="after timing: drop this fraction of edges (E changes, grouping kept), time the first call "
                         "after the neighbour-list change and check vs the eager path on the new graph")
    ap.add_argument("--epoch", action="store_true")
    args = ap.parse_args()
    if args.epoch:
        from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
        set_topology_epoch(0)
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    ei = g["edge_index"].to(dev)
    x, wg, wi, rad = [t.to(dev).float().contiguous() for t in (L["x"], g["wigner"], g["wigner_inv_env"], L["radial"])]
    mode = {"none": False, "static": True, "cap": "cap"}[args.graph]
    blk = FusedEdgeBlockV3(w, dev, cuda_graph=mode)
    torch.manual_seed(0)
    dout = torch.randn(x.shape[0], 9, x.shape[2], device=dev)

    def call():
        e = ei.clone() if args.new_ei else ei
        out, st = blk.fwd_impl(blk, x, e, wg, wi, rad)
        grads = blk.bwd_impl(blk, st, dout)
        return out, grads

    blk0 = FusedEdgeBlockV3(w, dev, cuda_graph=False)
    o0, st0 = blk0.fwd_impl(blk0, x, ei, wg, wi, rad)
    ref0 = (o0.clone(), tuple(t.clone() for t in blk0.bwd_impl(blk0, st0, dout)))
    ref = call()
    ref = (ref[0].clone(), tuple(t.clone() for t in ref[1]))
    torch.cuda.synchronize()
    print("bitwise == eager path:", torch.equal(ref[0], ref0[0]) and all(torch.equal(a, b) for a, b in zip(ref[1], ref0[1])))
    for nm, a, b in zip(("out", "dx", "dD", "dDinv", "drad"), (ref[0],) + ref[1], (ref0[0],) + ref0[1]):
        if not torch.equal(a, b):
            dd = (a - b).abs()
            print(f"  {nm}: max |diff| {dd.max().item():.3e}  rel {(dd.norm() / b.norm()).item():.2e}  "
                  f"rows differing {int((dd.view(dd.shape[0], -1).amax(1) > 0).sum())} / {dd.shape[0]}  shapes {tuple(a.shape)} {tuple(b.shape)}")
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        o = call()
    t1 = time.perf_counter()
    e.record()
    torch.cuda.synchronize()
    print(f"E={ei.shape[1]} fwd+bwd: host enqueue {(t1 - t0) / args.iters * 1e3:.3f} ms/call, "
          f"wall {s.elapsed_time(e) / args.iters:.3f} ms/call")
    same = torch.equal(o[0], ref[0]) and all(torch.equal(a, b) for a, b in zip(o[1], ref[1]))
    print("bitwise reproducible:", same)
    # GPU-only time: one big queue after a long host head start is not possible here; use the profiler-free
    # estimate = wall when host enqueue < wall
    if args.perturb > 0:
        gen = torch.Generator(device="cpu").manual_seed(1)
        keep = (torch.rand(ei.shape[1], generator=gen) >= args.perturb).to(dev)
        ei2 = ei[:, keep].contiguous()
        wg2, wi2, rad2 = wg[keep].contiguous(), wi[keep].contiguous(), rad[keep].contiguous()
        torch.cuda.synchronize()
        for k in range(3):
            t0 = time.perf_counter()
            o2, st2 = blk.fwd_impl(blk, x, ei2 if k == 0 else ei2.clone(), wg2, wi2, rad2)
            gr2 = blk.bwd_impl(blk, st2, dout)
            torch.cuda.synchronize()
            print(f"perturbed graph E={ei2.shape[1]}: call {k} after the change {(time.perf_counter() - t0) * 1e3:.1f} ms"
                  + ("  (fresh edge_index tensor: GPU re-pack)" if k else ""))
        o2, gr2 = o2.clone(), tuple(t.clone() for t in gr2)
        blkE = FusedEdgeBlockV3(w, dev, cuda_graph=False)
        oE, stE = blkE.fwd_impl(blkE, x, ei2, wg2, wi2, rad2)
        grE = blkE.bwd_impl(blkE, stE, dout)
        print("perturbed: bitwise == eager path:", torch.equal(o2, oE) and all(torch.equal(a, b) for a, b in zip(gr2, grE)),
              " max |diff| out", (o2 - oE).abs().max().item())
    if args.prof:
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(args.iters):
            call()
        pr.disable()
        torch.cuda.synchronize()
        pstats.Stats(pr).sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main()
