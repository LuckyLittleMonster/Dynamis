"""Baseline to beat: fairchem umas_fast_gpu Edgewise block, one layer, single GPU.

Times ``blocks[i].edge_wise`` of uma-s-1p2 on captured real inputs
(capture_edge_block.py), TF32 on:
  fwd      : forward only (no autograd graph)
  fwd+bwd  : forward + backward w.r.t. x, radial, wigner, wigner_inv_env
             (everything force evaluation needs; weights are frozen)
in eager mode and under torch.compile.

Usage:
    python benchmarks/uma_fused/bench_baseline.py --capture $SCRATCH/uma_capture
"""

import argparse
import os

import torch

from fairchem.core import pretrained_mlip
from fairchem.core.units.mlip_unit import InferenceSettings


def timeit(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    settings = InferenceSettings(tf32=True, merge_mole=True, compile=False,
                                 activation_checkpointing=False, external_graph_gen=True)
    pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=settings,
                                            device="cuda")
    # trigger merge + backend preparation with a tiny dummy system
    import profile_uma_breakdown as P  # noqa: E402
    pred.predict(P.load_data("ch4_1k_splited", 6.0).to("cpu"))
    ew = pred.model.module.backbone.blocks[args.layer].edge_wise

    g = torch.load(os.path.join(args.capture, "graph.pt"))
    L = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    ei = g["edge_index"].to(dev)
    x = L["x"].to(dev)
    rad = L["radial"].to(dev)
    W = g["wigner"].to(dev)
    Wi = g["wigner_inv_env"].to(dev)
    N, E = x.shape[0], ei.shape[1]

    def call(x_, r_, w_, wi_):
        return ew(x_, r_, ei, w_, wi_, N, scatter_target=ei[1])

    xg, rg, wg, wig = (t.clone().requires_grad_(True) for t in (x, rad, W, Wi))
    gout = torch.randn(N, 9, x.shape[2], device=dev)

    def fwd():
        with torch.no_grad():
            return call(x, rad, W, Wi)

    def fwd_bwd(fn=call):
        out = fn(xg, rg, wg, wig)
        torch.autograd.grad(out, (xg, rg, wg, wig), gout)

    print(f"layer {args.layer}: N={N} E={E} C={x.shape[2]} (TF32 on)")
    res = {}
    res["eager fwd"] = timeit(fwd)
    res["eager fwd+bwd"] = timeit(fwd_bwd)
    comp = torch.compile(call, dynamic=False)
    torch.cuda.reset_peak_memory_stats()

    def cfwd():
        with torch.no_grad():
            return comp(x, rad, W, Wi)

    res["compiled fwd"] = timeit(cfwd)
    res["compiled fwd+bwd"] = timeit(lambda: fwd_bwd(comp))
    for k, v in res.items():
        print(f"  {k:<18s} {v:8.2f} ms")
    print(f"  peak mem (compiled fwd+bwd) {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
