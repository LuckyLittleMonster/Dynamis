"""Fused forward with save_act=True, then edge_block_backward_saved in packed tile order;
compare with the fp64 hand/autograd backward and time it (fp32 + TF32).

    TILE_LOCAL=1 python benchmarks/uma_fused/test_bwd_saved.py --capture $SCRATCH/uma_capture [--max-edges N]
"""
import argparse
import os
import sys
import time

import torch
import cutlass.cute as cute

sys.path.insert(0, os.path.dirname(__file__))
from test_block_fwd import ORDER, cu, ilv_alloc, ilv_rows, prepare  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd import block_fwd_host  # noqa: E402
from dynamis_model.nnp.uma_fused.reference_bwd import (  # noqa: E402
    edge_block_backward_reference, edge_block_backward_saved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--no-ref", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    inp, _, _, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=True, save=False)
    # saved buffers (prepare(save=True) also builds an fp64 forward; not needed here)
    w_h = torch.load(os.path.join(args.capture, f"layer{args.layer}.pt"))
    H, C = w_h["H"], w_h["C"]
    inp.update(save_z=ilv_alloc(Ep, 9 * H, torch.float16, dev),
               save_g=ilv_alloc(Ep, 2 * H, torch.float16, dev),
               save_v=torch.zeros(Ep, 9 * C, device=dev, dtype=torch.float16))
    a = tuple(cu(inp[k]) for k in ORDER) + (torch.cuda.get_device_properties(0).multi_processor_count,)
    fn = cute.compile(block_fwd_host, *a, 0, True)
    fn(*a)
    torch.cuda.synchronize()

    w = R.EdgeBlockWeights(H=H, C=C, **{k: v.to(dev) for k, v in w_h["weights"].items()})
    x = w_h["x"].to(dev)
    torch.manual_seed(0)
    dOut = torch.randn(x.shape[0], 9, C, device=dev)
    perm = inp["_perm"].to(dev)
    valid = perm >= 0
    src, tgt = inp["src"].long(), inp["tgt"].long()
    Dp, Dip, rp = inp["d"], inp["dinv"], inp["r"]

    def run():
        return edge_block_backward_saved(x, src, tgt, Dp, Dip, rp, w, dOut,
                                         ilv_rows(inp["save_z"]), ilv_rows(inp["save_g"]), inp["save_v"])
    got = run()
    torch.cuda.synchronize()
    if not args.no_ref:
        g = torch.load(os.path.join(args.capture, "graph.pt"))
        ei = g["edge_index"].to(dev)
        D, Di, rad = g["wigner"].to(dev), g["wigner_inv_env"].to(dev), w_h["radial"].to(dev)
        if args.max_edges:
            ei, D, Di, rad = ei[:, :args.max_edges], D[:args.max_edges], Di[:args.max_edges], rad[:args.max_edges]
        ref = edge_block_backward_reference(x.double(), ei, D.double(), Di.double(), rad.double(),
                                            w.to(torch.float64), dOut.double())
        pv = perm[valid]
        for name, gt, rf, per_edge in zip(("dx", "dD", "dDinv", "dradial"), got, ref, (False, True, True, True)):
            if per_edge:
                gt, rf = gt.reshape(Ep, -1)[valid], rf.reshape(E, -1)[pv]
            print(f"{name:8s} rel err vs fp64: {((gt.double() - rf).norm() / rf.norm()).item():.2e}")
        del ref
    for _ in range(2):
        run()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    print(f"E={E} tiles={Ep // 128}: backward from saved activations (torch, fp32+TF32): "
          f"{(time.time() - t0) / 5 * 1e3:.2f} ms   peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
