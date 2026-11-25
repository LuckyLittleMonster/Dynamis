"""agent A: fused edge_degree_embedding scatter vs fairchem's formula (fp64 reference), timing vs fairchem fp32.

    python benchmarks/uma_fused/test_ede_fused.py --capture $UMA_CAP2K
"""
import argparse
import os
import time

import torch

from dynamis_model.nnp.uma_fused.ede_fused import edge_degree_scatter_fused


def fairchem_ede(x, radial, winv, tgt, rescale):
    r = radial.reshape(-1, 3, x.shape[2])
    e = torch.bmm(winv[:, :, [0, 2, 6]], r).to(x.dtype)
    return x.index_add(0, tgt, e / rescale)


def tm(f, n=20):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--no-ref", action="store_true")
    args = ap.parse_args()
    dev = "cuda"
    g = torch.load(os.path.join(args.capture, "graph.pt"))
    ei = g["edge_index"].to(dev)
    tgt = ei[1].contiguous()
    print("tgt sorted:", bool((tgt[1:] >= tgt[:-1]).all()))
    N = int(tgt.max()) + 1
    E = tgt.numel()
    C = 128
    torch.manual_seed(0)
    winv = g["wigner_inv_env"].to(dev).float().reshape(E, 9, 9)
    radial = torch.randn(E, 3 * C, device=dev)
    x = torch.randn(N, 9, C, device=dev)
    rescale = 5.0
    leaves = [t.clone().requires_grad_(True) for t in (x, radial, winv)]
    y = edge_degree_scatter_fused(leaves[0], leaves[1], leaves[2], tgt, 3, C, rescale)
    gy = torch.randn_like(y)
    gr = torch.autograd.grad(y, leaves, gy)
    y2 = edge_degree_scatter_fused(leaves[0], leaves[1], leaves[2], tgt, 3, C, rescale)
    gr2 = torch.autograd.grad(y2, leaves, gy)
    print("bitwise repro:", torch.equal(y, y2) and all(torch.equal(a, b) for a, b in zip(gr, gr2)))
    rel = lambda p, q: ((p.double() - q).norm() / q.norm()).item()  # noqa: E731
    if not args.no_ref:
        rl = [t.detach().double().clone().requires_grad_(True) for t in (x, radial, winv)]
        yr = fairchem_ede(rl[0], rl[1], rl[2], tgt, rescale)
        grr = torch.autograd.grad(yr, rl, gy.double())
        fl = [t.clone().requires_grad_(True) for t in (x, radial, winv)]
        yf = fairchem_ede(fl[0], fl[1], fl[2], tgt, rescale)
        grf = torch.autograd.grad(yf, fl, gy)
        for name, a, b, r in (("y", y, yf, yr), ("dx", gr[0], grf[0], grr[0]), ("dradial", gr[1], grf[1], grr[1]),
                              ("dwinv", gr[2], grf[2], grr[2])):
            print(f"{name:8s} fused vs fp64 {rel(a, r):.2e}   fairchem fp32 vs fp64 {rel(b, r):.2e}")
    for name, fn in (("fused", edge_degree_scatter_fused), ("fairchem", fairchem_ede)):
        torch.backends.cuda.matmul.allow_tf32 = True

        def fwd():
            return fn(leaves[0], leaves[1], leaves[2], tgt, 3, C, rescale) if name == "fused" else \
                fn(leaves[0], leaves[1], leaves[2], tgt, rescale)

        def fb():
            out = fwd()
            return torch.autograd.grad(out, leaves, gy)
        print(f"{name:8s} fwd {tm(lambda: fwd().detach()):.3f} ms   fwd+bwd {tm(fb):.3f} ms")


if __name__ == "__main__":
    main()
