"""GPU tile packing vs host pack_node_tiles (agent B, NOTES_B.md).

    python benchmarks/uma_fused/test_gpu_pack.py --capture $UMA_CAP2K [--capture2 $UMA_CAP16K]
Checks perm / slot / tile_nodes identical to the host version (window 32), times both, reports the tile fill
for look-ahead windows 0 / 8 / 32.
"""
import argparse
import os
import time

import torch

from dynamis_model.nnp.uma_fused.fused_block import pack_node_tiles
from dynamis_model.nnp.uma_fused.gpu_pack import pack_node_tiles_gpu


def run(cap):
    ei = torch.load(os.path.join(cap, "graph.pt"))["edge_index"].cuda()
    tgt = ei[1]
    E = tgt.numel()
    t0 = time.perf_counter()
    p, s, tn = pack_node_tiles(tgt)
    th = time.perf_counter() - t0
    T = tn.shape[0]
    cap_t = int(T * 1.15) + 1
    pg, sg, tg, c = pack_node_tiles_gpu(tgt, cap_t)
    torch.cuda.synchronize()
    c = c.cpu().tolist()
    same = (c[0] == T and torch.equal(pg[: T * 128].cpu(), p) and torch.equal(sg[: T * 128].cpu(), s)
            and torch.equal(tg[:T].cpu(), tn) and bool((pg[T * 128:] == -1).all()) and bool((tg[T:] == -1).all()))
    print(f"{cap}: E={E} host tiles {T} ({th * 1e3:.0f} ms)  gpu counts {c}  identical: {same}")
    for w in (-1, 0, 8, 16, 32):
        for _ in range(2):
            pack_node_tiles_gpu(tgt, cap_t, window=w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 10
        for _ in range(n):
            out = pack_node_tiles_gpu(tgt, cap_t, window=w)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        nt = int(out[3][0])
        print(f"  window {w:2d}: tiles {nt}  fill {E / (nt * 128) * 100:.2f} %  gpu pack {dt * 1e3:.3f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", nargs="+", required=True)
    for c in ap.parse_args().capture:
        run(c)
