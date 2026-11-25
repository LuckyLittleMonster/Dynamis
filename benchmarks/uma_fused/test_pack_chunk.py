"""Chunked greedy tile packer (gpu_pack, DYNAMIS_UMA_PACK_CHUNK) vs the single-warp greedy. NOTES_OVH.md.

    python benchmarks/uma_fused/test_pack_chunk.py <xyz> [<xyz> ...]
"""
import sys
import time

import torch

import dynamis_model.nnp.uma_fused.gpu_pack as GP
from dynamis_state import radius_graph_pbc_cuda


def edges(path):
    from ase.io import read
    at = read(path)
    pos = torch.tensor(at.get_positions(), dtype=torch.float32, device="cuda")
    cell = torch.tensor(at.cell.array, dtype=torch.float32, device="cuda")[None]
    pbc = torch.tensor([[True] * 3], device="cuda")
    ei, _, _ = radius_graph_pbc_cuda(data=type("D", (object,), {"pos": pos, "cell": cell, "natoms": [pos.shape[0]],
                                     "pbc": pbc})(), radius=6.0, max_num_neighbors_threshold=0,
                                     enforce_max_neighbors_strictly=False)
    return ei, pos.shape[0]


def check(tgt, perm, slot, tn, counts):
    T = int(counts[0])
    E = tgt.numel()
    p = perm[: T * 128]
    real = p[p >= 0]
    ok = real.numel() == E and torch.equal(torch.sort(real)[0], torch.arange(E, device=p.device))
    # every slot's edges belong to the slot's node
    pt = p.view(T, 128)
    st = slot[: T * 128].view(T, 128).long()
    node = torch.gather(tn[:T].long(), 1, st)
    m = pt >= 0
    ok &= bool((tgt[pt[m]] == node[m]).all())
    return ok, T


def main():
    for path in sys.argv[1:]:
        ei, N = edges(path)
        tgt = ei[1]
        E = tgt.numel()
        res = {}
        for chunk in (0, 128, 256, 512, 1024, 2048):
            GP.PACK_CHUNK = chunk
            out = GP.pack_node_tiles_gpu(tgt, N + 1, seg_cap=N)
            torch.cuda.synchronize()
            ok, T = check(tgt, *out)
            ts = []
            for _ in range(20):
                torch.cuda.synchronize()
                t = time.perf_counter()
                GP.pack_node_tiles_gpu(tgt, N + 1, seg_cap=N)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1e3)
            ts.sort()
            res[chunk] = T
            print(f"{path.split('/')[-1]}: N {N} E {E} chunk {chunk:5d}: tiles {T} (fill {E / (T * 128):.4f}, "
                  f"+{T - res[0]} vs single) valid {ok}  pack {ts[len(ts) // 2]:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
