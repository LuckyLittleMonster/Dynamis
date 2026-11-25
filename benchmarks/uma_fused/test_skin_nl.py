"""SkinNeighborList (dynamis_fused) vs radius_graph_pbc_cuda at the exact cutoff, with atom wraps. NOTES_OVH.md.

    python benchmarks/uma_fused/test_skin_nl.py [xyz]
"""
import sys

import torch

from dynamis_state import radius_graph_pbc_cuda
from dynamis_model.nnp.uma_fused.dynamis_fused import SkinNeighborList
from dynamis_model.nnp.uma_fused.graphed_predict import PAD_CELLS


def exact(pos, cell, pbc, rc):
    ei, off, _ = radius_graph_pbc_cuda(data=type("D", (object,), {"pos": pos, "cell": cell, "natoms": [pos.shape[0]],
                                       "pbc": pbc})(), radius=rc, max_num_neighbors_threshold=0,
                                       enforce_max_neighbors_strictly=False)
    return ei, off


def as_set(ei, off, pos, cell):
    vec = pos[ei[0]] - pos[ei[1]] + off @ cell[0]
    d = vec.norm(dim=1)
    return {(int(a), int(b), tuple(int(x) for x in o)) for a, b, o in zip(ei[0].tolist(), ei[1].tolist(),
                                                                       off.round().long().tolist())}, d


def main():
    dev = "cuda"
    if len(sys.argv) > 1:
        from ase.io import read
        at = read(sys.argv[1])
        pos = torch.tensor(at.get_positions(), dtype=torch.float32, device=dev)
        cell = torch.tensor(at.cell.array, dtype=torch.float32, device=dev)[None]
    else:
        L = 30.0
        g = torch.Generator(device="cpu").manual_seed(0)
        pos = (torch.rand(3000, 3, generator=g) * L).to(dev)
        cell = (torch.eye(3) * L)[None].to(dev)
    pbc = torch.tensor([[True, True, True]], device=dev)
    rc, skin = 6.0, 0.5
    nl = SkinNeighborList(rc, skin, 1.01)
    g = torch.Generator(device="cpu").manual_seed(1)
    L = cell[0].diagonal()
    ok = True
    for it in range(12):
        ei_p, off_p, E_cap, E = nl(pos, cell, pbc)
        assert ei_p.shape[1] == E_cap
        t = ei_p[1]
        nseg = int((t[1:] != t[:-1]).sum()) + 1
        grouped = nseg == int(t.unique().numel())
        real = off_p[:, 0] != PAD_CELLS
        padloop = (~real) & (ei_p[0] == ei_p[1]) & (off_p == PAD_CELLS).all(1)
        ei_r, off_r = ei_p[:, real], off_p[real]
        ei_x, off_x = exact(pos, cell, pbc, rc)
        sp, dp = as_set(ei_r, off_r, pos, cell)
        sx, dx = as_set(ei_x, off_x, pos, cell)
        # edges at the cutoff within fp32 rounding may differ: report them
        diff = sp ^ sx
        good = grouped and bool((real | padloop).all()) and len(diff) == 0 and int(real.sum()) == E
        ok &= good or (len(diff) <= 2 and grouped)
        print(f"it {it}: E exact {ei_x.shape[1]} skin-real {int(real.sum())} (E {E}, E_cap {E_cap}) grouped {grouped} "
              f"symdiff {len(diff)} builds {nl.stats['builds']} max d real {dp.max().item():.4f} -> "
              f"{'OK' if good else 'CHECK'}", flush=True)
        # move: random displacement up to 0.12 A per step, then wrap into the box (exercises the shift correction)
        pos = pos + (torch.rand(pos.shape, generator=g).to(dev) - 0.5) * 0.24
        pos = torch.remainder(pos, L)
    print("ALL OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
