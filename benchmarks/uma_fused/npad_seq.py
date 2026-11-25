"""Atom-count padding of the whole-predict CUDA graph (NOTES_NPAD.md).

(1) padded (N -> N_cap ghost atoms, E -> E_cap) vs unpadded predict on the same system (ungraphed fused, no padding);
(2) a sequence of systems with varying N (remove / re-add units of 1 C + 4 H + 4 O, which keeps the reduced composition
    fairchem's merged MOLE checks) through ONE GraphedPredict: per-predict times, re-captures, forces vs fairchem.

    RAD_FOLD=1 python benchmarks/uma_fused/npad_seq.py --system ch4_2k_splited [--deterministic]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import e2e_forces as EF  # noqa: E402


def subset(data, keep):
    from dynamis_state import radius_graph_pbc_cuda
    from fairchem.core.datasets.atomic_data import AtomicData
    keep = torch.as_tensor(keep, device=data.pos.device)
    n = keep.numel()
    pos = data.pos[keep].contiguous()
    with torch.no_grad():
        ei, off, _ = radius_graph_pbc_cuda(data=type("Data", (object,), {
            "pos": pos, "cell": data.cell, "natoms": [n], "pbc": data.pbc})(), radius=6.0,
            max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
    lng = dict(dtype=torch.long, device=pos.device)
    return AtomicData(pos, data.atomic_numbers[keep].contiguous(), data.cell, data.pbc, torch.tensor([n], **lng), ei,
                      off, torch.tensor([ei.shape[1]], **lng), data.charge.clone(), data.spin.clone(),
                      torch.zeros(n, **lng), torch.zeros(n, **lng), dataset=list(data.dataset))


def units(data, k_max):
    """k_max removal units, each 1 C + its nearest (minimum image) unused atoms of every other element in the system's
    ratio (ch4_*_splited: C:H:O = 1:4:4 -> 1 C + 4 H + 4 O), so the reduced composition (merged MOLE) is unchanged"""
    from ase import Atoms
    z = data.atomic_numbers.cpu().numpy()
    at = Atoms(numbers=z, positions=data.pos.cpu().numpy(), cell=data.cell[0].cpu().numpy(), pbc=True)
    C = np.where(z == 6)[0]
    els, cnt = np.unique(z, return_counts=True)
    ratio = {int(e): int(c) // len(C) for e, c in zip(els, cnt) if e != 6}
    assert all(c == ratio[int(e)] * len(C) for e, c in zip(els, cnt) if e != 6), "composition not a multiple of C"
    used = np.zeros(len(z), bool)
    out = []
    for c in C[np.linspace(0, len(C) - 1, k_max).astype(int)]:
        u = [c]
        for e, r in ratio.items():
            idx = np.where(z == e)[0]
            d = at.get_distances(c, idx, mic=True)
            d[used[idx]] = np.inf
            u.extend(idx[np.argsort(d)[:r]])
        u = np.array(u)
        used[u] = True
        out.append(u)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--pad", type=float, default=1.01)
    ap.add_argument("--pad-atoms", type=float, default=1.02)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seq", default="10,7,12,9,10,6,11,8,0,3",
                    help="units (1 C + 4 H + 4 O) removed per system; the first sets N_cap")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--no-fairchem", action="store_true")
    ap.add_argument("--skip-ungraphed", action="store_true")
    args = ap.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from dynamis_model.nnp.uma_fused.fused_block import set_topology_epoch
    from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict

    seq = [int(s) for s in args.seq.split(",")]
    pred1, full = EF.load(args.system, True)
    EF.patch(pred1, use_op=True, path="v3", cuda_graph="cap")
    U = units(full, max(seq))
    N0 = full.pos.shape[0]

    def system(k):
        rm = np.concatenate(U[:k]) if k else np.zeros(0, int)
        keep = np.setdiff1d(np.arange(N0), rm)
        return subset(full, keep)

    rel = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm()).item()  # noqa: E731
    systems = [system(k) for k in seq]

    # (1) padded vs unpadded on the first system
    d0 = systems[0]
    set_topology_epoch(0)
    def seeded(fn, *a):
        torch.manual_seed(0)
        o = fn(*a)
        return o["energy"].detach().clone(), o["forces"].detach().clone()
    ref = [seeded(pred1.predict, (full if args.skip_ungraphed else d0).clone()) for _ in range(3)]
    (e_u, f_u), (e_u2, f_u2) = ref[1], ref[2]
    print(f"[1] system k={seq[0]}: N={d0.pos.shape[0]} E={d0.edge_index.shape[1]}")
    print(f"[1] ungraphed unpadded run-to-run: forces bitwise {torch.equal(f_u, f_u2)} rel {rel(f_u2, f_u):.2e}  "
          f"energy diff {abs(e_u2.item() - e_u.item()):.3e}")
    gp = GraphedPredict(pred1, pad=args.pad, pad_atoms=args.pad_atoms or None)
    set_topology_epoch(1)
    o = gp(d0)
    print(f"[1] N_cap={gp.N_cap} E_cap={gp.E_cap} captures={gp.ncapture} timings {gp.timings}")
    res = [seeded(gp, d0) for _ in range(4)]
    e_p, f_p = res[-1]
    assert f_p.shape == f_u.shape
    print(f"[1] padded graphed run-to-run: forces bitwise {torch.equal(res[-2][1], f_p)} energy bitwise {torch.equal(res[-2][0], e_p)}")
    print(f"[1] padded graphed vs unpadded ungraphed: forces bitwise {torch.equal(f_p, f_u)}  rel {rel(f_p, f_u):.2e}  "
          f"max abs {(f_p - f_u).abs().max().item():.3e}  energy {e_p.item():.9f} vs {e_u.item():.9f} "
          f"(diff {abs(e_p.item() - e_u.item()):.3e}, bitwise {torch.equal(e_p, e_u)})")

    # ghost leakage test: change every ghost row (Z 1 -> 8, positions random) at the same shapes; real outputs must not move
    N = d0.pos.shape[0]
    print(f"[1] ghost forces exactly 0: {bool((gp.out['forces'][N:] == 0).all())}  (ghost rows {gp.N_cap - N})")
    with torch.no_grad():
        gp.inputs["atomic_numbers"][N:] = 8
        gp.inputs["pos"][N:] = 50 * torch.rand_like(gp.inputs["pos"][N:])
    e_g, f_g = seeded(gp, d0)
    print(f"[1] ghosts changed (Z=8, random pos): real forces bitwise {torch.equal(f_g, f_p)} energy bitwise "
          f"{torch.equal(e_g, e_p)} (max abs {(f_g - f_p).abs().max().item():.3e})")
    gp._filled_N = None     # restore the ghost rows at the next call

    # (2) sequence through the same GraphedPredict
    print(f"[2] seq (units removed): {seq}")
    for i, (k, d) in enumerate(zip(seq, systems)):
        set_topology_epoch(10 + i)
        nc0 = gp.ncapture
        torch.cuda.synchronize()
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            o = gp(d)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        e1, f1 = o["energy"].detach().clone(), o["forces"].detach().clone()
        recap = gp.ncapture - nc0
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(args.iters):
            o = gp(d)
        torch.cuda.synchronize()
        steady = (time.perf_counter() - t) / args.iters * 1e3
        msg = (f"[2] k={k:2d} N={d.pos.shape[0]} E={d.edge_index.shape[1]} N_cap={gp.N_cap} E_cap={gp.E_cap} "
               f"recaptures={recap} 1st/2nd/3rd {ts[0]:.1f}/{ts[1]:.1f}/{ts[2]:.1f} ms steady {steady:.2f} ms")
        if recap:
            msg += f" (recapture {gp.timings})"
        if not args.no_fairchem:
            if i == 0:
                pref, _ = EF.load(args.system, True)
            r = pref.predict(d.clone())
            e0, f0 = r["energy"].detach(), r["forces"].detach()
            msg += (f" | vs fairchem: forces rel {rel(f1, f0):.2e} max abs {(f1 - f0).abs().max().item():.2e}"
                    f" energy diff {abs(e1.item() - e0.item()):.2e} eV")
        print(msg, flush=True)
    print(f"total captures {gp.ncapture}")


if __name__ == "__main__":
    main()
