"""Run-to-run determinism probe for Dynamis UMAModel (single GPU, W = 1). NOTES_DET.md.

    python benchmarks/uma_fused/det/det_probe.py --system ch4_2k_mixed --mode graph --calls 4 --out a.npz
    python benchmarks/uma_fused/det/det_probe.py --cmp a.npz b.npz

Saves per call: energy, forces (eV/A), sha of the edge_index / cell_offsets the radius graph returned.
--det 1: torch.use_deterministic_algorithms(True); --det warn: same with warn_only=True (lists the offending ops).
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def sha(t):
    return hashlib.sha1(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:12]


def cmp(a, b):
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    for k in range(min(len(A["E"]), len(B["E"]))):
        fa, fb = A["F"][k], B["F"][k]
        rel = np.linalg.norm(fa - fb) / np.linalg.norm(fb)
        print(f"call {k}: E {A['E'][k]:.6f} vs {B['E'][k]:.6f} dE {A['E'][k]-B['E'][k]:+.3e}  F rel {rel:.3e} "
              f"max {np.abs(fa-fb).max():.2e} bitwise {np.array_equal(fa, fb)}  graph {A['G'][k]} {B['G'][k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_mixed")
    ap.add_argument("--mode", default="graph", choices=("stock", "fused", "graph"))
    ap.add_argument("--eager", action="store_true", help="compile=False")
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--det", default="0", choices=("0", "1", "warn"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cmp", nargs=2, default=None)
    ap.add_argument("--within", action="store_true", help="print in-process call-to-call comparison")
    ap.add_argument("--hooks", action="store_true", help="eager/non-graph: forward hooks on every backbone module, "
                    "compare outputs of call 1 vs call 2 in execution order")
    ap.add_argument("--hook-depth", type=int, default=3)
    args = ap.parse_args()
    if args.cmp:
        cmp(*args.cmp)
        return
    if args.det != "0":
        torch.use_deterministic_algorithms(True, warn_only=(args.det == "warn"))
    import dynamis_md as DM
    import dynamis_model.nnp.uma as U
    graphs = []
    rg0 = U.radius_graph_pbc_cuda

    def rg(*a, **k):
        r = rg0(*a, **k)
        graphs.append(sha(r[0]) + "/" + sha(r[1]))
        return r
    U.radius_graph_pbc_cuda = rg
    spy_log = []
    if os.environ.get("DET_SPY_EDE", "0") == "1":
        import dynamis_model.nnp.uma_fused.ede_fused as EF
        f0 = EF.edge_degree_scatter_fused

        def spy(x, radial_output, wigner_inv, scatter_target, *a):
            out = f0(x, radial_output, wigner_inv, scatter_target, *a)
            spy_log.append("ede x %s rad %s wig %s tgt %s out %s" % tuple(sha(t) for t in (x, radial_output, wigner_inv, scatter_target, out)))
            return out
        EF.edge_degree_scatter_fused = spy
    model = DM.make_model(args.mode != "stock", not args.eager, graph=args.mode == "graph")
    sim = DM.make_sim(model, args.system, 0.5, os.environ.get("TMPDIR", "/tmp") + f"/det_{os.getpid()}")
    state = sim.state._state
    K = DM_K()
    rec = None
    if args.hooks:
        rec = []
        bb = model.predictor.model.module.backbone if hasattr(model.predictor.model, "module") else None

        def install(root, prefix):
            for name, m in root.named_modules():
                if name.count(".") >= args.hook_depth:
                    continue
                def hk(mod, inp, out, _n=prefix + name):
                    if rec is not None and rec_on[0]:
                        t = out if torch.is_tensor(out) else (out[0] if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]) else
                             (next((v for v in out.values() if torch.is_tensor(v)), None) if isinstance(out, dict) else None))
                        if t is not None:
                            rec.append((_n, t.detach().clone()))
                m.register_forward_hook(hk)
        rec_on = [False]
    Es, Fs = [], []
    recs = []
    for c in range(args.calls):
        if rec is not None:
            if c == 1:
                install(model.predictor.model.module, "")
            rec.clear(); rec_on[0] = c >= 1
        t = time.time()
        e, f = model(state)
        torch.cuda.synchronize()
        Es.append(float(e.sum().item() / K))
        Fs.append((f / K).double().cpu().numpy())
        print(f"call {c}: {time.time()-t:.2f} s E {Es[-1]:.6f} graph {graphs[-1]}", flush=True)
        for l_ in spy_log:
            print("  spy", l_)
        spy_log.clear()
        if rec is not None and c >= 1:
            recs.append(list(rec))
    if rec is not None and len(recs) >= 2:
        first = None
        for (n1, a), (n2, b) in zip(recs[0], recs[1]):
            assert n1 == n2
            if a.shape != b.shape:
                print(f"hook {n1}: shape {tuple(a.shape)} vs {tuple(b.shape)}"); continue
            same = torch.equal(a, b)
            if a.is_floating_point():
                d = (a.double() - b.double()).norm() / max(b.double().norm(), 1e-30)
                print(f"hook {n1:60s} {str(tuple(a.shape)):22s} {a.dtype} bitwise {same} rel {float(d):.3e}")
            else:
                print(f"hook {n1:60s} {str(tuple(a.shape)):22s} {a.dtype} bitwise {same}")
            if not same and first is None:
                first = n1
        print("FIRST NON-BITWISE:", first, f"(of {len(recs[0])} hooked outputs)")
    if args.within:
        for c in range(1, args.calls):
            rel = np.linalg.norm(Fs[c] - Fs[0]) / np.linalg.norm(Fs[0])
            print(f"within: call {c} vs 0: dE {Es[c]-Es[0]:+.3e} F rel {rel:.3e} bitwise {np.array_equal(Fs[c], Fs[0])}")
    if args.out:
        np.savez(args.out, E=np.array(Es), F=np.stack(Fs), G=np.array(graphs[-args.calls:]))
    sys.stdout.flush()
    os._exit(0)


def DM_K():
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as K
    return K


if __name__ == "__main__":
    main()
