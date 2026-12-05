"""NOTES_DET2.md: fresh-process determinism probe with per-stage backward stash (edge_block DET2_STASH).
python benchmarks/uma_fused/det2/probe2.py --system ch4_2k_mixed --calls 3 --out logs/det2/r/x.npz
Saves E/F per call + sha of every stashed backward tensor (padding rows masked) + small tensors in full."""
import argparse, hashlib, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("DYNAMIS_DET2_STASH", "1")


def sha(t):
    return hashlib.sha1(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_mixed")
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--mode", default="graph", choices=("fused", "graph", "stock"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", default="dout,dx,x,dh_out,ddinv,dD")
    args = ap.parse_args()
    if os.environ.get("DET2_DETALG", "0") != "0":
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("deterministic algorithms on, fill_uninitialized_memory",
              torch.utils.deterministic.fill_uninitialized_memory)
    if os.environ.get("DET2_BLAS"):
        torch.backends.cuda.preferred_blas_library(os.environ["DET2_BLAS"])
        print("blas", torch.backends.cuda.preferred_blas_library())
    EXT = {}
    WIN = os.environ.get("DET2_WIN", "")      # "<modprefix>:<line0>:<line1>[,...]"
    wins = [(w.split(":")[0], int(w.split(":")[1]), int(w.split(":")[2])) for w in WIN.split(",")] if WIN else []

    def record(fr, key, ts):
        fn = os.path.basename(fr.f_code.co_filename)
        if wins and not any(fn.startswith(m) and l0 <= fr.f_lineno <= l1 for m, l0, l1 in wins):
            return
        ts = [t for t in ts if torch.is_tensor(t)]
        cap = torch.cuda.is_current_stream_capturing()
        if key in EXT and len(EXT[key]) == len(ts) and all(b.shape == t.shape and b.dtype == t.dtype for b, t in zip(EXT[key], ts)):
            for b, t in zip(EXT[key], ts):
                b.copy_(t)
        elif not cap:
            EXT[key] = [t.clone() for t in ts]
        else:
            EXT[key] = [t.clone() for t in ts]
            print("DET2 clone during capture", key)
    if os.environ.get("DET2_EXTERN", "0") == "1":
        from torch._inductor.select_algorithm import extern_kernels as EK
        for nm in ("mm", "bmm", "addmm"):
            f0 = getattr(EK, nm)

            def wrap(*a, _f0=f0, _nm=nm, **k):
                r = _f0(*a, **k)
                fr = sys._getframe(1)
                key = f"{os.path.basename(fr.f_code.co_filename)[:10]}:{fr.f_lineno:06d}:{_nm}"
                o = k.get("out", r)
                record(fr, key, list(a) + [o])
                return r
            setattr(EK, nm, wrap)
    KMOD = tuple(x for x in os.environ.get("DET2_KMOD", "").split(",") if x)
    if KMOD:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        r0 = CachingAutotuner.run

        def krun(self, *a, **k):
            fr = sys._getframe(1)
            if os.environ.get("DET2_PRE", "0") == "1" and os.path.basename(fr.f_code.co_filename).startswith(KMOD):
                record(fr, f"{os.path.basename(fr.f_code.co_filename)[:10]}:{fr.f_lineno:06d}:kpre", list(a))
            r = r0(self, *a, **k)
            fr = sys._getframe(1)
            fn = os.path.basename(fr.f_code.co_filename)
            if fn.startswith(KMOD):
                key = f"{fn[:10]}:{fr.f_lineno:06d}:k"
                record(fr, key, list(a))
            return r
        CachingAutotuner.run = krun
    import dynamis_md as DM
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as K
    model = DM.make_model(args.mode != "stock", True, graph=args.mode == "graph")
    sim = DM.make_sim(model, args.system, 0.5, os.environ.get("TMPDIR", "/tmp") + f"/det2_{os.getpid()}")
    state = sim.state._state
    Es, Fs = [], []
    for c in range(args.calls):
        t = time.time()
        e, f = model(state)
        torch.cuda.synchronize()
        Es.append(float(e.sum().item() / K)); Fs.append((f / K).double().cpu().numpy())
        print(f"call {c}: {time.time()-t:.2f} s E {Es[-1]:.6f}", flush=True)
    out = dict(E=np.array(Es), F=np.stack(Fs))
    try:
        from dynamis_model.nnp.uma_fused import edge_block as EB
        S = EB.DET2_STASH
    except Exception:
        S = {}
    N = Fs[-1].shape[0]
    full = set(args.full.split(","))
    names = []
    for (b, k), t in sorted(S.items()):
        orig = S.get((b, "orig"))
        tt = t
        if k in ("s1_dh", "da0", "da1", "da2", "drad16", "sz_rm", "sg_rm") and orig is not None:
            tt = t[orig >= 0]
        elif k in ("dD", "ddinv", "dh_out", "s1_ddinv"):
            E = int(S[(b, "orig")].max()) + 1 if (b, "orig") in S else t.shape[0]
            tt = t[:E]
        elif k in ("x", "dout", "dx"):
            tt = t[:N]
        h = sha(tt)
        out[f"sha_{b}_{k}"] = np.array(h)
        names.append(f"{b}_{k}")
        if k in full:
            out[f"t_{b}_{k}"] = tt.detach().float().cpu().numpy()
        print(f"stash {b} {k:10s} {str(tuple(tt.shape)):20s} {h}")
    out["names"] = np.array(names)
    ek = sorted(EXT)
    out["ext_keys"] = np.array(ek)
    for kk in ek:
        out["ext_" + kk] = np.array([sha(t) for t in EXT[kk]])
        out["extshape_" + kk] = np.array([str(tuple(t.shape)) for t in EXT[kk]])
    try:
        from torch._inductor.codecache import PyCodeCache
        mods = [getattr(m, "__file__", "?") for m in PyCodeCache.modules] if hasattr(PyCodeCache, "modules") else \
            [getattr(m, "__file__", "?") for m in PyCodeCache.modules_no_attr.values()] if hasattr(PyCodeCache, "modules_no_attr") else []
        if not mods:
            mods = [v.__file__ for v in getattr(PyCodeCache, "cache", {}).values() if hasattr(v, "__file__")]
        out["pycode"] = np.array(mods)
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        kin = []
        for m in PyCodeCache.modules:
            for nm, v in sorted(vars(m).items()):
                if isinstance(v, CachingAutotuner):
                    try:
                        ls = list(getattr(v, "launchers", None) or [])
                        cfg = [str(getattr(l, "config", "?")) for l in ls]
                        cf = getattr(v, "configs", None)
                        info = getattr(v, "autotune_cache_info", None)
                        kin.append(f"{os.path.basename(getattr(m, '__file__', '?'))[:10]}|{nm}|ncfg={len(cf) if cf is not None else -1}|nl={len(ls)}|{cfg}|{info}")
                    except Exception as ex:
                        kin.append(f"{nm}|err {ex}")
        out["kinfo"] = np.array(kin)
        print("kernels", len(kin))
        print("pycode modules", len(mods))
    except Exception as ex:
        print("pycode err", ex)
    np.savez(args.out, **out)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
