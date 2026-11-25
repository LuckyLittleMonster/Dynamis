import sys, glob, os, numpy as np, torch
R = "/mnt/home/hqin1/git/Dynamis-wt/mts/mts_study/runs/"
N = 1998
CM = 33356.4   # 1/fs -> cm^-1
cost = {"full": float(os.environ.get("C_FULL", 60.0)), "A": float(os.environ.get("C_A", 55.0)),
        "B2": float(os.environ.get("C_B", 0.5)), "B4": float(os.environ.get("C_B", 0.5)), "vv": 0.0}

def spec_peak(series, dt, lo, hi):
    s = series.double() - series.double().mean(0)
    P = (torch.fft.rfft(s, dim=0).abs() ** 2).mean(1)
    f = torch.fft.rfftfreq(s.shape[0], d=dt) * CM
    m = (f > lo) & (f < hi)
    return float(f[m][P[m].argmax()])

def load(name):
    return torch.load(R + name + ".pt", weights_only=False)

ref = load(sys.argv[1] if len(sys.argv) > 1 else "ref05")
rv = {el: (ref["vacf"][el] / ref["vacf"][el][0]).numpy() for el in (1, 6, 8)}
def obs(r):
    t = np.array(r["t"]); E = (np.array(r["Epot"]) + np.array(r["KE"])) / N * 1e3
    E -= E[0]
    p = np.polyfit(t / 1000, E, 1) if len(t) > 3 else [np.nan, 0]
    fl = np.std(E - np.polyval(p, t / 1000))
    T = np.mean(np.array(r["KE"])) * 2 / ((3 * N - 3) * 8.617333262e-5)
    dts = r["dt"] if r["method"] != "vv" else r["dt"] * r["K"]
    ch = r["dch"]; oo = r["doo"]
    pk_ch = spec_peak(ch, dts, 2000, 4000) if ch.shape[0] > 20 else np.nan
    pk_oo = spec_peak(oo, dts, 1000, 2000) if oo.shape[0] > 20 else np.nan
    # VACF error vs reference at common lags (normalized)
    step = int(round(r["vacf_dt"] / ref["vacf_dt"]))
    err = []
    for el in (1, 6, 8):
        a = (r["vacf"][el] / r["vacf"][el][0]).numpy()
        if step == 0:
            a = a[::int(round(ref["vacf_dt"] / r["vacf_dt"]))]; step = 1
        b = rv[el][::step][:len(a)]; a = a[:len(b)]
        err.append(np.sqrt(np.mean((a - b) ** 2)))
    rt = {round(a, 3): b for a, b in zip(ref["snap_t"], ref["snap_x"])}
    dev_ = {}
    for a, b in zip(r["snap_t"], r["snap_x"]):
        a = round(a, 3)
        if a in (24.0, 48.0, 96.0, 192.0) and a in rt:
            dev_[a] = float((b - rt[a]).pow(2).sum(-1).mean().sqrt())
    return dict(dev=dev_, drift=p[0], fluct=fl, T=T, ch=(float(ch.mean()), float(ch.std())), oo=(float(oo.mean()), float(oo.std())),
                pk_ch=pk_ch, pk_oo=pk_oo, vacf_err=err, tmax=t[-1], unstable=r.get("unstable", False))

ref_cost = 1 / ref["dt"] * cost["full"]   # per fs
print(f"costs (ms/eval): {cost}; reference cost {ref_cost:.1f} ms/fs")
print(f"{'run':10s} {'meth':4s} {'dt':>5s} {'K':>2s} {'Dt':>4s} {'cost/ref':>8s} {'drift':>9s} {'fluct':>7s} {'T':>6s} "
      f"{'<CH>':>7s} {'sdCH':>7s} {'<OO>':>7s} {'sdOO':>7s} {'nuCH':>6s} {'nuOO':>6s} {'vacfErr H/C/O':>18s} t_end")
names = sys.argv[2:] if len(sys.argv) > 2 else sorted(os.path.basename(p)[:-3] for p in glob.glob(R + "*.pt")
                                                     if not os.path.basename(p).startswith("equil"))
for nm in names:
    r = load(nm)
    o = obs(r)
    m = r["method"]; dt = r["dt"]; K = r["K"]
    c = (cost["full"] / (dt * K) + (cost[m] / dt if m != "vv" else 0)) / ref_cost
    print(f"{nm:10s} {m:4s} {dt:5.2f} {K:2d} {dt*K:4.1f} {c:8.3f} {o['drift']:+9.4f} {o['fluct']:7.4f} {o['T']:6.1f} "
          f"{o['ch'][0]:7.4f} {o['ch'][1]:7.4f} {o['oo'][0]:7.4f} {o['oo'][1]:7.4f} {o['pk_ch']:6.0f} {o['pk_oo']:6.0f} "
          f"{'/'.join('%.3f' % e for e in o['vacf_err']):>18s} {o['tmax']:.0f}{' UNSTABLE' if o['unstable'] else ''}  rmsd@24/48/96/192fs {'/'.join('%.3f' % o['dev'].get(k, float('nan')) for k in (24.0, 48.0, 96.0, 192.0))}")
print("drift meV/atom/ps, fluct meV/atom (std of detrended Etot at outer steps), bonds A, nu cm^-1 (bond-length spectrum peak)")

if "diagF" in ref:
    D = ref["diagF"].double()        # [T, 4, N, 3]
    dt = ref["dt"]
    z = torch.tensor(__import__("ase.io", fromlist=["read"]).read(
        "/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines/ch4_2k_splited.xyz").get_atomic_numbers())
    f = torch.fft.rfftfreq(D.shape[0], d=dt) * CM
    print("\nsmoothness of slow forces along the reference trajectory (dt 0.5 fs):")
    for i, lab in enumerate(["F_full", "F_full-F_A", "F_full-F_B2", "F_full-F_B4"]):
        line = f"  {lab:12s}"
        for el, en in ((1, "H"), (6, "C"), (8, "O")):
            X = D[:, i][:, z == el].reshape(D.shape[0], -1)
            rms = float(X.pow(2).mean().sqrt())
            Xc = X - X.mean(0)
            P = (torch.fft.rfft(Xc, dim=0).abs() ** 2).mean(1)
            fr1 = float(P[f > 1000].sum() / P.sum()); fr2 = float(P[f > 2500].sum() / P.sum())
            pk = float(f[1:][P[1:].argmax()])
            ac = torch.stack([(Xc[:Xc.shape[0] - l] * Xc[l:]).mean() for l in range(80)]); ac = ac / ac[0]
            tau = float(np.argmax(ac.numpy() < 0.5)) * dt if (ac < 0.5).any() else float("inf")
            line += f" | {en}: rms {rms:.3f} eV/A, P>1000cm-1 {fr1:.2f}, P>2500 {fr2:.2f}, peak {pk:.0f}, t1/2 {tau:.1f} fs"
        print(line)
