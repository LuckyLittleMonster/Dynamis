"""MTS (r-RESPA) feasibility study: UMA-s-1p2 full model + cheap fast models. Units eV, A, amu, fs."""
import time
import numpy as np
import torch
from ase.io import read

ACC = 9.648533212e-3          # eV/(A amu) -> A/fs^2
KB = 8.617333262e-5           # eV/K
XYZ = "/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines/ch4_2k_splited.xyz"
dev = torch.device("cuda")


class System:
    def __init__(self, path=XYZ):
        at = read(path)
        self.atoms = at
        self.N = len(at)
        self.z = torch.tensor(at.get_atomic_numbers(), device=dev)
        self.m = torch.tensor(at.get_masses(), dtype=torch.float64, device=dev)
        self.L = float(at.cell.array[0, 0])
        self.cell = torch.tensor(at.cell.array, dtype=torch.float32, device=dev)[None]
        x = torch.tensor(at.get_positions(), dtype=torch.float64, device=dev)
        self.x0 = x - torch.floor(x / self.L) * self.L      # wrapped start; integrator never re-wraps
        self._topology()

    def mic(self, d):
        return d - self.L * torch.round(d / self.L)

    def _topology(self):
        x = self.x0
        z = self.z
        C = torch.nonzero(z == 6).flatten(); H = torch.nonzero(z == 1).flatten(); O = torch.nonzero(z == 8).flatten()
        dHC = self.mic(x[H][:, None] - x[C][None]).norm(dim=-1)
        hc = C[dHC.argmin(1)]
        dOO = self.mic(x[O][:, None] - x[O][None]).norm(dim=-1); dOO.fill_diagonal_(1e9)
        oo = O[dOO.argmin(1)]
        mol = torch.full((self.N,), -1, device=dev, dtype=torch.long)
        mol[C] = torch.arange(len(C), device=dev); mol[H] = mol[hc]
        keep = O < oo
        nm = len(C)
        mol[O[keep]] = nm + torch.arange(int(keep.sum()), device=dev); mol[oo[keep]] = mol[O[keep]]
        assert (mol >= 0).all()
        self.mol = mol
        self.bCH = torch.stack([hc, H], 1)                  # 888 C-H bonds
        self.bOO = torch.stack([O[keep], oo[keep]], 1)      # 444 O=O
        # H-C-H angles: for each C, its 4 H's
        Hs = H[torch.argsort(hc[...] * 10**6 + H)]          # grouped by carbon
        hc_sorted = hc[torch.argsort(hc * 10**6 + H)]
        Hs = Hs.view(-1, 4); Cs = hc_sorted.view(-1, 4)[:, 0]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        self.aHCH = torch.cat([torch.stack([Hs[:, a], Cs, Hs[:, b]], 1) for a, b in pairs])   # 1332 angles
        print(f"topology: {len(C)} CH4, {int(keep.sum())} O2, max C-H {dHC.min(1).values.max():.3f} A, "
              f"O-O {dOO.min(1).values.mean():.3f} A")

    def bond_lengths(self, x):
        dch = self.mic(x[self.bCH[:, 1]] - x[self.bCH[:, 0]]).norm(dim=-1)
        doo = self.mic(x[self.bOO[:, 1]] - x[self.bOO[:, 0]]).norm(dim=-1)
        return dch, doo

    def angles(self, x):
        a = self.mic(x[self.aHCH[:, 0]] - x[self.aHCH[:, 1]]); b = self.mic(x[self.aHCH[:, 2]] - x[self.aHCH[:, 1]])
        c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
        return torch.acos(c.clamp(-1 + 1e-12, 1 - 1e-12))

    def maxwell(self, T, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        v = torch.randn(self.N, 3, generator=g, device=dev, dtype=torch.float64) * torch.sqrt(KB * T * ACC / self.m)[:, None]
        v = self.remove_com(v)
        return v * (T / self.temp(v)) ** 0.5

    def remove_com(self, v):
        return v - (self.m[:, None] * v).sum(0) / self.m.sum()

    def ke(self, v):
        return 0.5 * (self.m[:, None] * v * v).sum() / ACC

    def temp(self, v):
        return float(2 * self.ke(v) / ((3 * self.N - 3) * KB))


class UMA:
    """uma-s-1p2 TF32 via fairchem predict, external graph. full(): radius graph (6 A) rebuilt each call;
    mol(): edges restricted to atoms of the same molecule (fixed topology + fixed cell offsets)."""

    def __init__(self, sysm, compile_=False, cutoff=6.0, spin=None):
        import os
        self.spin = int(os.environ.get('MTS_SPIN', '1')) if spin is None else spin
        from fairchem.core import pretrained_mlip
        from fairchem.core.units.mlip_unit import InferenceSettings
        tf32 = os.environ.get("MTS_TF32", "1") == "1"
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        st = InferenceSettings(tf32=tf32, merge_mole=True, compile=compile_, activation_checkpointing=False,
                               external_graph_gen=True)
        self.pred = pretrained_mlip.get_predict_unit("uma-s-1p2", inference_settings=st, device="cuda")
        self.s = sysm; self.cutoff = cutoff
        ei, off = self.graph(sysm.x0)
        self._predict(sysm.x0.float(), ei, off, cpu=True)   # fairchem lazy init (MoLE merge) on CPU data
        same = sysm.mol[ei[0]] == sysm.mol[ei[1]]
        self.mol_ei, self.mol_off = ei[:, same].contiguous(), off[same].contiguous()
        print(f"full graph {ei.shape[1]} edges, molecular graph {self.mol_ei.shape[1]} edges "
              f"({ei.shape[1] / self.mol_ei.shape[1]:.1f}x fewer)")
        self.nfull = 0; self.nmol = 0

    def graph(self, x):
        from dynamis_state import radius_graph_pbc_cuda
        s = self.s
        xw = (x - torch.floor(x / s.L) * s.L).float()
        with torch.no_grad():
            ei, co, _ = radius_graph_pbc_cuda(
                data=type("D", (object,), {"pos": xw, "cell": s.cell, "natoms": [s.N],
                                           "pbc": torch.tensor([[True] * 3], device=dev)})(),
                radius=self.cutoff, max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
        return ei, co   # fairchem: vec = pos[ei0] - pos[ei1] + off@cell  -> +co (NOT -co, see NOTES_MTS)

    def _predict(self, pos32, ei, off, cpu=False):
        from fairchem.core.datasets.atomic_data import AtomicData
        s = self.s; n = s.N
        lng = dict(dtype=torch.long, device=dev)
        d = AtomicData(pos32, s.z, s.cell, torch.tensor([[True] * 3], device=dev), torch.tensor([n], **lng), ei, off,
                       torch.tensor([ei.shape[1]], **lng), torch.zeros(1, **lng), torch.full((1,), self.spin, **lng),
                       torch.zeros(n, **lng), torch.zeros(n, **lng), dataset=["omol"])
        if cpu:
            d = d.to("cpu")
        o = self.pred.predict(d, undo_element_references=False)
        return float(o["energy"].double().sum()), o["forces"].detach().double()

    def full(self, x):
        self.nfull += 1
        xw = x - torch.floor(x / self.s.L) * self.s.L
        ei, off = self.graph(xw)
        return self._predict(xw.float(), ei, off)

    def mol(self, x):
        self.nmol += 1
        return self._predict(x.float(), self.mol_ei, self.mol_off)


class Bonded:
    """Model B: polynomial bonds (C-H, O-O) in (r - r_ref) up to order `bo` + polynomial H-C-H angles up to `ao`.
    Energy linear in params -> fitted by force matching (least squares)."""
    REF = {"CH": 1.09, "OO": 1.21, "HCH": 1.9106}

    def __init__(self, sysm, bo=2, ao=2):
        self.s = sysm; self.bo = bo; self.ao = ao
        self.p = None; self.n = 0

    def features(self, x):
        """phi_k(x) for k in params; returns list of scalar energies terms (linear basis)."""
        s = self.s
        dch, doo = s.bond_lengths(x); th = s.angles(x)
        phis = []
        for r, ref in ((dch, self.REF["CH"]), (doo, self.REF["OO"])):
            for k in range(1, self.bo + 1):
                phis.append(((r - ref) ** k).sum())
        for k in range(1, self.ao + 1):
            phis.append(((th - self.REF["HCH"]) ** k).sum())
        return phis

    def feature_grads(self, x):
        x = x.detach().clone().requires_grad_(True)
        phis = self.features(x)
        return torch.stack([torch.autograd.grad(p, x, retain_graph=True)[0] for p in phis])  # [P, N, 3]

    def fit(self, xs, Fs):
        A = []; b = []
        for x, F in zip(xs, Fs):
            G = self.feature_grads(x)                 # E = p.phi  -> F = -p.G
            A.append(-G.reshape(G.shape[0], -1).T); b.append(F.reshape(-1))
        A = torch.cat(A); b = torch.cat(b)
        sol = torch.linalg.lstsq(A.cpu(), b.cpu()[:, None]).solution.flatten()
        self.p = sol.to(dev)
        res = b - A @ self.p
        print(f"bonded fit params {self.p.cpu().numpy()}, captured force variance {1 - res.var() / b.var():.4f}")
        return self.p

    def __call__(self, x):
        self.n += 1
        xg = x.detach().clone().requires_grad_(True)
        phis = self.features(xg)
        E = sum(pi * ph for pi, ph in zip(self.p, phis))
        (g,) = torch.autograd.grad(E, xg)
        return float(E), -g


def respa(sysm, full, fast, x, v, dt, K, n_outer, sample_every_fs=12.0, diag=None, log=None):
    """r-RESPA (Tuckerman): slow half-kick(K dt/2) -> K velocity-Verlet steps with F_fast -> slow half-kick.
    fast=None -> plain velocity Verlet with dt (K must be 1). Conserved energy = E_full + KE at outer steps."""
    m = sysm.m[:, None]
    a = ACC / m
    x = x.clone(); v = v.clone()
    E, Ff_full = full(x)
    if fast is not None:
        _, Ffast = fast(x)
        Fs = Ff_full - Ffast
    else:
        Ffast = None; Fs = Ff_full
    rec = dict(t=[], Epot=[], KE=[], T=[], dch=[], doo=[], snap_t=[], snap_x=[], snap_v=[], vout=[])
    E0 = E
    t = 0.0
    Dt = K * dt
    snap_k = int(round(sample_every_fs * 4))

    def record_outer():
        ke = float(sysm.ke(v))
        rec["t"].append(t); rec["Epot"].append(E); rec["KE"].append(ke)
        rec["vout"].append(v.float())
        if int(round(t * 4)) % snap_k == 0:
            rec["snap_t"].append(t); rec["snap_x"].append(x.float().cpu()); rec["snap_v"].append(v.float().cpu())

    def record_inner():
        dch, doo = sysm.bond_lengths(x)
        rec["dch"].append(dch.float()); rec["doo"].append(doo.float())

    record_outer(); record_inner()
    t0 = time.time()
    for it in range(n_outer):
        v += 0.5 * Dt * Fs * a
        if fast is None:
            x += Dt * v
            t += Dt
        else:
            for k in range(K):
                v += 0.5 * dt * Ffast * a
                x += dt * v
                _, Ffast = fast(x)
                v += 0.5 * dt * Ffast * a
                t += dt
                if k < K - 1:
                    record_inner()
        E, Ff_full = full(x)
        Fs = Ff_full - Ffast if fast is not None else Ff_full
        v += 0.5 * Dt * Fs * a
        record_outer(); record_inner()
        if diag is not None:
            diag(x, Ff_full)
        if log and (it + 1) % max(1, n_outer // 10) == 0:
            Etot = rec["Epot"][-1] + rec["KE"][-1]
            print(f"  t={t:7.1f} fs  T={2 * rec['KE'][-1] / ((3 * sysm.N - 3) * KB):6.1f} K  "
                  f"dEtot={(Etot - rec['Epot'][0] - rec['KE'][0]) / sysm.N * 1e3:+8.4f} meV/atom  "
                  f"wall {time.time() - t0:6.1f}s", flush=True)
            if not np.isfinite(Etot) or abs(Etot - rec['Epot'][0] - rec['KE'][0]) / sysm.N > 1.0:
                print("  UNSTABLE -> stop"); rec["unstable"] = True; break
    rec["wall"] = time.time() - t0
    rec["x"] = x; rec["v"] = v
    return rec


def langevin(sysm, full, x, v, dt, gamma, T, nsteps, seed=0, collect_every=0):
    """BAOAB Langevin with the full model (equilibration). Returns x, v and optional (x, F) snapshots."""
    g = torch.Generator(device=dev).manual_seed(seed)
    m = sysm.m[:, None]; a = ACC / m
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(1 - c1 ** 2)
    sig = torch.sqrt(KB * T * ACC / m)
    E, F = full(x)
    snaps = []
    for i in range(nsteps):
        v += 0.5 * dt * F * a
        x += 0.5 * dt * v
        v = c1 * v + c2 * sig * torch.randn(v.shape, generator=g, device=dev, dtype=torch.float64)
        x += 0.5 * dt * v
        E, F = full(x)
        v += 0.5 * dt * F * a
        if (i + 1) % 100 == 0:
            print(f"  equil step {i + 1}: T={sysm.temp(v):6.1f} K  Epot={E / sysm.N:.5f} eV/atom", flush=True)
        if collect_every and (i + 1) % collect_every == 0:
            snaps.append((x.clone(), F.clone()))
    return x, sysm.remove_com(v), snaps
