"""Fused UMA-s edge block forward (cute_block_fwd.py) vs fairchem, on captured real data.

    python benchmarks/uma_fused/test_block_fwd.py --capture $SCRATCH/uma_capture [--layer 1] [--max-edges N]

Compares node messages with fairchem's Edgewise output (fp32, captured) and
with the fp64 reference, checks bitwise reproducibility and times the kernel.
"""

import argparse
import os
import sys
import time

import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

sys.path.insert(0, os.path.dirname(__file__))
from test_cute_m1_tc import node_tiles  # noqa: E402

import dynamis_model.nnp.uma_fused.reference as R  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_m1_kouter import w_col_perm  # noqa: E402
from dynamis_model.nnp.uma_fused.cute_block_fwd_v3d import block_fwd_host  # noqa: E402
from dynamis_model.nnp.uma_fused import cute_block_fwd_v3d as _fwd_mod  # noqa: E402
W_KB_FWD = getattr(_fwd_mod, "W_KB", 16)
FWD2 = bool(os.environ.get("FWD2"))
if FWD2:  # 2-CTA kernel
    from dynamis_model.nnp.uma_fused.cute_block_fwd2 import block_fwd2_host as block_fwd_host  # noqa: E402,F811


def cu(t):
    return from_dlpack(t, assumed_align=16)


def node_tiles_packed(tgt, max_edges=128, max_slots=7):
    """Like node_tiles, but bin-packs whole target segments (largest first, then the
    largest that still fits) to raise tile fill; node order inside the output is free."""
    import bisect
    t = tgt.cpu()
    E = t.numel()
    brk = torch.nonzero(t[1:] != t[:-1]).flatten() + 1
    starts = torch.cat([torch.tensor([0]), brk]).tolist()
    ends = starts[1:] + [E]
    segs = sorted(zip([e - s for s, e in zip(starts, ends)], starts, ends))  # ascending length
    lens = [x[0] for x in segs]
    assert lens[-1] <= max_edges, f"target degree {lens[-1]} > {max_edges}"
    tiles = []
    while segs:
        ln, s, e = segs.pop()
        lens.pop()
        cur, room = [(s, e)], max_edges - ln
        while len(cur) < max_slots and segs:
            k = bisect.bisect_right(lens, room) - 1
            if k < 0:
                break
            ln, s, e = segs.pop(k)
            lens.pop(k)
            cur.append((s, e))
            room -= ln
        tiles.append(cur)
    if len(tiles) % 2:
        tiles.append([])
    nt = len(tiles)
    perm = torch.full((nt * max_edges,), -1, dtype=torch.long)
    slot = torch.zeros(nt * max_edges, dtype=torch.int32)
    tnodes = torch.full((nt, max_slots), -1, dtype=torch.int32)
    for ti, sg in enumerate(tiles):
        p = ti * max_edges
        for si, (s, e) in enumerate(sg):
            perm[p:p + e - s] = torch.arange(s, e)
            slot[p:p + e - s] = si
            tnodes[ti, si] = int(t[s])
            p += e - s
    return perm, slot, tnodes


def node_tiles_local(tgt, max_edges=128, max_slots=7, window=32):
    """Locality-preserving packing: walk segments in graph (cell) order; each tile starts
    with the next unassigned segment and is filled with the largest segments that fit
    from a look-ahead window."""
    t = tgt.cpu()
    E = t.numel()
    brk = torch.nonzero(t[1:] != t[:-1]).flatten() + 1
    starts = torch.cat([torch.tensor([0]), brk]).tolist()
    ends = starts[1:] + [E]
    n = len(starts)
    used = [False] * n
    tiles = []
    head = 0
    while head < n:
        while head < n and used[head]:
            head += 1
        if head >= n:
            break
        used[head] = True
        cur = [(starts[head], ends[head])]
        room = max_edges - (ends[head] - starts[head])
        while len(cur) < max_slots:
            best, bl = -1, 0
            for k in range(head + 1, min(n, head + 1 + window)):
                ln = ends[k] - starts[k]
                if not used[k] and bl < ln <= room:
                    best, bl = k, ln
            if best < 0:
                break
            used[best] = True
            cur.append((starts[best], ends[best]))
            room -= bl
        tiles.append(cur)
    if len(tiles) % 2:
        tiles.append([])
    nt = len(tiles)
    perm = torch.full((nt * max_edges,), -1, dtype=torch.long)
    slot = torch.zeros(nt * max_edges, dtype=torch.int32)
    tnodes = torch.full((nt, max_slots), -1, dtype=torch.int32)
    for ti, sg in enumerate(tiles):
        p = ti * max_edges
        for si, (s, e) in enumerate(sg):
            perm[p:p + e - s] = torch.arange(s, e)
            slot[p:p + e - s] = si
            tnodes[ti, si] = int(t[s])
            p += e - s
    return perm, slot, tnodes


def ilv_alloc(E, ncols, dtype, dev):
    """tile-blocked edge-interleaved buffer (E/128, ncols/v, 128, v), v = 16 B / element size
    (see cute_block_fwd.ilv); E is rounded up to a multiple of 128"""
    v = 16 // torch.empty(0, dtype=dtype).element_size()
    return torch.zeros((E + 127) // 128, ncols // v, 128, v, device=dev, dtype=dtype)


def ilv_rows(t):
    """(E/128, ncols/v, 128, v) -> (E, ncols)"""
    return t.permute(0, 2, 1, 3).reshape(t.shape[0] * 128, -1)


def m2_col_perm():
    perm = []
    for kt in range(8):
        half, cch = kt // 4, kt % 4
        for row in (0, 1):
            perm += [row * 256 + half * 128 + cch * 32 + i for i in range(32)]
    return perm


def prepare(capture, layer, max_edges=0, dev="cuda", no_ref=False, pack=False, save=False):
    g = torch.load(os.path.join(capture, "graph.pt"))
    L = torch.load(os.path.join(capture, f"layer{layer}.pt"))
    ei = g["edge_index"].to(dev)
    D = g["wigner"].to(dev).reshape(-1, 81)
    Dinv = g["wigner_inv_env"].to(dev).reshape(-1, 81)
    rad = L["radial"].to(dev)
    out_fc = L["out"].to(dev)
    if max_edges:
        ei, D, Dinv, rad = ei[:, :max_edges], D[:max_edges], Dinv[:max_edges], rad[:max_edges]
        out_fc = None
    x = L["x"].to(dev)
    w = R.EdgeBlockWeights(H=L["H"], C=L["C"], **{k: v.to(dev) for k, v in L["weights"].items()})
    E, N = ei.shape[1], x.shape[0]

    perm, slot, tnodes = (node_tiles_local if os.environ.get('TILE_LOCAL') else node_tiles_packed)(ei[1])  # <= 7 targets per tile
    pc = perm.clamp_min(0).to(dev)
    padm = (perm >= 0).to(dev)

    def P(t):
        o = t[pc].clone()
        o[~padm] = 0
        return o.contiguous()

    def pack2(m):
        """[256, K] -> [512, K/2]: per 32-wide K chunk i, rows 0-255 get cols [32i, 32i+16),
        rows 256-511 get [32i+16, 32i+32) (one 512 x 16 W stage = two K slabs, no padding)"""
        K = m.shape[1]
        wk = W_KB_FWD
        v = m.half().view(256, K // (2 * wk), 2, wk)
        return torch.cat((v[:, :, 0].reshape(256, K // 2), v[:, :, 1].reshape(256, K // 2)), 0).contiguous()

    def pad_rows(m, rows=512):
        o = torch.zeros(rows, m.shape[1], device=dev, dtype=torch.float16)
        o[: m.shape[0]] = m.half()
        return o

    inp = dict(
        wg=pack2(w.W0[:256]), w1=w.W1.half()[:, w_col_perm()].contiguous(),
        w2=pack2(w.W2[:, m2_col_perm()]), ws=pad_rows(w.W0[256:640]),
        v1=w.V1.half().contiguous(), v2=w.V2.half().contiguous(), v0=w.V0.half().contiguous(),
        b0=w.b0.float().contiguous(), c0=w.c0.float().contiguous(),
        x=x.half().contiguous(), src=P(ei[0]).to(torch.int32), tgt=P(ei[1]).to(torch.int32),
        d=P(D), r=P(rad.half()), dinv=P(Dinv), slot=slot.to(dev).contiguous(),
        tile_nodes=tnodes.to(dev).contiguous(),
        node_out=torch.zeros(N, 9, w.C, device=dev),
        dbg=torch.zeros(128, dtype=torch.int64, device=dev),
    )
    Ep = perm.numel()
    if getattr(_fwd_mod, "DEDUP_M1", False):   # direction D: [T ; B] per 64-K tile (W1p = [[T, B], [-B, T]])
        Wp = inp["w1"]
        tt = torch.cat([Wp[:256, 64 * t: 64 * t + 32] for t in range(16)], 1)
        tb = torch.cat([Wp[:256, 64 * t + 32: 64 * t + 64] for t in range(16)], 1)
        bt = torch.cat([Wp[256:, 64 * t: 64 * t + 32] for t in range(16)], 1)
        bb = torch.cat([Wp[256:, 64 * t + 32: 64 * t + 64] for t in range(16)], 1)
        assert torch.equal(bb, tt) and torch.equal(bt, -tb), "W1 is not SO(2)-structured"
        inp["w1"] = torch.cat((tt, tb), 0).contiguous()   # [512, 512]
    if FWD2:
        # cta_group::2 N=128 MMA for the third s0 block reads, in CTA v, the stage rows the
        # N=256 TMA split put there (global 256 + 128 v + r): place W rows 256 + 64 v + r there
        ws = inp["ws"]
        ws2 = torch.zeros_like(ws)
        ws2[:256] = ws[:256]
        for v in range(2):
            ws2[256 + 128 * v: 256 + 128 * v + 64] = ws[256 + 64 * v: 256 + 64 * v + 64]
        inp["ws"] = ws2.contiguous()
    if os.environ.get("R_ILV"):   # radial in the tile-blocked edge interleave (coalesced producer loads)
        inp["r"] = inp["r"].view(Ep // 128, 128, -1, 8).permute(0, 2, 1, 3).contiguous()
    if save:
        inp.update(save_z=ilv_alloc(Ep, 9 * w.H, torch.float16, dev),
                   save_g=ilv_alloc(Ep, 2 * w.H, torch.float16, dev),
                   save_v=torch.zeros(Ep, 9 * w.C, device=dev, dtype=torch.float16))
    else:
        inp.update(save_z=ilv_alloc(1, 9 * w.H, torch.float16, dev),
                   save_g=ilv_alloc(1, 2 * w.H, torch.float16, dev),
                   save_v=torch.zeros(1, 9 * w.C, device=dev, dtype=torch.float16))
    inp["_perm"] = perm
    inp["_saveref"] = None
    if save:
        xd, Dd, rd, wd = x.double(), D.view(E, 9, 9).double(), rad.double(), w.to(torch.float64)
        a0, a1, a2 = R.rotate_pack(xd, ei[0], ei[1], Dd, rd)
        H = w.H
        h0 = a0 @ wd.W0.T + wd.b0
        zp = torch.cat((h0[:, 2 * H:].view(E, 3, H), (a1 @ wd.W1.T).view(E, 4, H), (a2 @ wd.W2.T).view(E, 2, H)), 1)
        gs = torch.sigmoid(h0[:, : 2 * H])
        gg = gs.view(E, 2, H)[:, list(R.GATE_IDX)]
        z = torch.cat((torch.nn.functional.silu(zp[:, :1]), zp[:, 1:] * gg), 1)
        vM = torch.cat(((z[:, 0:3].reshape(E, -1) @ wd.V0.T + wd.c0).view(E, 3, -1),
                        (z[:, 3:7].reshape(E, -1) @ wd.V1.T).view(E, 4, -1),
                        (z[:, 7:9].reshape(E, -1) @ wd.V2.T).view(E, 2, -1)), 1)
        inp["_saveref"] = (zp.reshape(E, -1), gs, vM.reshape(E, -1))
    ref64 = None if no_ref else R.edge_block_reference(x.double(), ei, D.view(E, 9, 9).double(),
                                   Dinv.view(E, 9, 9).double(), rad.double(), w.to(torch.float64))
    return inp, ref64, out_fc, E, perm.numel()


ORDER = ("wg", "w1", "w2", "ws", "v1", "v2", "v0", "b0", "c0", "x", "src", "tgt", "d", "r",
         "dinv", "slot", "tile_nodes", "node_out", "dbg", "save_z", "save_g", "save_v")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-edges", type=int, default=0)
    ap.add_argument("--probe", type=int, default=0, help="timing probe bits (see kernel)")
    ap.add_argument("--timeline", action="store_true")
    ap.add_argument("--save", action="store_true", help="also save zp / gate / conv2 output for the backward")
    ap.add_argument("--pack", action="store_true", help="bin-pack target segments into tiles")
    ap.add_argument("--no-ref", action="store_true", help="skip the fp64 reference (timing only)")
    args = ap.parse_args()
    inp, ref64, out_fc, E, Ep = prepare(args.capture, args.layer, args.max_edges, no_ref=args.no_ref, pack=args.pack, save=args.save)
    nsm = int(os.environ.get("NCTAS", torch.cuda.get_device_properties(0).multi_processor_count))
    a = tuple(cu(inp[k]) for k in ORDER) + (nsm,)
    t0 = time.time()
    fn = cute.compile(block_fwd_host, *a, args.probe, args.save)
    print(f"E={E} -> {Ep // 128} tiles (fill {E / Ep:.0%}); compile {time.time()-t0:.1f}s")
    fn(*a)
    torch.cuda.synchronize()
    out = inp["node_out"]
    rel = lambda p, q: ((p.double() - q.double()).norm() / q.double().norm()).item()
    if ref64 is not None:
      print(f"node messages: rel err vs fp64 reference {rel(out, ref64):.2e}"
          + (f"   vs fairchem (fp32) {rel(out, out_fc):.2e}   [fairchem fp32 vs fp64 {rel(out_fc, ref64):.2e}]"
             if out_fc is not None else ""))
    if inp["_saveref"] is not None:
        perm = inp["_perm"].to(out.device)
        valid = perm >= 0
        for name, key, ref in zip(("zp", "gate"), ("save_z", "save_g"), inp["_saveref"][:2]):
            got = inp[key]
            got = (ilv_rows(got) if got.dim() == 4 else got)[valid].double()
            exp = ref[perm[valid]]
            print(f"saved {name:5s}: rel err vs fp64 {((got - exp).norm() / exp.norm()).item():.2e}")
    o1 = out.clone()
    fn(*a)
    torch.cuda.synchronize()
    print(f"bitwise reproducible: {torch.equal(o1, out)}")
    for _ in range(3):
        fn(*a)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        fn(*a)
    e.record()
    torch.cuda.synchronize()
    print(f"fused edge block forward: {s.elapsed_time(e) / 20:.3f} ms")
    if args.probe & 128:
        d = inp["dbg"].cpu().tolist()
        # the timed launch loop ran 1 + 1 + 3 + 20 = 25 times on top of these totals; report per launch
        nl = 25
        names = {40: "MMA wait A (producers)", 41: "MMA wait W", 42: "MMA wait acc free (conv1)",
                 43: "MMA wait acc free (conv2)", 44: "MMA wait V", 46: "MMA warp total (all tiles)", 45: "MMA wait ab3 (epilogue coef/G)",
                 50: "EPI wait acc (gate_z)", 51: "EPI wait acc (rows)", 52: "EPI wait ab3 free",
                 60: "PROD wait A slot"}
        for k, nm in names.items():
            print(f"  {nm:32s} {d[k] / nl / 1.9e3:9.1f} us per launch (CTA 0)")
    if args.timeline:
        d = inp["dbg"].cpu().tolist()
        for t in range(2):
            ep, mm = d[t * 64: t * 64 + 23], d[t * 64 + 32: t * 64 + 40]
            t0 = ep[0]
            e_seq = [("gate wait", ep[22]), ("gate", ep[20]), ("m1 z", ep[1]), ("m1 red x4", ep[2]), ("m2 z", ep[3]),
                     ("m2 red x2", ep[4]), ("s0 z", ep[5]), ("m0 red x3", ep[6]), ("Y out", ep[21])]
            # MMA-side stamp slots: 1 gate c1, 2 m1 c1, 5 m1 rows, 3 m2 c1, 6 m2 rows, 4 s0 c1, 7 m0 rows
            m_seq = [("gate c1", mm[1]), ("m1 c1", mm[2]), ("m1 c2+red x4", mm[5]), ("m2 c1", mm[3]),
                     ("m2 c2+red x2", mm[6]), ("s0 c1", mm[4]), ("m0 c2+red x3", mm[7])]
            print(f"tile {t} epilogue done at (us @1.9GHz): " + "  ".join(f"{n}:{(v - t0) / 1.9e3:.1f}" for n, v in e_seq))
            print(f"tile {t} MMA issued  at (us @1.9GHz): " + "  ".join(f"{n}:{(v - t0) / 1.9e3:.1f}" for n, v in m_seq))

if __name__ == "__main__":
    main()
