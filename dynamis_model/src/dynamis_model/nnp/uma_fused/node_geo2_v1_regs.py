"""Round-2 node / geometry backward, CUDA-core variant (generated Triton source, every
(L, j) block-diagonal pair unrolled). One program per node and side, all 128 channels, BE edges
of the node's CSR list per iteration as [BE, 128] tiles; tgt pass (side 1) writes, src pass
(side 0) adds in a fixed order -> deterministic. Outputs as node_geo.node_geo.
da: three row-major tensors (da0 [Ep,768], da1 [Ep,1024], da2 [Ep,512], M-rows 0-2 / 3-6 / 7-8,
each row = (side, c)). radial: R_L 0 row-major [Ep,1536], 1 ilv8 (contract v2).
"""
import importlib.util
import os
import tempfile

import torch

from dynamis_model.nnp.uma_fused.reference import M_PERM, RAD_ROW

LB = [0, 1, 1, 1, 2, 2, 2, 2, 2]
BLK = {0: range(0, 1), 1: range(1, 4), 2: range(4, 9)}


def _gen():
    o = []
    w = o.append
    w("import triton\nimport triton.language as tl\n\n")
    w("@triton.jit\n")
    w("def node_geo2_kernel(x_ptr, d_ptr, da0, da1, da2, r_ptr, orig_ptr, ptr, eidx, dx_ptr, drad_ptr, dd_ptr,\n"
      "                     SIDE: tl.constexpr, FIRST: tl.constexpr, R_L: tl.constexpr, BE: tl.constexpr):\n")
    w("    n = tl.program_id(0).to(tl.int64)\n")
    w("    cc = tl.arange(0, 128)\n    eb = tl.arange(0, BE)\n")
    for j in range(9):
        w(f"    x{j} = tl.load(x_ptr + n * 1152 + {j * 128} + cc)\n")
        w(f"    dx{j} = tl.zeros((128,), dtype=tl.float32)\n")
    w("    start = tl.load(ptr + n)\n    end = tl.load(ptr + n + 1)\n")
    w("    for k0 in range(start, end, BE):\n")
    w("        k = k0 + eb\n        ev = k < end\n        evm = ev[:, None]\n")
    w("        e = tl.load(eidx + k, mask=ev, other=0).to(tl.int64)\n")
    w("        eo = tl.load(orig_ptr + e, mask=ev, other=0).to(tl.int64)\n")
    w("        e2 = e[:, None]\n")
    for L in range(9):
        for j in BLK[LB[L]]:
            w(f"        D{L}_{j} = tl.load(d_ptr + e * 81 + {L * 9 + j}, mask=ev, other=0.0)\n")
    w("        if R_L == 1:\n            rbase = (e2 // 128) * (128 * 1536) + (e2 % 128) * 8\n")
    w("        else:\n            rbase = e2 * 1536\n")
    loaded_q = set()
    pending = {}
    for R in range(9):
        L = M_PERM[R]
        q = RAD_ROW[R]
        if R < 3:
            ptr, ld, off = "da0", 768, R * 256
        elif R < 7:
            ptr, ld, off = "da1", 1024, (R - 3) * 256
        else:
            ptr, ld, off = "da2", 512, (R - 7) * 256
        w(f"        da = tl.load({ptr} + e2 * {ld} + ({off} + SIDE * 128) + cc[None, :], mask=evm, other=0.0).to(tl.float32)\n")
        if q not in loaded_q:
            loaded_q.add(q)
            w(f"        rcol = {q * 256} + SIDE * 128 + cc[None, :]\n")
            w("        if R_L == 1:\n            roff = rbase + (rcol // 8) * 1024 + rcol % 8\n")
            w("        else:\n            roff = rbase + rcol\n")
            w(f"        r{q} = tl.load(r_ptr + roff, mask=evm, other=0.0).to(tl.float32)\n")
        js = list(BLK[LB[L]])
        w("        y = " + " + ".join(f"D{L}_{j}[:, None] * x{j}[None, :]" for j in js) + "\n")
        w(f"        dy = da * r{q}\n")
        n_rows_q = RAD_ROW.count(q)
        if q in pending:
            w(f"        dr{q} = dr{q} + da * y\n")
            pending[q] += 1
        else:
            w(f"        dr{q} = da * y\n")
            pending[q] = 1
        if pending[q] == n_rows_q:
            w(f"        tl.store(drad_ptr + eo[:, None] * 1536 + ({q * 256} + SIDE * 128) + cc[None, :], dr{q}, mask=evm)\n")
        for j in js:
            w(f"        v = tl.sum(dy * x{j}[None, :], axis=1)\n")
            w(f"        po = dd_ptr + eo * 81 + {L * 9 + j}\n")
            w("        if FIRST:\n            tl.store(po, v, mask=ev)\n")
            w("        else:\n            tl.store(po, v + tl.load(po, mask=ev, other=0.0), mask=ev)\n")
            w(f"        dx{j} += tl.sum(D{L}_{j}[:, None] * dy, axis=0)\n")
    for j in range(9):
        w(f"    xo = dx_ptr + n * 1152 + {j * 128} + cc\n")
        w("    if FIRST:\n")
        w(f"        tl.store(xo, dx{j})\n")
        w("    else:\n")
        w(f"        tl.store(xo, dx{j} + tl.load(xo))\n")
    return "".join(o)


_MOD = None


def _kernel():
    global _MOD
    if _MOD is None:
        d = os.path.join(tempfile.gettempdir(), f"node_geo2_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "_node_geo2_gen.py")
        src = _gen()
        if not os.path.exists(p) or open(p).read() != src:
            with open(p, "w") as f:
                f.write(src)
        spec = importlib.util.spec_from_file_location("_node_geo2_gen", p)
        _MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MOD)
    return _MOD.node_geo2_kernel


def node_geo2(x, d, da, radial, csr, orig, num_out, r_layout, be=4, nw=1):
    """x [N, 9, 128] fp32; da = (da0, da1, da2) FP16 row-major; returns dx, dD [E, 81] (off-block 0),
    dradial [E, 1536] fp32 in the original edge order."""
    k = _kernel()
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    for side, first in ((1, True), (0, False)):
        p, ei = (csr[2], csr[3]) if side == 1 else (csr[0], csr[1])
        k[(N,)](x, d, *da, radial, orig, p, ei, dx, drad, dD, SIDE=side, FIRST=first, R_L=r_layout, BE=be,
                num_warps=nw)
    return dx, dD, drad
