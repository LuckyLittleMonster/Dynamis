"""Round-2 node / geometry backward v3: per M-row small tensor-core dots (generated Triton).
One program per node and side, BE (>= 16) edges per iteration; per M-row R (unrolled):
    Dr [BE, 16 j] (block of L(R)), y = Dr . x16, dy = da * r, dradial (row pairs summed in regs),
    dD_R = dy . x16^T [BE, 16], dx^T += dy^T . Dr [128, 16]
(node_geo2 showed that the 70 cross-lane reductions per iteration cost ~5 ms at 16k).
tgt pass writes dx / dD, src pass adds (fixed order, deterministic). Same interface as node_geo2.
"""
import importlib.util
import os
import tempfile

import torch

from dynamis_model.nnp.uma_fused.reference import M_PERM, RAD_ROW

LB = [0, 1, 1, 1, 2, 2, 2, 2, 2]
BLK = {0: (0, 1), 1: (1, 4), 2: (4, 9)}


def _gen():
    o = []
    w = o.append
    w("import triton\nimport triton.language as tl\n\n@triton.jit\n")
    w("def node_geo3_kernel(x_ptr, d_ptr, da0, da1, da2, r_ptr, orig_ptr, ptr, eidx, dx_ptr, drad_ptr, dd_ptr,\n"
      "                     SIDE: tl.constexpr, FIRST: tl.constexpr, R_L: tl.constexpr, BE: tl.constexpr, PREC: tl.constexpr):\n")
    w("    n = tl.program_id(0).to(tl.int64)\n    cc = tl.arange(0, 128)\n    eb = tl.arange(0, BE)\n    jj = tl.arange(0, 16)\n")
    w("    x16 = tl.load(x_ptr + n * 1152 + jj[:, None] * 128 + cc[None, :], mask=jj[:, None] < 9, other=0.0)\n")
    w("    dxT = tl.zeros((128, 16), dtype=tl.float32)\n")
    w("    start = tl.load(ptr + n)\n    end = tl.load(ptr + n + 1)\n")
    w("    for k0 in range(start, end, BE):\n")
    w("        k = k0 + eb\n        ev = k < end\n        evm = ev[:, None]\n")
    w("        e = tl.load(eidx + k, mask=ev, other=0).to(tl.int64)\n")
    w("        eo = tl.load(orig_ptr + e, mask=ev, other=0).to(tl.int64)\n        e2 = e[:, None]\n")
    w("        if R_L == 1:\n            rbase = (e2 // 128) * (128 * 1536) + (e2 % 128) * 8\n")
    w("        else:\n            rbase = e2 * 1536\n")
    loaded_q, pending = set(), {}
    for R in range(9):
        L, q = M_PERM[R], RAD_ROW[R]
        lo, hi = BLK[LB[L]]
        if R < 3:
            p, ld, off = "da0", 768, R * 256
        elif R < 7:
            p, ld, off = "da1", 1024, (R - 3) * 256
        else:
            p, ld, off = "da2", 512, (R - 7) * 256
        w(f"        jm = (jj[None, :] >= {lo}) & (jj[None, :] < {hi})\n")
        w(f"        Dr = tl.load(d_ptr + e2 * 81 + {L * 9} + jj[None, :], mask=evm & jm, other=0.0)\n")
        w(f"        da = tl.load({p} + e2 * {ld} + ({off} + SIDE * 128) + cc[None, :], mask=evm, other=0.0).to(tl.float32)\n")
        if q not in loaded_q:
            loaded_q.add(q)
            w(f"        rcol = {q * 256} + SIDE * 128 + cc[None, :]\n")
            w("        if R_L == 1:\n            roff = rbase + (rcol // 8) * 1024 + rcol % 8\n")
            w("        else:\n            roff = rbase + rcol\n")
            w(f"        r{q} = tl.load(r_ptr + roff, mask=evm, other=0.0).to(tl.float32)\n")
        w("        y = tl.dot(Dr, x16, input_precision=PREC)\n")
        w(f"        dy = da * r{q}\n")
        if q in pending:
            w(f"        dr{q} = dr{q} + da * y\n")
            pending[q] += 1
        else:
            w(f"        dr{q} = da * y\n")
            pending[q] = 1
        if pending[q] == RAD_ROW.count(q):
            w(f"        tl.store(drad_ptr + eo[:, None] * 1536 + ({q * 256} + SIDE * 128) + cc[None, :], dr{q}, mask=evm)\n")
        w("        dDr = tl.dot(dy, tl.trans(x16), input_precision=PREC)\n")
        w(f"        po = dd_ptr + eo[:, None] * 81 + {L * 9} + jj[None, :]\n")
        w("        if FIRST:\n            tl.store(po, dDr, mask=evm & jm)\n")
        w("        else:\n            tl.store(po, dDr + tl.load(po, mask=evm & jm, other=0.0), mask=evm & jm)\n")
        w("        dxT += tl.dot(tl.trans(dy), Dr, input_precision=PREC)\n")
    w("    xo = dx_ptr + n * 1152 + jj[None, :] * 128 + cc[:, None]\n")
    w("    if FIRST:\n        tl.store(xo, dxT, mask=jj[None, :] < 9)\n")
    w("    else:\n        tl.store(xo, dxT + tl.load(xo, mask=jj[None, :] < 9, other=0.0), mask=jj[None, :] < 9)\n")
    return "".join(o)


_MOD = None


def _kernel():
    global _MOD
    if _MOD is None:
        d = os.path.join(tempfile.gettempdir(), f"node_geo3_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "_node_geo3_gen.py")
        src = _gen()
        if not os.path.exists(p) or open(p).read() != src:
            with open(p, "w") as f:
                f.write(src)
        spec = importlib.util.spec_from_file_location("_node_geo3_gen", p)
        _MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MOD)
    return _MOD.node_geo3_kernel


def node_geo3(x, d, da, radial, csr, orig, num_out, r_layout, be=16, nw=4, prec="tf32"):
    k = _kernel()
    dev = x.device
    N = x.shape[0]
    dx = torch.empty(N, 9, 128, device=dev, dtype=torch.float32)
    drad = torch.empty(num_out, 1536, device=dev, dtype=torch.float32)
    dD = torch.zeros(num_out, 81, device=dev, dtype=torch.float32)
    for side, first in ((1, True), (0, False)):
        p, ei = (csr[2], csr[3]) if side == 1 else (csr[0], csr[1])
        k[(N,)](x, d, *da, radial, orig, p, ei, dx, drad, dD, SIDE=side, FIRST=first, R_L=r_layout, BE=be,
                PREC=prec, num_warps=nw)
    return dx, dD, drad
