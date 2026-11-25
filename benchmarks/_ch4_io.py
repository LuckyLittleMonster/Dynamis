"""Shared dataset loader for the benchmarks.

``<name>.npz`` (written by ``03_generate_ch4.py --format npz``) is preferred: it
loads a 64M-atom system in seconds. Otherwise ``<name>.xyz`` (extended XYZ with
a ``Lattice=`` header) is parsed with numpy. For the CH4 ladder both formats
hold identical values (the npz positions are rounded to the xyz's 8 decimals).

The data directory defaults to the generated CH4 ladder and is overridden by
``DYNAMIS_DATA_DIR``.
"""

import os
import re

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(_HERE, "..", "experiments", "exp_datasets", "baselines")


def data_dir(default: str = DEFAULT_DATA_DIR) -> str:
    return os.path.abspath(os.environ.get("DYNAMIS_DATA_DIR", default))


def find(name: str, directory: str):
    """Path of <name>.npz or <name>.xyz in directory (npz first), else None."""
    for ext in (".npz", ".xyz"):
        p = os.path.join(directory, name + ext)
        if os.path.exists(p):
            return p
    return None


def load(name: str, directory: str, device="cpu", dtype=torch.float32):
    """Return (positions [N,3], cell [3,3]) as tensors on device."""
    path = find(name, directory)
    if path is None:
        raise FileNotFoundError(f"{name}.npz/.xyz not found in {directory}")
    if path.endswith(".npz"):
        with np.load(path) as d:
            pos = d["positions"]
            cell = d["cell"]
    else:
        with open(path) as f:
            n = int(f.readline())
            hdr = f.readline()
        m = re.search(r'Lattice="([^"]+)"', hdr)
        if m is None:
            raise ValueError(f"{path}: no Lattice= in header (need a periodic cell)")
        cell = np.array(m.group(1).split(), dtype=np.float64).reshape(3, 3)
        pos = np.loadtxt(path, skiprows=2, usecols=(1, 2, 3), max_rows=n, dtype=np.float64)
    return (
        torch.from_numpy(np.ascontiguousarray(pos)).to(device=device, dtype=dtype),
        torch.from_numpy(np.ascontiguousarray(cell)).to(device=device, dtype=dtype),
    )
