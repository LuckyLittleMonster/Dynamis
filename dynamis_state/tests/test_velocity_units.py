"""Velocity units of the extended-xyz reader.

MolecularInfo stores velocities in A/fs. ASE writes `momenta` columns in
amu*A/t_ase (t_ase = A*sqrt(amu/eV) ~= 10.18 fs), so the reader must use
v = p / m * ase.units.fs; Dynamis' own `vel` columns are already A/fs and must
be read back unchanged.
"""

import os
import pathlib

import pytest
import torch

from dynamis_state import MolecularInfo, TrajectoryReader, TrajectoryWriter, translate_dynamis_to_xyz
from dynamis_state.masses import TORCH_ATOMIC_MASSES

ASE_FS = 0.09822694788464063  # ase.units.fs: 1 fs in ASE time units
KB_EV_PER_K = 8.617333262e-5  # Boltzmann constant, eV/K
# kinetic energy amu*(A/fs)^2 -> eV:  1 amu*A^2/fs^2 = 1 / ASE_FS^2 eV
AMU_A2_PER_FS2_IN_EV = 1.0 / ASE_FS**2

CH4_2K = pathlib.Path(
    os.environ.get(
        "DYNAMIS_DATA_DIR",
        pathlib.Path(__file__).resolve().parents[2] / "experiments/exp_datasets/baselines",
    )
) / "ch4_2k_splited.xyz"


def _temperature(vel, masses, remove_com):
    """Instantaneous temperature (K) from velocities in A/fs and masses in amu."""
    vel = vel.double()
    masses = masses.double()
    dof = 3 * vel.shape[0]
    if remove_com:
        v_com = (masses[:, None] * vel).sum(0) / masses.sum()
        vel = vel - v_com
        dof -= 3
    ekin = 0.5 * (masses[:, None] * vel**2).sum() * AMU_A2_PER_FS2_IN_EV
    return float(2.0 * ekin / (dof * KB_EV_PER_K))


def test_momenta_column_converted_from_ase_units(tmp_path):
    xyz = tmp_path / "momenta.xyz"
    xyz.write_text(
        "2\n"
        'Lattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" '
        'Properties=species:S:1:pos:R:3:momenta:R:3 pbc="T T T"\n'
        "C 0.0 1.0 2.0 0.5 1.5 2.5\n"
        "H 3.0 4.0 5.0 3.5 4.5 5.5\n"
    )
    env, _, _ = TrajectoryReader.read(str(xyz))
    c, h = float(TORCH_ATOMIC_MASSES[6]), float(TORCH_ATOMIC_MASSES[1])
    expected = torch.tensor(
        [[0.5 / c, 1.5 / c, 2.5 / c], [3.5 / h, 4.5 / h, 5.5 / h]], dtype=torch.float64
    ) * ASE_FS
    assert torch.allclose(env.atom_velocities.double(), expected, rtol=1e-6, atol=0)


@pytest.mark.skipif(not CH4_2K.exists(), reason="CH4 2k dataset not available")
def test_ch4_2k_momenta_match_ase():
    """The CH4 file's momenta read through Dynamis give the same velocities and
    temperature as ASE. (The file's momenta are drawn as N(0, 0.5) regardless of
    mass by 03_generate_ch4.py, so this is ~1379 K, not the header's T_K=298.)"""
    env, _, _ = TrajectoryReader.read(str(CH4_2K))
    masses = TORCH_ATOMIC_MASSES[env.atom_types]
    t_all = _temperature(env.atom_velocities, masses, remove_com=False)
    t_com = _temperature(env.atom_velocities, masses, remove_com=True)
    assert 1300.0 < t_com < 1450.0, t_com  # was ~1.4e5 K with the missing ase.units.fs

    ase_io = pytest.importorskip("ase.io")
    atoms = ase_io.read(str(CH4_2K))
    ase_vel = torch.from_numpy(atoms.get_velocities() * ASE_FS)  # A/t_ase -> A/fs
    assert torch.allclose(env.atom_velocities.double(), ase_vel, rtol=1e-5, atol=1e-9)
    assert t_all == pytest.approx(atoms.get_temperature(), rel=1e-5)


def test_dynamis_writer_vel_column_round_trips_unchanged(tmp_path):
    """A Dynamis-written trajectory (binary `velocity` field, and its xyz
    translation with a `vel` column) reads back in A/fs without any scaling."""
    gen = torch.Generator().manual_seed(0)
    n = 6
    src = MolecularInfo()
    src.num_atoms = n
    src.atom_vertex_numbers = torch.arange(n, dtype=torch.int64)
    src.atom_types = torch.tensor([6, 1, 1, 1, 1, 8], dtype=torch.int64)
    src.atom_positions = torch.rand(n, 3, generator=gen) * 10.0
    # 6-decimal values so the xyz text (std::to_string, %f) is exact to float32
    src.atom_velocities = (torch.randn(n, 3, generator=gen, dtype=torch.float64) * 0.02).mul(
        1e6
    ).round().div(1e6).float()
    cell = torch.eye(3) * 10.0
    pbc = torch.tensor([True, True, True])

    with TrajectoryWriter(
        0, b"1234", "author", str(tmp_path) + "/", "vel.dynamis", src, cell, pbc, 0.5, 1
    ) as writer:
        writer.update_atom_counts(torch.tensor([n], dtype=torch.uint32))
        writer.submit(0, src)

    binary, _, _ = TrajectoryReader.read(str(tmp_path / "vel.dynamis"))
    assert torch.equal(binary.atom_velocities, src.atom_velocities)

    xyz = tmp_path / "vel.xyz"
    translate_dynamis_to_xyz(str(tmp_path / "vel.dynamis"), str(xyz))
    assert ":vel:R:3" in xyz.read_text().splitlines()[1]
    text, _, _ = TrajectoryReader.read(str(xyz))
    assert torch.equal(text.atom_velocities, src.atom_velocities)
