"""Tests for physical observables computed from ED ground-state vectors."""

import numpy as np
import pytest
from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_ground_state
from src.analysis.observables import (
    magnetization_z, magnetization_x, abs_magnetization_z,
    spin_spin_correlation_zz, structure_factor_zz,
)


@pytest.fixture
def psi_h0():
    """Ground state at h=0 (ferromagnetic phase)."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=0.0)
    _, psi = exact_ground_state(ham)
    return psi


@pytest.fixture
def psi_h2():
    """Ground state at h=2 (paramagnetic phase)."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=2.0)
    _, psi = exact_ground_state(ham)
    return psi


def test_magnetization_z_finite(psi_h0):
    mz = magnetization_z(psi_h0, 6)
    assert np.isfinite(mz)


def test_magnetization_x_finite(psi_h2):
    mx = magnetization_x(psi_h2, 6)
    assert np.isfinite(mx)


def test_magnetization_z_bounded(psi_h0, psi_h2):
    """Magnetization must satisfy |m_z| <= 1."""
    assert abs(magnetization_z(psi_h0, 6)) <= 1.0 + 1e-10
    assert abs(magnetization_z(psi_h2, 6)) <= 1.0 + 1e-10


def test_magnetization_x_bounded(psi_h0, psi_h2):
    """Magnetization must satisfy |m_x| <= 1."""
    assert abs(magnetization_x(psi_h0, 6)) <= 1.0 + 1e-10
    assert abs(magnetization_x(psi_h2, 6)) <= 1.0 + 1e-10


def test_abs_magnetization_z_shape_and_positive(psi_h0):
    mz_abs = abs_magnetization_z(psi_h0, 6)
    assert np.isfinite(mz_abs)
    assert mz_abs >= 0


def test_abs_magnetization_z_ordered_at_h0():
    """At h=0, |m_z| should be close to 1 (fully ordered)."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=0.0)
    _, psi = exact_ground_state(ham)
    mz_abs = abs_magnetization_z(psi, 6)
    assert mz_abs > 0.9


def test_abs_magnetization_z_small_at_large_h():
    """At h >> J, |m_z| should be smaller than in ordered phase."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=5.0)
    _, psi = exact_ground_state(ham)
    mz_abs = abs_magnetization_z(psi, 6)
    # At finite size, quantum fluctuations keep |m_z| ~ 1/sqrt(N)
    # but it should be much less than the h=0 value (~1)
    assert mz_abs < 0.6


def test_magnetization_x_increases_with_h():
    """m_x should increase as h/J increases."""
    mx_values = []
    for h in [0.2, 1.0, 2.0]:
        ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=h)
        _, psi = exact_ground_state(ham)
        mx_values.append(magnetization_x(psi, 6))
    assert mx_values[0] < mx_values[1] < mx_values[2]


def test_correlation_zz_shape(psi_h0):
    """C_zz(r) should have shape (N//2 + 1,)."""
    corr = spin_spin_correlation_zz(psi_h0, 6)
    assert corr.shape == (6 // 2 + 1,)


def test_correlation_zz_finite(psi_h0, psi_h2):
    corr0 = spin_spin_correlation_zz(psi_h0, 6)
    corr2 = spin_spin_correlation_zz(psi_h2, 6)
    assert np.all(np.isfinite(corr0))
    assert np.all(np.isfinite(corr2))


def test_correlation_zz_r0_is_variance():
    """C_zz(0) = <sigma_z^2> - <sigma_z>^2 = 1 - <sigma_z>^2 (since sigma_z^2=I)."""
    ham = TransverseFieldIsing(num_sites=4, J=1.0, hx=1.0)
    _, psi = exact_ground_state(ham)
    corr = spin_spin_correlation_zz(psi, 4)
    mz = magnetization_z(psi, 4)
    # C_zz(0) = 1 - mz^2 on average per site
    assert abs(corr[0] - (1.0 - mz**2)) < 1e-10


def test_correlation_decays_in_paramagnetic_phase():
    """In paramagnetic phase (h>>J), correlations should decay with distance."""
    ham = TransverseFieldIsing(num_sites=8, J=1.0, hx=3.0)
    _, psi = exact_ground_state(ham)
    corr = spin_spin_correlation_zz(psi, 8)
    # |C_zz(1)| > |C_zz(2)| > |C_zz(3)| (decay)
    assert abs(corr[1]) > abs(corr[2])
    assert abs(corr[2]) > abs(corr[3])


def test_structure_factor_finite(psi_h0):
    S = structure_factor_zz(psi_h0, 6, q=0.0)
    assert np.isfinite(S)
