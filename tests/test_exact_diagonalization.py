"""Tests for exact diagonalization."""

import numpy as np
import pytest
from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_ground_state, exact_energy_gap


def test_ed_returns_finite_energy():
    """ED must return a finite ground-state energy."""
    ham = TransverseFieldIsing(num_sites=4, J=1.0, hx=1.0)
    energy, psi = exact_ground_state(ham)
    assert np.isfinite(energy)
    assert isinstance(energy, float)


def test_ed_vector_shape():
    """Ground state vector should have dimension 2^N."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=0.5)
    _, psi = exact_ground_state(ham)
    assert psi.shape == (2**6,)


def test_ed_ground_state_is_negative():
    """For J>0 and h>=0, ground state energy should be negative."""
    for hx in [0.0, 0.5, 1.0, 2.0]:
        ham = TransverseFieldIsing(num_sites=4, J=1.0, hx=hx)
        energy, _ = exact_ground_state(ham)
        assert energy < 0


def test_ed_energy_gap_nonnegative():
    """Energy gap must be non-negative."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=1.0)
    e0, e1, gap = exact_energy_gap(ham)
    assert gap >= -1e-12
    assert e1 >= e0 - 1e-12


def test_ed_large_field_limit():
    """In limit hx >> J, E0 -> -N*hx (all spins aligned with x-field)."""
    N = 6
    hx = 100.0
    ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=hx)
    energy, _ = exact_ground_state(ham)
    assert abs(energy - (-N * hx)) / (N * hx) < 0.01


def test_ed_zero_field_limit():
    """At h=0, E0 = -J*N (fully ordered ferromagnet with PBC)."""
    N = 6
    J = 1.0
    ham = TransverseFieldIsing(num_sites=N, J=J, hx=0.0)
    energy, _ = exact_ground_state(ham)
    # With PBC, N bonds, each contributing -J -> E0 = -J*N
    assert abs(energy - (-J * N)) < 1e-10


def test_ed_gap_closes_at_criticality():
    """Gap should be smaller near h/J=1 than away from it (finite-size effect)."""
    N = 8
    ham_crit = TransverseFieldIsing(num_sites=N, J=1.0, hx=1.0)
    ham_away = TransverseFieldIsing(num_sites=N, J=1.0, hx=2.0)
    _, _, gap_crit = exact_energy_gap(ham_crit)
    _, _, gap_away = exact_energy_gap(ham_away)
    assert gap_crit < gap_away


def test_ed_works_up_to_n12():
    """ED must work for N=12 (2^12 = 4096 dimensional Hilbert space)."""
    ham = TransverseFieldIsing(num_sites=12, J=1.0, hx=1.0)
    energy, psi = exact_ground_state(ham)
    assert np.isfinite(energy)
    assert psi.shape == (2**12,)
