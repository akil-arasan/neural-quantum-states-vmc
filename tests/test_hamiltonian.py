"""Tests for TFIM Hamiltonian construction."""

import numpy as np
import pytest
from src.hamiltonians.tfim import TransverseFieldIsing


def test_tfim_construction():
    ham = TransverseFieldIsing(num_sites=4, J=1.0, hx=1.0, hz=0.0)
    assert ham.num_sites == 4
    assert ham.J == 1.0
    assert ham.hx == 1.0


def test_sparse_matrix_shape():
    """Matrix shape is 2^N x 2^N."""
    for N in [4, 6, 8]:
        ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=0.5)
        H = ham.to_sparse()
        assert H.shape == (2**N, 2**N)


def test_hamiltonian_hermitian():
    """Hamiltonian must be Hermitian."""
    ham = TransverseFieldIsing(num_sites=6, J=1.0, hx=0.7)
    H = ham.to_sparse()
    diff = H - H.conj().T
    assert abs(diff).max() < 1e-12


def test_periodic_boundary_conditions():
    """PBC: sigma^z_N sigma^z_1 coupling should be present.

    Compare with open boundary conditions to verify the extra bond.
    """
    N = 4
    J, hx = 1.0, 0.0  # no transverse field to isolate ZZ terms

    # PBC Hamiltonian
    ham_pbc = TransverseFieldIsing(num_sites=N, J=J, hx=hx)
    H_pbc = ham_pbc.to_sparse()

    # Manually build OBC (N-1 bonds only)
    from src.hamiltonians.tfim import _kron_op, _SZ
    dim = 2**N
    from scipy import sparse
    H_obc = sparse.csr_matrix((dim, dim), dtype=complex)
    for i in range(N - 1):  # open: no wrap-around bond
        sz_i = _kron_op(_SZ, i, N)
        sz_j = _kron_op(_SZ, i + 1, N)
        H_obc -= J * (sz_i @ sz_j)

    # Difference should be exactly the boundary bond -J * sz_N-1 @ sz_0
    diff = H_pbc - H_obc
    assert diff.nnz > 0, "PBC should add extra terms vs OBC"
    # The boundary term has eigenvalues +/- J, so max element should be J
    assert abs(abs(diff).max() - J) < 1e-12


def test_zero_field_ground_state_degeneracy():
    """At h=0, TFIM ground state is doubly degenerate (|+++...> and |---...>)."""
    N = 4
    ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=0.0)
    H = ham.to_sparse().toarray()
    eigenvalues = np.linalg.eigvalsh(H)
    e0, e1 = eigenvalues[0], eigenvalues[1]
    # Doubly degenerate
    assert abs(e0 - e1) < 1e-12
