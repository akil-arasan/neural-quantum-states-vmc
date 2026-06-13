"""Physical observables computed from exact ground-state vectors.

All functions accept a ground-state vector (numpy array of shape (2^N,))
and return scalar expectation values. Operators are constructed via
scipy.sparse Kronecker products of Pauli matrices.
"""

import numpy as np
from scipy import sparse

# Pauli matrices
_SZ = sparse.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
_SX = sparse.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
_I2 = sparse.eye(2, format="csr", dtype=complex)


def _kron_op(op: sparse.spmatrix, site: int, num_sites: int) -> sparse.spmatrix:
    """Place a single-site operator at position `site` in an N-site chain."""
    ops = [_I2] * num_sites
    ops[site] = op
    result = ops[0]
    for o in ops[1:]:
        result = sparse.kron(result, o, format="csr")
    return result


def expectation(op: sparse.spmatrix, psi: np.ndarray) -> float:
    """Compute <psi|op|psi>."""
    return np.real(psi.conj() @ op @ psi)


def magnetization_z(psi: np.ndarray, num_sites: int) -> float:
    """Longitudinal magnetization m_z = (1/N) sum_i <sigma^z_i>."""
    mz = 0.0
    for i in range(num_sites):
        op = _kron_op(_SZ, i, num_sites)
        mz += expectation(op, psi)
    return mz / num_sites


def magnetization_x(psi: np.ndarray, num_sites: int) -> float:
    """Transverse magnetization m_x = (1/N) sum_i <sigma^x_i>."""
    mx = 0.0
    for i in range(num_sites):
        op = _kron_op(_SX, i, num_sites)
        mx += expectation(op, psi)
    return mx / num_sites


def abs_magnetization_z(psi: np.ndarray, num_sites: int) -> float:
    """Absolute longitudinal magnetization |m_z| = (1/N) <|sum_i sigma^z_i|>.

    Computed as sqrt(<M_z^2>) where M_z = sum_i sigma^z_i.
    """
    # Build M_z = sum_i sigma^z_i
    dim = 2**num_sites
    Mz = sparse.csr_matrix((dim, dim), dtype=complex)
    for i in range(num_sites):
        Mz += _kron_op(_SZ, i, num_sites)
    Mz2 = Mz @ Mz
    mz2_exp = expectation(Mz2, psi)
    return np.sqrt(max(mz2_exp, 0.0)) / num_sites


def spin_spin_correlation_zz(psi: np.ndarray, num_sites: int) -> np.ndarray:
    """Connected spin-spin correlation function.

    C_zz(r) = (1/N) sum_i [<sigma^z_i sigma^z_{i+r}> - <sigma^z_i><sigma^z_{i+r}>]

    Returns array of shape (num_sites//2 + 1,) for r = 0, 1, ..., N//2.
    """
    # Precompute single-site expectations
    sz_exp = np.array([
        expectation(_kron_op(_SZ, i, num_sites), psi)
        for i in range(num_sites)
    ])

    max_r = num_sites // 2 + 1
    corr = np.zeros(max_r)

    for r in range(max_r):
        c_r = 0.0
        for i in range(num_sites):
            j = (i + r) % num_sites
            sz_i = _kron_op(_SZ, i, num_sites)
            sz_j = _kron_op(_SZ, j, num_sites)
            szisz_j = expectation(sz_i @ sz_j, psi)
            c_r += szisz_j - sz_exp[i] * sz_exp[j]
        corr[r] = c_r / num_sites

    return corr


def structure_factor_zz(psi: np.ndarray, num_sites: int, q: float = np.pi) -> float:
    """Static structure factor S_zz(q) = sum_r e^{iqr} C_zz(r).

    Default q=pi corresponds to antiferromagnetic ordering wavevector.
    For ferromagnetic order use q=0.
    """
    corr = spin_spin_correlation_zz(psi, num_sites)
    max_r = len(corr)
    S_q = 0.0
    for r in range(max_r):
        weight = 1.0 if (r == 0 or r == num_sites // 2) else 2.0
        S_q += weight * corr[r] * np.cos(q * r)
    return S_q
