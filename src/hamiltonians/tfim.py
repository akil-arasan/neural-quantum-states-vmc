"""Transverse-Field Ising Model Hamiltonian.

H = -J * sum_i sigma^z_i sigma^z_{i+1} - h * sum_i sigma^x_i

Supports both a pure scipy.sparse construction (for ED) and a NetKet operator
interface (for VMC).
"""

import numpy as np
from scipy import sparse


# Pauli matrices (sparse, 2x2)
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


class TransverseFieldIsing:
    """1D TFIM with periodic boundary conditions.

    H = -J sum_i sigma^z_i sigma^z_{i+1} - hx sum_i sigma^x_i - hz sum_i sigma^z_i
    """

    def __init__(self, num_sites: int, J: float = 1.0, hx: float = 1.0, hz: float = 0.0):
        self.num_sites = num_sites
        self.J = J
        self.hx = hx
        self.hz = hz
        self._sparse_H = None
        self._hilbert = None
        self._nk_operator = None

    def to_sparse(self) -> sparse.csr_matrix:
        """Build and cache the sparse Hamiltonian matrix (2^N x 2^N)."""
        if self._sparse_H is None:
            self._sparse_H = self._build_sparse()
        return self._sparse_H

    def _build_sparse(self) -> sparse.csr_matrix:
        N = self.num_sites
        dim = 2**N
        H = sparse.csr_matrix((dim, dim), dtype=complex)

        # ZZ interaction with PBC
        for i in range(N):
            j = (i + 1) % N
            sz_i = _kron_op(_SZ, i, N)
            sz_j = _kron_op(_SZ, j, N)
            H -= self.J * (sz_i @ sz_j)

        # Transverse field (sigma^x)
        for i in range(N):
            H -= self.hx * _kron_op(_SX, i, N)

        # Longitudinal field (sigma^z)
        if self.hz != 0.0:
            for i in range(N):
                H -= self.hz * _kron_op(_SZ, i, N)

        return H

    # --- NetKet interface (for VMC usage) ---

    @property
    def hilbert(self):
        if self._hilbert is None:
            import netket as nk
            graph = nk.graph.Chain(length=self.num_sites, pbc=True)
            self._hilbert = nk.hilbert.Spin(s=0.5, N=graph.n_nodes)
        return self._hilbert

    @property
    def operator(self):
        if self._nk_operator is None:
            self._nk_operator = self._build_nk_hamiltonian()
        return self._nk_operator

    def _build_nk_hamiltonian(self):
        import netket as nk
        hilbert = self.hilbert
        H = nk.operator.LocalOperator(hilbert, dtype=complex)
        for i in range(self.num_sites):
            j = (i + 1) % self.num_sites
            H -= self.J * (nk.operator.spin.sigmaz(hilbert, i) @ nk.operator.spin.sigmaz(hilbert, j))
        for i in range(self.num_sites):
            H -= self.hx * nk.operator.spin.sigmax(hilbert, i)
        if self.hz != 0.0:
            for i in range(self.num_sites):
                H -= self.hz * nk.operator.spin.sigmaz(hilbert, i)
        return H
