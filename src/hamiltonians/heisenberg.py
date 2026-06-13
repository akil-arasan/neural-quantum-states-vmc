"""1D Heisenberg XXZ Spin Chain.

H = J * sum_i [S^x_i S^x_{i+1} + S^y_i S^y_{i+1} + Delta * S^z_i S^z_{i+1}]

For the isotropic case (Delta=1), this is the Heisenberg antiferromagnet.
Uses S = sigma/2 convention, so the Hamiltonian in terms of Pauli matrices is:
H = (J/4) * sum_i [sigma^x_i sigma^x_{i+1} + sigma^y_i sigma^y_{i+1} + Delta * sigma^z_i sigma^z_{i+1}]
"""

import numpy as np
from scipy import sparse

# Pauli matrices
_SZ = sparse.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
_SX = sparse.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
_SY = sparse.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
_I2 = sparse.eye(2, format="csr", dtype=complex)


def _kron_op(op, site, num_sites):
    """Place a single-site operator at given site in N-site chain."""
    ops = [_I2] * num_sites
    ops[site] = op
    result = ops[0]
    for o in ops[1:]:
        result = sparse.kron(result, o, format="csr")
    return result


class HeisenbergChain:
    """1D Heisenberg chain with periodic boundary conditions.

    H = (J/4) sum_i [sigma^x_i sigma^x_{i+1} + sigma^y_i sigma^y_{i+1}
                      + Delta * sigma^z_i sigma^z_{i+1}]

    Args:
        num_sites: Number of spin-1/2 sites.
        J: Exchange coupling (J>0 antiferromagnetic, J<0 ferromagnetic).
        Delta: Anisotropy parameter (Delta=1 for isotropic Heisenberg).
    """

    def __init__(self, num_sites: int, J: float = 1.0, Delta: float = 1.0):
        self.num_sites = num_sites
        self.J = J
        self.Delta = Delta
        self._sparse_H = None
        self._hilbert = None
        self._nk_operator = None

    def to_sparse(self) -> sparse.csr_matrix:
        """Build sparse Hamiltonian matrix (2^N x 2^N)."""
        if self._sparse_H is None:
            self._sparse_H = self._build_sparse()
        return self._sparse_H

    def _build_sparse(self) -> sparse.csr_matrix:
        N = self.num_sites
        dim = 2**N
        H = sparse.csr_matrix((dim, dim), dtype=complex)
        prefactor = self.J / 4.0

        for i in range(N):
            j = (i + 1) % N
            sx_i = _kron_op(_SX, i, N)
            sx_j = _kron_op(_SX, j, N)
            sy_i = _kron_op(_SY, i, N)
            sy_j = _kron_op(_SY, j, N)
            sz_i = _kron_op(_SZ, i, N)
            sz_j = _kron_op(_SZ, j, N)

            H += prefactor * (sx_i @ sx_j + sy_i @ sy_j + self.Delta * (sz_i @ sz_j))

        return H

    # --- NetKet interface ---

    @property
    def hilbert(self):
        if self._hilbert is None:
            import netket as nk
            graph = nk.graph.Chain(length=self.num_sites, pbc=True)
            # Restrict to total Sz=0 sector for antiferromagnet
            self._hilbert = nk.hilbert.Spin(s=0.5, N=graph.n_nodes, total_sz=0)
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
        prefactor = self.J / 4.0

        for i in range(self.num_sites):
            j = (i + 1) % self.num_sites
            H += prefactor * (
                nk.operator.spin.sigmax(hilbert, i) @ nk.operator.spin.sigmax(hilbert, j)
                + nk.operator.spin.sigmay(hilbert, i) @ nk.operator.spin.sigmay(hilbert, j)
                + self.Delta * (nk.operator.spin.sigmaz(hilbert, i) @ nk.operator.spin.sigmaz(hilbert, j))
            )
        return H
