"""Heisenberg XXZ Model Hamiltonian (placeholder for future extension)."""

import netket as nk


class HeisenbergXXZ:
    """Heisenberg XXZ chain with periodic boundary conditions."""

    def __init__(self, num_sites: int, Jx: float = 1.0, Jy: float = 1.0, Jz: float = 1.0):
        self.num_sites = num_sites
        self.Jx = Jx
        self.Jy = Jy
        self.Jz = Jz

    @property
    def hilbert(self) -> nk.hilbert.Spin:
        graph = nk.graph.Chain(length=self.num_sites, pbc=True)
        return nk.hilbert.Spin(s=0.5, N=graph.n_nodes, total_sz=0)

    @property
    def operator(self) -> nk.operator.LocalOperator:
        raise NotImplementedError("Heisenberg model implementation pending.")
