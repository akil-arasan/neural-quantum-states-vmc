"""Exact Diagonalization for small quantum spin systems.

Uses scipy.sparse.linalg.eigsh for efficient sparse diagonalization.
"""

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy import sparse


def exact_ground_state(hamiltonian) -> tuple[float, np.ndarray]:
    """Compute ground state energy and wavefunction.

    Args:
        hamiltonian: Object with .to_sparse() method returning a scipy sparse matrix.

    Returns:
        (ground_state_energy, ground_state_vector)
    """
    H = hamiltonian.to_sparse()
    eigenvalues, eigenvectors = eigsh(H, k=1, which="SA")
    return float(eigenvalues[0].real), eigenvectors[:, 0]


def exact_energy_gap(hamiltonian) -> tuple[float, float, float]:
    """Compute ground state energy, first excited energy, and the gap.

    Args:
        hamiltonian: Object with .to_sparse() method.

    Returns:
        (ground_energy, first_excited_energy, gap)
    """
    H = hamiltonian.to_sparse()
    dim = H.shape[0]
    # For very small systems, use dense diag
    k = min(2, dim - 1)
    eigenvalues, _ = eigsh(H, k=k, which="SA")
    eigenvalues = np.sort(eigenvalues.real)
    e0 = float(eigenvalues[0])
    e1 = float(eigenvalues[1]) if k > 1 else e0
    return e0, e1, e1 - e0
