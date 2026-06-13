"""Mean-field theory baseline (placeholder for future extension)."""


def mean_field_energy_tfim(J: float, hx: float, num_sites: int) -> float:
    """Simple mean-field estimate for TFIM ground-state energy."""
    import numpy as np

    # Mean-field: E/N = -sqrt(J^2 + hx^2) for the 1D TFIM
    return -num_sites * np.sqrt(J**2 + hx**2)
