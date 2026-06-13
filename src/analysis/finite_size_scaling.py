"""Finite-size scaling analysis tools."""

import numpy as np


def binder_cumulant(m2: float, m4: float) -> float:
    """Binder cumulant U = 1 - <m^4> / (3 <m^2>^2)."""
    if m2 == 0:
        return 0.0
    return 1.0 - m4 / (3.0 * m2**2)


def scaling_collapse(sizes: list, observable: list, hx_values: list, nu: float, beta: float):
    """Attempt data collapse with given critical exponents (placeholder)."""
    raise NotImplementedError("Finite-size scaling collapse not yet implemented.")
