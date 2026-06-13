"""Reproducibility utilities: seeding, environment info."""

import sys
from pathlib import Path


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all frameworks."""
    import numpy as np

    np.random.seed(seed)

    try:
        import jax
        # JAX uses explicit PRNG keys; this returns one for convenience
        return jax.random.PRNGKey(seed)
    except ImportError:
        return None


def print_environment():
    """Print package versions for reproducibility logging."""
    print(f"Python: {sys.version}")
    packages = ["numpy", "scipy", "jax", "netket", "flax", "optax", "matplotlib"]
    for pkg in packages:
        try:
            mod = __import__(pkg)
            print(f"  {pkg}: {mod.__version__}")
        except ImportError:
            print(f"  {pkg}: not installed")


if __name__ == "__main__":
    print("=== NQS-VMC Environment ===")
    print_environment()
    print("\nReproducibility module loaded successfully.")
