"""Reproducibility utilities: seeding, environment info, run metadata.

Provides tools to ensure experiments are reproducible:
- Deterministic seeding across numpy and JAX
- Environment info logging
- Config and metadata saving for each run
"""

import sys
import json
import datetime
from pathlib import Path
from typing import Optional

import numpy as np


def set_seed(seed: int = 42) -> Optional[object]:
    """Set random seeds for reproducibility across all frameworks.

    Args:
        seed: Integer seed value.

    Returns:
        JAX PRNGKey if JAX is available, else None.
    """
    np.random.seed(seed)

    try:
        import jax
        return jax.random.PRNGKey(seed)
    except ImportError:
        return None


def get_environment() -> dict:
    """Collect package versions for reproducibility logging.

    Returns:
        Dict mapping package names to version strings.
    """
    info = {"python": sys.version.split()[0], "platform": sys.platform}
    packages = ["numpy", "scipy", "jax", "netket", "flax", "optax", "matplotlib", "pandas"]
    for pkg in packages:
        try:
            mod = __import__(pkg)
            info[pkg] = mod.__version__
        except ImportError:
            info[pkg] = "not installed"
    return info


def print_environment() -> None:
    """Print package versions to stdout."""
    info = get_environment()
    print(f"Python: {info['python']} ({info['platform']})")
    for k, v in info.items():
        if k not in ("python", "platform"):
            print(f"  {k}: {v}")


def ensure_dir(path: str) -> Path:
    """Create directory (and parents) if it doesn't exist.

    Args:
        path: Directory path to create.

    Returns:
        Path object for the directory.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_run_metadata(output_dir: str, config: dict, extra: dict = None) -> Path:
    """Save run metadata (config, environment, timestamp) to JSON.

    Args:
        output_dir: Directory to save metadata.
        config: Configuration dict used for the run.
        extra: Optional extra metadata (e.g. results summary).

    Returns:
        Path to the saved metadata file.
    """
    p = ensure_dir(output_dir)
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),
        "environment": get_environment(),
        "config": config,
    }
    if extra:
        metadata["results"] = extra

    meta_path = p / "run_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    return meta_path


def save_config(config: dict, output_path: str) -> Path:
    """Save a configuration dict as YAML.

    Args:
        config: Configuration dict.
        output_path: File path to save.

    Returns:
        Path to saved file.
    """
    import yaml
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return p


if __name__ == "__main__":
    print("=== NQS-VMC Environment ===")
    print_environment()
    print("\nReproducibility module loaded successfully.")
