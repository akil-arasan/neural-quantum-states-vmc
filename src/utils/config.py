"""Configuration loading and validation.

Provides YAML config loading with schema validation and clear error messages.
"""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str) -> dict:
    """Load YAML configuration file.

    Args:
        path: Path to YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If config file is empty or invalid.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Available configs: {list(Path('configs').glob('*.yaml'))}"
        )
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config file is empty: {path}")

    return config


def validate_config(config: dict, required_keys: list[str] = None) -> None:
    """Validate that required keys exist in configuration.

    Args:
        config: Configuration dict to validate.
        required_keys: List of dot-separated key paths (e.g. 'hamiltonian.num_sites').

    Raises:
        KeyError: If a required key is missing, with a helpful error message.
    """
    if required_keys is None:
        required_keys = ["model", "hamiltonian", "training"]

    for key_path in required_keys:
        parts = key_path.split(".")
        obj = config
        for part in parts:
            if not isinstance(obj, dict) or part not in obj:
                raise KeyError(
                    f"Missing required config key: '{key_path}'\n"
                    f"Current config keys at this level: {list(obj.keys()) if isinstance(obj, dict) else 'N/A'}"
                )
            obj = obj[part]
