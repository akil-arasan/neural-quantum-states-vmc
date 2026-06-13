"""Tests for reproducibility, configuration, imports, and output schema."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config, validate_config
from src.utils.reproducibility import (
    set_seed, get_environment, ensure_dir, save_run_metadata, save_config,
)


# --- Import tests ---

def test_import_src():
    import src


def test_import_utils():
    from src.utils import load_config, set_seed, validate_config, ensure_dir


def test_import_hamiltonians():
    from src.hamiltonians import TransverseFieldIsing, HeisenbergChain


def test_import_models():
    from src.models import ComplexRBM, MLPWavefunction


def test_import_baselines():
    from src.baselines import exact_ground_state, exact_energy_gap


def test_import_analysis():
    from src.analysis import estimate_all_observables


# --- Configuration tests ---

def test_load_config_tfim():
    config = load_config("configs/tfim_1d_rbm.yaml")
    assert config["model"]["name"] == "ComplexRBM"
    assert config["hamiltonian"]["name"] == "TFIM"
    assert config["hamiltonian"]["num_sites"] == 12
    assert config["training"]["num_iterations"] == 500
    assert config["seed"] == 42


def test_load_config_mlp():
    config = load_config("configs/tfim_1d_mlp.yaml")
    assert config["model"]["name"] == "MLPWavefunction"
    assert config["model"]["hidden_dims"] == [32, 32]


def test_load_config_heisenberg():
    config = load_config("configs/heisenberg_1d.yaml")
    assert config["hamiltonian"]["name"] == "Heisenberg"
    assert config["hamiltonian"]["Delta"] == 1.0


def test_load_config_sweep():
    config = load_config("configs/sweep_system_size.yaml")
    assert "sweep" in config
    assert 1.0 in config["sweep"]["values"]


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config("configs/nonexistent.yaml")


def test_validate_config_passes():
    config = {"model": {"name": "RBM"}, "hamiltonian": {"num_sites": 4}, "training": {}}
    validate_config(config)  # should not raise


def test_validate_config_fails():
    config = {"model": {"name": "RBM"}}
    with pytest.raises(KeyError, match="Missing required config key"):
        validate_config(config, required_keys=["hamiltonian.num_sites"])


# --- Reproducibility tests ---

def test_set_seed_returns_key():
    key = set_seed(123)
    assert key is not None


def test_set_seed_deterministic():
    """Numpy random should be deterministic after seeding."""
    set_seed(42)
    a = np.random.rand(5)
    set_seed(42)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)


def test_get_environment():
    env = get_environment()
    assert "python" in env
    assert "numpy" in env
    assert env["numpy"] != "not installed"


def test_ensure_dir():
    with tempfile.TemporaryDirectory() as tmp:
        new_dir = Path(tmp) / "a" / "b" / "c"
        result = ensure_dir(str(new_dir))
        assert result.exists()
        assert result.is_dir()


def test_save_run_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        config = {"model": {"name": "test"}, "seed": 1}
        meta_path = save_run_metadata(tmp, config, extra={"energy": -1.5})
        assert meta_path.exists()
        with open(meta_path) as f:
            data = json.load(f)
        assert "timestamp" in data
        assert "environment" in data
        assert data["config"]["seed"] == 1
        assert data["results"]["energy"] == -1.5


def test_save_config():
    with tempfile.TemporaryDirectory() as tmp:
        config = {"model": {"name": "RBM", "alpha": 4}}
        out = save_config(config, str(Path(tmp) / "test.yaml"))
        assert out.exists()
        loaded = load_config(str(out))
        assert loaded["model"]["alpha"] == 4


# --- CSV output schema tests ---

def test_ed_sweep_csv_schema():
    """ED sweep CSV should have required columns."""
    csv_path = Path("results/raw/ed_tfim_sweep.csv")
    if not csv_path.exists():
        pytest.skip("ED sweep not yet run")
    df = pd.read_csv(csv_path)
    required_cols = ["N", "J", "h", "ground_energy", "energy_per_site", "gap"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    assert len(df) > 0
    assert df["ground_energy"].notna().all()


def test_vmc_benchmark_csv_schema():
    """VMC benchmark CSV should have required columns."""
    csv_path = Path("results/processed/vmc_vs_ed_summary.csv")
    if not csv_path.exists():
        pytest.skip("VMC benchmark not yet run")
    df = pd.read_csv(csv_path)
    required_cols = ["N", "h", "seed", "ed_energy", "vmc_energy", "rel_error"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    assert df["rel_error"].notna().all()
    assert (df["rel_error"] >= 0).all()


def test_heisenberg_csv_schema():
    """Heisenberg benchmark CSV should have required columns."""
    csv_path = Path("results/processed/heisenberg_vmc_vs_ed.csv")
    if not csv_path.exists():
        pytest.skip("Heisenberg benchmark not yet run")
    df = pd.read_csv(csv_path)
    required_cols = ["N", "J", "Delta", "ed_energy", "vmc_energy", "rel_error"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"


def test_model_comparison_csv_schema():
    """Model comparison CSV should have required columns."""
    csv_path = Path("results/processed/model_comparison.csv")
    if not csv_path.exists():
        pytest.skip("Model comparison not yet run")
    df = pd.read_csv(csv_path)
    required_cols = ["model", "N", "h", "ed_energy", "vmc_energy", "rel_error", "runtime_s"]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    assert set(df["model"].unique()) == {"RBM (a=4)", "MLP [32,32]"}
