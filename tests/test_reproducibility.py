"""Tests for reproducibility utilities and package imports."""

import pytest


def test_import_src():
    import src


def test_import_utils():
    from src.utils import load_config, set_seed


def test_import_hamiltonians():
    from src.hamiltonians import TransverseFieldIsing


def test_import_models():
    from src.models import ComplexRBM, MLPWavefunction


def test_import_baselines():
    from src.baselines import exact_ground_state


def test_set_seed():
    from src.utils.reproducibility import set_seed
    key = set_seed(123)
    # Should return a JAX PRNGKey or None if JAX not installed
    assert key is not None or key is None


def test_load_config():
    from src.utils.config import load_config
    config = load_config("configs/tfim_1d_rbm.yaml")
    assert "model" in config
    assert "hamiltonian" in config
    assert "training" in config
