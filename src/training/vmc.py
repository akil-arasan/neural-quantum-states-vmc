"""Variational Monte Carlo training with NetKet.

Provides:
- build_vmc: Construct VMC driver from config (supports TFIM, Heisenberg, etc.).
- run_vmc: Execute training loop with logging to CSV.
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import netket as nk

from src.models.rbm import ComplexRBM
from src.models.mlp_wavefunction import MLPWavefunction


def _build_model(model_cfg: dict):
    """Instantiate NQS model from configuration."""
    name = model_cfg.get("name", "ComplexRBM")

    if name == "ComplexRBM":
        return ComplexRBM(
            alpha=model_cfg.get("alpha", 4),
            use_visible_bias=model_cfg.get("use_visible_bias", True),
        )
    elif name == "MLPWavefunction":
        hidden_dims = tuple(model_cfg.get("hidden_dims", [32, 32]))
        return MLPWavefunction(hidden_dims=hidden_dims)
    else:
        raise ValueError(f"Unknown model: {name}. Available: ComplexRBM, MLPWavefunction")


def _build_hamiltonian(ham_cfg: dict):
    """Instantiate Hamiltonian from configuration."""
    name = ham_cfg.get("name", "TFIM")

    if name == "TFIM":
        from src.hamiltonians.tfim import TransverseFieldIsing
        return TransverseFieldIsing(
            num_sites=ham_cfg["num_sites"],
            J=ham_cfg.get("J", 1.0),
            hx=ham_cfg.get("hx", 1.0),
            hz=ham_cfg.get("hz", 0.0),
        )
    elif name == "Heisenberg":
        from src.hamiltonians.heisenberg import HeisenbergChain
        return HeisenbergChain(
            num_sites=ham_cfg["num_sites"],
            J=ham_cfg.get("J", 1.0),
            Delta=ham_cfg.get("Delta", 1.0),
        )
    else:
        raise ValueError(f"Unknown hamiltonian: {name}. Available: TFIM, Heisenberg")


def build_vmc(config: dict, hamiltonian=None) -> tuple:
    """Build VMC driver from configuration.

    Args:
        config: Configuration dict with 'model', 'hamiltonian', 'training' keys.
        hamiltonian: Optional pre-built Hamiltonian object. If None, built from config.

    Returns:
        (driver, hamiltonian)
    """
    model_cfg = config["model"]
    train_cfg = config["training"]
    seed = config.get("seed", 42)

    # Hamiltonian
    if hamiltonian is None:
        hamiltonian = _build_hamiltonian(config["hamiltonian"])

    # Model
    model = _build_model(model_cfg)

    # Sampler — use MetropolisExchange for Heisenberg (conserves total Sz)
    ham_name = config.get("hamiltonian", {}).get("name", "TFIM")
    if ham_name == "Heisenberg":
        graph = nk.graph.Chain(length=hamiltonian.num_sites, pbc=True)
        sampler = nk.sampler.MetropolisExchange(
            hamiltonian.hilbert, graph=graph, n_chains=train_cfg.get("num_chains", 16)
        )
    else:
        sampler = nk.sampler.MetropolisLocal(
            hamiltonian.hilbert, n_chains=train_cfg.get("num_chains", 16)
        )

    # Variational state
    vstate = nk.vqs.MCState(
        sampler=sampler,
        model=model,
        n_samples=train_cfg.get("num_samples", 1024),
        seed=seed,
    )

    # Optimizer with Stochastic Reconfiguration
    optimizer = nk.optimizer.Sgd(learning_rate=train_cfg.get("learning_rate", 0.01))
    sr = nk.optimizer.SR(diag_shift=train_cfg.get("diag_shift", 0.01), holomorphic=True)

    # VMC driver
    driver = nk.VMC(
        hamiltonian=hamiltonian.operator,
        optimizer=optimizer,
        preconditioner=sr,
        variational_state=vstate,
    )

    return driver, hamiltonian


def run_vmc(config: dict, hamiltonian=None, output_path: str = None, verbose: bool = True) -> pd.DataFrame:
    """Run VMC optimization and return training log as DataFrame.

    Args:
        config: Full configuration dict.
        hamiltonian: Optional pre-built Hamiltonian object.
        output_path: If provided, save CSV to this path.
        verbose: Print progress during training.

    Returns:
        DataFrame with columns: iteration, energy_mean, energy_error,
        variance, acceptance_rate, runtime_seconds.
    """
    train_cfg = config["training"]
    num_iterations = train_cfg.get("num_iterations", 500)

    warnings.filterwarnings("ignore", category=UserWarning, message=".*[Hh]olomorphic.*")

    driver, hamiltonian = build_vmc(config, hamiltonian=hamiltonian)

    log = nk.logging.RuntimeLog()
    t_start = time.time()

    if verbose:
        driver.run(n_iter=num_iterations, out=log)
    else:
        driver.run(n_iter=num_iterations, out=log, show_progress=False)

    total_time = time.time() - t_start

    data = log.data
    energy_mean = np.array(data["Energy"]["Mean"]).real
    energy_var = np.array(data["Energy"]["Variance"]).real
    energy_err = np.array(data["Energy"]["Sigma"]).real
    acceptance = np.array(data["acceptance"]["value"])

    n_steps = len(energy_mean)
    runtime = np.linspace(0, total_time, n_steps)

    df = pd.DataFrame({
        "iteration": np.arange(n_steps),
        "energy_mean": energy_mean,
        "energy_error": energy_err,
        "variance": energy_var,
        "acceptance_rate": acceptance,
        "runtime_seconds": runtime,
    })

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        if verbose:
            print(f"\n  Log saved to {path}")

    return df
