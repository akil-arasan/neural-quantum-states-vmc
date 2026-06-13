"""Variational Monte Carlo training for TFIM with NetKet.

Provides:
- build_vmc: Construct VMC driver from config dict.
- run_vmc: Execute training loop with logging to CSV.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import netket as nk

from src.hamiltonians.tfim import TransverseFieldIsing
from src.models.rbm import ComplexRBM


def build_vmc(config: dict) -> tuple:
    """Build VMC driver and Hamiltonian from configuration.

    Returns:
        (driver, hamiltonian, variational_state)
    """
    ham_cfg = config["hamiltonian"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    seed = config.get("seed", 42)

    # Hamiltonian (NetKet interface)
    hamiltonian = TransverseFieldIsing(
        num_sites=ham_cfg["num_sites"],
        J=ham_cfg["J"],
        hx=ham_cfg["hx"],
        hz=ham_cfg.get("hz", 0.0),
    )

    # Model
    model = ComplexRBM(
        alpha=model_cfg.get("alpha", 4),
        use_visible_bias=model_cfg.get("use_visible_bias", True),
    )

    # Sampler
    sampler = nk.sampler.MetropolisLocal(
        hamiltonian.hilbert,
        n_chains=train_cfg.get("num_chains", 16),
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
    sr = nk.optimizer.SR(diag_shift=train_cfg.get("diag_shift", 0.01))

    # VMC driver
    driver = nk.VMC(
        hamiltonian=hamiltonian.operator,
        optimizer=optimizer,
        preconditioner=sr,
        variational_state=vstate,
    )

    return driver, hamiltonian, vstate


def run_vmc(config: dict, output_path: str = None) -> pd.DataFrame:
    """Run VMC optimization and return training log as DataFrame.

    Args:
        config: Full configuration dict.
        output_path: If provided, save CSV to this path.

    Returns:
        DataFrame with columns: iteration, energy_mean, energy_error,
        variance, acceptance_rate, runtime_seconds.
    """
    train_cfg = config["training"]
    num_iterations = train_cfg.get("num_iterations", 500)

    driver, hamiltonian, vstate = build_vmc(config)

    # Training loop with manual logging for fine-grained control
    records = []
    t_start = time.time()

    for step in range(num_iterations):
        t_step = time.time()
        # One VMC step
        log = driver.advance()

        # Extract stats
        energy_stats = vstate.expect(hamiltonian.operator)
        e_mean = energy_stats.mean.real
        e_err = energy_stats.error_of_mean.real if hasattr(energy_stats, 'error_of_mean') else 0.0
        e_var = energy_stats.variance.real

        # Acceptance rate
        try:
            acc = float(vstate.sampler_state.acceptance)
        except (AttributeError, TypeError):
            acc = np.nan

        elapsed = time.time() - t_start

        records.append({
            "iteration": step,
            "energy_mean": float(e_mean),
            "energy_error": float(e_err),
            "variance": float(e_var),
            "acceptance_rate": float(acc),
            "runtime_seconds": elapsed,
        })

        if step % 50 == 0 or step == num_iterations - 1:
            print(f"  step {step:4d}  E={e_mean:.6f} ± {e_err:.6f}  var={e_var:.4f}  t={elapsed:.1f}s")

    df = pd.DataFrame(records)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"  Log saved to {path}")

    return df
