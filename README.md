# Neural Quantum States for the Transverse-Field Ising Model

**Variational Monte Carlo with JAX/NetKet**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-0.4%2B-green.svg)](https://github.com/google/jax)
[![NetKet](https://img.shields.io/badge/NetKet-3.0%2B-orange.svg)](https://www.netket.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Abstract

This project implements Neural Quantum State (NQS) variational ansätze for approximating
ground states of quantum many-body systems, with a focus on the one-dimensional
Transverse-Field Ising Model (TFIM). We employ Variational Monte Carlo (VMC) optimized
via Stochastic Reconfiguration (natural gradient descent) and benchmark against Exact
Diagonalization for systems up to N=12 sites. The implementation explores the quantum
phase transition between ferromagnetic and paramagnetic phases, computing magnetization
order parameters and spin–spin correlation functions to characterize critical behavior.

## Research Motivation

Understanding quantum phase transitions in many-body systems remains a central challenge
in condensed matter physics. Neural Quantum States — parameterized wavefunctions based on
neural network architectures — offer a powerful variational framework that scales beyond
the exponential limitations of exact methods. This project demonstrates:

- How complex-valued Restricted Boltzmann Machines (RBMs) can encode quantum correlations
- The effectiveness of Stochastic Reconfiguration for navigating the variational landscape
- Finite-size scaling analysis near the quantum critical point h/J = 1
- Comparison of different NQS architectures (RBM, MLP, autoregressive) for ground-state approximation

## Model

The Transverse-Field Ising Model with periodic boundary conditions:

$$H = -J\sum_{i=1}^{N} \sigma_i^z\sigma_{i+1}^z - h_x\sum_{i=1}^{N}\sigma_i^x - h_z\sum_{i=1}^{N}\sigma_i^z$$

## Methods

| Method | Purpose |
|--------|---------|
| Complex RBM | Primary NQS ansatz with log-cosh activation |
| MLP Wavefunction | Deep network comparison architecture |
| Variational Monte Carlo | Stochastic energy minimization |
| Stochastic Reconfiguration | Natural gradient optimizer |
| Exact Diagonalization | Ground-truth benchmark (N ≤ 12) |
| Metropolis-Hastings | MCMC sampling of spin configurations |

## Planned Figures

1. **Energy convergence**: VMC energy vs. training iteration with ED baseline
2. **Phase diagram**: Ground-state energy and magnetization vs. h/J
3. **Spin–spin correlations**: C_zz(r) across the phase transition
4. **Finite-size scaling**: Critical exponents from multiple system sizes
5. **Architecture comparison**: RBM vs. MLP vs. autoregressive accuracy

## Installation

```bash
# Clone the repository
git clone https://github.com/<username>/neural-quantum-states-vmc.git
cd neural-quantum-states-vmc

# Create conda environment
conda env create -f environment.yml
conda activate nqs-vmc

# Install package in development mode
pip install -e .
```

## Quick Start

```bash
# Run exact diagonalization sweep
python scripts/run_ed_sweep.py --config configs/tfim_1d_rbm.yaml

# Run VMC optimization
python scripts/run_vmc_tfim.py --config configs/tfim_1d_rbm.yaml

# Run full phase transition analysis
python scripts/run_phase_transition_analysis.py --config configs/sweep_system_size.yaml
```

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
neural-quantum-states-vmc/
├── configs/          # YAML configuration files
├── src/              # Source code (installable package)
│   ├── hamiltonians/ # Hamiltonian definitions (TFIM, Heisenberg)
│   ├── models/       # NQS architectures (RBM, MLP, autoregressive)
│   ├── training/     # VMC loop, optimizers, callbacks
│   ├── baselines/    # Exact diagonalization, mean-field
│   ├── analysis/     # Observables, finite-size scaling, plotting
│   └── utils/        # Configuration, reproducibility utilities
├── experiments/      # Jupyter notebooks for exploration
├── scripts/          # Reproducible CLI experiment runners
├── results/          # Output data and figures
├── tests/            # Unit and integration tests
└── paper/            # Mini-report and publication figures
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{nqs_vmc_2025,
  author = {Evinaki},
  title = {Neural Quantum States for the Transverse-Field Ising Model},
  year = {2025},
  url = {https://github.com/<username>/neural-quantum-states-vmc}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
