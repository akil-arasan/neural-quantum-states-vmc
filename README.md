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

## Models

**Primary benchmark — Transverse-Field Ising Model** with periodic boundary conditions:

$$H = -J\sum_{i=1}^{N} \sigma_i^z\sigma_{i+1}^z - h_x\sum_{i=1}^{N}\sigma_i^x - h_z\sum_{i=1}^{N}\sigma_i^z$$

**Extension — Heisenberg antiferromagnetic chain** (isotropic, PBC, Sz=0 sector):

$$H = \frac{J}{4}\sum_{i=1}^{N} \vec{\sigma}_i \cdot \vec{\sigma}_{i+1}$$

## Methods

| Method | Purpose |
|--------|---------|
| Complex RBM | Primary NQS ansatz with log-cosh activation |
| MLP Wavefunction | Deep network comparison architecture |
| Variational Monte Carlo | Stochastic energy minimization |
| Stochastic Reconfiguration | Natural gradient optimizer |
| Exact Diagonalization | Ground-truth benchmark (N ≤ 12) |
| Metropolis-Hastings | MCMC sampling of spin configurations |

## Key Result

> The RBM neural quantum state reaches below **0.1% relative energy error** for the 1D TFIM
> up to N = 12 spins across all tested transverse field strengths (h/J = 0.5, 1.0, 1.5),
> benchmarked against exact diagonalization over 3 independent random seeds.

## Figures

1. **Energy convergence**: VMC energy vs. training iteration with ED baseline
2. **Phase diagram**: Ground-state energy and magnetization vs. h/J
3. **Spin–spin correlations**: C_zz(r) across the phase transition
4. **Finite-size scaling**: Energy gap closing near the quantum critical point
5. **VMC vs ED benchmark**: Relative error vs. system size with error bars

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
python -m scripts.run_ed_sweep

# Run VMC optimization for a single configuration
python -m scripts.run_vmc_tfim --N 12 --hx 1.0 --iterations 300

# Run VMC vs ED benchmark (multiple sizes, fields, seeds)
python -m scripts.run_vmc_benchmark

# Run phase transition analysis (ED observables + figures)
python -m scripts.run_phase_transition_analysis

# Run Heisenberg chain extension benchmark
python -m scripts.run_heisenberg_benchmark
```

## Running Tests

```bash
pytest tests/ -v
```

## Makefile Commands

| Command | Description |
|---------|-------------|
| `make install` | Install package in development mode |
| `make test` | Run all tests |
| `make ed` | Run ED sweep (all sizes and fields) |
| `make figures-ed` | Generate ED phase transition figures |
| `make vmc` | Run single VMC optimization (N=12) |
| `make benchmark` | Full VMC vs ED benchmark (3 seeds) |
| `make comparison` | RBM vs MLP architecture comparison |
| `make observables` | VMC observable analysis (magnetization + correlations) |
| `make heisenberg` | Heisenberg chain extension benchmark |
| `make figures` | Generate all figures |
| `make all` | Full pipeline (install + test + all experiments) |
| `make clean` | Remove all generated results |

## Compiling the Report

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
# Output: paper/main.pdf
```

## Limitations and Future Work

- System sizes limited to N ≤ 12 by ED reference; larger systems need DMRG comparison.
- The Heisenberg AFM extension shows the RBM struggles with sign-problematic Hamiltonians.
- The MLP comparison uses a single architecture; broader hyperparameter sweeps may help.
- Future: 2D frustrated systems, autoregressive NQS, finite-size scaling for critical exponents.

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
