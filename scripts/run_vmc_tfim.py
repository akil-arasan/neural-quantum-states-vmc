"""Run VMC optimization for TFIM with RBM Neural Quantum State.

Usage:
    python -m scripts.run_vmc_tfim --config configs/tfim_1d_rbm.yaml
    python -m scripts.run_vmc_tfim --N 12 --hx 1.0 --alpha 4 --iterations 500

Output:
    results/raw/vmc_tfim_rbm_N{N}_h{h}_seed{seed}.csv
"""

import argparse
from src.utils.config import load_config
from src.utils.reproducibility import set_seed
from src.training.vmc import run_vmc
from src.baselines.exact_diagonalization import exact_ground_state
from src.hamiltonians.tfim import TransverseFieldIsing


def main():
    parser = argparse.ArgumentParser(description="VMC training for TFIM")
    parser.add_argument("--config", type=str, default=None)
    # Override options
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--hx", type=float, default=None)
    parser.add_argument("--J", type=float, default=None)
    parser.add_argument("--alpha", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # Load base config or use defaults
    if args.config:
        config = load_config(args.config)
    else:
        config = {
            "model": {"name": "ComplexRBM", "alpha": 4, "use_visible_bias": True},
            "hamiltonian": {"name": "TFIM", "num_sites": 12, "J": 1.0, "hx": 1.0, "hz": 0.0},
            "training": {
                "optimizer": "sr",
                "learning_rate": 0.01,
                "diag_shift": 0.01,
                "num_samples": 1024,
                "num_iterations": 500,
                "num_chains": 16,
            },
            "seed": 42,
        }

    # Apply CLI overrides
    if args.N is not None:
        config["hamiltonian"]["num_sites"] = args.N
    if args.hx is not None:
        config["hamiltonian"]["hx"] = args.hx
    if args.J is not None:
        config["hamiltonian"]["J"] = args.J
    if args.alpha is not None:
        config["model"]["alpha"] = args.alpha
    if args.iterations is not None:
        config["training"]["num_iterations"] = args.iterations
    if args.samples is not None:
        config["training"]["num_samples"] = args.samples
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.seed is not None:
        config["seed"] = args.seed

    N = config["hamiltonian"]["num_sites"]
    hx = config["hamiltonian"]["hx"]
    seed = config.get("seed", 42)

    print(f"=== VMC Training: TFIM N={N}, h/J={hx}, seed={seed} ===")
    set_seed(seed)

    # Compute ED reference
    ham_ed = TransverseFieldIsing(num_sites=N, J=config["hamiltonian"]["J"], hx=hx)
    ed_energy, _ = exact_ground_state(ham_ed)
    print(f"ED ground-state energy: {ed_energy:.8f} ({ed_energy/N:.8f} per site)")

    # Run VMC
    output_path = f"results/raw/vmc_tfim_rbm_N{N}_h{hx}_seed{seed}.csv"
    print(f"\nStarting VMC ({config['training']['num_iterations']} iterations)...")
    df = run_vmc(config, output_path=output_path)

    # Summary
    final_energy = df["energy_mean"].iloc[-1]
    relative_error = abs(final_energy - ed_energy) / abs(ed_energy)
    print(f"\n=== Results ===")
    print(f"  Final VMC energy:  {final_energy:.8f}")
    print(f"  ED energy:         {ed_energy:.8f}")
    print(f"  Relative error:    {relative_error:.2e}")
    print(f"  Total runtime:     {df['runtime_seconds'].iloc[-1]:.1f}s")


if __name__ == "__main__":
    main()
