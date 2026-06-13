"""Heisenberg chain VMC vs ED benchmark.

Trains RBM-VMC on the 1D isotropic Heisenberg antiferromagnet (J=1, Delta=1)
for N = 4, 6, 8, 10, 12 and compares against exact diagonalization.

Output:
    results/processed/heisenberg_vmc_vs_ed.csv
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.hamiltonians.heisenberg import HeisenbergChain
from src.baselines.exact_diagonalization import exact_ground_state
from src.training.vmc import run_vmc


def main():
    parser = argparse.ArgumentParser(description="Heisenberg chain VMC vs ED benchmark")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--Delta", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results/processed/heisenberg_vmc_vs_ed.csv")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")

    print("=== Heisenberg Chain: VMC vs ED ===")
    print(f"  J={args.J}, Delta={args.Delta}, Sizes={args.sizes}")
    print(f"  Iterations={args.iterations}, Samples={args.samples}")
    print()

    records = []

    for N in args.sizes:
        print(f"N={N}:", flush=True)

        # ED
        ham = HeisenbergChain(num_sites=N, J=args.J, Delta=args.Delta)
        ed_energy, _ = exact_ground_state(ham)
        print(f"  ED energy: {ed_energy:.8f} ({ed_energy/N:.8f} per site)")

        # VMC
        config = {
            "model": {"name": "ComplexRBM", "alpha": 4, "use_visible_bias": True},
            "hamiltonian": {"name": "Heisenberg", "num_sites": N, "J": args.J, "Delta": args.Delta},
            "training": {
                "learning_rate": 0.01,
                "diag_shift": 0.01,
                "num_samples": args.samples,
                "num_iterations": args.iterations,
                "num_chains": 16,
            },
            "seed": args.seed,
        }

        t0 = time.time()
        df = run_vmc(config, verbose=False)
        runtime = time.time() - t0

        vmc_energy = df["energy_mean"].iloc[-1]
        vmc_err = df["energy_error"].iloc[-1]
        vmc_var = df["variance"].iloc[-1]
        abs_err = abs(vmc_energy - ed_energy)
        rel_err = abs_err / abs(ed_energy)

        print(f"  VMC energy: {vmc_energy:.8f} +/- {vmc_err:.6f}")
        print(f"  Rel error:  {rel_err:.2e}  ({runtime:.1f}s)")

        records.append({
            "N": N,
            "J": args.J,
            "Delta": args.Delta,
            "ed_energy": ed_energy,
            "ed_energy_per_site": ed_energy / N,
            "vmc_energy": vmc_energy,
            "vmc_energy_per_site": vmc_energy / N,
            "vmc_error": vmc_err,
            "vmc_variance": vmc_var,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "runtime_s": runtime,
        })

    # Save
    out_df = pd.DataFrame(records)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    # Summary
    print("\n=== Summary ===")
    print(out_df[["N", "ed_energy", "vmc_energy", "rel_error"]].to_string(index=False))
    max_rel = out_df["rel_error"].max() * 100
    print(f"\n  Max relative error: {max_rel:.3f}%")
    print("\nHeisenberg benchmark complete.")


if __name__ == "__main__":
    main()
