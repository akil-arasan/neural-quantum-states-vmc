"""Run exact diagonalization sweep over system sizes and h/J values.

Outputs results to results/raw/ed_tfim_sweep.csv with columns:
    N, J, h, ground_energy, energy_per_site, gap
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_energy_gap


def main():
    parser = argparse.ArgumentParser(description="ED sweep for 1D TFIM")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument("--h-min", type=float, default=0.0)
    parser.add_argument("--h-max", type=float, default=2.0)
    parser.add_argument("--h-points", type=int, default=21)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--output", type=str, default="results/raw/ed_tfim_sweep.csv")
    args = parser.parse_args()

    h_values = np.linspace(args.h_min, args.h_max, args.h_points)
    records = []

    for N in args.sizes:
        print(f"N={N}:")
        for h in h_values:
            ham = TransverseFieldIsing(num_sites=N, J=args.J, hx=float(h))
            e0, e1, gap = exact_energy_gap(ham)
            records.append({
                "N": N,
                "J": args.J,
                "h": float(h),
                "ground_energy": e0,
                "energy_per_site": e0 / N,
                "gap": gap,
            })
            print(f"  h/J={h:.3f}  E0={e0:.8f}  E0/N={e0/N:.8f}  gap={gap:.8f}")

    df = pd.DataFrame(records)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
