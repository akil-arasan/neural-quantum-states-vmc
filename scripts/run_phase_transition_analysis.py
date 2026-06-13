"""Run phase transition analysis: compute observables from ED and produce figures.

Outputs:
    results/figures/ed_energy_gap_vs_h.png
    results/figures/ed_magnetization_vs_h.png
    results/figures/ed_correlation_functions.png
"""

import argparse
import numpy as np

from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_ground_state, exact_energy_gap
from src.analysis.observables import (
    magnetization_z, magnetization_x, abs_magnetization_z, spin_spin_correlation_zz,
)
from src.analysis.plotting import plot_energy_gap, plot_magnetization, plot_correlation_functions


def main():
    parser = argparse.ArgumentParser(description="ED phase transition analysis for TFIM")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument("--h-min", type=float, default=0.0)
    parser.add_argument("--h-max", type=float, default=2.0)
    parser.add_argument("--h-points", type=int, default=21)
    parser.add_argument("--corr-size", type=int, default=12,
                        help="System size for correlation function plot")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    args = parser.parse_args()

    h_values = np.linspace(args.h_min, args.h_max, args.h_points)

    # --- 1. Energy gap vs h for multiple sizes ---
    print("Computing energy gaps...")
    gaps = {}
    for N in args.sizes:
        gap_arr = []
        for h in h_values:
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=float(h))
            _, _, gap = exact_energy_gap(ham)
            gap_arr.append(gap)
        gaps[N] = np.array(gap_arr)
        print(f"  N={N} done")
    plot_energy_gap(h_values, gaps, args.output_dir)
    print(f"  Saved: {args.output_dir}/ed_energy_gap_vs_h.png")

    # --- 2. Magnetization vs h for multiple sizes ---
    print("Computing magnetization...")
    mag_data = {}
    for N in args.sizes:
        mz_abs_arr = []
        mx_arr = []
        for h in h_values:
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=float(h))
            _, psi = exact_ground_state(ham)
            mz_abs_arr.append(abs_magnetization_z(psi, N))
            mx_arr.append(magnetization_x(psi, N))
        mag_data[N] = {"mz_abs": np.array(mz_abs_arr), "mx": np.array(mx_arr)}
        print(f"  N={N} done")
    plot_magnetization(h_values, mag_data, args.output_dir)
    print(f"  Saved: {args.output_dir}/ed_magnetization_vs_h.png")

    # --- 3. Correlation functions at fixed N for select h values ---
    print(f"Computing correlations (N={args.corr_size})...")
    corr_h_values = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    corr_data = {}
    for h in corr_h_values:
        ham = TransverseFieldIsing(num_sites=args.corr_size, J=1.0, hx=h)
        _, psi = exact_ground_state(ham)
        corr_data[h] = spin_spin_correlation_zz(psi, args.corr_size)
    plot_correlation_functions(corr_data, args.corr_size, args.output_dir)
    print(f"  Saved: {args.output_dir}/ed_correlation_functions.png")

    print("\nPhase transition analysis complete.")


if __name__ == "__main__":
    main()
