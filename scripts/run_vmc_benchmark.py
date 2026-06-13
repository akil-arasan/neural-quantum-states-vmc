"""Run VMC vs ED benchmark across system sizes, fields, and random seeds.

Produces:
    results/processed/vmc_vs_ed_summary.csv
    results/figures/vmc_energy_convergence.png
    results/figures/vmc_vs_ed_energy_per_site.png
    results/figures/vmc_relative_error_vs_size.png
    results/figures/vmc_error_bars.png
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_ground_state
from src.training.vmc import run_vmc
from src.analysis.plotting import set_style, save_figure


def run_benchmark(sizes, h_values, seeds, iterations, samples):
    """Run VMC for all configurations and return results + training logs."""
    records = []
    training_logs = {}  # key: (N, h, seed) -> DataFrame

    for N in sizes:
        for h in h_values:
            # ED reference
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=h)
            ed_energy, _ = exact_ground_state(ham)

            for seed in seeds:
                print(f"  N={N}, h/J={h:.1f}, seed={seed}...", end=" ", flush=True)
                config = {
                    "model": {"alpha": 4, "use_visible_bias": True},
                    "hamiltonian": {"num_sites": N, "J": 1.0, "hx": h, "hz": 0.0},
                    "training": {
                        "learning_rate": 0.01,
                        "diag_shift": 0.01,
                        "num_samples": samples,
                        "num_iterations": iterations,
                        "num_chains": 16,
                    },
                    "seed": seed,
                }

                t0 = time.time()
                output_path = f"results/raw/vmc_tfim_rbm_N{N}_h{h}_seed{seed}.csv"
                df = run_vmc(config, output_path=output_path, verbose=False)
                runtime = time.time() - t0

                final_energy = df["energy_mean"].iloc[-1]
                final_error = df["energy_error"].iloc[-1]
                final_variance = df["variance"].iloc[-1]
                abs_err = abs(final_energy - ed_energy)
                rel_err = abs_err / abs(ed_energy)

                records.append({
                    "N": N,
                    "h": h,
                    "seed": seed,
                    "ed_energy": ed_energy,
                    "ed_energy_per_site": ed_energy / N,
                    "vmc_energy": final_energy,
                    "vmc_energy_per_site": final_energy / N,
                    "vmc_error": final_error,
                    "vmc_variance": final_variance,
                    "abs_error": abs_err,
                    "rel_error": rel_err,
                    "runtime_s": runtime,
                })
                training_logs[(N, h, seed)] = df
                print(f"E_vmc={final_energy:.4f}, rel_err={rel_err:.2e}, {runtime:.1f}s")

    return pd.DataFrame(records), training_logs


def plot_energy_convergence(training_logs, sizes, h_values, seeds, output_dir):
    """Plot VMC energy vs iteration for select configurations."""
    set_style()
    fig, axes = plt.subplots(1, len(h_values), figsize=(5 * len(h_values), 4.5), sharey=False)
    if len(h_values) == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(sizes)))

    for ax, h in zip(axes, h_values):
        for idx, N in enumerate(sizes):
            # Use first seed for convergence plot
            seed = seeds[0]
            key = (N, h, seed)
            if key not in training_logs:
                continue
            df = training_logs[key]
            ax.plot(df["iteration"], df["energy_mean"], color=colors[idx],
                    label=f"N={N}", alpha=0.85)
            # ED line
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=h)
            ed_e, _ = exact_ground_state(ham)
            ax.axhline(ed_e, color=colors[idx], linestyle="--", alpha=0.5)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Energy")
        ax.set_title(f"$h/J = {h}$")
        ax.legend(fontsize=8)

    fig.suptitle("VMC Energy Convergence (dashed = ED)", fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, "vmc_energy_convergence", output_dir)


def plot_vmc_vs_ed_energy(summary_df, output_dir):
    """Plot VMC vs ED energy per site."""
    set_style()
    fig, ax = plt.subplots()

    # Average over seeds
    grouped = summary_df.groupby(["N", "h"]).agg(
        ed=("ed_energy_per_site", "first"),
        vmc_mean=("vmc_energy_per_site", "mean"),
        vmc_std=("vmc_energy_per_site", "std"),
    ).reset_index()

    markers = ["o", "s", "^"]
    h_values = sorted(summary_df["h"].unique())

    for idx, h in enumerate(h_values):
        subset = grouped[grouped["h"] == h]
        ax.plot(subset["N"], subset["ed"], "k--", alpha=0.5)
        ax.errorbar(subset["N"], subset["vmc_mean"], yerr=subset["vmc_std"],
                    marker=markers[idx], capsize=3, label=f"VMC h/J={h}")
        ax.scatter(subset["N"], subset["ed"], marker="x", color="black", s=40, zorder=5)

    ax.set_xlabel("System size $N$")
    ax.set_ylabel("Energy per site $E_0/N$")
    ax.set_title("VMC vs ED: Energy per Site")
    ax.legend()
    # Add "x = ED" to legend
    ax.scatter([], [], marker="x", color="black", label="ED (exact)")
    ax.legend()

    save_figure(fig, "vmc_vs_ed_energy_per_site", output_dir)


def plot_relative_error_vs_size(summary_df, output_dir):
    """Plot relative energy error vs system size."""
    set_style()
    fig, ax = plt.subplots()

    grouped = summary_df.groupby(["N", "h"]).agg(
        rel_err_mean=("rel_error", "mean"),
        rel_err_std=("rel_error", "std"),
    ).reset_index()

    markers = ["o", "s", "^"]
    h_values = sorted(summary_df["h"].unique())

    for idx, h in enumerate(h_values):
        subset = grouped[grouped["h"] == h]
        ax.errorbar(subset["N"], subset["rel_err_mean"] * 100,
                    yerr=subset["rel_err_std"] * 100,
                    marker=markers[idx], capsize=3, label=f"h/J={h}")

    ax.set_xlabel("System size $N$")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("VMC Relative Energy Error vs System Size")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, "vmc_relative_error_vs_size", output_dir)


def plot_error_bars_across_seeds(summary_df, output_dir):
    """Plot energy with error bars across random seeds."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    h_values = sorted(summary_df["h"].unique())
    sizes = sorted(summary_df["N"].unique())
    width = 0.25
    x_base = np.arange(len(sizes))

    for idx, h in enumerate(h_values):
        subset = summary_df[summary_df["h"] == h]
        grouped = subset.groupby("N").agg(
            vmc_mean=("vmc_energy_per_site", "mean"),
            vmc_std=("vmc_energy_per_site", "std"),
            ed=("ed_energy_per_site", "first"),
        ).reset_index()

        offset = (idx - 1) * width
        ax.bar(x_base + offset, grouped["vmc_mean"] - grouped["ed"],
               width=width, yerr=grouped["vmc_std"],
               label=f"h/J={h}", capsize=3, alpha=0.8)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("System size $N$")
    ax.set_ylabel(r"$\Delta E / N$ (VMC $-$ ED)")
    ax.set_title("VMC Energy Deviation from ED (per site)")
    ax.set_xticks(x_base)
    ax.set_xticklabels(sizes)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    save_figure(fig, "vmc_error_bars", output_dir)


def main():
    parser = argparse.ArgumentParser(description="VMC vs ED benchmark")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument("--h-values", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--output-dir", type=str, default="results/figures")
    args = parser.parse_args()

    print(f"=== VMC vs ED Benchmark ===")
    print(f"  Sizes: {args.sizes}")
    print(f"  Fields: {args.h_values}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Iterations: {args.iterations}, Samples: {args.samples}")
    print()

    summary_df, training_logs = run_benchmark(
        args.sizes, args.h_values, args.seeds, args.iterations, args.samples
    )

    # Save summary
    out_path = Path("results/processed/vmc_vs_ed_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"\nSummary saved to {out_path} ({len(summary_df)} rows)")

    # Print summary table
    print("\n=== Summary (averaged over seeds) ===")
    agg = summary_df.groupby(["N", "h"]).agg(
        rel_err_mean=("rel_error", "mean"),
        rel_err_max=("rel_error", "max"),
    ).reset_index()
    print(agg.to_string(index=False))

    # Produce figures
    print("\nGenerating figures...")
    plot_energy_convergence(training_logs, args.sizes, args.h_values, args.seeds, args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_energy_convergence.png")
    plot_vmc_vs_ed_energy(summary_df, args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_vs_ed_energy_per_site.png")
    plot_relative_error_vs_size(summary_df, args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_relative_error_vs_size.png")
    plot_error_bars_across_seeds(summary_df, args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_error_bars.png")

    # Key result for README
    max_rel_err = summary_df["rel_error"].max() * 100
    max_N = max(args.sizes)
    print(f"\n=== Key Result ===")
    print(f"  Max relative error across all configs: {max_rel_err:.3f}%")
    print(f"  Maximum system size tested: N={max_N}")

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
