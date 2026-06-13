"""Run model comparison: RBM vs MLP wavefunction on TFIM.

Produces:
    results/processed/model_comparison.csv
    results/figures/model_comparison_convergence.png
    results/figures/model_comparison_relative_error.png
    results/figures/model_comparison_runtime.png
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


# Model configurations
MODELS = {
    "RBM (a=4)": {"name": "ComplexRBM", "alpha": 4, "use_visible_bias": True},
    "MLP [32,32]": {"name": "MLPWavefunction", "hidden_dims": [32, 32]},
}


def run_comparison(sizes, h_values, iterations, samples, seed):
    """Run both models for all configurations."""
    records = []
    training_logs = {}

    for N in sizes:
        for h in h_values:
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=h)
            ed_energy, _ = exact_ground_state(ham)

            for model_label, model_cfg in MODELS.items():
                print(f"  {model_label}, N={N}, h/J={h}...", end=" ", flush=True)

                config = {
                    "model": model_cfg,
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
                df = run_vmc(config, verbose=False)
                runtime = time.time() - t0

                final_energy = df["energy_mean"].iloc[-1]
                final_var = df["variance"].iloc[-1]
                abs_err = abs(final_energy - ed_energy)
                rel_err = abs_err / abs(ed_energy)

                records.append({
                    "model": model_label,
                    "N": N,
                    "h": h,
                    "ed_energy": ed_energy,
                    "vmc_energy": final_energy,
                    "vmc_variance": final_var,
                    "abs_error": abs_err,
                    "rel_error": rel_err,
                    "runtime_s": runtime,
                })
                training_logs[(model_label, N, h)] = df
                print(f"E={final_energy:.4f}, rel_err={rel_err:.2e}, {runtime:.1f}s")

    return pd.DataFrame(records), training_logs


def plot_convergence(training_logs, sizes, h_values, output_dir):
    """Plot energy convergence for RBM vs MLP."""
    set_style()
    n_cols = len(h_values)
    n_rows = len(sizes)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows), squeeze=False)

    colors = {"RBM (a=4)": "C0", "MLP [32,32]": "C1"}

    for row, N in enumerate(sizes):
        for col, h in enumerate(h_values):
            ax = axes[row, col]
            ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=h)
            ed_e, _ = exact_ground_state(ham)

            for model_label in MODELS:
                key = (model_label, N, h)
                if key not in training_logs:
                    continue
                df = training_logs[key]
                ax.plot(df["iteration"], df["energy_mean"],
                        color=colors[model_label], label=model_label, alpha=0.85)

            ax.axhline(ed_e, color="black", linestyle="--", alpha=0.5, label="ED")
            ax.set_title(f"N={N}, h/J={h}", fontsize=10)
            if col == 0:
                ax.set_ylabel("Energy")
            if row == n_rows - 1:
                ax.set_xlabel("Iteration")
            if row == 0 and col == n_cols - 1:
                ax.legend(fontsize=8)

    fig.suptitle("VMC Energy Convergence: RBM vs MLP", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "model_comparison_convergence", output_dir)


def plot_relative_error(summary_df, output_dir):
    """Bar chart of relative error by model."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    models = list(MODELS.keys())
    h_values = sorted(summary_df["h"].unique())
    sizes = sorted(summary_df["N"].unique())

    x = np.arange(len(sizes) * len(h_values))
    width = 0.35
    labels = []

    for i, N in enumerate(sizes):
        for j, h in enumerate(h_values):
            labels.append(f"N={N}\nh={h}")

    for idx, model in enumerate(models):
        subset = summary_df[summary_df["model"] == model].sort_values(["N", "h"])
        offset = (idx - 0.5) * width
        ax.bar(x + offset, subset["rel_error"].values * 100, width,
               label=model, alpha=0.8)

    ax.set_xlabel("Configuration")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("RBM vs MLP: Relative Energy Error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    save_figure(fig, "model_comparison_relative_error", output_dir)


def plot_runtime(summary_df, output_dir):
    """Bar chart comparing runtimes."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    models = list(MODELS.keys())
    h_values = sorted(summary_df["h"].unique())
    sizes = sorted(summary_df["N"].unique())

    x = np.arange(len(sizes) * len(h_values))
    width = 0.35
    labels = [f"N={N}\nh={h}" for N in sizes for h in h_values]

    for idx, model in enumerate(models):
        subset = summary_df[summary_df["model"] == model].sort_values(["N", "h"])
        offset = (idx - 0.5) * width
        ax.bar(x + offset, subset["runtime_s"].values, width,
               label=model, alpha=0.8)

    ax.set_xlabel("Configuration")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("RBM vs MLP: Training Runtime")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    save_figure(fig, "model_comparison_runtime", output_dir)


def main():
    parser = argparse.ArgumentParser(description="Model comparison: RBM vs MLP")
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 12])
    parser.add_argument("--h-values", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/figures")
    args = parser.parse_args()

    print("=== Model Comparison: RBM vs MLP ===")
    print(f"  Sizes: {args.sizes}, Fields: {args.h_values}")
    print(f"  Iterations: {args.iterations}, Samples: {args.samples}")
    print()

    summary_df, training_logs = run_comparison(
        args.sizes, args.h_values, args.iterations, args.samples, args.seed
    )

    # Save summary
    out_path = Path("results/processed/model_comparison.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"\nSummary saved to {out_path}")

    # Print table
    print("\n=== Results ===")
    pivot = summary_df.pivot_table(
        index=["N", "h"], columns="model", values="rel_error", aggfunc="first"
    )
    print((pivot * 100).to_string(float_format="%.4f"))

    # Figures
    print("\nGenerating figures...")
    plot_convergence(training_logs, args.sizes, args.h_values, args.output_dir)
    print(f"  Saved: {args.output_dir}/model_comparison_convergence.png")
    plot_relative_error(summary_df, args.output_dir)
    print(f"  Saved: {args.output_dir}/model_comparison_relative_error.png")
    plot_runtime(summary_df, args.output_dir)
    print(f"  Saved: {args.output_dir}/model_comparison_runtime.png")

    # Analysis summary
    print("\n=== Analysis ===")
    rbm_df = summary_df[summary_df["model"] == "RBM (a=4)"]
    mlp_df = summary_df[summary_df["model"] == "MLP [32,32]"]
    rbm_avg = rbm_df["rel_error"].mean() * 100
    mlp_avg = mlp_df["rel_error"].mean() * 100
    rbm_rt = rbm_df["runtime_s"].mean()
    mlp_rt = mlp_df["runtime_s"].mean()
    print(f"  RBM avg relative error: {rbm_avg:.4f}%  (avg runtime: {rbm_rt:.1f}s)")
    print(f"  MLP avg relative error: {mlp_avg:.4f}%  (avg runtime: {mlp_rt:.1f}s)")
    if rbm_avg < mlp_avg:
        print("  -> RBM achieves better accuracy.")
    else:
        print("  -> MLP achieves better accuracy.")
    if rbm_rt < mlp_rt:
        print("  -> RBM is faster per iteration.")
    else:
        print("  -> MLP is faster per iteration.")

    print("\nModel comparison complete.")


if __name__ == "__main__":
    main()
