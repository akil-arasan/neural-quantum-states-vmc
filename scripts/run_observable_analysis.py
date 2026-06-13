"""VMC vs ED observable comparison: magnetization and correlations.

Produces:
    results/figures/vmc_ed_magnetization_vs_h.png
    results/figures/vmc_ed_correlation_functions.png
"""

import argparse
import warnings

import numpy as np
import matplotlib.pyplot as plt

from src.hamiltonians.tfim import TransverseFieldIsing
from src.baselines.exact_diagonalization import exact_ground_state
from src.training.vmc import build_vmc
from src.analysis.observables import (
    magnetization_x as ed_magnetization_x,
    abs_magnetization_z as ed_abs_magnetization_z,
    spin_spin_correlation_zz as ed_spin_spin_correlation_zz,
)
from src.analysis.vmc_observables import estimate_all_observables
from src.analysis.plotting import set_style, save_figure

import netket as nk


def train_and_measure(N, hx, iterations=300, samples=2048, seed=42):
    """Train VMC and estimate observables."""
    warnings.filterwarnings("ignore")

    config = {
        "model": {"name": "ComplexRBM", "alpha": 4, "use_visible_bias": True},
        "hamiltonian": {"num_sites": N, "J": 1.0, "hx": hx, "hz": 0.0},
        "training": {
            "learning_rate": 0.01,
            "diag_shift": 0.01,
            "num_samples": samples,
            "num_iterations": iterations,
            "num_chains": 16,
        },
        "seed": seed,
    }

    driver, hamiltonian = build_vmc(config)
    log = nk.logging.RuntimeLog()
    driver.run(n_iter=iterations, out=log, show_progress=False)

    # Estimate observables from trained state
    vstate = driver.state
    # Take fresh samples for observable estimation
    vstate.n_samples = samples * 4  # more samples for better observable estimates
    vstate.sample()

    obs = estimate_all_observables(vstate, N)
    return obs


def main():
    parser = argparse.ArgumentParser(description="VMC vs ED observable analysis")
    parser.add_argument("--N", type=int, default=12)
    parser.add_argument("--h-points", type=int, default=11)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/figures")
    args = parser.parse_args()

    N = args.N
    h_values = np.linspace(0.2, 2.0, args.h_points)

    print(f"=== VMC vs ED Observable Analysis (N={N}) ===")

    # --- Compute ED observables ---
    print("Computing ED observables...")
    ed_abs_mz = []
    ed_mx = []
    ed_corr = {}

    for h in h_values:
        ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=float(h))
        _, psi = exact_ground_state(ham)
        ed_abs_mz.append(ed_abs_magnetization_z(psi, N))
        ed_mx.append(ed_magnetization_x(psi, N))

    # Correlations at select h values
    corr_h_values = [0.5, 1.0, 1.5]
    for h in corr_h_values:
        ham = TransverseFieldIsing(num_sites=N, J=1.0, hx=h)
        _, psi = exact_ground_state(ham)
        ed_corr[h] = ed_spin_spin_correlation_zz(psi, N)

    ed_abs_mz = np.array(ed_abs_mz)
    ed_mx = np.array(ed_mx)
    print("  ED done.")

    # --- Compute VMC observables ---
    print("Computing VMC observables...")
    vmc_abs_mz = []
    vmc_abs_mz_err = []
    vmc_mx = []
    vmc_mx_err = []
    vmc_corr = {}

    for h in h_values:
        print(f"  h/J={h:.2f}...", end=" ", flush=True)
        obs = train_and_measure(N, float(h), args.iterations, args.samples, args.seed)
        vmc_abs_mz.append(obs["abs_mz"])
        vmc_abs_mz_err.append(obs["abs_mz_err"])
        vmc_mx.append(obs["mx"])
        vmc_mx_err.append(obs["mx_err"])
        print(f"|mz|={obs['abs_mz']:.4f}, mx={obs['mx']:.4f}")

    # Correlations at select h values
    for h in corr_h_values:
        print(f"  C_zz at h/J={h}...", end=" ", flush=True)
        obs = train_and_measure(N, h, args.iterations, args.samples, args.seed)
        vmc_corr[h] = obs["corr_zz"]
        print("done")

    vmc_abs_mz = np.array(vmc_abs_mz)
    vmc_abs_mz_err = np.array(vmc_abs_mz_err)
    vmc_mx = np.array(vmc_mx)
    vmc_mx_err = np.array(vmc_mx_err)

    # --- Plot magnetization ---
    print("\nGenerating magnetization figure...")
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # |m_z|
    ax1.plot(h_values, ed_abs_mz, "k-", linewidth=2, label="ED (exact)")
    ax1.errorbar(h_values, vmc_abs_mz, yerr=vmc_abs_mz_err,
                 fmt="o", color="C0", capsize=3, markersize=5, label="VMC (RBM)")
    ax1.axvline(1.0, color="gray", linestyle="--", alpha=0.5, label="$h_c/J=1$")
    ax1.set_xlabel("$h/J$")
    ax1.set_ylabel("$|m_z|$")
    ax1.set_title(f"Order Parameter (N={N})")
    ax1.legend()
    ax1.set_ylim(bottom=0)

    # m_x
    ax2.plot(h_values, ed_mx, "k-", linewidth=2, label="ED (exact)")
    ax2.errorbar(h_values, vmc_mx, yerr=vmc_mx_err,
                 fmt="s", color="C1", capsize=3, markersize=5, label="VMC (RBM)")
    ax2.axvline(1.0, color="gray", linestyle="--", alpha=0.5, label="$h_c/J=1$")
    ax2.set_xlabel("$h/J$")
    ax2.set_ylabel("$m_x$")
    ax2.set_title(f"Transverse Magnetization (N={N})")
    ax2.legend()

    fig.tight_layout()
    save_figure(fig, "vmc_ed_magnetization_vs_h", args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_ed_magnetization_vs_h.png")

    # --- Plot correlations ---
    print("Generating correlation figure...")
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    titles = ["Ferromagnetic ($h/J=0.5$)", "Critical ($h/J=1.0$)", "Paramagnetic ($h/J=1.5$)"]

    for ax, h, title in zip(axes, corr_h_values, titles):
        r_vals = np.arange(len(ed_corr[h]))
        ax.plot(r_vals, ed_corr[h], "k-o", markersize=5, linewidth=1.5, label="ED")
        ax.plot(r_vals, vmc_corr[h], "s--", color="C0", markersize=5, label="VMC")
        ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
        ax.set_xlabel("Distance $r$")
        ax.set_ylabel("$C_{zz}(r)$")
        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.suptitle(f"Spin-Spin Correlation: VMC vs ED (N={N})", fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, "vmc_ed_correlation_functions", args.output_dir)
    print(f"  Saved: {args.output_dir}/vmc_ed_correlation_functions.png")

    # --- Summary ---
    print(f"\n=== Summary ===")
    print(f"  N = {N}, {len(h_values)} field values, {len(corr_h_values)} correlation profiles")
    mz_max_err = np.max(np.abs(vmc_abs_mz - ed_abs_mz))
    mx_max_err = np.max(np.abs(vmc_mx - ed_mx))
    print(f"  Max |m_z| deviation: {mz_max_err:.4f}")
    print(f"  Max m_x deviation:   {mx_max_err:.4f}")
    for h in corr_h_values:
        corr_err = np.max(np.abs(vmc_corr[h] - ed_corr[h]))
        print(f"  Max C_zz error at h/J={h}: {corr_err:.4f}")

    print("\nObservable analysis complete.")


if __name__ == "__main__":
    main()
