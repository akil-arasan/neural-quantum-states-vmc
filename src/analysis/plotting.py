"""Plotting utilities for NQS and ED results."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def set_style():
    """Set publication-quality matplotlib style."""
    plt.rcParams.update({
        "font.size": 12,
        "font.family": "serif",
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.figsize": (7, 5),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
    })


def save_figure(fig, name: str, output_dir: str = "results/figures"):
    """Save figure in both PDF and PNG formats."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{name}.pdf")
    fig.savefig(path / f"{name}.png")
    plt.close(fig)


def plot_energy_gap(h_values: np.ndarray, gaps: dict, output_dir: str = "results/figures"):
    """Plot energy gap vs transverse field for multiple system sizes.

    Args:
        h_values: Array of h/J values.
        gaps: Dict mapping N -> array of gap values.
        output_dir: Where to save the figure.
    """
    set_style()
    fig, ax = plt.subplots()

    markers = ["o", "s", "^", "D", "v"]
    for idx, (N, gap_arr) in enumerate(sorted(gaps.items())):
        ax.plot(h_values, gap_arr, marker=markers[idx % len(markers)],
                label=f"N={N}", markersize=4, markevery=2)

    ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.7, label=r"$h_c/J=1$")
    ax.set_xlabel(r"$h/J$")
    ax.set_ylabel(r"Energy gap $\Delta E$")
    ax.set_title("TFIM Energy Gap vs. Transverse Field")
    ax.legend()
    ax.set_xlim(h_values[0], h_values[-1])
    ax.set_ylim(bottom=0)

    save_figure(fig, "ed_energy_gap_vs_h", output_dir)


def plot_magnetization(h_values: np.ndarray, mag_data: dict, output_dir: str = "results/figures"):
    """Plot magnetization vs transverse field for multiple system sizes.

    Args:
        h_values: Array of h/J values.
        mag_data: Dict mapping N -> dict with keys 'mz_abs', 'mx'.
        output_dir: Where to save the figure.
    """
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    markers = ["o", "s", "^", "D", "v"]
    for idx, (N, data) in enumerate(sorted(mag_data.items())):
        m = markers[idx % len(markers)]
        ax1.plot(h_values, data["mz_abs"], marker=m, label=f"N={N}",
                 markersize=4, markevery=2)
        ax2.plot(h_values, data["mx"], marker=m, label=f"N={N}",
                 markersize=4, markevery=2)

    for ax in (ax1, ax2):
        ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.7, label=r"$h_c/J=1$")
        ax.set_xlabel(r"$h/J$")
        ax.legend()
        ax.set_xlim(h_values[0], h_values[-1])

    ax1.set_ylabel(r"$|m_z|$")
    ax1.set_title(r"Order Parameter $|m_z|$")
    ax1.set_ylim(bottom=0)

    ax2.set_ylabel(r"$m_x$")
    ax2.set_title(r"Transverse Magnetization $m_x$")

    fig.tight_layout()
    save_figure(fig, "ed_magnetization_vs_h", output_dir)


def plot_correlation_functions(corr_data: dict, num_sites: int, output_dir: str = "results/figures"):
    """Plot C_zz(r) for different h/J values at fixed system size.

    Args:
        corr_data: Dict mapping h_value -> correlation array C_zz(r).
        num_sites: System size used.
        output_dir: Where to save the figure.
    """
    set_style()
    fig, ax = plt.subplots()

    cmap = plt.cm.coolwarm
    h_vals = sorted(corr_data.keys())
    norm = plt.Normalize(vmin=min(h_vals), vmax=max(h_vals))

    for h in h_vals:
        corr = corr_data[h]
        r_vals = np.arange(len(corr))
        color = cmap(norm(h))
        ax.plot(r_vals, corr, "o-", color=color, markersize=4, label=f"h/J={h:.1f}")

    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax.set_xlabel(r"Distance $r$")
    ax.set_ylabel(r"$C_{zz}(r)$")
    ax.set_title(f"Spin-Spin Correlation Function (N={num_sites})")
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    save_figure(fig, "ed_correlation_functions", output_dir)
