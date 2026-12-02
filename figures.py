"""Single entry point that regenerates every figure.

Usage (from the repository root):
    python figures.py

Figures:
    step 1  fig_step1_aif.png       gamma-variate AIF, fine grid vs sampled
    (a)     fig_curves.png          AIF, tissue curve and noisy signal   (later)
    (b)     fig_bias_vs_snr.png     CBF bias vs SNR for several P        (later)
    (c)     fig_bias_variance.png   bias/variance trade-off vs P         (later)
"""

import os

import matplotlib
matplotlib.use("Agg")                     # file output only, no window needed
import matplotlib.pyplot as plt

import config as cfg
from simulation import (fine_time_grid, gamma_variate_aif, gamma_variate_integral,
                        gamma_variate_peak_time)

# Colour-blind-safe categorical colours, used in a fixed order
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
MARKERS = ("o", "s", "^", "D")            # second channel so colour is never alone


def _style(ax, xlabel, ylabel, title):
    """Shared axis styling: labels with units, light grid, no top/right spines."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, name):
    """Save a figure as PNG in FIG_DIR and close it."""
    path = os.path.join(cfg.FIG_DIR, name)
    fig.savefig(path, dpi=cfg.FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def fig_step1_aif():
    """AIF on the fine grid, and the samples actually seen for each Δt."""
    t_fine = fine_time_grid()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_fine, gamma_variate_aif(t_fine), color="0.2", lw=2,
            label=f"true AIF (grid {cfg.DT_FINE} s)")
    for i, dt in enumerate(cfg.DT_VALUES):
        t = cfg.sample_times(dt)
        ax.plot(t, gamma_variate_aif(t), ls="none", marker=MARKERS[i], ms=6,
                color=COLORS[i], label=f"samples, Δt = {dt} s")
    ax.axvline(cfg.AIF_T0, color="0.6", ls=":", lw=1)
    ax.annotate(f"t0 = {cfg.AIF_T0:g} s", (cfg.AIF_T0, 0.9), xytext=(-62, 0),
                textcoords="offset points", fontsize=9, color="0.35")
    ax.annotate(f"peak at t0 + αβ = {gamma_variate_peak_time():g} s",
                (gamma_variate_peak_time(), cfg.AIF_PEAK), xytext=(12, -4),
                textcoords="offset points", fontsize=9, color="0.35")
    ax.set_xlim(0, 40)
    _style(ax, "time t (s)", "arterial concentration C_a(t) (a.u.)",
           f"Gamma-variate AIF  (α = {cfg.AIF_ALPHA:g}, β = {cfg.AIF_BETA:g} s, "
           f"area = {gamma_variate_integral():.3f} a.u.·s)")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, "fig_step1_aif.png")


def main():
    """Create the output folders, then build every figure."""
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    fig_step1_aif()


if __name__ == "__main__":
    main()
