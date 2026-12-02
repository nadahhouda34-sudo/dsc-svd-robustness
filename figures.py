"""Single entry point that regenerates every figure.

Usage (from the repository root):
    python figures.py

Figures:
    step 1  fig_step1_aif.png       gamma-variate AIF, fine grid vs sampled
    step 2  fig_step2_tissue.png    tissue curves and residue functions
    step 5  fig_step5_residue.png   noise-free sSVD: rectangle vs trapezoid matrix
    (a)     fig_curves.png          AIF, tissue curve and noisy signal   (step 3)
    (b)     fig_bias_vs_snr.png     CBF bias vs SNR for several P        (later)
    (c)     fig_bias_variance.png   bias/variance trade-off vs P         (later)
"""

import os

import matplotlib
matplotlib.use("Agg")                     # file output only, no window needed
import matplotlib.pyplot as plt

import config as cfg
from deconvolution import convolution_matrix, deconvolve, ssvd_pseudo_inverse
from simulation import (fine_time_grid, gamma_variate_aif, gamma_variate_integral,
                        gamma_variate_peak_time, residue_function, tissue_curve,
                        tissue_curve_fine, add_noise, concentration_to_signal)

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


def fig_step2_tissue():
    """Left: tissue curves vs CBV-scaled AIF. Right: k(t) = CBF·R(t), area = CBV."""
    t_fine = fine_time_grid()
    t_s = cfg.sample_times(cfg.DT_DEFAULT)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, p) in enumerate(cfg.TISSUES.items()):
        cbv = cfg.cbv_ml_100g(p["CBF"], p["MTT"])
        label = f"{name}: CBF {p['CBF']:g} mL/100 g/min, MTT {p['MTT']:g} s"
        _, ct = tissue_curve_fine(tissue=name)
        ax1.plot(t_fine, ct, color=COLORS[i], lw=2, label=label)
        ax1.plot(t_s, tissue_curve(t_s, tissue=name), ls="none", marker=MARKERS[i],
                 ms=4, color=COLORS[i])
        ax1.plot(t_fine, cbv / 100 * gamma_variate_aif(t_fine), color=COLORS[i],
                 lw=1, ls="--", alpha=0.8)
        k = cfg.cbf_to_per_second(p["CBF"]) * residue_function(t_fine, p["MTT"])
        ax2.plot(t_fine, k, color=COLORS[i], lw=2,
                 label=f"{name}: area = CBV = {cbv:g} mL/100 g")
        ax2.fill_between(t_fine, k, color=COLORS[i], alpha=0.12, lw=0)
    ax1.plot([], [], color="0.4", ls="--", lw=1, label="AIF × CBV (same area)")
    ax1.set_xlim(0, 60)
    _style(ax1, "time t (s)", "tissue concentration C_t(t) (a.u.)",
           f"Tissue curves (lines: fine grid, dots: Δt = {cfg.DT_DEFAULT:g} s)")
    ax1.legend(frameon=False, fontsize=8)
    ax2.set_xlim(0, 30)
    _style(ax2, "time since arrival t (s)", "k(t) = CBF·R(t) (s⁻¹)",
           "Flow-scaled residue function (what the SVD must recover)")
    ax2.legend(frameon=False, fontsize=8)
    _save(fig, "fig_step2_tissue.png")


def fig_curves():
    """Key figure (a): AIF, GM-like tissue curve and the noisy MR signal."""
    t_fine = fine_time_grid()
    t_s = cfg.sample_times(cfg.DT_DEFAULT)
    _, ct_fine = tissue_curve_fine()
    s_fine = concentration_to_signal(ct_fine)
    s_clean = concentration_to_signal(tissue_curve(t_s))
    baseline_end = cfg.AIF_T0 - cfg.BASELINE_MARGIN

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.plot(t_fine, gamma_variate_aif(t_fine), color="0.2", lw=2)
    _style(ax, "time t (s)", "C_a(t) (a.u.)", "1. Arterial input function")
    ax = axes[1]
    ax.plot(t_fine, ct_fine, color=COLORS[0], lw=2)
    _style(ax, "time t (s)", "C_t(t) (a.u.)",
           f"2. GM-like tissue (≈{100 * ct_fine.max():.1f} % of AIF peak)")
    ax = axes[2]
    ax.axvspan(0, baseline_end, color="0.9", lw=0)
    ax.text(baseline_end / 2, cfg.S0 * 1.43, "baseline\n(S0 estimate)", ha="center",
            va="top", fontsize=8, color="0.35")
    for i, snr in enumerate((10, 50)):
        noisy = add_noise(s_clean, snr, cfg.rng_for_condition(99, i))
        ax.plot(t_s, noisy, ls="-", lw=0.8, marker=MARKERS[i + 1], ms=4,
                color=COLORS[i + 1], label=f"noisy, SNR = {snr}")
    ax.plot(t_fine, s_fine, color="0.2", lw=2, label="noise-free")
    ax.set_ylim(0.3, 1.45)
    _style(ax, "time t (s)", "signal S(t) / S0",
           f"3. GRE signal, TE = {cfg.TE * 1e3:g} ms, {100 * cfg.PEAK_SIGNAL_DROP:g} % drop")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        ax.set_xlim(0, 60)
    _save(fig, "fig_curves.png")


def fig_step5_residue():
    """Noise-free k(t) recovered by sSVD, rectangle vs trapezoid matrix (GM-like, Δt = 1 s)."""
    dt = cfg.DT_DEFAULT
    t = cfg.sample_times(dt)
    ca, ct = gamma_variate_aif(t), tissue_curve(t)
    p = cfg.TISSUES[cfg.TISSUE_DEFAULT]
    t_fine = fine_time_grid()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, scheme in zip(axes, ("rectangle", "trapezoid")):
        ax.plot(t_fine, p["CBF"] * residue_function(t_fine, p["MTT"]), color="0.2", lw=2,
                label=f"true k(t), CBF = {p['CBF']:g}")
        for i, thr in enumerate((cfg.P_VALIDATION, 0.2)):
            a_pinv, n_kept = ssvd_pseudo_inverse(convolution_matrix(ca, dt, scheme), thr)
            k = cfg.cbf_to_ml_100g_min(deconvolve(ct, a_pinv))
            ax.plot(t, k, marker=MARKERS[i], ms=5, lw=1.2, color=COLORS[i],
                    label=f"sSVD, P = {thr:g} ({n_kept} σ kept), max = {k.max():.1f}")
        ax.set_xlim(0, 30)
        _style(ax, "time since arrival t (s)", "k(t) = CBF·R(t) (mL/100 g/min)" if scheme == "rectangle" else "",
               f"{scheme} matrix, noise-free, Δt = {dt:g} s")
        ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_step5_residue.png")


def main():
    """Create the output folders, then build every figure."""
    os.makedirs(cfg.FIG_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    fig_step1_aif()
    fig_step2_tissue()
    fig_step5_residue()
    fig_curves()


if __name__ == "__main__":
    main()
