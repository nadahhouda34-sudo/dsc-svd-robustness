"""Monte-Carlo robustness study of sSVD (step 6).

For every condition (tissue, SNR, Δt, P), N_REALIZATIONS noisy signals are
quantified and compared to the ground truth:

    relative bias (%) = 100 (mean(x_hat) - x_true) / x_true
    CV (%)            = 100 std(x_hat) / mean(x_hat)
    RMSE (%)          = 100 sqrt(mean((x_hat - x_true)^2)) / x_true

Design choice ("common random numbers"): for a given (tissue, SNR, Δt) the
SAME 500 noisy curves are deconvolved with every P. Differences between P
are therefore due to P only, not to different noise draws.

Usage:  python monte_carlo.py      (writes results/mc_results.csv)
"""

import csv
import os

import numpy as np

import config as cfg
from deconvolution import (convolution_matrix, deconvolve, delta_r2star_to_concentration,
                           perfusion_parameters, signal_to_delta_r2star, ssvd_pseudo_inverse)
from simulation import (add_noise, calibrate_relaxivity, concentration_to_signal,
                        gamma_variate_aif, tissue_curve)

PARAMS = ("CBF", "CBV", "MTT")
RESULTS_FILE = os.path.join(cfg.RESULTS_DIR, "mc_results.csv")


def summarize(estimates, truth):
    """Relative bias, CV and RMSE (all in %) of an array of estimates.

    Non-finite estimates (failed fits, see perfusion_parameters) are excluded
    and counted in 'n_fail'.
    """
    estimates = np.asarray(estimates, dtype=float)
    ok = np.isfinite(estimates)
    estimates = estimates[ok]
    mean, std = np.mean(estimates), np.std(estimates, ddof=1)
    return {
        "n_fail": int((~ok).sum()),
        "mean": mean,
        "bias_pct": 100.0 * (mean - truth) / truth,
        "cv_pct": 100.0 * std / mean,
        "rmse_pct": 100.0 * np.sqrt(np.mean((estimates - truth) ** 2)) / truth,
    }


def run_condition(tissue, snr, dt, rng, p_values=cfg.P_VALUES,
                  n=cfg.N_REALIZATIONS, noise_model=cfg.NOISE_MODEL, scheme=cfg.MATRIX_SCHEME):
    """Quantify n noisy curves for one (tissue, SNR, Δt) and every P.

    Returns a list of dicts, one per P, with the summary of CBF, CBV, MTT.
    """
    p_true = cfg.TISSUES[tissue]
    truth = {"CBF": p_true["CBF"], "MTT": p_true["MTT"],
             "CBV": cfg.cbv_ml_100g(p_true["CBF"], p_true["MTT"])}
    t = cfg.sample_times(dt)
    ca = gamma_variate_aif(t)                                   # noise-free AIF (assumption)
    k_relax = calibrate_relaxivity()
    signal = concentration_to_signal(tissue_curve(t, tissue=tissue), k_relax)
    noisy = add_noise(signal, snr, rng, n_realizations=n, model=noise_model)
    ct = delta_r2star_to_concentration(signal_to_delta_r2star(noisy, t), k_relax)
    a = convolution_matrix(ca, dt, scheme)

    rows = []
    for p in p_values:
        a_pinv, n_kept = ssvd_pseudo_inverse(a, p)
        est = perfusion_parameters(deconvolve(ct, a_pinv), ct, ca)
        row = {"tissue": tissue, "snr": snr, "dt": dt, "P": p, "n_kept": n_kept,
               "noise": noise_model, "scheme": scheme}
        for name in PARAMS:
            for key, val in summarize(est[name], truth[name]).items():
                row[f"{name}_{key}"] = val
        rows.append(row)
    return rows


def run_study(noise_model=cfg.NOISE_MODEL, scheme=cfg.MATRIX_SCHEME, path=RESULTS_FILE):
    """Run every condition with fixed seeds and save the table as CSV."""
    rows = []
    for i_t, tissue in enumerate(cfg.TISSUES):
        for i_s, snr in enumerate(cfg.SNR_VALUES):
            for i_d, dt in enumerate(cfg.DT_VALUES):
                rng = cfg.rng_for_condition(i_t, i_s, i_d)     # one stream per condition
                rows += run_condition(tissue, snr, dt, rng, noise_model=noise_model,
                                      scheme=scheme)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}  ({len(rows)} conditions x {cfg.N_REALIZATIONS} realisations)")
    return rows


def select(rows, **criteria):
    """Rows matching every key=value criterion (floats compared with tolerance)."""
    def match(r):
        return all(np.isclose(r[k], v) if isinstance(v, float) else r[k] == v
                   for k, v in criteria.items())
    return [r for r in rows if match(r)]


def print_summary(rows, dt=cfg.DT_DEFAULT):
    """Headline numbers quoted in the README (Δt = 1 s): optimal P and P = 0.2."""
    print(f"\nHeadline results, Δt = {dt:g} s, {rows[0]['scheme']} matrix, {rows[0]['noise']} noise")
    print("tissue   SNR | P_opt  CBF_RMSE%  CBF_bias% | P=0.2: CBF_bias%  CBF_CV%  CBV_bias%  MTT_bias%")
    for tissue in cfg.TISSUES:
        for snr in cfg.SNR_VALUES:
            sub = select(rows, tissue=tissue, snr=snr, dt=float(dt))
            best = min(sub, key=lambda r: r["CBF_rmse_pct"])
            ref = select(sub, P=0.2)[0]
            print(f"{tissue:8s} {snr:4d} | {best['P']:5.2f} {best['CBF_rmse_pct']:9.1f} "
                  f"{best['CBF_bias_pct']:10.1f} | {ref['CBF_bias_pct']:15.1f} {ref['CBF_cv_pct']:8.1f}"
                  f" {ref['CBV_bias_pct']:10.1f} {ref['MTT_bias_pct']:10.1f}")


if __name__ == "__main__":
    print_summary(run_study())
