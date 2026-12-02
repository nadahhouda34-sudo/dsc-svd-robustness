"""Forward model of DSC-MRI (ground truth).

Contents:
    gamma_variate_aif(t)          -> C_a(t), a.u.            (step 1)
    tissue_curve(t, cbf, mtt)     -> C_t(t), a.u.            (step 2)
    concentration_to_signal(c)    -> S(t), a.u.              (step 3)
    add_noise(s, snr, rng)        -> noisy S(t)              (step 3)
"""

import numpy as np
from scipy.special import gamma as gamma_function

import config as cfg


# ---------------------------------------------------------------------------
# Step 1 - Arterial input function (gamma-variate)
# ---------------------------------------------------------------------------
def gamma_variate_amplitude(peak=cfg.AIF_PEAK, alpha=cfg.AIF_ALPHA, beta=cfg.AIF_BETA):
    """Amplitude A [a.u. s^-alpha] such that max(C_a) = `peak`.

    The maximum of (t-t0)^alpha exp(-(t-t0)/beta) is reached at
    t - t0 = alpha*beta, where it equals (alpha*beta)^alpha * exp(-alpha).
    """
    return peak / ((alpha * beta) ** alpha * np.exp(-alpha))


def gamma_variate_aif(t, t0=cfg.AIF_T0, alpha=cfg.AIF_ALPHA, beta=cfg.AIF_BETA,
                      peak=cfg.AIF_PEAK):
    """Arterial concentration C_a(t) [a.u.] at times `t` [s].

    C_a(t) = A (t - t0)^alpha exp(-(t - t0)/beta)  for t > t0,  0 otherwise.
    """
    t = np.asarray(t, dtype=float)
    a = gamma_variate_amplitude(peak, alpha, beta)
    tau = np.clip(t - t0, 0.0, None)          # 0 before arrival -> C_a = 0
    return np.where(t > t0, a * tau ** alpha * np.exp(-tau / beta), 0.0)


def gamma_variate_peak_time(t0=cfg.AIF_T0, alpha=cfg.AIF_ALPHA, beta=cfg.AIF_BETA):
    """Time of the AIF maximum [s]: t_peak = t0 + alpha*beta."""
    return t0 + alpha * beta


def gamma_variate_integral(alpha=cfg.AIF_ALPHA, beta=cfg.AIF_BETA, peak=cfg.AIF_PEAK):
    """Exact area under C_a over [t0, +inf) [a.u. s].

    integral = A * beta^(alpha+1) * Gamma(alpha+1)
    """
    a = gamma_variate_amplitude(peak, alpha, beta)
    return a * beta ** (alpha + 1) * gamma_function(alpha + 1)


def fine_time_grid(t_total=cfg.T_TOTAL, dt_fine=cfg.DT_FINE):
    """Fine 'ground-truth' time grid [s] used to avoid the inverse crime."""
    return np.arange(0.0, t_total + dt_fine / 2, dt_fine)
