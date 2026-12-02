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


# ---------------------------------------------------------------------------
# Step 2 - Tissue concentration (indicator-dilution, one compartment)
# ---------------------------------------------------------------------------
def residue_function(t, mtt):
    """Residue function R(t) = exp(-t/MTT) for t >= 0, 0 otherwise (dimensionless).

    R(t) is the fraction of contrast agent, entered at t = 0, still in the
    tissue at time t. R(0) = 1 and its area is MTT [s].
    """
    t = np.asarray(t, dtype=float)
    return np.where(t >= 0.0, np.exp(-np.clip(t, 0.0, None) / mtt), 0.0)


def convolve_causal(f, g, dt):
    """Causal convolution (f ⊗ g)(t_k) = ∫_0^t_k f(s) g(t_k - s) ds, trapezoidal rule.

    f and g are sampled on the same regular grid starting at t = 0.
    np.convolve gives the rectangle sum dt*Σ f[j] g[k-j]; subtracting half of
    the two end terms turns it into the trapezoidal rule (error O(dt^2)).
    """
    n = len(f)
    rect = np.convolve(f, g)[:n] * dt
    return rect - 0.5 * dt * (f[0] * g + f * g[0])


def tissue_curve_fine(cbf=None, mtt=None, tissue=cfg.TISSUE_DEFAULT):
    """Ground-truth tissue curve on the fine grid.

    C_t(t) = CBF · (C_a ⊗ R)(t),  CBF in s^-1, C_t in the same a.u. as C_a.

    Parameters
    ----------
    cbf : float, mL/100 g/min (default: value of `tissue` in config)
    mtt : float, s            (default: value of `tissue` in config)

    Returns
    -------
    t_fine [s], ct_fine [a.u.]
    """
    cbf = cfg.TISSUES[tissue]["CBF"] if cbf is None else cbf
    mtt = cfg.TISSUES[tissue]["MTT"] if mtt is None else mtt
    t_fine = fine_time_grid()
    ca = gamma_variate_aif(t_fine)
    r = residue_function(t_fine, mtt)
    ct = cfg.cbf_to_per_second(cbf) * convolve_causal(ca, r, cfg.DT_FINE)
    return t_fine, ct


def tissue_curve(t, cbf=None, mtt=None, tissue=cfg.TISSUE_DEFAULT):
    """Tissue curve C_t [a.u.] sampled at acquisition times `t` [s].

    Computed on the fine grid, then read at the sample times: the
    discretisation used to *generate* the data is never the one used to
    *invert* it (no inverse crime).
    """
    t_fine, ct_fine = tissue_curve_fine(cbf, mtt, tissue)
    return np.interp(t, t_fine, ct_fine)


# ---------------------------------------------------------------------------
# Step 3 - MR signal and noise
# ---------------------------------------------------------------------------
def calibrate_relaxivity(drop=cfg.PEAK_SIGNAL_DROP, tissue=cfg.TISSUE_DEFAULT, te=cfg.TE):
    """Effective relaxivity k [s^-1 per a.u.] giving a fractional signal `drop` at the tissue peak.

    S_min/S0 = exp(-TE k max(C_t)) = 1 - drop  =>  k = -ln(1 - drop) / (TE max(C_t))
    The concentration unit is arbitrary, so k is the only link between
    'concentration' and 'ΔR2*': ΔR2*(t) = k C(t)  [s^-1].
    """
    _, ct = tissue_curve_fine(tissue=tissue)
    return -np.log(1.0 - drop) / (te * ct.max())


def concentration_to_signal(c, k=None, te=cfg.TE, s0=cfg.S0):
    """Noise-free GRE signal S(t) = S0 exp(-TE k C(t))  [a.u.]."""
    k = calibrate_relaxivity() if k is None else k
    return s0 * np.exp(-te * k * np.asarray(c, dtype=float))


def add_noise(s, snr, rng, n_realizations=None, model=cfg.NOISE_MODEL, s0=cfg.S0):
    """Add noise to a signal. SNR is defined as S0 / sigma.

    Parameters
    ----------
    s : array (N,), noise-free signal [a.u.]
    snr : float, S0 / sigma (sigma = std of the Gaussian noise per channel)
    rng : numpy Generator (fixed seed, see config.rng_for_condition)
    n_realizations : int or None. If given, returns an array (n_realizations, N)
    model : "gaussian"  ->  S + n
            "rician"    ->  |S + n_re + i n_im|  (magnitude image)
    """
    sigma = s0 / snr
    shape = np.shape(s) if n_realizations is None else (n_realizations, len(s))
    if model == "gaussian":
        return s + sigma * rng.standard_normal(shape)
    if model == "rician":
        real = s + sigma * rng.standard_normal(shape)
        imag = sigma * rng.standard_normal(shape)
        return np.hypot(real, imag)
    raise ValueError(f"unknown noise model: {model!r}")
