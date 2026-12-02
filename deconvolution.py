"""Inverse problem: from the measured signal back to CBF, CBV, MTT.

Contents:
    signal_to_delta_r2star(s, t)     -> ΔR2*(t) [s^-1]                (step 4)
    delta_r2star_to_concentration    -> C(t) [a.u.]                   (step 4)
    convolution_matrix(ca, dt)       -> A, lower-triangular Toeplitz  (step 5)
    ssvd_pseudo_inverse(a, p)        -> A^+ truncated at P·sigma_max  (step 5)
    perfusion_parameters(k, ct, ca)  -> CBF, CBV, MTT                 (step 5)
    quantify(...)                    -> whole chain signal -> CBF, CBV, MTT

All functions accept a single curve (N,) or a batch (n_realizations, N).
"""

import numpy as np
from scipy.linalg import toeplitz

import config as cfg

_EPS_SIGNAL = 1e-6   # a.u., floor to keep the logarithm finite if noise makes S <= 0


# ---------------------------------------------------------------------------
# Step 4 - Signal -> ΔR2* -> concentration
# ---------------------------------------------------------------------------
def baseline_mask(t, t0=cfg.AIF_T0, margin=cfg.BASELINE_MARGIN):
    """Boolean mask of the pre-bolus samples (t < t0 - margin) used to estimate S0."""
    return np.asarray(t) < t0 - margin


def signal_to_delta_r2star(s, t, te=cfg.TE):
    """ΔR2*(t) = -ln(S(t)/Ŝ0)/TE [s^-1], Ŝ0 = mean of the baseline samples.

    s : (N,) or (n, N) signal [a.u.];  t : (N,) sample times [s]
    """
    s = np.asarray(s, dtype=float)
    s0_hat = s[..., baseline_mask(t)].mean(axis=-1, keepdims=True)
    ratio = np.clip(s, _EPS_SIGNAL, None) / s0_hat
    return -np.log(ratio) / te


def delta_r2star_to_concentration(dr2, k_relax):
    """C(t) = ΔR2*(t)/k [a.u.]  (linear relaxivity assumption)."""
    return np.asarray(dr2) / k_relax


# ---------------------------------------------------------------------------
# Step 5 - Standard truncated SVD deconvolution (sSVD)
# ---------------------------------------------------------------------------
def convolution_matrix(ca, dt, scheme=cfg.MATRIX_SCHEME):
    """Lower-triangular Toeplitz convolution matrix, so that C_t ≈ A·k.

    "rectangle": A[i, j] = Δt·C_a(t_i - t_j) for i >= j, 0 otherwise
                 C_t(t_i) ≈ Δt Σ_j C_a(t_i - t_j) k(t_j)  (k assumed constant over Δt)
    "trapezoid": same matrix with the j = 0 column halved -> trapezoidal rule.
                 (The other end term, C_a(0), is zero because C_a = 0 before t0.)
                 Much smaller model error when k(t) decays fast within one Δt.
    """
    ca = np.asarray(ca, dtype=float)
    a = dt * toeplitz(ca, np.zeros_like(ca))
    if scheme == "trapezoid":
        a[:, 0] *= 0.5
    elif scheme != "rectangle":
        raise ValueError(f"unknown scheme: {scheme!r}")
    return a


def ssvd_pseudo_inverse(a, p):
    """Truncated pseudo-inverse A^+ = V Σ^+ U^T.

    Singular values below p·sigma_max are discarded (1/sigma -> 0):
    they correspond to fast-oscillating components that the bolus cannot
    'see' and that would mostly amplify noise.

    Returns
    -------
    a_pinv : (N, N) array
    n_kept : number of singular values kept
    """
    u, sig, vt = np.linalg.svd(a)
    keep = sig >= p * sig.max()
    sig_inv = np.zeros_like(sig)
    sig_inv[keep] = 1.0 / sig[keep]
    return (vt.T * sig_inv) @ u.T, int(keep.sum())


def deconvolve(ct, a_pinv):
    """k = A^+ C_t  [s^-1]; works for one curve (N,) or a batch (n, N)."""
    return np.asarray(ct) @ a_pinv.T


def perfusion_parameters(k, ct, ca):
    """CBF, CBV, MTT from the residue function and the curves.

    CBF = max(k)                   -> mL/100 g/min
    CBV = Σ C_t / Σ C_a            -> mL/100 g  (Δt cancels in the ratio)
    MTT = CBV / CBF                -> s         (central volume theorem)

    A non-positive CBF (possible for pure-noise curves at very low SNR) gives
    MTT = NaN: such a 'voxel' is physically meaningless and is counted as a failure.
    """
    cbf_s = np.max(k, axis=-1)                                   # s^-1
    cbv_frac = np.sum(ct, axis=-1) / np.sum(ca)                  # mL/mL
    return {
        "CBF": cfg.cbf_to_ml_100g_min(cbf_s),
        "CBV": 100.0 * cbv_frac / cfg.TISSUE_DENSITY,
        "MTT": np.divide(cbv_frac, cbf_s, out=np.full(np.shape(cbf_s), np.nan),
                         where=cbf_s > 0),
    }


def quantify(signal, t, ca, dt, p, k_relax, scheme=cfg.MATRIX_SCHEME):
    """Full inverse chain: signal -> ΔR2* -> C_t -> sSVD -> CBF, CBV, MTT."""
    ct = delta_r2star_to_concentration(signal_to_delta_r2star(signal, t), k_relax)
    a_pinv, _ = ssvd_pseudo_inverse(convolution_matrix(ca, dt, scheme), p)
    return perfusion_parameters(deconvolve(ct, a_pinv), ct, ca)
