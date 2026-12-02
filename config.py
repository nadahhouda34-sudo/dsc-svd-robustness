"""Central configuration: every physical constant and simulation parameter.

Rule: no "magic number" anywhere else in the code. Every other module
imports its constants from here, so changing a value in this file is
enough to regenerate the whole study.

Units are given in the comments. Internally all times are in seconds (s)
and CBF is converted to s^-1 (see `cbf_to_per_second`).
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1. Time grid
# ---------------------------------------------------------------------------
T_TOTAL = 60.0            # s, total acquisition duration
DT_FINE = 0.01            # s, fine "ground truth" grid (avoids the inverse crime)
DT_VALUES = (1.0, 1.5, 2.0)   # s, sampling intervals (~TR) studied
DT_DEFAULT = 1.0          # s, Δt used for single-condition figures / tests

# ---------------------------------------------------------------------------
# 2. Arterial input function (gamma-variate)
#    C_a(t) = A (t - t0)^alpha exp(-(t - t0)/beta)  for t > t0, else 0
# ---------------------------------------------------------------------------
AIF_T0 = 10.0             # s, bolus arrival time
AIF_ALPHA = 3.0           # dimensionless, shape
AIF_BETA = 1.5            # s, scale
AIF_PEAK = 1.0            # a.u., A is chosen so that max(C_a) = AIF_PEAK
AIF_NOISY = False         # PROVISIONAL choice: noise-free AIF in the main study

# ---------------------------------------------------------------------------
# 3. Tissue (one-compartment model, R(t) = exp(-t/MTT))
#    Values are brain-like proxies: reliable human spinal-cord reference
#    values are uncertain -> to be compared with Lévy et al. 2021.
# ---------------------------------------------------------------------------
TISSUES = {
    "GM_like": {"CBF": 60.0, "MTT": 4.0},   # CBF in mL/100 g/min, MTT in s
    "WM_like": {"CBF": 20.0, "MTT": 6.0},
}
TISSUE_DEFAULT = "GM_like"

TISSUE_DENSITY = 1.0      # g/mL, rho (1.04 in clinical practice; cancels here)
HEMATOCRIT_FACTOR = 1.0   # k_H = (1-Hct_large)/(1-Hct_small) (0.73 in practice; cancels here)

# ---------------------------------------------------------------------------
# 4. MR signal model  S(t) = S0 exp(-TE * k * C(t))
# ---------------------------------------------------------------------------
S0 = 1.0                  # a.u., baseline signal
TE = 0.020                # s, echo time (plausible 7T GRE value: CHECK in Lévy et al.)
PEAK_SIGNAL_DROP = 0.40   # fraction: k is calibrated so that the GM-like tissue
                          # signal drops by 40 % at its peak (PROVISIONAL)

# Baseline used to estimate S0: all samples with t < AIF_T0 - BASELINE_MARGIN
BASELINE_MARGIN = 1.0     # s (PROVISIONAL: fixed duration, number of points varies with Δt)

# ---------------------------------------------------------------------------
# 5. Noise.  SNR := S0 / sigma, sigma = std of the Gaussian noise per channel
# ---------------------------------------------------------------------------
SNR_VALUES = (10, 20, 50, 100)
NOISE_MODEL = "gaussian"  # "gaussian" or "rician"

# ---------------------------------------------------------------------------
# 6. Deconvolution (standard SVD)
# ---------------------------------------------------------------------------
P_VALUES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)  # truncation threshold, fraction of sigma_max
P_VALIDATION = 1e-3       # very small threshold for the noise-free validation test
MATRIX_SCHEME = "trapezoid"   # "trapezoid" (main study) or "rectangle" (textbook sSVD)
                              # rectangle: A[i,j] = Δt·C_a(t_i - t_j)
                              # trapezoid: same, with half weight on the j = 0 column,
                              # i.e. trapezoidal rule for ∫ C_a(t_i - s) k(s) ds

# ---------------------------------------------------------------------------
# 7. Monte-Carlo and reproducibility
# ---------------------------------------------------------------------------
N_REALIZATIONS = 500
MASTER_SEED = 2026

# ---------------------------------------------------------------------------
# 8. Output
# ---------------------------------------------------------------------------
FIG_DIR = "figures"
RESULTS_DIR = "results"
FIG_DPI = 200


# ---------------------------------------------------------------------------
# Small helpers (unit conversions only, no physics)
# ---------------------------------------------------------------------------
def cbf_to_per_second(cbf_ml_100g_min):
    """Convert CBF from mL/100 g/min to s^-1 (volume fraction per second).

    CBF[s^-1] = CBF[mL/100 g/min] * rho[g/mL] / (100 g * 60 s/min)
    """
    return cbf_ml_100g_min * TISSUE_DENSITY / 6000.0


def cbf_to_ml_100g_min(cbf_per_s):
    """Inverse of `cbf_to_per_second`: s^-1 -> mL/100 g/min."""
    return cbf_per_s * 6000.0 / TISSUE_DENSITY


def cbv_ml_100g(cbf_ml_100g_min, mtt_s):
    """Central volume theorem: CBV [mL/100 g] = CBF [mL/100 g/min] * MTT [s] / 60."""
    return cbf_ml_100g_min * mtt_s / 60.0


def sample_times(dt, t_total=T_TOTAL):
    """Sampling instants t_i = i*dt, i = 0..N-1, in s (t_total excluded)."""
    return np.arange(0.0, t_total - 1e-9, dt)


def rng_for_condition(*condition_indices):
    """Independent, reproducible generator for one Monte-Carlo condition.

    The same condition indices always give the same random stream,
    whatever the order in which conditions are run.
    """
    seq = np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=tuple(condition_indices))
    return np.random.default_rng(seq)
