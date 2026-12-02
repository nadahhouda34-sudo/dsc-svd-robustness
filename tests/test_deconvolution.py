"""Steps 4-5 tests: ΔR2* conversion and sSVD deconvolution."""

import numpy as np
import pytest

import config as cfg
from deconvolution import (baseline_mask, convolution_matrix, deconvolve, perfusion_parameters,
                           quantify, signal_to_delta_r2star, ssvd_pseudo_inverse)
from simulation import (add_noise, calibrate_relaxivity, concentration_to_signal,
                        gamma_variate_aif, residue_function, tissue_curve)


def _noise_free(dt, tissue=cfg.TISSUE_DEFAULT):
    """Sample times, AIF, tissue curve and signal without noise."""
    t = cfg.sample_times(dt)
    ca = gamma_variate_aif(t)
    ct = tissue_curve(t, tissue=tissue)
    return t, ca, ct, concentration_to_signal(ct)


# ---------------------------- step 4 ---------------------------------------
@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_delta_r2star_inverts_signal_model(dt):
    """Noise-free: ΔR2*/k gives back C_t exactly."""
    t, _, ct, s = _noise_free(dt)
    k = calibrate_relaxivity()
    assert np.allclose(signal_to_delta_r2star(s, t) / k, ct, atol=1e-12)


def test_delta_r2star_noise_level():
    """Noise on ΔR2* ≈ (1/(TE·SNR))·sqrt(1 + 1/n_baseline).

    1/(TE·SNR) comes from propagating the noise through the log; the factor
    sqrt(1 + 1/n_baseline) is the extra noise of the estimated Ŝ0 (mean of n points).
    """
    t, _, _, s = _noise_free(1.0)
    snr = 50
    noisy = add_noise(s, snr, np.random.default_rng(3), n_realizations=2000)
    dr2 = signal_to_delta_r2star(noisy, t)
    late = t > 50.0                               # signal back to S0, outside the baseline
    n_base = baseline_mask(t).sum()
    expected = np.sqrt(1 + 1 / n_base) / (cfg.TE * snr)
    assert dr2[:, late].std() == pytest.approx(expected, rel=2e-2)


# ---------------------------- step 5 ---------------------------------------
SCHEMES = ("rectangle", "trapezoid")


def _true_k(t, name):
    """Exact flow-scaled residue function k(t) = CBF·R(t) [s^-1] at times t."""
    p = cfg.TISSUES[name]
    return cfg.cbf_to_per_second(p["CBF"]) * residue_function(t, p["MTT"])


def test_matrix_structure():
    """Lower-triangular Toeplitz, A[i, j] = Δt·C_a[i - j]; trapezoid halves column 0."""
    ca = np.array([0.0, 1.0, 2.0, 3.0])
    a = convolution_matrix(ca, 0.5, "rectangle")
    assert np.allclose(a, np.tril(a))
    assert a[3, 1] == pytest.approx(0.5 * ca[2])
    b = convolution_matrix(ca, 0.5, "trapezoid")
    assert np.allclose(b[:, 0], 0.5 * a[:, 0]) and np.allclose(b[:, 1:], a[:, 1:])


@pytest.mark.parametrize("name", list(cfg.TISSUES))
def test_validation_algorithm_inverse_crime(name):
    """THE implementation test (cahier des charges): no noise, Δt = 1 s, P = 1e-3,
    data generated with the matrix itself -> CBF, CBV, MTT within 1 %.

    This validates the code (SVD, truncation, parameter formulas), not the
    physics: with data that the discrete model represents exactly, the
    algorithm must give back the inputs.
    """
    dt = cfg.DT_DEFAULT
    t = cfg.sample_times(dt)
    ca = gamma_variate_aif(t)
    a = convolution_matrix(ca, dt)
    ct = a @ _true_k(t, name)
    a_pinv, _ = ssvd_pseudo_inverse(a, cfg.P_VALIDATION)
    est = perfusion_parameters(deconvolve(ct, a_pinv), ct, ca)
    p = cfg.TISSUES[name]
    assert est["CBF"] == pytest.approx(p["CBF"], rel=1e-2)
    assert est["CBV"] == pytest.approx(cfg.cbv_ml_100g(p["CBF"], p["MTT"]), rel=1e-2)
    assert est["MTT"] == pytest.approx(p["MTT"], rel=1e-2)


@pytest.mark.parametrize("name", list(cfg.TISSUES))
def test_model_error_rectangle_vs_trapezoid(name):
    """Realistic (fine-grid) data at Δt = 1 s: max|A·k_true - C_t| / max C_t is
    > 15 % with the rectangle matrix and < 2 % with the trapezoid matrix."""
    t = cfg.sample_times(1.0)
    ca, ct, k = gamma_variate_aif(t), tissue_curve(t, tissue=name), _true_k(t, name)
    err = {s: np.abs(convolution_matrix(ca, 1.0, s) @ k - ct).max() / ct.max() for s in SCHEMES}
    assert err["rectangle"] > 0.15
    assert err["trapezoid"] < 0.02


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_cbv_insensitive_to_sampling(dt):
    """CBV is a ratio of areas: correct within 0.5 % for every Δt, independent of the SVD."""
    t, ca, ct, _ = _noise_free(dt)
    est = perfusion_parameters(np.ones((1, len(t))), ct, ca)
    assert est["CBV"] == pytest.approx(4.0, rel=5e-3)


@pytest.mark.parametrize("name", list(cfg.TISSUES))
def test_realistic_noise_free_cbf(name):
    """Realistic noise-free data, Δt = 1 s, P = 1e-3: CBF within 10 % only.

    Documented limitation: with almost no truncation, k(t) oscillates and
    max(k) is the top of an oscillation (see fig_step5_residue.png).
    """
    t, ca, _, s = _noise_free(1.0, name)
    est = quantify(s, t, ca, 1.0, cfg.P_VALIDATION, calibrate_relaxivity())
    assert est["CBF"] == pytest.approx(cfg.TISSUES[name]["CBF"], rel=0.10)


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
@pytest.mark.parametrize("name", list(cfg.TISSUES))
def test_trapezoid_reduces_truncation_bias(dt, name):
    """At the usual threshold P = 0.2, the trapezoid matrix gives a CBF closer to the truth."""
    t, ca, _, s = _noise_free(dt, name)
    k_relax = calibrate_relaxivity()
    cbf = {sch: quantify(s, t, ca, dt, 0.2, k_relax, sch)["CBF"] for sch in SCHEMES}
    true = cfg.TISSUES[name]["CBF"]
    assert abs(cbf["trapezoid"] - true) < abs(cbf["rectangle"] - true)


def test_truncation_bias_grows_with_p():
    """Noise-free: beyond P = 0.05, a larger threshold smooths k more -> lower CBF."""
    t, ca, _, s = _noise_free(1.0)
    k_relax = calibrate_relaxivity()
    cbf = [quantify(s, t, ca, 1.0, p, k_relax)["CBF"] for p in (0.05, 0.1, 0.2, 0.4)]
    assert all(a >= b for a, b in zip(cbf, cbf[1:]))
    assert cbf[-1] < 60.0


def test_batch_equals_loop():
    """Vectorised deconvolution of 5 curves = 5 separate deconvolutions."""
    t, ca, _, s = _noise_free(1.0)
    noisy = add_noise(s, 20, np.random.default_rng(4), n_realizations=5)
    k_relax = calibrate_relaxivity()
    batch = quantify(noisy, t, ca, 1.0, 0.2, k_relax)["CBF"]
    loop = [quantify(x, t, ca, 1.0, 0.2, k_relax)["CBF"] for x in noisy]
    assert np.allclose(batch, loop)
