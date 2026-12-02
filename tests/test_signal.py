"""Step 3 tests: MR signal model, SNR definition, Gaussian and Rician noise."""

import numpy as np
import pytest

import config as cfg
from simulation import (add_noise, calibrate_relaxivity, concentration_to_signal,
                        tissue_curve, tissue_curve_fine)


def test_calibrated_peak_drop():
    """GM-like tissue signal drops by exactly PEAK_SIGNAL_DROP (40 %) at its peak."""
    _, ct = tissue_curve_fine()
    s = concentration_to_signal(ct)
    assert 1 - s.min() / cfg.S0 == pytest.approx(cfg.PEAK_SIGNAL_DROP, rel=1e-9)


def test_signal_bounds_and_baseline():
    """0 < S <= S0, and S = S0 exactly before the bolus arrives."""
    t, ct = tissue_curve_fine()
    s = concentration_to_signal(ct)
    assert np.all((s > 0) & (s <= cfg.S0))
    assert np.allclose(s[t <= cfg.AIF_T0], cfg.S0)


def test_peak_delta_r2star_value():
    """Peak ΔR2* = -ln(0.6)/TE ≈ 25.5 s^-1 for the GM-like tissue."""
    _, ct = tissue_curve_fine()
    assert calibrate_relaxivity() * ct.max() == pytest.approx(-np.log(0.6) / cfg.TE)


@pytest.mark.parametrize("snr", cfg.SNR_VALUES)
def test_gaussian_noise_matches_snr_definition(snr):
    """Gaussian noise: mean 0 and std = S0/SNR (within 2 % over 200 000 samples)."""
    rng = np.random.default_rng(0)
    s = np.full(1000, cfg.S0)
    noisy = add_noise(s, snr, rng, n_realizations=200, model="gaussian")
    residual = noisy - s
    assert residual.std() == pytest.approx(cfg.S0 / snr, rel=2e-2)
    assert abs(residual.mean()) < 3 * (cfg.S0 / snr) / np.sqrt(residual.size)


def test_rician_equals_gaussian_at_high_snr():
    """At high S/sigma the Rician mean equals the true signal (bias < 0.1 %)."""
    rng = np.random.default_rng(1)
    noisy = add_noise(np.full(1000, cfg.S0), 100, rng, n_realizations=100, model="rician")
    assert noisy.mean() == pytest.approx(cfg.S0, rel=1e-3)


def test_rician_noise_floor():
    """Zero true signal -> Rician mean = sigma sqrt(pi/2) (positive bias, 'noise floor')."""
    rng = np.random.default_rng(2)
    snr = 10
    noisy = add_noise(np.zeros(1000), snr, rng, n_realizations=200, model="rician")
    assert noisy.mean() == pytest.approx(cfg.S0 / snr * np.sqrt(np.pi / 2), rel=1e-2)


def test_noise_is_reproducible():
    """Same seed -> identical noisy curves; different seed -> different ones."""
    s = concentration_to_signal(tissue_curve(cfg.sample_times(1.0)))
    a = add_noise(s, 20, cfg.rng_for_condition(0, 0, 0), n_realizations=3)
    b = add_noise(s, 20, cfg.rng_for_condition(0, 0, 0), n_realizations=3)
    c = add_noise(s, 20, cfg.rng_for_condition(0, 0, 1), n_realizations=3)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_unknown_noise_model_raises():
    with pytest.raises(ValueError):
        add_noise(np.ones(5), 10, np.random.default_rng(0), model="poisson")
