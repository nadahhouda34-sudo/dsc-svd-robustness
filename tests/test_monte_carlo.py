"""Step 6 tests: Monte-Carlo statistics and reproducibility."""

import numpy as np
import pytest

import config as cfg
import monte_carlo as mc
from deconvolution import quantify
from simulation import calibrate_relaxivity, concentration_to_signal, gamma_variate_aif, tissue_curve


def test_summarize_on_known_numbers():
    """bias, CV and RMSE formulas on a hand-checkable example."""
    s = mc.summarize(np.array([9.0, 11.0, 13.0, np.nan]), truth=10.0)
    assert s["n_fail"] == 1
    assert s["bias_pct"] == pytest.approx(10.0)              # mean 11 vs 10
    assert s["cv_pct"] == pytest.approx(100 * 2.0 / 11.0)    # std (ddof=1) = 2
    assert s["rmse_pct"] == pytest.approx(100 * np.sqrt((1 + 1 + 9) / 3) / 10)


def test_condition_is_reproducible():
    """Same seed -> bit-identical Monte-Carlo summary."""
    a = mc.run_condition("GM_like", 20, 1.0, cfg.rng_for_condition(0, 1, 0), n=50)
    b = mc.run_condition("GM_like", 20, 1.0, cfg.rng_for_condition(0, 1, 0), n=50)
    assert a == b


@pytest.mark.parametrize("p", (0.05, 0.2))
def test_high_snr_converges_to_noise_free(p):
    """At SNR = 1e5 the MC mean equals the noise-free estimate and the CV vanishes."""
    t = cfg.sample_times(1.0)
    s = concentration_to_signal(tissue_curve(t))
    noise_free = quantify(s, t, gamma_variate_aif(t), 1.0, p, calibrate_relaxivity())["CBF"]
    row = mc.run_condition("GM_like", 1e5, 1.0, np.random.default_rng(0), p_values=(p,), n=50)[0]
    assert row["CBF_mean"] == pytest.approx(noise_free, rel=1e-3)
    assert row["CBF_cv_pct"] < 0.5


def test_variance_decreases_with_snr():
    """More SNR -> smaller CV of CBF (P = 0.2, GM-like, Δt = 1 s)."""
    cv = [mc.run_condition("GM_like", snr, 1.0, np.random.default_rng(1),
                           p_values=(0.2,), n=300)[0]["CBF_cv_pct"] for snr in cfg.SNR_VALUES]
    assert all(a > b for a, b in zip(cv, cv[1:]))
