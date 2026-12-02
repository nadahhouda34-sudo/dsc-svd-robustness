"""Step 2 tests: tissue curve C_t = CBF (C_a ⊗ R) and central volume theorem."""

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import gammainc, gamma as gamma_function

import config as cfg
from simulation import (gamma_variate_aif, gamma_variate_amplitude,
                        gamma_variate_integral, tissue_curve, tissue_curve_fine)

TISSUE_NAMES = list(cfg.TISSUES)


def analytic_tissue_curve(t, cbf, mtt):
    """Closed form of CBF·(C_a ⊗ R) for a gamma-variate AIF (valid if MTT > beta).

    With tau = t - t0 and lam = 1/beta - 1/MTT:
    (C_a ⊗ R)(t) = A e^{-tau/MTT} Γ(α+1) P(α+1, lam·tau) / lam^(α+1),
    where P is the regularised lower incomplete gamma function.
    """
    a, alpha = gamma_variate_amplitude(), cfg.AIF_ALPHA
    lam = 1.0 / cfg.AIF_BETA - 1.0 / mtt
    tau = np.clip(t - cfg.AIF_T0, 0.0, None)
    conv = a * np.exp(-tau / mtt) * gamma_function(alpha + 1) \
        * gammainc(alpha + 1, lam * tau) / lam ** (alpha + 1)
    return cfg.cbf_to_per_second(cbf) * conv


@pytest.mark.parametrize("name", TISSUE_NAMES)
def test_numeric_convolution_matches_closed_form(name):
    """Fine-grid convolution = analytic solution, error < 0.01 % of the peak."""
    p = cfg.TISSUES[name]
    t, ct = tissue_curve_fine(tissue=name)
    exact = analytic_tissue_curve(t, p["CBF"], p["MTT"])
    assert np.max(np.abs(ct - exact)) < 1e-4 * exact.max()


@pytest.mark.parametrize("name", TISSUE_NAMES)
def test_central_volume_theorem(name):
    """∫C_t / ∫C_a = CBF·MTT (= CBV) within 0.5 % over the 60 s acquisition."""
    p = cfg.TISSUES[name]
    t, ct = tissue_curve_fine(tissue=name)
    cbv_fraction = trapezoid(ct, t) / trapezoid(gamma_variate_aif(t), t)
    expected = cfg.cbf_to_per_second(p["CBF"]) * p["MTT"]      # mL/mL
    assert cbv_fraction == pytest.approx(expected, rel=5e-3)
    # same thing in clinical units
    assert 100 * cbv_fraction / cfg.TISSUE_DENSITY == pytest.approx(
        cfg.cbv_ml_100g(p["CBF"], p["MTT"]), rel=5e-3)


def test_causality():
    """No contrast in the tissue before it arrives in the artery."""
    t, ct = tissue_curve_fine()
    assert np.all(ct[t <= cfg.AIF_T0] == 0.0)
    assert np.all(ct >= -1e-12)


def test_tissue_peak_is_later_and_lower():
    """The tissue curve is a delayed, smoothed and scaled copy of the AIF."""
    t, ct = tissue_curve_fine()
    ca = gamma_variate_aif(t)
    assert t[np.argmax(ct)] > t[np.argmax(ca)]
    assert ct.max() < ca.max()


def test_linear_in_cbf():
    """C_t is proportional to CBF (MTT fixed)."""
    _, c1 = tissue_curve_fine(cbf=30.0, mtt=4.0)
    _, c2 = tissue_curve_fine(cbf=60.0, mtt=4.0)
    assert np.allclose(c2, 2 * c1)


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_sampling_reads_the_fine_curve(dt):
    """Sampled curve = fine curve at the sample times (pure read-out, no new model)."""
    t = cfg.sample_times(dt)
    t_fine, ct_fine = tissue_curve_fine()
    idx = np.rint(t / cfg.DT_FINE).astype(int)
    assert np.allclose(tissue_curve(t), ct_fine[idx])


def test_aif_area_unchanged():
    """Sanity: step 1 constant still valid (guards against config edits)."""
    t, _ = tissue_curve_fine()
    assert trapezoid(gamma_variate_aif(t), t) == pytest.approx(gamma_variate_integral(), rel=1e-3)
