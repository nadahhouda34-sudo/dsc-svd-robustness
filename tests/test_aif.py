"""Step 1 tests: gamma-variate arterial input function."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

import config as cfg
from simulation import (fine_time_grid, gamma_variate_aif, gamma_variate_integral,
                        gamma_variate_peak_time)


def test_zero_before_arrival():
    """No contrast agent in the artery before t0."""
    t = np.linspace(0.0, cfg.AIF_T0, 200)
    assert np.all(gamma_variate_aif(t) == 0.0)


def test_non_negative():
    """A concentration can never be negative."""
    assert np.all(gamma_variate_aif(fine_time_grid()) >= 0.0)


def test_peak_position_and_value():
    """Maximum equals AIF_PEAK and is reached at t0 + alpha*beta (14.5 s)."""
    t = fine_time_grid()
    ca = gamma_variate_aif(t)
    assert ca.max() == pytest.approx(cfg.AIF_PEAK, rel=1e-6)
    assert t[np.argmax(ca)] == pytest.approx(gamma_variate_peak_time(), abs=cfg.DT_FINE)
    assert gamma_variate_peak_time() == pytest.approx(14.5)


def test_numeric_integral_matches_analytic():
    """Trapezoidal area on the fine grid = A beta^(alpha+1) Gamma(alpha+1) within 0.1 %."""
    t = fine_time_grid()
    numeric = trapezoid(gamma_variate_aif(t), t)
    assert numeric == pytest.approx(gamma_variate_integral(), rel=1e-3)


def test_bolus_fully_inside_acquisition():
    """Less than 0.1 % of the AIF area falls after the end of the acquisition."""
    t = np.arange(0.0, 10 * cfg.T_TOTAL, cfg.DT_FINE)
    ca = gamma_variate_aif(t)
    tail = trapezoid(ca[t >= cfg.T_TOTAL], t[t >= cfg.T_TOTAL])
    assert tail / gamma_variate_integral() < 1e-3


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_sampled_area(dt):
    """Rectangle-rule area of the sampled AIF stays within 1 % of the exact area.

    This is the quantity the SVD will use (A[i,j] = dt*C_a(t_i - t_j)).
    """
    t = cfg.sample_times(dt)
    area = dt * gamma_variate_aif(t).sum()
    assert area == pytest.approx(gamma_variate_integral(), rel=1e-2)
