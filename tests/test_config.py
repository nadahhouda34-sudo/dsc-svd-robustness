"""Step 0 tests: the configuration is self-consistent and reproducible."""

import numpy as np
import pytest

import config as cfg


def test_central_volume_theorem_values():
    """CBV = CBF * MTT gives physiologically plausible values (mL/100 g)."""
    gm = cfg.TISSUES["GM_like"]
    assert cfg.cbv_ml_100g(gm["CBF"], gm["MTT"]) == pytest.approx(4.0)
    wm = cfg.TISSUES["WM_like"]
    assert cfg.cbv_ml_100g(wm["CBF"], wm["MTT"]) == pytest.approx(2.0)


def test_cbf_unit_round_trip():
    """mL/100 g/min -> s^-1 -> mL/100 g/min is the identity."""
    for cbf in (20.0, 60.0):
        assert cfg.cbf_to_ml_100g_min(cfg.cbf_to_per_second(cbf)) == pytest.approx(cbf)
    # 60 mL/100 g/min = 0.01 s^-1 (1 % of the tissue volume renewed per second)
    assert cfg.cbf_to_per_second(60.0) == pytest.approx(0.01)


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_enough_baseline_points(dt):
    """Every Δt leaves at least 3 pre-bolus points to estimate S0."""
    t = cfg.sample_times(dt)
    n_baseline = np.sum(t < cfg.AIF_T0 - cfg.BASELINE_MARGIN)
    assert n_baseline >= 3


@pytest.mark.parametrize("dt", cfg.DT_VALUES)
def test_sampling_grid(dt):
    """Regular grid starting at 0 and covering the whole acquisition."""
    t = cfg.sample_times(dt)
    assert t[0] == 0.0
    assert np.allclose(np.diff(t), dt)
    assert t[-1] < cfg.T_TOTAL


def test_seeds_are_reproducible_and_independent():
    """Same condition -> same noise; different conditions -> different noise."""
    a1 = cfg.rng_for_condition(0, 1, 2).standard_normal(5)
    a2 = cfg.rng_for_condition(0, 1, 2).standard_normal(5)
    b = cfg.rng_for_condition(0, 1, 3).standard_normal(5)
    assert np.array_equal(a1, a2)
    assert not np.allclose(a1, b)


def test_fine_grid_is_much_finer_than_sampling():
    """The ground-truth grid must be >> finer than any Δt (inverse crime)."""
    assert cfg.DT_FINE <= min(cfg.DT_VALUES) / 50
