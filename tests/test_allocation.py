"""Allocation logic: tactical bands, remainder split, and the tranche ladder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etfbacktest.config import GOLD, LIQUIDBEES, NIFTY
from etfbacktest.strategies import (DeploymentState, build_strategies, normalise_weights,
                                    split_remainder, tactical_nifty_weight)


# --- tactical bands ---------------------------------------------------------
@pytest.mark.parametrize("dist_pct,expected", [
    (25.0, 0.30), (10.0, 0.30), (10.001, 0.30),     # >10% above
    (9.99, 0.40), (5.0, 0.40),                      # 5-10% above
    (4.99, 0.50), (0.0, 0.50), (-5.0, 0.50),        # -5% .. +5%
    (-5.01, 0.60), (-10.0, 0.60),                   # 5-10% below
    (-10.01, 0.70), (-15.0, 0.70),                  # 10-15% below
    (-15.01, 0.80), (-60.0, 0.80),                  # >15% below
])
def test_tactical_bands_map_to_specified_weights(cfg, dist_pct, expected):
    weight, _label = tactical_nifty_weight(dist_pct, cfg)
    assert weight == pytest.approx(expected)


def test_bands_are_monotonic_in_distance(cfg):
    """Cheaper market => more equity, never less."""
    grid = np.arange(-40.0, 40.0, 0.25)
    weights = [tactical_nifty_weight(d, cfg)[0] for d in grid]
    assert all(a >= b for a, b in zip(weights, weights[1:]))


def test_missing_signal_falls_back_to_base_allocation(cfg):
    for missing in (None, np.nan, float("inf")):
        weight, label = tactical_nifty_weight(missing, cfg)
        assert weight == pytest.approx(cfg["strategy.base_allocation"][NIFTY])
        assert "base allocation" in label


def test_bands_cover_the_real_line(cfg):
    for dist in np.arange(-100.0, 100.0, 0.5):
        tactical_nifty_weight(float(dist), cfg)          # must not raise


# --- remainder split --------------------------------------------------------
@pytest.mark.parametrize("nifty_w", [0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
def test_remainder_splits_in_the_base_gold_to_cash_ratio(cfg, nifty_w):
    weights = split_remainder(nifty_w, cfg)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights[NIFTY] == pytest.approx(nifty_w)
    remainder = 1.0 - nifty_w
    base = cfg.base_weights
    share = base[GOLD] / (base[GOLD] + base[LIQUIDBEES])
    assert weights[GOLD] == pytest.approx(remainder * share)
    assert weights[LIQUIDBEES] == pytest.approx(remainder * (1 - share))


def test_base_case_reproduces_the_50_20_30_mix(cfg):
    weights = split_remainder(0.50, cfg)
    assert weights[NIFTY] == pytest.approx(0.50)
    assert weights[GOLD] == pytest.approx(0.20)
    assert weights[LIQUIDBEES] == pytest.approx(0.30)


def test_no_short_selling_or_leverage(cfg):
    for dist in np.arange(-60.0, 60.0, 1.0):
        nifty_w, _ = tactical_nifty_weight(float(dist), cfg)
        weights = normalise_weights(split_remainder(nifty_w, cfg))
        assert all(w >= 0.0 for w in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0)
        assert max(weights.values()) <= 1.0


def test_fixed_gold_split_mode(cfg):
    derived = cfg.derive({"strategy.remainder_split": "fixed_gold",
                          "strategy.fixed_gold_weight": 0.20})
    weights = split_remainder(0.80, derived)
    assert weights[GOLD] == pytest.approx(0.20)
    assert weights[LIQUIDBEES] == pytest.approx(0.0)


# --- tranche ladder ---------------------------------------------------------
def _state(cfg, **kwargs) -> DeploymentState:
    state = DeploymentState.from_config(cfg)
    for key, value in kwargs.items():
        setattr(state, key, value)
    return state


def test_tranches_fire_once_each_as_the_drawdown_deepens(cfg):
    state = _state(cfg)
    date = pd.Timestamp("2020-03-31")
    reserve = 100_000.0

    assert state.step(date, -0.05, reserve, 1e6) == 0.0        # above the first rung
    first = state.step(date, -0.10, reserve, 1e6)
    assert first == pytest.approx(20_000.0)                    # 20% of the reserve
    assert state.step(date, -0.10, reserve - first, 1e6) == 0.0  # same rung, no re-fire
    second = state.step(date, -0.125, reserve - first, 1e6)
    assert second == pytest.approx(20_000.0)                   # still 20% of the SNAPSHOT


def test_never_deploys_more_than_the_whole_reserve(cfg):
    state = _state(cfg)
    date = pd.Timestamp("2008-10-31")
    reserve = 50_000.0
    total = 0.0
    for depth in (0.10, 0.125, 0.15, 0.20, 0.25, 0.40, 0.60):
        total += state.step(date, -depth, reserve - total, 1e6)
    assert total <= reserve + 1e-9
    assert state.tranches_fired == len(cfg["strategy.drawdown_deployment.thresholds"])


def test_a_deep_crash_fires_every_crossed_tranche_at_once(cfg):
    state = _state(cfg)
    deployed = state.step(pd.Timestamp("2020-03-31"), -0.30, 100_000.0, 1e6)
    assert deployed == pytest.approx(100_000.0)
    assert state.tranches_fired == 5


def test_ladder_rearms_only_after_recovery(cfg):
    state = _state(cfg)
    date = pd.Timestamp("2011-08-31")
    state.step(date, -0.13, 100_000.0, 1e6)          # crosses the 10% and 12.5% rungs
    assert state.tranches_fired == 2

    state.step(date, -0.06, 60_000.0, 1e6)          # still inside the episode
    assert state.in_episode and state.tranches_fired == 2

    state.step(date, -0.01, 60_000.0, 1e6)          # recovered past the reset level
    assert not state.in_episode and state.tranches_fired == 0

    again = state.step(date, -0.10, 60_000.0, 1e6)   # a new episode can fire again
    assert again == pytest.approx(12_000.0)


def test_current_basis_shrinks_each_tranche(cfg):
    derived = cfg.derive({"strategy.drawdown_deployment.tranche_base": "current"})
    state = DeploymentState.from_config(derived)
    date = pd.Timestamp("2020-03-31")
    first = state.step(date, -0.10, 100_000.0, 1e6)
    second = state.step(date, -0.125, 100_000.0 - first, 1e6)
    assert first == pytest.approx(20_000.0)
    assert second == pytest.approx(16_000.0)         # 20% of what is left


def test_nan_drawdown_is_inert(cfg):
    state = _state(cfg)
    assert state.step(pd.Timestamp("2020-03-31"), float("nan"), 100_000.0, 1e6) == 0.0
    assert state.tranches_fired == 0


def test_minimum_reserve_floor_is_respected(cfg):
    derived = cfg.derive({"strategy.drawdown_deployment.min_liquidbees_weight_after_deploy": 0.10})
    state = DeploymentState.from_config(derived)
    deployed = state.step(pd.Timestamp("2020-03-31"), -0.40, 100_000.0, 500_000.0)
    assert deployed == pytest.approx(50_000.0)       # floor = 10% of 5,00,000


# --- strategy definitions ---------------------------------------------------
def test_all_six_comparison_lines_exist(cfg):
    strategies = build_strategies(cfg)
    assert set(strategies) == {"nifty_sip", "gold_only", "nifty_gold_5050", "static",
                               "tactical", "tactical_drawdown"}
    assert strategies["tactical_drawdown"].use_deployment
    assert not strategies["tactical"].use_deployment


def test_fixed_strategies_ignore_the_signal(cfg):
    strategies = build_strategies(cfg)
    signal = pd.Series({"dist_pct": -30.0})
    weights, _ = strategies["static"].target_weights(signal, cfg)
    assert weights == pytest.approx(cfg.base_weights)


def test_tactical_strategy_reacts_to_the_signal(cfg):
    tactical = build_strategies(cfg)["tactical"]
    cheap, _ = tactical.target_weights(pd.Series({"dist_pct": -20.0}), cfg)
    rich, _ = tactical.target_weights(pd.Series({"dist_pct": 20.0}), cfg)
    assert cheap[NIFTY] == pytest.approx(0.80)
    assert rich[NIFTY] == pytest.approx(0.30)
    assert cheap[LIQUIDBEES] < rich[LIQUIDBEES]
