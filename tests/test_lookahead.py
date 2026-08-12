"""Look-ahead bias prevention.

The decisive test is the mutation test: change prices strictly *after* a cut-off
and every signal and trade at or before it must be bit-for-bit identical.  If any
future information leaked into the decision path, these fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_bundle

from etfbacktest.config import ASSETS, NIFTY
from etfbacktest.engine import run_backtest
from etfbacktest.schedule import build_execution_dates
from etfbacktest.signals import compute_signals
from etfbacktest.strategies import build_strategies


def _bundle(seed: int = 11, n_years: int = 8):
    index = pd.bdate_range("2012-01-02", periods=252 * n_years)
    rng = np.random.default_rng(seed)
    nifty = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(index)))), index=index)
    gold = pd.Series(500 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(index)))), index=index)
    return make_bundle(nifty, gold)


def _mutate_after(bundle, cutoff: pd.Timestamp, factor: float = 3.0):
    """Same history up to *cutoff*, wildly different afterwards."""
    prices = bundle.prices.copy()
    mask = prices.index > cutoff
    for asset in ASSETS:
        prices.loc[mask, asset] = prices.loc[mask, asset] * factor
    mutated = make_bundle(prices[NIFTY], prices["GOLD"])
    return mutated


# --- signals ----------------------------------------------------------------
def test_signals_use_only_earlier_bars(cfg):
    bundle = _bundle()
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    signals = compute_signals(bundle, dates, cfg)
    valid = signals.dropna(subset=["signal_date"])
    assert (valid["signal_date"] < valid.index).all(), "signal date must precede the trade date"


def test_signal_lag_is_exactly_the_configured_number_of_bars(cfg):
    bundle = _bundle()
    index = pd.DatetimeIndex(bundle.prices.index)
    dates = build_execution_dates(index, "month_end")
    for lag in (1, 2, 5):
        signals = compute_signals(bundle, dates, cfg.derive({"signals.lag_bars": lag}))
        for trade_date, row in signals.dropna(subset=["signal_date"]).iterrows():
            assert index.get_loc(trade_date) - index.get_loc(row["signal_date"]) == lag


def test_future_prices_cannot_change_past_signals(cfg):
    bundle = _bundle()
    cutoff = pd.Timestamp("2016-06-30")
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")

    original = compute_signals(bundle, dates, cfg)
    mutated = compute_signals(_mutate_after(bundle, cutoff), dates, cfg)

    before = original.index <= cutoff
    for column in ("signal_nifty_price", "ma", "dist_pct", "nifty_peak", "nifty_drawdown"):
        left = original.loc[before, column].to_numpy(dtype=float)
        right = mutated.loc[before, column].to_numpy(dtype=float)
        assert np.allclose(left, right, equal_nan=True), f"{column} leaked future information"


def test_moving_average_at_a_date_equals_the_manual_trailing_mean(cfg):
    bundle = _bundle()
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    signals = compute_signals(bundle, dates, cfg)
    prices = bundle.prices[NIFTY]
    window = int(cfg["signals.dma_window_days"])

    row = signals.dropna(subset=["ma"]).iloc[-1]
    position = prices.index.get_loc(row["signal_date"])
    manual = prices.iloc[position - window + 1: position + 1].mean()
    assert row["ma"] == pytest.approx(manual)


def test_running_peak_never_looks_forward(cfg):
    bundle = _bundle()
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    signals = compute_signals(bundle, dates, cfg).dropna(subset=["signal_date"])
    prices = bundle.prices[NIFTY]
    for _, row in signals.iloc[::7].iterrows():
        assert row["nifty_peak"] == pytest.approx(prices.loc[:row["signal_date"]].max())


# --- whole-engine mutation test ---------------------------------------------
@pytest.mark.parametrize("strategy_key", ["static", "tactical", "tactical_drawdown"])
def test_backtest_decisions_before_a_cutoff_are_immune_to_later_prices(cfg, strategy_key):
    bundle = _bundle()
    cutoff = pd.Timestamp("2017-03-31")
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    strategy = build_strategies(cfg)[strategy_key]

    original = run_backtest(bundle, cfg, strategy, "monthly", None, dates)
    mutated = run_backtest(_mutate_after(bundle, cutoff), cfg, strategy, "monthly", None, dates)

    before = original.monthly.index <= cutoff
    for asset in ASSETS:
        assert np.allclose(original.monthly.loc[before, f"units_{asset}"],
                           mutated.monthly.loc[before, f"units_{asset}"], rtol=1e-12), asset
        assert np.allclose(original.monthly.loc[before, f"target_weight_{asset}"],
                           mutated.monthly.loc[before, f"target_weight_{asset}"], rtol=1e-12), asset
    assert np.allclose(original.monthly.loc[before, "value_post"],
                       mutated.monthly.loc[before, "value_post"], rtol=1e-12)


def test_deployment_events_before_a_cutoff_are_unchanged_by_later_prices(cfg):
    bundle = _bundle(seed=5)
    cutoff = pd.Timestamp("2016-12-31")
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    strategy = build_strategies(cfg)["tactical_drawdown"]

    original = run_backtest(bundle, cfg, strategy, "monthly", None, dates)
    mutated = run_backtest(_mutate_after(bundle, cutoff), cfg, strategy, "monthly", None, dates)

    def early(result):
        events = result.deployments
        return events[pd.to_datetime(events["date"]) <= cutoff].reset_index(drop=True) \
            if not events.empty else events
    pd.testing.assert_frame_equal(early(original), early(mutated))


def test_trades_are_priced_at_the_execution_date_not_the_signal_date(cfg):
    bundle = _bundle()
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    result = run_backtest(bundle, cfg, build_strategies(cfg)["tactical"], "monthly", None, dates)
    prices = bundle.prices[NIFTY]
    assert np.allclose(result.monthly[f"price_{NIFTY}"], prices.loc[dates].to_numpy())


def test_zero_lag_is_configurable_but_the_default_is_lagged(cfg):
    """lag_bars = 0 trades on the same close the signal reads — allowed, not default."""
    assert cfg["signals.lag_bars"] >= 1
    bundle = _bundle()
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    signals = compute_signals(bundle, dates, cfg.derive({"signals.lag_bars": 0}))
    assert (signals.dropna(subset=["signal_date"])["signal_date"] ==
            signals.dropna(subset=["signal_date"]).index).all()


def test_negative_lag_is_rejected_by_config_validation(cfg):
    from etfbacktest.config import ConfigError
    with pytest.raises(ConfigError):
        cfg.derive({"signals.lag_bars": -1})


def test_moving_average_is_nan_until_the_window_is_full(cfg):
    """A partial-window average would quietly borrow precision the data lacks."""
    index = pd.bdate_range("2020-01-01", periods=300)
    bundle = make_bundle(pd.Series(np.linspace(100, 200, len(index)), index=index))
    dates = build_execution_dates(pd.DatetimeIndex(bundle.prices.index), "month_end")
    signals = compute_signals(bundle, dates, cfg)
    assert not signals["ma_valid"].iloc[0]
    assert signals["ma_valid"].iloc[-1]
