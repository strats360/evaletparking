"""SIP contributions, the execution calendar, costs, and portfolio bookkeeping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_bundle

from etfbacktest.config import ASSETS, GOLD, LIQUIDBEES, NIFTY
from etfbacktest.engine import run_backtest
from etfbacktest.schedule import build_execution_dates
from etfbacktest.strategies import build_strategies


def run(bundle, cfg, key="static", policy="monthly"):
    return run_backtest(bundle, cfg, build_strategies(cfg)[key], policy)


# --- execution calendar -----------------------------------------------------
def test_one_execution_date_per_month(flat_daily_bundle):
    dates = build_execution_dates(pd.DatetimeIndex(flat_daily_bundle.prices.index), "month_end")
    assert len(dates) == 24
    assert dates.to_period("M").is_unique


def test_month_end_picks_the_last_observed_trading_day(flat_daily_bundle):
    dates = build_execution_dates(pd.DatetimeIndex(flat_daily_bundle.prices.index), "month_end")
    assert dates[0] == pd.Timestamp("2015-01-30")        # 31 Jan 2015 was a Saturday
    assert all(d in flat_daily_bundle.prices.index for d in dates)


def test_month_begin_picks_the_first_observed_trading_day(flat_daily_bundle):
    dates = build_execution_dates(pd.DatetimeIndex(flat_daily_bundle.prices.index), "month_begin")
    assert dates[0] == pd.Timestamp("2015-01-01")
    assert dates[1] == pd.Timestamp("2015-02-02")        # 1 Feb 2015 was a Sunday


def test_custom_window_is_respected(flat_daily_bundle):
    dates = build_execution_dates(pd.DatetimeIndex(flat_daily_bundle.prices.index), "month_end",
                                  start="2015-07-01", end="2016-06-30")
    assert len(dates) == 12
    assert dates.min() >= pd.Timestamp("2015-07-01")
    assert dates.max() <= pd.Timestamp("2016-06-30")


def test_empty_window_raises(flat_daily_bundle):
    with pytest.raises(ValueError):
        build_execution_dates(pd.DatetimeIndex(flat_daily_bundle.prices.index), "month_end",
                              start="2099-01-01")


# --- contributions ----------------------------------------------------------
def test_total_invested_is_initial_capital_plus_every_sip(flat_daily_bundle, cfg):
    result = run(flat_daily_bundle, cfg)
    months = len(result.monthly)
    expected = cfg["backtest.initial_capital"] + months * cfg["backtest.monthly_sip"]
    assert result.total_invested == pytest.approx(expected)


def test_contribution_amounts_are_configurable(flat_daily_bundle, cfg):
    derived = cfg.derive({"backtest.initial_capital": 1_000_000.0, "backtest.monthly_sip": 10_000.0})
    result = run(flat_daily_bundle, derived)
    assert result.monthly["contribution"].iloc[0] == pytest.approx(1_010_000.0)
    assert result.monthly["contribution"].iloc[1] == pytest.approx(10_000.0)


def test_cumulative_invested_increases_by_the_sip_each_month(flat_daily_bundle, cfg):
    result = run(flat_daily_bundle, cfg)
    steps = result.monthly["cumulative_invested"].diff().dropna()
    assert steps.round(6).eq(cfg["backtest.monthly_sip"]).all()


def test_zero_sip_is_a_lump_sum_backtest(flat_daily_bundle, cfg):
    derived = cfg.derive({"backtest.monthly_sip": 0.0})
    result = run(flat_daily_bundle, derived)
    assert result.total_invested == pytest.approx(derived["backtest.initial_capital"])
    assert result.monthly["contribution"].iloc[1:].sum() == pytest.approx(0.0)


def test_flat_prices_return_capital_minus_costs(flat_daily_bundle, cfg):
    """With zero market movement and a 0% cash sleeve, the only leakage is fees."""
    index = flat_daily_bundle.prices.index
    bundle = make_bundle(pd.Series(100.0, index=index), pd.Series(50.0, index=index), liq_rate=0.0)
    result = run(bundle, cfg)
    assert result.final_value < result.total_invested
    assert result.final_value > result.total_invested * 0.98
    assert result.monthly["twr_return"].abs().max() < 0.01


def test_a_positive_cash_sleeve_lifts_an_otherwise_flat_portfolio(flat_daily_bundle, cfg):
    """The 3.5% LiquidBees proxy is the only source of return here — and it shows."""
    result = run(flat_daily_bundle, cfg)
    assert result.final_value > result.total_invested


def test_no_costs_and_flat_prices_preserve_capital_exactly(flat_daily_bundle, cfg):
    derived = cfg.derive({
        "costs.transaction_bps": 0.0, "costs.slippage_bps": 0.0,
        "costs.per_asset_bps": {},
        "costs.expense_ratio_annual": {NIFTY: 0.0, GOLD: 0.0, LIQUIDBEES: 0.0},
        "liquidbees.proxy_annual_return": 0.0,
    })
    bundle = make_bundle(pd.Series(100.0, index=flat_daily_bundle.prices.index),
                         pd.Series(50.0, index=flat_daily_bundle.prices.index), liq_rate=0.0)
    result = run(bundle, derived)
    assert result.final_value == pytest.approx(result.total_invested, rel=1e-9)


# --- bookkeeping ------------------------------------------------------------
def test_books_balance_every_month(trending_daily_bundle, cfg):
    for key in ("static", "tactical", "tactical_drawdown", "nifty_sip"):
        result = run(trending_daily_bundle, cfg, key)
        monthly = result.monthly
        expected = monthly["value_pre"] + monthly["contribution"] - monthly["cost"]
        assert np.allclose(monthly["value_post"], expected, rtol=1e-9, atol=1e-6), key


def test_units_reconcile_with_values(trending_daily_bundle, cfg):
    monthly = run(trending_daily_bundle, cfg, "tactical").monthly
    for asset in ASSETS:
        assert np.allclose(monthly[f"units_{asset}"] * monthly[f"price_{asset}"],
                           monthly[f"value_{asset}"], rtol=1e-9, atol=1e-6)


def test_weights_sum_to_one_and_are_never_negative(trending_daily_bundle, cfg):
    for key in ("static", "tactical", "tactical_drawdown", "gold_only"):
        monthly = run(trending_daily_bundle, cfg, key).monthly
        weights = monthly[[f"weight_{a}" for a in ASSETS]]
        assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-9), key
        assert (weights >= -1e-12).all().all(), key


def test_no_leverage_portfolio_value_never_exceeds_contributions_plus_market_gains(
        flat_daily_bundle, cfg):
    result = run(flat_daily_bundle, cfg, "nifty_sip")
    assert (result.monthly["value_post"] <= result.monthly["cumulative_invested"] + 1e-6).all()


# --- costs ------------------------------------------------------------------
def test_costs_scale_with_the_configured_rate(trending_daily_bundle, cfg):
    cheap = run(trending_daily_bundle, cfg.derive({"costs.transaction_bps": 1.0,
                                                   "costs.slippage_bps": 0.0}), "static")
    dear = run(trending_daily_bundle, cfg.derive({"costs.transaction_bps": 50.0,
                                                  "costs.slippage_bps": 25.0}), "static")
    assert dear.monthly["cost"].sum() > cheap.monthly["cost"].sum() * 10
    assert dear.final_value < cheap.final_value


def test_zero_cost_config_charges_nothing(trending_daily_bundle, cfg):
    derived = cfg.derive({"costs.transaction_bps": 0.0, "costs.slippage_bps": 0.0,
                          "costs.per_asset_bps": {}})
    assert run(trending_daily_bundle, derived, "static").monthly["cost"].sum() == pytest.approx(0.0)


def test_cost_never_exceeds_the_traded_notional(trending_daily_bundle, cfg):
    monthly = run(trending_daily_bundle, cfg, "tactical").monthly
    assert (monthly["cost"] <= monthly["turnover"] * 0.01 + 1e-9).all()


def test_expense_ratio_erodes_a_buy_and_hold_position(flat_daily_bundle, cfg):
    free = cfg.derive({"costs.expense_ratio_annual": {NIFTY: 0.0, GOLD: 0.0, LIQUIDBEES: 0.0},
                       "costs.transaction_bps": 0.0, "costs.slippage_bps": 0.0,
                       "costs.per_asset_bps": {}})
    charged = free.derive({"costs.expense_ratio_annual": {NIFTY: 0.02, GOLD: 0.0, LIQUIDBEES: 0.0}})
    assert run(flat_daily_bundle, charged, "nifty_sip").final_value < \
           run(flat_daily_bundle, free, "nifty_sip").final_value


# --- rebalancing ------------------------------------------------------------
def test_quarterly_rebalances_less_often_than_monthly(trending_daily_bundle, cfg):
    monthly = run(trending_daily_bundle, cfg, "static", "monthly")
    quarterly = run(trending_daily_bundle, cfg, "static", "quarterly")
    threshold = run(trending_daily_bundle, cfg, "static", "threshold")
    assert monthly.monthly["rebalanced"].sum() == len(monthly.monthly)
    assert quarterly.monthly["rebalanced"].sum() < monthly.monthly["rebalanced"].sum()
    assert threshold.monthly["turnover"].sum() < monthly.monthly["turnover"].sum()


def test_threshold_policy_only_trades_when_the_band_is_breached(trending_daily_bundle, cfg):
    derived = cfg.derive({"rebalancing.threshold_band_pp": 10.0})
    result = run(trending_daily_bundle, derived, "static", "threshold")
    monthly = result.monthly
    non_rebalanced = monthly[~monthly["rebalanced"]]
    # Off a rebalance month only the contribution is traded.
    assert (non_rebalanced["turnover"] <= non_rebalanced["contribution"] + 1e-6).all()


def test_a_wide_band_rebalances_less_than_a_narrow_one(trending_daily_bundle, cfg):
    narrow = run(trending_daily_bundle, cfg.derive({"rebalancing.threshold_band_pp": 2.0}),
                 "static", "threshold")
    wide = run(trending_daily_bundle, cfg.derive({"rebalancing.threshold_band_pp": 25.0}),
               "static", "threshold")
    assert narrow.monthly["rebalanced"].sum() >= wide.monthly["rebalanced"].sum()


# --- deployment integration -------------------------------------------------
def test_deployment_moves_cash_into_nifty_during_a_crash(cfg):
    index = pd.bdate_range("2018-01-01", "2021-12-31")
    level = pd.Series(np.where(index < pd.Timestamp("2020-02-01"), 1000.0,
                               np.where(index < pd.Timestamp("2020-07-01"), 650.0, 1000.0)),
                      index=index)
    bundle = make_bundle(level, pd.Series(500.0, index=index))

    plain = run(bundle, cfg, "tactical")
    deploying = run(bundle, cfg, "tactical_drawdown")

    assert not deploying.deployments.empty
    assert deploying.deployments["amount"].sum() > 0
    crash_window = slice(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-07-01"))
    assert (deploying.monthly.loc[crash_window, f"weight_{NIFTY}"].max()
            > plain.monthly.loc[crash_window, f"weight_{NIFTY}"].max())


def test_a_calm_market_never_deploys(flat_daily_bundle, cfg):
    assert run(flat_daily_bundle, cfg, "tactical_drawdown").deployments.empty


def test_deployment_never_drives_the_reserve_negative(trending_daily_bundle, cfg):
    monthly = run(trending_daily_bundle, cfg, "tactical_drawdown").monthly
    assert (monthly[f"value_{LIQUIDBEES}"] >= -1e-6).all()


# --- window controls --------------------------------------------------------
def test_custom_start_and_end_dates_restrict_the_run(trending_daily_bundle, cfg):
    derived = cfg.derive({"backtest.start": "2013-01-01", "backtest.end": "2016-12-31"})
    monthly = run(trending_daily_bundle, derived).monthly
    assert monthly.index.min() >= pd.Timestamp("2013-01-01")
    assert monthly.index.max() <= pd.Timestamp("2016-12-31")
    assert len(monthly) == 48


def test_sip_timing_changes_the_trade_dates(trending_daily_bundle, cfg):
    ends = run(trending_daily_bundle, cfg.derive({"backtest.sip_timing": "month_end"})).monthly
    begins = run(trending_daily_bundle, cfg.derive({"backtest.sip_timing": "month_begin"})).monthly
    assert (ends.index != begins.index).all()
    assert ends.index[0].day > begins.index[0].day
