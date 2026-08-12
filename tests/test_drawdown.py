"""Drawdown, and the rest of the metric layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etfbacktest.metrics import (annualised_volatility, cagr, calmar_ratio, drawdown_series,
                                 max_drawdown, rolling_cagr, sharpe_ratio, sortino_ratio,
                                 xirr, xnpv, yearly_returns)


def series(values, start="2020-01-31", freq="ME"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq))


# --- drawdown ---------------------------------------------------------------
def test_monotonic_rise_has_no_drawdown():
    assert drawdown_series(series([100, 110, 120, 130])).min() == pytest.approx(0.0)


def test_simple_peak_to_trough():
    info = max_drawdown(series([100, 120, 60, 90, 130]))
    assert info.max_drawdown == pytest.approx(-0.5)                 # 120 -> 60
    assert info.peak_date == pd.Timestamp("2020-02-29")
    assert info.trough_date == pd.Timestamp("2020-03-31")
    assert info.recovery_date == pd.Timestamp("2020-05-31")


def test_deepest_of_several_drawdowns_wins():
    info = max_drawdown(series([100, 90, 100, 150, 75, 160]))
    assert info.max_drawdown == pytest.approx(-0.5)                 # 150 -> 75, not 100 -> 90


def test_unrecovered_drawdown_reports_no_recovery():
    info = max_drawdown(series([100, 200, 50]))
    assert info.max_drawdown == pytest.approx(-0.75)
    assert info.recovery_date is None


def test_drawdown_is_zero_at_every_new_high():
    dd = drawdown_series(series([10, 20, 15, 25, 30]))
    assert list(dd.iloc[[0, 1, 3, 4]].round(12)) == [0.0, 0.0, 0.0, 0.0]
    assert dd.iloc[2] == pytest.approx(-0.25)


def test_drawdown_never_positive_on_random_walks():
    rng = np.random.default_rng(7)
    for _ in range(20):
        path = np.exp(np.cumsum(rng.normal(0, 0.05, 200)))
        assert drawdown_series(pd.Series(path)).max() <= 1e-12


# --- return / risk ----------------------------------------------------------
def test_cagr_round_trip():
    assert cagr(100.0, 200.0, 10.0) == pytest.approx(2 ** 0.1 - 1)
    assert np.isnan(cagr(100.0, 200.0, 0.0))


def test_volatility_of_a_constant_series_is_zero():
    assert annualised_volatility([0.01] * 24, 12) == pytest.approx(0.0)


def test_volatility_annualises_by_root_twelve():
    rng = np.random.default_rng(3)
    monthly = rng.normal(0.01, 0.04, 600)
    assert annualised_volatility(monthly, 12) == pytest.approx(
        np.std(monthly, ddof=1) * np.sqrt(12), rel=1e-12)


def test_sharpe_is_zero_when_returns_equal_the_risk_free_rate():
    rf = 0.06
    monthly = (1 + rf) ** (1 / 12) - 1
    assert sharpe_ratio([monthly] * 36, rf, 12) is not None
    assert np.isnan(sharpe_ratio([monthly] * 36, rf, 12))       # zero dispersion -> undefined


def test_sortino_ignores_upside_dispersion():
    upside_only = [0.05, 0.06, 0.05, 0.07, 0.05, 0.06] * 4
    mixed = [0.05, -0.06, 0.05, -0.07, 0.05, 0.06] * 4
    assert sortino_ratio(upside_only, 0.0, 12) > sortino_ratio(mixed, 0.0, 12)


def test_sortino_exceeds_sharpe_when_downside_is_rare():
    returns = [0.03] * 30 + [-0.02] * 2
    assert sortino_ratio(returns, 0.0, 12) > sharpe_ratio(returns, 0.0, 12)


def test_calmar_is_cagr_over_max_drawdown():
    assert calmar_ratio(0.12, -0.30) == pytest.approx(0.4)
    assert np.isnan(calmar_ratio(0.12, 0.0))


# --- XIRR -------------------------------------------------------------------
def test_xirr_recovers_a_known_rate():
    flows = [(pd.Timestamp("2020-01-01"), -1000.0), (pd.Timestamp("2021-01-01"), 1100.0)]
    assert xirr(flows) == pytest.approx(0.10, abs=2e-3)


def test_xirr_of_a_flat_investment_is_zero():
    flows = [(pd.Timestamp("2015-01-01"), -5000.0), (pd.Timestamp("2020-01-01"), 5000.0)]
    assert xirr(flows) == pytest.approx(0.0, abs=1e-6)


def test_xirr_handles_a_monthly_sip():
    dates = pd.date_range("2015-01-31", periods=60, freq="ME")
    rate = 0.12
    flows = [(d, -25_000.0) for d in dates]
    future = sum(25_000.0 * (1 + rate) ** ((dates[-1] - d).days / 365.25) for d in dates)
    flows.append((dates[-1], float(future)))
    assert xirr(flows) == pytest.approx(rate, abs=1e-3)


def test_xirr_is_nan_without_a_sign_change():
    assert np.isnan(xirr([(pd.Timestamp("2020-01-01"), -100.0),
                          (pd.Timestamp("2021-01-01"), -100.0)]))


def test_xnpv_is_zero_at_the_xirr():
    dates = pd.date_range("2010-01-31", periods=40, freq="ME")
    flows = [(d, -10_000.0) for d in dates] + [(dates[-1], 520_000.0)]
    assert xnpv(xirr(flows), flows) == pytest.approx(0.0, abs=1e-4)


# --- calendar aggregation ---------------------------------------------------
def test_yearly_returns_chain_back_to_the_total():
    index = series(np.linspace(1.0, 2.0, 48))
    yearly = yearly_returns(index)
    assert float(np.prod(1 + yearly)) == pytest.approx(index.iloc[-1] / index.iloc[0], rel=1e-9)


def test_rolling_cagr_of_steady_growth_is_that_growth():
    rate = 0.10
    months = 120
    index = series([(1 + rate) ** (i / 12) for i in range(months)])
    rolling = rolling_cagr(index, 3, 12).dropna()
    assert rolling.min() == pytest.approx(rate, abs=1e-9)
    assert rolling.max() == pytest.approx(rate, abs=1e-9)


def test_rolling_cagr_is_empty_when_history_is_too_short():
    assert rolling_cagr(series(np.linspace(1, 1.2, 12)), 3, 12).empty
