"""Performance and risk metrics.

Two return notions are kept apart on purpose, because a SIP backtest makes it
easy to conflate them:

* **Time-weighted (TWR)** — contributions removed.  This is what volatility,
  drawdown, Sharpe, Sortino and Calmar are computed on; it measures the strategy.
* **Money-weighted (XIRR)** — the return the investor's actual cashflow schedule
  earned.  This is what a saver feels.

``max_drawdown`` on raw portfolio value is reported too, but labelled, since a
growing SIP pot mechanically shows shallower percentage drawdowns over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import optimize

from .config import GOLD, LIQUIDBEES, NIFTY, Config
from .engine import BacktestResult

DAYS_PER_YEAR = 365.25


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def cagr(start_value: float, end_value: float, years: float) -> float:
    if years <= 0 or start_value <= 0 or end_value <= 0:
        return float("nan")
    return (end_value / start_value) ** (1.0 / years) - 1.0


def annualised_volatility(returns: Sequence[float], periods_per_year: int) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


@dataclass
class DrawdownInfo:
    max_drawdown: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None
    series: pd.Series


def drawdown_series(index_series: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak (0 at a new high, negative below)."""
    clean = pd.Series(index_series).astype(float)
    return clean / clean.cummax() - 1.0


def max_drawdown(index_series: pd.Series) -> DrawdownInfo:
    dd = drawdown_series(index_series)
    if dd.empty or not np.isfinite(dd.min()):
        return DrawdownInfo(float("nan"), None, None, None, dd)
    trough = dd.idxmin()
    peak = index_series.loc[:trough].idxmax()
    after = index_series.loc[trough:]
    recovered = after[after >= index_series.loc[peak]]
    return DrawdownInfo(float(dd.min()), peak, trough,
                        recovered.index[0] if len(recovered) else None, dd)


def sharpe_ratio(returns: Sequence[float], risk_free_annual: float, periods_per_year: int) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    rf_period = (1.0 + risk_free_annual) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_period
    sd = excess.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(returns: Sequence[float], risk_free_annual: float, periods_per_year: int) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    rf_period = (1.0 + risk_free_annual) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_period
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside ** 2).mean())
    if dd <= 0:
        return float("inf") if excess.mean() > 0 else float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def calmar_ratio(cagr_value: float, max_dd: float) -> float:
    if not np.isfinite(cagr_value) or not np.isfinite(max_dd) or abs(max_dd) < 1e-12:
        return float("nan")
    return float(cagr_value / abs(max_dd))


def xnpv(rate: float, cashflows: Sequence[tuple[pd.Timestamp, float]]) -> float:
    t0 = cashflows[0][0]
    return float(sum(cf / (1.0 + rate) ** ((pd.Timestamp(d) - pd.Timestamp(t0)).days / DAYS_PER_YEAR)
                     for d, cf in cashflows))


def xirr(cashflows: Sequence[tuple[pd.Timestamp, float]], guess: float = 0.12) -> float:
    """Money-weighted annual return for irregular cashflows (Excel's XIRR).

    Bracketed bisection first (robust), Newton only as a fallback.  Returns NaN
    when the cashflows have no sign change and therefore no solution.
    """
    flows = sorted(((pd.Timestamp(d), float(v)) for d, v in cashflows), key=lambda x: x[0])
    if len(flows) < 2:
        return float("nan")
    amounts = [v for _, v in flows]
    if not (min(amounts) < 0 < max(amounts)):
        return float("nan")

    lo, hi = -0.9999, 10.0
    f_lo, f_hi = xnpv(lo, flows), xnpv(hi, flows)
    if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi < 0:
        try:
            return float(optimize.brentq(lambda r: xnpv(r, flows), lo, hi, maxiter=200, xtol=1e-10))
        except (ValueError, RuntimeError):
            pass
    try:
        result = float(optimize.newton(lambda r: xnpv(r, flows), guess, maxiter=200, tol=1e-9))
        return result if -0.9999 < result < 100 else float("nan")
    except (RuntimeError, OverflowError, FloatingPointError):
        return float("nan")


def yearly_returns(twr_index: pd.Series) -> pd.Series:
    """Calendar-year time-weighted returns.

    The first year is measured from the first observation, so a mid-year start
    produces a partial-year figure — flagged by the caller, not silently annualised.
    """
    idx = pd.Series(twr_index).dropna()
    if idx.empty:
        return pd.Series(dtype=float)
    year_end = idx.groupby(idx.index.year).last()
    prior = year_end.shift(1)
    prior.iloc[0] = idx.iloc[0]
    out = year_end / prior - 1.0
    out.index.name = "year"
    return out


def rolling_cagr(twr_index: pd.Series, years: int, periods_per_year: int = 12) -> pd.Series:
    window = int(years * periods_per_year)
    idx = pd.Series(twr_index).dropna()
    if len(idx) <= window:
        return pd.Series(dtype=float, index=idx.index[:0])
    ratio = idx / idx.shift(window)
    return ratio ** (1.0 / years) - 1.0


# ---------------------------------------------------------------------------
# Result-level summary
# ---------------------------------------------------------------------------
def _crash_deployment(result: BacktestResult, cfg: Config) -> float:
    """Rupees released from the reserve inside the configured crash windows."""
    events = result.deployments
    if events.empty:
        return 0.0
    dates = pd.to_datetime(events["date"])
    mask = pd.Series(False, index=events.index)
    for window in cfg["crash_windows"]:
        mask |= (dates >= pd.Timestamp(window["start"])) & (dates <= pd.Timestamp(window["end"]))
    return float(events.loc[mask, "amount"].sum())


def summarise(result: BacktestResult, cfg: Config) -> dict[str, float | str]:
    """Every metric the brief asks for, for one (strategy, policy) run."""
    monthly = result.monthly
    ppy = int(cfg["metrics.periods_per_year"])
    rf = float(cfg["metrics.risk_free_annual"])

    twr = monthly["twr_index"]
    returns = monthly["twr_return"].iloc[1:]
    span_years = (monthly.index[-1] - monthly.index[0]).days / DAYS_PER_YEAR

    twr_cagr = cagr(float(twr.iloc[0]), float(twr.iloc[-1]), span_years)
    dd_twr = max_drawdown(twr)
    dd_value = max_drawdown(monthly["value_post"])
    dd_basis = dd_twr if cfg["metrics.drawdown_basis"] == "twr" else dd_value

    years = yearly_returns(twr)
    trades = result.trades
    buys = trades[trades["side"] == "BUY"] if not trades.empty else trades

    invested = float(monthly["contribution"].sum())
    final = float(monthly["value_post"].iloc[-1])

    return {
        "strategy": result.strategy_key,
        "strategy_label": result.strategy_label,
        "policy": result.policy,
        "start": monthly.index[0].date().isoformat(),
        "end": monthly.index[-1].date().isoformat(),
        "months": int(len(monthly)),
        "years": span_years,
        "total_invested": invested,
        "final_value": final,
        "absolute_profit": final - invested,
        "multiple_on_invested": final / invested if invested > 0 else float("nan"),
        "cagr_twr": twr_cagr,
        "xirr": xirr(result.cashflows, float(cfg["metrics.xirr_guess"])),
        "volatility_annual": annualised_volatility(returns, ppy),
        "max_drawdown_twr": dd_twr.max_drawdown,
        "max_drawdown_portfolio_value": dd_value.max_drawdown,
        "max_drawdown_peak": dd_basis.peak_date.date().isoformat() if dd_basis.peak_date is not None else "",
        "max_drawdown_trough": dd_basis.trough_date.date().isoformat() if dd_basis.trough_date is not None else "",
        "max_drawdown_recovered": dd_basis.recovery_date.date().isoformat() if dd_basis.recovery_date is not None else "not recovered",
        "sharpe": sharpe_ratio(returns, rf, ppy),
        "sortino": sortino_ratio(returns, rf, ppy),
        "calmar": calmar_ratio(twr_cagr, dd_basis.max_drawdown),
        "best_year": float(years.max()) if len(years) else float("nan"),
        "best_year_label": str(years.idxmax()) if len(years) else "",
        "worst_year": float(years.min()) if len(years) else float("nan"),
        "worst_year_label": str(years.idxmin()) if len(years) else "",
        "winning_months": int((returns > 0).sum()),
        "losing_months": int((returns < 0).sum()),
        "flat_months": int((returns == 0).sum()),
        "win_rate": float((returns > 0).mean()) if len(returns) else float("nan"),
        "nifty_purchases": int((buys["asset"] == NIFTY).sum()) if not buys.empty else 0,
        "gold_purchases": int((buys["asset"] == GOLD).sum()) if not buys.empty else 0,
        "liquidbees_purchases": int((buys["asset"] == LIQUIDBEES).sum()) if not buys.empty else 0,
        "avg_liquidbees_allocation": float(monthly[f"weight_{LIQUIDBEES}"].mean()),
        "max_liquidbees_allocation": float(monthly[f"weight_{LIQUIDBEES}"].max()),
        "max_nifty_allocation": float(monthly[f"weight_{NIFTY}"].max()),
        "avg_nifty_allocation": float(monthly[f"weight_{NIFTY}"].mean()),
        "max_gold_allocation": float(monthly[f"weight_{GOLD}"].max()),
        "avg_gold_allocation": float(monthly[f"weight_{GOLD}"].mean()),
        "total_costs": float(monthly["cost"].sum()),
        "total_turnover": float(monthly["turnover"].sum()),
        "cost_drag_pct_of_invested": float(monthly["cost"].sum()) / invested if invested > 0 else float("nan"),
        "n_rebalances": int(monthly["rebalanced"].sum()),
        "cash_deployed_total": float(result.deployments["amount"].sum()) if not result.deployments.empty else 0.0,
        "cash_deployed_in_crashes": _crash_deployment(result, cfg),
        "n_deployment_events": int(len(result.deployments)),
    }


def comparison_table(results: dict[str, BacktestResult], cfg: Config) -> pd.DataFrame:
    rows = [summarise(r, cfg) for r in results.values()]
    frame = pd.DataFrame(rows)
    return frame.sort_values(["policy", "final_value"], ascending=[True, False]).reset_index(drop=True)


def yearly_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Calendar-year TWR for every run, one column per run."""
    columns = {}
    for name, result in results.items():
        columns[name] = yearly_returns(result.monthly["twr_index"])
    return pd.DataFrame(columns).sort_index()


def drawdown_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    columns = {}
    for name, result in results.items():
        columns[name] = drawdown_series(result.monthly["twr_index"])
    frame = pd.DataFrame(columns)
    frame.index.name = "date"
    return frame
