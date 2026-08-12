"""The backtest engine.

One monthly loop, shared by every strategy and every rebalancing policy:

1. accrue ETF expense ratios against units held since the previous execution date
2. mark the portfolio to market  ->  ``value_pre``
3. read the signal (computed strictly from earlier bars — see signals.py)
4. add this month's contribution
5. work out target rupee values (full rebalance / contribution-only / threshold)
6. apply the staged drawdown deployment overlay, if the strategy uses one
7. charge transaction cost + slippage on the resulting turnover, solving the
   small fixed point that costs create, and convert values back into units

Time-weighted returns are recorded alongside raw portfolio values so that risk
metrics measure the *strategy* rather than the shape of the contribution
schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ASSETS, GOLD, LIQUIDBEES, NIFTY, Config
from .dataio import DataBundle
from .schedule import build_execution_dates, is_rebalance_month
from .signals import compute_signals
from .strategies import DeploymentState, Strategy, describe_parameters

_EPS = 1e-9


@dataclass
class BacktestResult:
    strategy_key: str
    strategy_label: str
    policy: str
    monthly: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.DataFrame
    deployments: pd.DataFrame
    cashflows: list[tuple[pd.Timestamp, float]]
    parameters: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.strategy_key}__{self.policy}"

    @property
    def final_value(self) -> float:
        return float(self.monthly["value_post"].iloc[-1])

    @property
    def total_invested(self) -> float:
        return float(self.monthly["contribution"].sum())


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
def _cost_rates(cfg: Config) -> dict[str, float]:
    """Per-asset round-trip-per-side cost as a fraction of notional."""
    base = (float(cfg["costs.transaction_bps"]) + float(cfg["costs.slippage_bps"])) / 10_000.0
    rates = {asset: base for asset in ASSETS}
    for asset, override in (cfg.get("costs.per_asset_bps") or {}).items():
        txn = float(override.get("transaction_bps", cfg["costs.transaction_bps"]))
        slip = float(override.get("slippage_bps", cfg["costs.slippage_bps"]))
        rates[asset.upper()] = (txn + slip) / 10_000.0
    return rates


def _turnover_cost(desired: dict[str, float], current: dict[str, float],
                   rates: dict[str, float]) -> float:
    return sum(abs(desired[a] - current[a]) * rates[a] for a in ASSETS)


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------
def _targets(current: dict[str, float], weights: dict[str, float], investable_net: float,
             contribution_net: float, rebalance: bool, offenders: set[str],
             mode: str) -> dict[str, float]:
    """Rupee targets for this month.

    ``rebalance`` -> everything moves to target.  Otherwise only the new money is
    deployed at target weights (buy-only), except in ``partial`` threshold mode
    where the assets that breached their band are pulled back to target and the
    resulting shortfall/excess is absorbed by those same assets.
    """
    if rebalance and (mode == "full" or not offenders):
        return {a: weights[a] * investable_net for a in ASSETS}

    if rebalance and mode == "partial":
        kept = {a: current[a] + weights[a] * contribution_net for a in ASSETS if a not in offenders}
        remaining = investable_net - sum(kept.values())
        offender_weight = sum(weights[a] for a in offenders) or 1.0
        out = dict(kept)
        for a in offenders:
            out[a] = max(0.0, remaining * weights[a] / offender_weight)
        return {a: out.get(a, 0.0) for a in ASSETS}

    return {a: current[a] + weights[a] * contribution_net for a in ASSETS}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run_backtest(bundle: DataBundle, cfg: Config, strategy: Strategy, policy: str,
                 signals: pd.DataFrame | None = None,
                 execution_dates: pd.DatetimeIndex | None = None) -> BacktestResult:
    """Run one strategy under one rebalancing policy."""
    if execution_dates is None:
        execution_dates = build_execution_dates(
            pd.DatetimeIndex(bundle.prices.index),
            cfg["backtest.sip_timing"],
            cfg.get("backtest.start"),
            cfg.get("backtest.end"),
        )
    if signals is None:
        signals = compute_signals(bundle, execution_dates, cfg)

    prices = bundle.prices.loc[execution_dates, list(ASSETS)]
    rates = _cost_rates(cfg)
    expense = {a: float(cfg["costs.expense_ratio_annual"].get(a, 0.0)) for a in ASSETS}
    band = float(cfg["rebalancing.threshold_band_pp"]) / 100.0
    mode = str(cfg["rebalancing.threshold_mode"])

    initial_capital = float(cfg["backtest.initial_capital"])
    sip = float(cfg["backtest.monthly_sip"])
    seed_into_target = bool(cfg["backtest.invest_initial_at_target"])

    deployment = DeploymentState.from_config(cfg) if strategy.use_deployment else None

    units = {a: 0.0 for a in ASSETS}
    if not seed_into_target and initial_capital > 0:
        units[LIQUIDBEES] = initial_capital / float(prices[LIQUIDBEES].iloc[0])

    rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    cashflows: list[tuple[pd.Timestamp, float]] = []
    prev_date: pd.Timestamp | None = None
    prev_value_post = np.nan
    twr_index = 1.0
    cumulative_invested = 0.0

    for step, date in enumerate(pd.DatetimeIndex(execution_dates)):
        px = {a: float(prices[a].loc[date]) for a in ASSETS}
        signal = signals.loc[date]

        # 1. expense accrual against units held over the elapsed period
        if prev_date is not None:
            years = (date - prev_date).days / 365.25
            for a in ASSETS:
                units[a] *= max(0.0, 1.0 - expense[a] * years)

        # 2. mark to market
        current = {a: units[a] * px[a] for a in ASSETS}
        value_pre = sum(current.values())

        # 3. time-weighted return over the month (contributions excluded)
        if step == 0 or not np.isfinite(prev_value_post) or prev_value_post <= _EPS:
            twr_return = 0.0
        else:
            twr_return = value_pre / prev_value_post - 1.0
        twr_index *= (1.0 + twr_return)

        # 4. contribution
        contribution = sip + (initial_capital if (step == 0 and seed_into_target) else 0.0)
        if step == 0 and not seed_into_target:
            cashflows.append((date, -initial_capital))
            cumulative_invested += initial_capital
        cashflows.append((date, -contribution))
        cumulative_invested += contribution
        investable = value_pre + contribution

        # 5. target weights from point-in-time information
        weights, band_label = strategy.target_weights(signal, cfg)

        current_weights = {a: (current[a] / value_pre if value_pre > _EPS else 0.0) for a in ASSETS}
        offenders = {a for a in ASSETS if abs(current_weights[a] - weights[a]) > band}
        calendar_due = is_rebalance_month(date, step, policy, cfg)
        threshold_due = policy == "threshold" and bool(offenders)
        rebalance = bool(calendar_due or threshold_due or value_pre <= _EPS)

        # 6. deployment overlay — sized once, before the cost fixed point, so the
        #    tranche state machine fires exactly once per execution date.
        provisional = _targets(current, weights, investable, contribution, rebalance, offenders, mode)
        deployed = 0.0
        if deployment is not None:
            deployed = deployment.step(
                date=date,
                nifty_drawdown=float(signal["nifty_drawdown"]) if np.isfinite(signal["nifty_drawdown"]) else np.nan,
                reserve_value=provisional[LIQUIDBEES],
                portfolio_value=investable,
            )

        # 7. cost fixed point: costs shrink the investable pot, which shrinks the
        #    trades, which shrinks the costs.  Converges in a couple of passes.
        cost = 0.0
        desired = provisional
        for _ in range(8):
            desired = _targets(current, weights, investable - cost, contribution - cost,
                               rebalance, offenders, mode)
            if deployed > 0:
                move = min(deployed, desired[LIQUIDBEES])
                desired[LIQUIDBEES] -= move
                desired[cfg["strategy.drawdown_deployment.deploy_into"]] += move
            new_cost = _turnover_cost(desired, current, rates)
            if abs(new_cost - cost) < 1e-7:
                cost = new_cost
                break
            cost = new_cost

        # Books must balance exactly: any rounding residue goes to the cash sleeve.
        residual = (investable - cost) - sum(desired.values())
        desired[LIQUIDBEES] += residual
        if desired[LIQUIDBEES] < 0:                    # no leverage, no negative sleeve
            shortfall = -desired[LIQUIDBEES]
            desired[LIQUIDBEES] = 0.0
            biggest = max((a for a in ASSETS if a != LIQUIDBEES), key=lambda a: desired[a])
            desired[biggest] = max(0.0, desired[biggest] - shortfall)

        turnover = sum(abs(desired[a] - current[a]) for a in ASSETS)
        for a in ASSETS:
            delta = desired[a] - current[a]
            if abs(delta) > 1e-6:
                trades.append({
                    "date": date, "asset": a, "side": "BUY" if delta > 0 else "SELL",
                    "notional": abs(delta), "price": px[a], "units": abs(delta) / px[a],
                    "cost": abs(delta) * rates[a], "reason": "deploy" if (a in (NIFTY, LIQUIDBEES) and deployed > 0 and not rebalance) else ("rebalance" if rebalance else "contribution"),
                })
            units[a] = desired[a] / px[a]

        value_post = sum(desired.values())
        row = {
            "date": date,
            "value_pre": value_pre,
            "contribution": contribution + (initial_capital if (step == 0 and not seed_into_target) else 0.0),
            "value_post": value_post,
            "cumulative_invested": cumulative_invested,
            "twr_return": twr_return,
            "twr_index": twr_index,
            "cost": cost,
            "turnover": turnover,
            "deployed": deployed,
            "rebalanced": rebalance,
            "rebalance_trigger": "calendar" if calendar_due else ("threshold" if threshold_due else ("seed" if value_pre <= _EPS else "none")),
            "band_label": band_label,
            "dist_pct": float(signal["dist_pct"]) if np.isfinite(signal["dist_pct"]) else np.nan,
            "nifty_drawdown": float(signal["nifty_drawdown"]) if np.isfinite(signal["nifty_drawdown"]) else np.nan,
            "signal_date": signal["signal_date"],
        }
        for a in ASSETS:
            row[f"price_{a}"] = px[a]
            row[f"units_{a}"] = units[a]
            row[f"value_{a}"] = desired[a]
            row[f"weight_{a}"] = desired[a] / value_post if value_post > _EPS else 0.0
            row[f"target_weight_{a}"] = weights[a]
        rows.append(row)

        prev_date = date
        prev_value_post = value_post

    monthly = pd.DataFrame(rows).set_index("date")
    cashflows.append((pd.DatetimeIndex(execution_dates)[-1], float(monthly["value_post"].iloc[-1])))

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["date", "asset", "side", "notional", "price", "units", "cost", "reason"])

    return BacktestResult(
        strategy_key=strategy.key,
        strategy_label=strategy.label,
        policy=policy,
        monthly=monthly,
        trades=trades_df,
        signals=signals,
        deployments=deployment.events_frame() if deployment else pd.DataFrame(
            columns=["date", "threshold", "tranche_index", "fraction", "amount",
                     "reserve_before", "nifty_drawdown"]),
        cashflows=cashflows,
        parameters=describe_parameters(cfg),
        meta={
            "uses_deployment": strategy.use_deployment,
            "is_benchmark": strategy.is_benchmark,
            "description": strategy.description,
            "ma_label": str(signals["ma_window_label"].iloc[0]),
            "liquidbees_is_proxy": bundle.liquidbees_is_proxy,
            "data_frequency": bundle.frequency,
            "provenance": bundle.provenance,
        },
    )


def run_matrix(bundle: DataBundle, cfg: Config, strategies: dict[str, Strategy],
               policies: list[str]) -> dict[str, BacktestResult]:
    """Every (strategy, policy) pair, reusing one signal table across all of them."""
    execution_dates = build_execution_dates(
        pd.DatetimeIndex(bundle.prices.index), cfg["backtest.sip_timing"],
        cfg.get("backtest.start"), cfg.get("backtest.end"),
    )
    signals = compute_signals(bundle, execution_dates, cfg)
    results: dict[str, BacktestResult] = {}
    for strategy in strategies.values():
        for policy in policies:
            result = run_backtest(bundle, cfg, strategy, policy, signals, execution_dates)
            results[result.name] = result
    return results
