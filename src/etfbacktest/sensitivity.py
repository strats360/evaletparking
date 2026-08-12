"""Parameter sensitivity and robustness testing.

The point is deliberately *not* to find the parameter set with the highest
historical return.  Every combination is re-scored inside several independent
sub-periods (halves, thirds and rolling windows) and ranked within each.  What
gets recommended is the combination with the best **mean rank** and the lowest
**rank dispersion** — i.e. the one that keeps working when the period changes —
alongside the single best full-period result so the gap between the two is
visible rather than hidden.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from .config import GOLD, LIQUIDBEES, NIFTY, Config, resolve_ladder
from .dataio import DataBundle
from .engine import run_backtest
from .metrics import summarise
from .schedule import build_execution_dates
from .signals import compute_signals
from .strategies import build_strategies

OBJECTIVES = {
    "calmar": "calmar",
    "sharpe": "sharpe",
    "sortino": "sortino",
    "cagr_twr": "cagr_twr",
}


@dataclass
class Combination:
    combo_id: str
    overrides: dict[str, Any]
    params: dict[str, Any]


def build_grid(cfg: Config) -> list[Combination]:
    """Full factorial over the four families of parameters in the brief."""
    sens = cfg["sensitivity"]
    offsets = sens["ladder_offsets_pp"]
    combos: list[Combination] = []

    space = itertools.product(
        sens["drawdown_first_threshold"],
        sens["n_tranches"],
        sens["rebalance_band_pp"],
        [tuple(pair) for pair in sens["base_allocations"]],
    )
    for first, n, band, (nifty_w, gold_w) in space:
        liq_w = round(1.0 - nifty_w - gold_w, 10)
        if liq_w < -1e-9:
            continue
        ladder = resolve_ladder(float(first), int(n), offsets)
        combos.append(Combination(
            combo_id=f"dd{first:.3f}_n{n}_band{band:g}_{nifty_w:.2f}-{gold_w:.2f}",
            overrides={
                "strategy.drawdown_deployment.thresholds": ladder,
                "strategy.drawdown_deployment.tranche_fractions": [round(1.0 / n, 10)] * n,
                "rebalancing.threshold_band_pp": float(band),
                "strategy.base_allocation": {NIFTY: float(nifty_w), GOLD: float(gold_w),
                                             LIQUIDBEES: float(liq_w)},
            },
            params={
                "first_threshold": float(first),
                "ladder": ",".join(f"{t:.4g}" for t in ladder),
                "n_tranches": int(n),
                "rebalance_band_pp": float(band),
                "base_nifty": float(nifty_w),
                "base_gold": float(gold_w),
                "base_liquidbees": float(liq_w),
            },
        ))
    return combos


def build_subperiods(execution_dates: pd.DatetimeIndex, cfg: Config) -> list[tuple[str, pd.DatetimeIndex]]:
    """Independent slices of history used to test whether a parameter set travels."""
    sens = cfg["sensitivity.robustness"]
    min_months = int(sens["min_months_per_subperiod"])
    dates = pd.DatetimeIndex(execution_dates)
    n = len(dates)
    out: list[tuple[str, pd.DatetimeIndex]] = []

    def add(name: str, slice_: pd.DatetimeIndex) -> None:
        if len(slice_) >= min_months:
            out.append((name, slice_))

    add("full", dates)
    scheme = str(sens["subperiod_scheme"])
    if "halves" in scheme:
        half = n // 2
        add("half_1", dates[:half])
        add("half_2", dates[half:])
    if "thirds" in scheme:
        third = n // 3
        add("third_1", dates[:third])
        add("third_2", dates[third:2 * third])
        add("third_3", dates[2 * third:])
    if "rolling" in scheme:
        window = int(float(sens["rolling_window_years"]) * 12)
        step = max(1, int(float(sens["rolling_step_years"]) * 12))
        for start in range(0, max(1, n - window + 1), step):
            block = dates[start:start + window]
            if len(block) >= min_months:
                out.append((f"roll_{block[0].date()}_{block[-1].date()}", block))
    return out


def run_sensitivity(bundle: DataBundle, cfg: Config,
                    strategy_key: str = "tactical_drawdown",
                    policy: str = "threshold",
                    progress: Callable[[str], None] | None = None) -> dict[str, pd.DataFrame]:
    """Score every combination over the full period and over every sub-period."""
    execution_dates = build_execution_dates(
        pd.DatetimeIndex(bundle.prices.index), cfg["backtest.sip_timing"],
        cfg.get("backtest.start"), cfg.get("backtest.end"),
    )
    signals = compute_signals(bundle, execution_dates, cfg)
    combos = build_grid(cfg)
    periods = build_subperiods(execution_dates, cfg)
    objective = OBJECTIVES[str(cfg["sensitivity.robustness.objective"])]

    if progress:
        progress(f"  {len(combos)} parameter combinations x {len(periods)} periods "
                 f"= {len(combos) * len(periods)} backtests")

    records: list[dict[str, Any]] = []
    for i, combo in enumerate(combos, start=1):
        derived = cfg.derive(combo.overrides)
        strategy = build_strategies(derived)[strategy_key]
        for period_name, period_dates in periods:
            result = run_backtest(bundle, derived, strategy, policy,
                                  signals.loc[period_dates], period_dates)
            row = summarise(result, derived)
            row.update(combo.params)
            row["combo_id"] = combo.combo_id
            row["period"] = period_name
            row["objective_metric"] = objective
            row["objective_value"] = row.get(objective, np.nan)
            records.append(row)
        if progress and (i % 25 == 0 or i == len(combos)):
            progress(f"    ... {i}/{len(combos)} combinations")

    detail = pd.DataFrame(records)
    return {
        "sensitivity_detail": detail,
        "sensitivity_full_period": _full_period_table(detail),
        "sensitivity_robustness": rank_robustness(detail),
        "sensitivity_by_factor": factor_effects(detail),
    }


def _full_period_table(detail: pd.DataFrame) -> pd.DataFrame:
    full = detail[detail["period"] == "full"].copy()
    if full.empty:
        return full
    full = full.sort_values("objective_value", ascending=False)
    full.insert(0, "full_period_rank", range(1, len(full) + 1))
    return full.reset_index(drop=True)


def rank_robustness(detail: pd.DataFrame) -> pd.DataFrame:
    """Rank each combination inside each sub-period, then score rank stability."""
    out_of_sample = detail[detail["period"] != "full"].copy()
    if out_of_sample.empty:
        return pd.DataFrame()

    out_of_sample["rank_in_period"] = (
        out_of_sample.groupby("period")["objective_value"]
        .rank(ascending=False, method="average")
    )

    param_cols = ["first_threshold", "ladder", "n_tranches", "rebalance_band_pp",
                  "base_nifty", "base_gold", "base_liquidbees"]
    grouped = out_of_sample.groupby("combo_id")
    summary = grouped.agg(
        periods_tested=("period", "nunique"),
        mean_rank=("rank_in_period", "mean"),
        rank_std=("rank_in_period", "std"),
        worst_rank=("rank_in_period", "max"),
        best_rank=("rank_in_period", "min"),
        mean_objective=("objective_value", "mean"),
        median_objective=("objective_value", "median"),
        min_objective=("objective_value", "min"),
        mean_cagr=("cagr_twr", "mean"),
        mean_max_drawdown=("max_drawdown_twr", "mean"),
        worst_max_drawdown=("max_drawdown_twr", "min"),
        mean_sharpe=("sharpe", "mean"),
    ).reset_index()

    params = out_of_sample.groupby("combo_id")[param_cols].first().reset_index()
    summary = summary.merge(params, on="combo_id")
    summary["rank_std"] = summary["rank_std"].fillna(0.0)
    # Lower is better: good on average AND consistent across periods.
    summary["robust_score"] = summary["mean_rank"] + summary["rank_std"]

    full = detail[detail["period"] == "full"][["combo_id", "objective_value"]]
    full = full.rename(columns={"objective_value": "full_period_objective"})
    full["full_period_rank"] = full["full_period_objective"].rank(ascending=False, method="average")
    summary = summary.merge(full, on="combo_id", how="left")

    return summary.sort_values("robust_score").reset_index(drop=True)


def factor_effects(detail: pd.DataFrame) -> pd.DataFrame:
    """Marginal effect of each parameter, averaged over every other choice.

    This is what survives when you stop cherry-picking a single winning row.
    """
    out_of_sample = detail[detail["period"] != "full"]
    if out_of_sample.empty:
        return pd.DataFrame()

    frames = []
    for factor in ["first_threshold", "n_tranches", "rebalance_band_pp", "base_nifty", "base_gold"]:
        grouped = out_of_sample.groupby(factor).agg(
            n_runs=("objective_value", "size"),
            mean_objective=("objective_value", "mean"),
            median_objective=("objective_value", "median"),
            std_objective=("objective_value", "std"),
            mean_cagr=("cagr_twr", "mean"),
            mean_max_drawdown=("max_drawdown_twr", "mean"),
            mean_sharpe=("sharpe", "mean"),
            mean_xirr=("xirr", "mean"),
        ).reset_index()
        grouped.insert(0, "factor", factor)
        grouped = grouped.rename(columns={factor: "level"})
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


def liquidbees_rate_sensitivity(bundle_builder: Callable[[Config], DataBundle], cfg: Config,
                                strategy_keys: Iterable[str] = ("static", "tactical", "tactical_drawdown"),
                                policy: str | None = None) -> pd.DataFrame:
    """Re-price the backtest at each configured LiquidBees proxy rate.

    The proxy is an assumption, so its effect on the conclusions has to be shown
    rather than asserted.
    """
    policy = policy or cfg["rebalancing.default_policy"]
    rows = []
    for rate in cfg["liquidbees.proxy_sensitivity_rates"]:
        derived = cfg.derive({"liquidbees.proxy_annual_return": float(rate)})
        bundle = bundle_builder(derived)
        execution_dates = build_execution_dates(
            pd.DatetimeIndex(bundle.prices.index), derived["backtest.sip_timing"],
            derived.get("backtest.start"), derived.get("backtest.end"),
        )
        signals = compute_signals(bundle, execution_dates, derived)
        strategies = build_strategies(derived)
        for key in strategy_keys:
            result = run_backtest(bundle, derived, strategies[key], policy, signals, execution_dates)
            row = summarise(result, derived)
            row["liquidbees_proxy_rate"] = float(rate)
            row["is_assumption"] = bundle.liquidbees_is_proxy
            rows.append(row)
    return pd.DataFrame(rows)
