"""Crash-window analysis.

For each configured correction: what Nifty did, what the portfolio did, how much
sat in the LiquidBees reserve going *into* the window, and how much of it was
actually deployed.  Windows that fall outside the data range are reported as
UNAVAILABLE — never estimated or extrapolated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LIQUIDBEES, NIFTY, Config
from .dataio import DataBundle
from .engine import BacktestResult
from .metrics import drawdown_series


def _window_bounds(cfg_window: dict, index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    start = pd.Timestamp(cfg_window["start"])
    end = pd.Timestamp(cfg_window["end"])
    if index.max() < start or index.min() > end:
        return start, end, "UNAVAILABLE — window outside the data range"
    covered_from = max(start, index.min())
    covered_to = min(end, index.max())
    status = "OK"
    if start < index.min() or end > index.max():
        status = f"PARTIAL — data covers {covered_from.date()} to {covered_to.date()}"
    return covered_from, covered_to, status


def crash_analysis(result: BacktestResult, bundle: DataBundle, cfg: Config) -> pd.DataFrame:
    monthly = result.monthly
    nifty = bundle.prices[NIFTY]
    lookback = int(cfg.get("crash_pre_window_months", 1))
    rows = []

    for window in cfg["crash_windows"]:
        start, end, status = _window_bounds(window, pd.DatetimeIndex(monthly.index))
        row = {
            "crash": window["name"],
            "window_start": window["start"],
            "window_end": window["end"],
            "status": status,
            "strategy": result.strategy_key,
            "policy": result.policy,
        }

        if status.startswith("UNAVAILABLE"):
            for key in ("nifty_drawdown_in_window", "portfolio_return_in_window",
                        "portfolio_drawdown_in_window", "reserve_before_value",
                        "reserve_before_weight", "reserve_deployed", "reserve_deployed_pct",
                        "tranches_fired", "portfolio_value_start", "portfolio_value_end"):
                row[key] = np.nan
            rows.append(row)
            continue

        segment = monthly.loc[start:end]
        nifty_seg = nifty.loc[start:end]

        # Reserve available going in: the last execution date strictly before the window.
        prior = monthly.loc[:start]
        prior = prior.iloc[:-1] if len(prior) and prior.index[-1] == start else prior
        prior = prior.iloc[-lookback:] if len(prior) else prior
        if len(prior):
            row["reserve_before_value"] = float(prior[f"value_{LIQUIDBEES}"].iloc[-1])
            row["reserve_before_weight"] = float(prior[f"weight_{LIQUIDBEES}"].iloc[-1])
            row["reserve_before_date"] = prior.index[-1].date().isoformat()
        else:
            row["reserve_before_value"] = np.nan
            row["reserve_before_weight"] = np.nan
            row["reserve_before_date"] = ""

        row["nifty_drawdown_in_window"] = float((nifty_seg / nifty_seg.cummax() - 1.0).min()) if len(nifty_seg) else np.nan
        row["nifty_return_in_window"] = float(nifty_seg.iloc[-1] / nifty_seg.iloc[0] - 1.0) if len(nifty_seg) > 1 else np.nan
        row["portfolio_return_in_window"] = float(segment["twr_index"].iloc[-1] / segment["twr_index"].iloc[0] - 1.0) if len(segment) > 1 else np.nan
        row["portfolio_drawdown_in_window"] = float(drawdown_series(segment["twr_index"]).min()) if len(segment) else np.nan
        row["portfolio_value_start"] = float(segment["value_post"].iloc[0]) if len(segment) else np.nan
        row["portfolio_value_end"] = float(segment["value_post"].iloc[-1]) if len(segment) else np.nan

        events = result.deployments
        if not events.empty:
            dates = pd.to_datetime(events["date"])
            inside = events[(dates >= start) & (dates <= end)]
            row["reserve_deployed"] = float(inside["amount"].sum())
            row["tranches_fired"] = int(len(inside))
        else:
            row["reserve_deployed"] = 0.0
            row["tranches_fired"] = 0

        reserve_before = row["reserve_before_value"]
        row["reserve_deployed_pct"] = (row["reserve_deployed"] / reserve_before
                                       if reserve_before and reserve_before > 0 else np.nan)
        row["min_liquidbees_weight_in_window"] = float(segment[f"weight_{LIQUIDBEES}"].min()) if len(segment) else np.nan
        row["max_nifty_weight_in_window"] = float(segment[f"weight_{NIFTY}"].max()) if len(segment) else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def crash_analysis_all(results: dict[str, BacktestResult], bundle: DataBundle,
                       cfg: Config) -> pd.DataFrame:
    frames = [crash_analysis(r, bundle, cfg) for r in results.values()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
