"""Execution calendar: which trading date each month's SIP is transacted on."""

from __future__ import annotations

import pandas as pd

from .config import Config


def build_execution_dates(index: pd.DatetimeIndex, timing: str,
                          start: str | pd.Timestamp | None = None,
                          end: str | pd.Timestamp | None = None) -> pd.DatetimeIndex:
    """One execution date per calendar month, taken from the actual price index.

    ``month_end`` uses the last observed trading date of each month, ``month_begin``
    the first.  Using observed dates (rather than calendar month ends) means the
    engine never prices a trade on a day the market did not print.
    """
    if timing not in ("month_end", "month_begin"):
        raise ValueError(f"unknown sip_timing: {timing!r}")

    idx = pd.DatetimeIndex(index).sort_values()
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    if len(idx) == 0:
        raise ValueError("no price observations inside the requested backtest window")

    grouped = pd.Series(idx, index=idx).groupby(idx.to_period("M"))
    picked = grouped.last() if timing == "month_end" else grouped.first()
    return pd.DatetimeIndex(picked.values)


def is_rebalance_month(date: pd.Timestamp, step: int, policy: str, cfg: Config) -> bool:
    """Calendar part of the rebalance decision (the threshold test lives in the engine)."""
    if policy == "monthly":
        return True
    if policy == "none":
        return False
    if policy == "quarterly":
        return date.month in set(cfg["rebalancing.quarter_months"])
    if policy == "threshold":
        return False          # handled by the deviation test
    raise ValueError(f"unknown rebalancing policy: {policy!r}")
