"""Point-in-time signals: distance from the 200-DMA, and Nifty drawdown.

Look-ahead prevention is structural rather than aspirational.  For an execution
date *d* the engine only ever sees ``prices.iloc[: pos(d) - lag_bars + 1]``.  With
the default ``signals.lag_bars = 1`` that is every bar strictly before *d*: the
decision uses yesterday's close and the trade prints at today's.  Each signal row
carries the exact ``signal_date`` it was computed from so the audit trail (and
``tests/test_lookahead.py``) can verify it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import NIFTY, Config
from .dataio import DataBundle


SIGNAL_COLUMNS = [
    "signal_date", "signal_nifty_price", "ma", "ma_window_label", "dist_pct",
    "ma_valid", "nifty_peak", "nifty_drawdown", "trade_nifty_price",
]


def moving_average(prices: pd.Series, bundle: DataBundle, cfg: Config) -> tuple[pd.Series, str]:
    """The 200-DMA on daily data, or its monthly approximation.

    Returns the series and a human label so every downstream artefact can say
    which one was actually used.
    """
    if bundle.frequency == "daily":
        window = int(cfg["signals.dma_window_days"])
        label = f"{window}-day MA (true 200-DMA)"
    elif bundle.frequency == "weekly":
        window = max(1, int(round(int(cfg["signals.dma_window_days"]) / 5)))
        label = f"{window}-week MA (APPROXIMATION of the 200-DMA)"
    else:
        window = int(cfg["signals.monthly_ma_months"])
        label = f"{window}-month MA (APPROXIMATION of the 200-DMA — data is {bundle.frequency})"

    min_periods = max(1, int(round(window * float(cfg["signals.min_periods_fraction"]))))
    return prices.rolling(window=window, min_periods=min_periods).mean(), label


def compute_signals(bundle: DataBundle, execution_dates: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Build the signal table used by every tactical strategy."""
    prices = bundle.prices[NIFTY]
    lag = int(cfg["signals.lag_bars"])

    ma, ma_label = moving_average(prices, bundle, cfg)
    running_peak = prices.cummax()

    positions = prices.index.get_indexer(pd.DatetimeIndex(execution_dates))
    if (positions < 0).any():
        missing = pd.DatetimeIndex(execution_dates)[positions < 0]
        raise ValueError(f"execution dates absent from the price index: {list(missing[:5])}")

    rows = []
    for exec_date, pos in zip(pd.DatetimeIndex(execution_dates), positions):
        src = pos - lag
        if src < 0:
            rows.append({
                "signal_date": pd.NaT, "signal_nifty_price": np.nan, "ma": np.nan,
                "ma_window_label": ma_label, "dist_pct": np.nan, "ma_valid": False,
                "nifty_peak": np.nan, "nifty_drawdown": np.nan,
                "trade_nifty_price": float(prices.iloc[pos]),
            })
            continue

        price = float(prices.iloc[src])
        ma_value = float(ma.iloc[src])
        peak = float(running_peak.iloc[src])
        valid = np.isfinite(ma_value) and ma_value > 0
        rows.append({
            "signal_date": prices.index[src],
            "signal_nifty_price": price,
            "ma": ma_value if valid else np.nan,
            "ma_window_label": ma_label,
            "dist_pct": (price / ma_value - 1.0) * 100.0 if valid else np.nan,
            "ma_valid": bool(valid),
            "nifty_peak": peak,
            "nifty_drawdown": price / peak - 1.0 if peak > 0 else 0.0,
            "trade_nifty_price": float(prices.iloc[pos]),
        })

    return pd.DataFrame(rows, index=pd.DatetimeIndex(execution_dates, name="date"))[SIGNAL_COLUMNS]
