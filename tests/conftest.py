"""Shared fixtures.

The tests build their own deterministic price panels rather than reading
``data/raw``, so the suite passes with or without the Kaggle download.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from etfbacktest.config import GOLD, LIQUIDBEES, NIFTY, load_config  # noqa: E402
from etfbacktest.dataio import DataBundle, SeriesReport, build_liquidbees_proxy  # noqa: E402


def make_bundle(nifty: pd.Series, gold: pd.Series | None = None, frequency: str = "daily",
                liq_rate: float = 0.035) -> DataBundle:
    """Wrap explicit price series in a DataBundle the engine can consume."""
    index = pd.DatetimeIndex(nifty.index)
    if gold is None:
        gold = pd.Series(np.linspace(1000.0, 1600.0, len(index)), index=index)
    prices = pd.DataFrame({NIFTY: nifty.astype(float), GOLD: gold.astype(float)}, index=index)
    prices[LIQUIDBEES] = build_liquidbees_proxy(index, liq_rate)

    reports = {
        asset: SeriesReport(asset, "test", "test", len(index), index.min(), index.max(),
                            frequency, 0, 0, 0, 0, is_proxy=(asset == LIQUIDBEES))
        for asset in (NIFTY, GOLD, LIQUIDBEES)
    }
    return DataBundle(
        prices=prices, frequency=frequency, series_reports=reports, file_reports=[],
        provenance="test-fixture", provenance_detail="unit test", liquidbees_is_proxy=True,
        ma_is_approximation=frequency != "daily",
    )


@pytest.fixture
def cfg():
    return load_config(os.path.join(ROOT, "config.yaml"))


@pytest.fixture
def flat_daily_bundle():
    """Two years of business days at a constant price — returns must be exactly zero."""
    index = pd.bdate_range("2015-01-01", "2016-12-31")
    return make_bundle(pd.Series(100.0, index=index), pd.Series(50.0, index=index))


@pytest.fixture
def trending_daily_bundle():
    """A deterministic saw-tooth: up 60%, down 45%, up again — exercises every band."""
    index = pd.bdate_range("2010-01-01", "2020-12-31")
    n = len(index)
    phase = np.linspace(0, 6 * np.pi, n)
    level = 1000.0 * np.exp(np.linspace(0, 0.9, n)) * (1.0 + 0.28 * np.sin(phase))
    gold = 500.0 * np.exp(np.linspace(0, 0.6, n)) * (1.0 + 0.10 * np.cos(phase / 2))
    return make_bundle(pd.Series(level, index=index), pd.Series(gold, index=index))
