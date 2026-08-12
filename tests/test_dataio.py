"""Dataset detection, cleaning and validation."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from etfbacktest.config import GOLD, LIQUIDBEES, NIFTY, load_config
from etfbacktest.dataio import (BANKNIFTY, SILVER, build_liquidbees_proxy, classify_asset,
                                detect_date_column, discover_files, infer_frequency, load_data,
                                parse_dates, validation_report_text)


# --- classification ---------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Nifty 50", NIFTY), ("NIFTY_50_Close", NIFTY), ("nifty50.csv", NIFTY), ("^NSEI", NIFTY),
    ("Bank Nifty", BANKNIFTY), ("BANKNIFTY.csv", BANKNIFTY), ("nifty_bank", BANKNIFTY),
    ("Gold Price (INR/10g)", GOLD), ("GOLDBEES", GOLD), ("XAU", GOLD),
    ("Silver", SILVER), ("SILVERBEES", SILVER),
    ("LiquidBees", LIQUIDBEES), ("liquid_bees_nav", LIQUIDBEES),
    ("Adj Close", None), ("Volume", None), ("Sensex", None),
])
def test_asset_classification(text, expected):
    assert classify_asset(text) == expected


def test_bank_nifty_is_never_mistaken_for_nifty():
    """The single most consequential misdetection in this dataset."""
    for variant in ("Bank Nifty", "BankNifty", "BANK_NIFTY", "Nifty Bank", "nifty-bank"):
        assert classify_asset(variant) == BANKNIFTY


# --- dates ------------------------------------------------------------------
def test_day_first_dates_parse_correctly():
    parsed = parse_dates(pd.Series(["31-01-2020", "29-02-2020", "31-03-2020"]))
    assert list(parsed) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29"),
                            pd.Timestamp("2020-03-31")]


def test_iso_dates_parse_correctly():
    parsed = parse_dates(pd.Series(["2020-01-31", "2020-02-29"]))
    assert parsed.iloc[0] == pd.Timestamp("2020-01-31")


def test_date_column_is_detected_among_numeric_columns():
    frame = pd.DataFrame({"Close": [1.0, 2.0, 3.0], "Date": ["2020-01-01", "2020-01-02", "2020-01-03"],
                          "Volume": [10, 20, 30]})
    assert detect_date_column(frame) == "Date"


def test_frequency_inference():
    assert infer_frequency(pd.bdate_range("2020-01-01", periods=100)) == "daily"
    assert infer_frequency(pd.date_range("2020-01-31", periods=40, freq="ME")) == "monthly"
    assert infer_frequency(pd.date_range("2020-01-04", periods=40, freq="W")) == "weekly"


# --- proxy ------------------------------------------------------------------
def test_liquidbees_proxy_compounds_at_the_configured_rate():
    index = pd.date_range("2010-01-01", "2020-01-01", freq="D")
    proxy = build_liquidbees_proxy(index, 0.04)
    years = (index[-1] - index[0]).days / 365.25
    assert proxy.iloc[-1] / proxy.iloc[0] == pytest.approx(1.04 ** years, rel=1e-9)


def test_liquidbees_proxy_never_falls():
    proxy = build_liquidbees_proxy(pd.date_range("2010-01-01", periods=500, freq="D"), 0.035)
    assert (proxy.diff().dropna() > 0).all()


def test_zero_rate_proxy_is_flat_cash():
    proxy = build_liquidbees_proxy(pd.date_range("2010-01-01", periods=100, freq="D"), 0.0)
    assert proxy.nunique() == 1


# --- end-to-end loading -----------------------------------------------------
@pytest.fixture
def messy_raw_dir(tmp_path):
    """A raw directory built to break naive loaders."""
    index = pd.bdate_range("2010-01-04", periods=800)
    rng = np.random.default_rng(1)
    nifty = 1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(index))))

    frame = pd.DataFrame({
        "Date": index.strftime("%d-%m-%Y"),
        "Open": nifty * 0.99,
        "Close": nifty * 0.98,
        "Adj Close": nifty,                       # must win over Close
        "Volume": rng.integers(1e5, 1e6, len(index)),
    })
    frame.loc[5, "Adj Close"] = np.nan            # missing value
    frame.loc[9, "Adj Close"] = -1.0              # invalid price
    frame = pd.concat([frame, frame.iloc[[100]]], ignore_index=True)   # duplicate date
    frame.to_csv(tmp_path / "nifty_50_history.csv", index=False)

    pd.DataFrame({
        "Month": index.strftime("%Y-%m-%d"),
        "Gold (INR/10g)": 5000 * np.exp(np.cumsum(rng.normal(0.0003, 0.007, len(index)))),
        "Silver": 40000 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, len(index)))),
    }).to_csv(tmp_path / "commodities.csv", index=False)

    pd.DataFrame({"Date": index.strftime("%Y-%m-%d"),
                  "Close": 2000 * np.ones(len(index))}).to_csv(tmp_path / "bank nifty.csv", index=False)
    (tmp_path / "notes.txt").write_text("not a table")
    return tmp_path


def _cfg_for(tmp_path):
    cfg = load_config()
    cfg.set("data.raw_dir", str(tmp_path))
    return cfg


def test_load_data_detects_every_series(messy_raw_dir):
    bundle = load_data(_cfg_for(messy_raw_dir))
    assert bundle.series_reports[NIFTY].source_column == "Adj Close"
    assert bundle.series_reports[NIFTY].source_file == "nifty_50_history.csv"
    assert bundle.series_reports[GOLD].source_file == "commodities.csv"
    assert "Gold" in bundle.series_reports[GOLD].source_column
    assert SILVER in bundle.extra_series and BANKNIFTY in bundle.extra_series


def test_load_data_cleans_bad_rows(messy_raw_dir):
    bundle = load_data(_cfg_for(messy_raw_dir))
    report = bundle.series_reports[NIFTY]
    assert report.duplicate_dates == 1
    assert report.non_positive_dropped == 1
    assert report.missing_values == 1
    assert bundle.prices.notna().all().all()
    assert (bundle.prices > 0).all().all()
    assert bundle.prices.index.is_monotonic_increasing
    assert not bundle.prices.index.duplicated().any()


def test_volume_is_never_treated_as_a_price(messy_raw_dir):
    bundle = load_data(_cfg_for(messy_raw_dir))
    assert bundle.prices[NIFTY].max() < 1e5          # a volume column would be far larger


def test_liquidbees_proxy_is_used_and_flagged(messy_raw_dir):
    bundle = load_data(_cfg_for(messy_raw_dir))
    assert bundle.liquidbees_is_proxy
    assert bundle.series_reports[LIQUIDBEES].is_proxy
    assert any("PROXY" in note for note in bundle.notes)


def test_liquidbees_data_mode_fails_loudly_when_absent(messy_raw_dir):
    cfg = _cfg_for(messy_raw_dir)
    cfg.set("liquidbees.mode", "data")
    with pytest.raises(ValueError, match="LiquidBees"):
        load_data(cfg)


def test_missing_required_asset_raises_a_useful_error(tmp_path):
    pd.DataFrame({"Date": ["2020-01-01", "2020-01-02"], "Sensex": [100.0, 101.0]}).to_csv(
        tmp_path / "unknown.csv", index=False)
    with pytest.raises(ValueError, match="Could not detect required asset"):
        load_data(_cfg_for(tmp_path))


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(_cfg_for(tmp_path))


def test_provenance_marker_is_read(messy_raw_dir):
    (messy_raw_dir / "PROVENANCE.json").write_text(json.dumps({"source": "kaggle", "detail": "x"}))
    assert load_data(_cfg_for(messy_raw_dir)).provenance == "kaggle"


def test_synthetic_filenames_force_the_synthetic_provenance(messy_raw_dir):
    os.rename(messy_raw_dir / "nifty_50_history.csv", messy_raw_dir / "SYNTHETIC_nifty.csv")
    assert load_data(_cfg_for(messy_raw_dir)).provenance == "synthetic-demo"


def test_validation_report_names_the_detected_sources(messy_raw_dir):
    cfg = _cfg_for(messy_raw_dir)
    text = validation_report_text(load_data(cfg), cfg)
    for expected in ("DATA VALIDATION REPORT", "Detected NIFTY", "Detected GOLD",
                     "LiquidBees", "Duplicate dates", "nifty_50_history.csv"):
        assert expected in text


def test_explicit_overrides_beat_detection(messy_raw_dir):
    cfg = _cfg_for(messy_raw_dir)
    cfg.set("data.overrides", {"nifty": {"file": "nifty_50_history.csv", "column": "Close"}})
    assert load_data(cfg).series_reports[NIFTY].source_column == "Close"


def test_discover_files_ignores_non_tables(messy_raw_dir):
    found = [os.path.basename(p) for p in discover_files(str(messy_raw_dir))]
    assert "notes.txt" in found          # .txt is scanned...
    assert all(not f.endswith(".json") for f in found)


def test_monthly_data_flags_the_moving_average_approximation(tmp_path):
    index = pd.date_range("2005-01-31", periods=200, freq="ME")
    pd.DataFrame({"Date": index, "Nifty": np.linspace(1000, 5000, 200),
                  "Gold": np.linspace(500, 3000, 200)}).to_csv(tmp_path / "sip_data.csv", index=False)
    bundle = load_data(_cfg_for(tmp_path))
    assert bundle.frequency == "monthly"
    assert bundle.ma_is_approximation
    assert any("APPROXIMAT" in note.upper() for note in bundle.notes)
