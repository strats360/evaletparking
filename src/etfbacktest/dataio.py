"""Dataset discovery, column detection, loading and validation.

Nothing here assumes a filename or a column name.  Every file in ``data/raw`` is
opened, its date column is inferred, and each numeric column is classified into
an asset (Nifty / BankNifty / Gold / Silver / LiquidBees) using keyword scoring
on the column name first and the filename second.  Whatever cannot be classified
is reported as unused rather than silently dropped.

The module also produces the pre-flight validation report the brief asks for:
filenames, detected columns, date ranges, observation counts, missing values,
duplicate dates, which series became Nifty and Gold, and whether a real
LiquidBees series exists at all.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ASSETS, GOLD, LIQUIDBEES, NIFTY, Config

BANKNIFTY = "BANKNIFTY"
SILVER = "SILVER"
KNOWN_ASSETS = (NIFTY, BANKNIFTY, GOLD, SILVER, LIQUIDBEES)

TABLE_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xls")

# Keyword -> asset.  Longer / more specific patterns are tested first so that
# "bank nifty" never falls through to the plain "nifty" rule.
_ASSET_PATTERNS: list[tuple[str, str]] = [
    (r"bank[\s_\-]*nifty", BANKNIFTY),
    (r"nifty[\s_\-]*bank", BANKNIFTY),
    (r"\bbnf\b", BANKNIFTY),
    (r"liquid[\s_\-]*bees", LIQUIDBEES),
    (r"\bliquid\b", LIQUIDBEES),
    (r"\bliqui", LIQUIDBEES),
    (r"gold[\s_\-]*bees", GOLD),
    (r"\bgold\b", GOLD),
    (r"\bxau\b", GOLD),
    (r"silver[\s_\-]*bees", SILVER),
    (r"\bsilver\b", SILVER),
    (r"\bxag\b", SILVER),
    (r"nifty[\s_\-]*50", NIFTY),
    (r"\bnifty\b", NIFTY),
    (r"\bnsei\b", NIFTY),
    (r"\bn50\b", NIFTY),
]

_DATE_NAME_HINTS = ("date", "month", "period", "time", "timestamp", "dt", "year_month", "yearmonth")
_NON_PRICE_HINTS = ("volume", "turnover", "shares", "qty", "quantity", "open interest", "oi",
                    "return", "pct", "%", "change", "units", "count")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@dataclass
class FileReport:
    path: str
    filename: str
    rows: int
    columns: list[str]
    date_column: str | None
    date_min: pd.Timestamp | None
    date_max: pd.Timestamp | None
    duplicate_dates: int
    parse_error: str | None = None
    series_found: dict[str, str] = field(default_factory=dict)   # asset -> column
    unused_columns: list[str] = field(default_factory=list)


@dataclass
class SeriesReport:
    asset: str
    source_file: str
    source_column: str
    observations: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    frequency: str
    missing_values: int
    filled_values: int
    duplicate_dates: int
    non_positive_dropped: int
    is_proxy: bool = False
    proxy_note: str = ""


@dataclass
class DataBundle:
    """Everything the engine needs to know about the input data."""

    prices: pd.DataFrame                 # aligned, index=DatetimeIndex, cols = asset keys
    frequency: str                       # 'daily' | 'monthly' | 'weekly' | 'irregular'
    series_reports: dict[str, SeriesReport]
    file_reports: list[FileReport]
    provenance: str                      # 'kaggle' | 'synthetic-demo' | 'local-unknown'
    provenance_detail: str
    liquidbees_is_proxy: bool
    ma_is_approximation: bool
    extra_series: dict[str, pd.Series] = field(default_factory=dict)  # BankNifty, Silver, ...
    notes: list[str] = field(default_factory=list)

    @property
    def is_real_market_data(self) -> bool:
        return self.provenance != "synthetic-demo"


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------
def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9%]+", " ", str(text).strip().lower()).strip()


def classify_asset(text: str) -> str | None:
    """Map a column or file name onto an asset key, or ``None`` if unrecognised."""
    norm = " " + _normalise(text) + " "
    for pattern, asset in _ASSET_PATTERNS:
        if re.search(pattern, norm):
            return asset
    return None


def _is_probably_price(column: str) -> bool:
    norm = _normalise(column)
    return not any(hint in norm for hint in _NON_PRICE_HINTS)


def _price_column_rank(column: str, priority: list[str]) -> int:
    """Lower is better.  Unlisted price-ish columns rank after every listed one."""
    norm = _normalise(column)
    for i, key in enumerate(priority):
        if _normalise(key) in norm:
            return i
    return len(priority) + 1


def discover_files(raw_dir: str) -> list[str]:
    """Every table-like file under *raw_dir*, recursively, sorted for determinism."""
    found: list[str] = []
    for ext in TABLE_EXTENSIONS:
        found.extend(glob.glob(os.path.join(raw_dir, "**", f"*{ext}"), recursive=True))
    return sorted(set(found))


def read_table(path: str) -> pd.DataFrame:
    """Read a CSV/TSV/Excel file without guessing dtypes too eagerly."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    sep = "\t" if ext == ".tsv" else None
    # sep=None + python engine sniffs ',', ';' or '\t'.
    return pd.read_csv(path, sep=sep, engine="python", skipinitialspace=True)


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column into timestamps, trying day-first and month-first orders.

    Indian datasets are usually ``DD-MM-YYYY`` but Kaggle exports are often
    ISO.  We parse both ways and keep whichever yields fewer failures; ties go to
    the parse that is monotonically increasing, which real price history is.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")

    candidates: list[tuple[int, int, pd.Series]] = []
    for dayfirst in (False, True):
        parsed = pd.to_datetime(series, errors="coerce", dayfirst=dayfirst, format="mixed")
        n_bad = int(parsed.isna().sum())
        monotonic = 0 if parsed.dropna().is_monotonic_increasing else 1
        candidates.append((n_bad, monotonic, parsed))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def detect_date_column(df: pd.DataFrame) -> str | None:
    """Pick the column that best behaves like a date axis."""
    best: tuple[float, int, str] | None = None
    for col in df.columns:
        parsed = parse_dates(df[col])
        good = float(parsed.notna().mean())
        if good < 0.8:
            continue
        name_bonus = 1 if any(h in _normalise(col) for h in _DATE_NAME_HINTS) else 0
        key = (good, name_bonus, str(col))
        if best is None or key[:2] > best[:2]:
            best = key
    return best[2] if best else None


def infer_frequency(index: pd.DatetimeIndex) -> str:
    if len(index) < 3:
        return "irregular"
    gap = float(np.median(np.diff(index.values).astype("timedelta64[D]").astype(float)))
    if gap <= 4:
        return "daily"
    if gap <= 10:
        return "weekly"
    if 20 <= gap <= 40:
        return "monthly"
    if 80 <= gap <= 100:
        return "quarterly"
    return "irregular"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _extract_series(df: pd.DataFrame, date_col: str, value_col: str,
                    max_ffill: int) -> tuple[pd.Series, dict[str, int]]:
    """Turn (date column, value column) into a clean, sorted, unique price series."""
    stats = {"duplicate_dates": 0, "missing_values": 0, "non_positive_dropped": 0, "filled_values": 0}

    dates = parse_dates(df[date_col])
    values = pd.to_numeric(
        df[value_col].astype(str).str.replace(",", "", regex=False).str.strip()
        if df[value_col].dtype == object else df[value_col],
        errors="coerce",
    )
    frame = pd.DataFrame({"date": dates, "value": values}).dropna(subset=["date"])

    stats["missing_values"] = int(frame["value"].isna().sum())
    non_positive = int((frame["value"] <= 0).sum())
    stats["non_positive_dropped"] = non_positive
    frame.loc[frame["value"] <= 0, "value"] = np.nan

    dup_mask = frame["date"].duplicated(keep="last")
    stats["duplicate_dates"] = int(dup_mask.sum())
    frame = frame[~dup_mask]

    series = frame.set_index("date")["value"].sort_index()
    before = int(series.isna().sum())
    series = series.ffill(limit=max_ffill)
    stats["filled_values"] = before - int(series.isna().sum())
    return series.dropna(), stats


def _scan_file(path: str, cfg: Config) -> tuple[FileReport, dict[str, tuple[pd.Series, dict]]]:
    """Read one file and pull out every asset series it contains."""
    filename = os.path.basename(path)
    try:
        df = read_table(path)
    except Exception as exc:  # unreadable file must not kill the run
        return FileReport(path, filename, 0, [], None, None, None, 0, parse_error=str(exc)), {}

    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed: 0.")]]
    date_col = detect_date_column(df)
    if date_col is None:
        return FileReport(path, filename, len(df), [str(c) for c in df.columns], None,
                          None, None, 0, parse_error="no date column detected"), {}

    parsed_dates = parse_dates(df[date_col])
    report = FileReport(
        path=path,
        filename=filename,
        rows=len(df),
        columns=[str(c) for c in df.columns],
        date_column=str(date_col),
        date_min=parsed_dates.min(),
        date_max=parsed_dates.max(),
        duplicate_dates=int(parsed_dates.dropna().duplicated().sum()),
    )

    priority = cfg["data.price_column_priority"]
    file_asset = classify_asset(filename)

    # candidate[asset] = list of (rank, column)
    candidates: dict[str, list[tuple[int, str]]] = {}
    unused: list[str] = []
    for col in df.columns:
        if str(col) == str(date_col):
            continue
        numeric_share = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False) if df[col].dtype == object else df[col],
            errors="coerce",
        ).notna().mean()
        if numeric_share < 0.5 or not _is_probably_price(str(col)):
            unused.append(str(col))
            continue
        asset = classify_asset(str(col)) or file_asset
        if asset is None:
            unused.append(str(col))
            continue
        candidates.setdefault(asset, []).append((_price_column_rank(str(col), priority), str(col)))

    series_map: dict[str, tuple[pd.Series, dict]] = {}
    for asset, cols in candidates.items():
        cols.sort()
        chosen = cols[0][1]
        series, stats = _extract_series(df, str(date_col), chosen, cfg["data.max_forward_fill"])
        if series.empty:
            unused.append(chosen)
            continue
        report.series_found[asset] = chosen
        series_map[asset] = (series, stats)
        unused.extend(col for _, col in cols[1:])

    report.unused_columns = sorted(set(unused))
    return report, series_map


def build_liquidbees_proxy(index: pd.DatetimeIndex, annual_rate: float, daycount: float = 365.25) -> pd.Series:
    """A total-return index compounding at *annual_rate*, normalised to 1000.

    LiquidBees itself holds NAV near Rs.1000 and distributes daily; this series
    stands in for that total return.  It is an ASSUMPTION, flagged as such
    everywhere it is used.
    """
    if len(index) == 0:
        return pd.Series(dtype=float)
    days = (index - index[0]).days.to_numpy(dtype=float)
    return pd.Series(1000.0 * (1.0 + annual_rate) ** (days / daycount), index=index, name=LIQUIDBEES)


def _read_provenance(raw_dir: str) -> tuple[str, str]:
    marker = os.path.join(raw_dir, "PROVENANCE.json")
    if os.path.exists(marker):
        try:
            with open(marker, "r", encoding="utf-8") as fh:
                blob = json.load(fh)
            return str(blob.get("source", "local-unknown")), str(blob.get("detail", ""))
        except Exception:
            pass
    return "local-unknown", "No PROVENANCE.json found in the raw data directory."


def load_data(cfg: Config) -> DataBundle:
    """Discover, classify, clean and align every price series the engine needs."""
    raw_dir = cfg.abspath("data.raw_dir")
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}\n"
            "Download the Kaggle dataset into it (see README.md, section 'Getting the data')."
        )

    files = discover_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"No CSV/Excel files found under {raw_dir}.\n"
            "Run `python backtest.py --download` (needs Kaggle API access) or unzip the\n"
            "dataset there manually.  Detection is filename-agnostic."
        )

    file_reports: list[FileReport] = []
    # asset -> list of (series, stats, file, column)
    pool: dict[str, list[tuple[pd.Series, dict, str, str]]] = {}
    for path in files:
        report, series_map = _scan_file(path, cfg)
        file_reports.append(report)
        for asset, (series, stats) in series_map.items():
            pool.setdefault(asset, []).append((series, stats, report.filename, report.series_found[asset]))

    # ---- explicit overrides win over detection -------------------------------
    overrides = cfg.get("data.overrides") or {}
    for asset_key, spec in overrides.items():
        asset = asset_key.upper()
        target = next((f for f in files if os.path.basename(f) == spec["file"]), None)
        if target is None:
            raise FileNotFoundError(f"data.overrides[{asset_key}] points at missing file {spec['file']!r}")
        df = read_table(target)
        date_col = spec.get("date_column") or detect_date_column(df)
        series, stats = _extract_series(df, str(date_col), spec["column"], cfg["data.max_forward_fill"])
        pool[asset] = [(series, stats, os.path.basename(target), spec["column"])]

    # ---- pick one series per asset ------------------------------------------
    chosen: dict[str, tuple[pd.Series, dict, str, str]] = {}
    for asset, entries in pool.items():
        if cfg.get("data.duplicate_asset_policy", "longest_history") == "longest_history":
            entries = sorted(entries, key=lambda e: (len(e[0]), e[0].index.max()), reverse=True)
        chosen[asset] = entries[0]

    notes: list[str] = []
    missing_required = [a for a in (NIFTY, GOLD) if a not in chosen]
    if missing_required:
        detected = ", ".join(sorted(chosen)) or "nothing"
        raise ValueError(
            f"Could not detect required asset(s) {missing_required} in {raw_dir}. Detected: {detected}. "
            "Set data.overrides in config.yaml to point at the right file/column."
        )

    # ---- LiquidBees: real series or explicit proxy ---------------------------
    liq_mode = cfg["liquidbees.mode"]
    liq_available = LIQUIDBEES in chosen
    use_proxy = liq_mode == "proxy" or (liq_mode == "auto" and not liq_available)
    if liq_mode == "data" and not liq_available:
        raise ValueError(
            "liquidbees.mode = 'data' but no LiquidBees series was detected. "
            "Set liquidbees.mode to 'proxy' (or 'auto') to use the configurable return proxy."
        )

    # ---- align -------------------------------------------------------------
    market = {a: chosen[a][0] for a in (NIFTY, GOLD)}
    if liq_available and not use_proxy:
        market[LIQUIDBEES] = chosen[LIQUIDBEES][0]

    index = market[NIFTY].index
    for series in market.values():
        index = index.union(series.index)
    index = pd.DatetimeIndex(sorted(index))

    aligned = pd.DataFrame(index=index)
    for asset, series in market.items():
        aligned[asset] = series.reindex(index).ffill(limit=cfg["data.max_forward_fill"])

    # Restrict to the span where every required asset is observed.
    first_valid = max(aligned[a].first_valid_index() for a in market)
    last_valid = min(aligned[a].last_valid_index() for a in market)
    aligned = aligned.loc[first_valid:last_valid].dropna(how="any")

    frequency = infer_frequency(pd.DatetimeIndex(aligned.index))

    if use_proxy:
        rate = float(cfg["liquidbees.proxy_annual_return"])
        aligned[LIQUIDBEES] = build_liquidbees_proxy(
            pd.DatetimeIndex(aligned.index), rate, float(cfg["liquidbees.proxy_daycount"])
        )
        notes.append(
            f"LiquidBees is a PROXY compounding at {rate:.2%} p.a. — an assumption, not market data."
        )

    # ---- reports ------------------------------------------------------------
    series_reports: dict[str, SeriesReport] = {}
    for asset in ASSETS:
        if asset == LIQUIDBEES and use_proxy:
            series_reports[asset] = SeriesReport(
                asset=asset,
                source_file="(none — synthetic proxy)",
                source_column="(none — synthetic proxy)",
                observations=int(aligned[asset].notna().sum()),
                date_min=aligned.index.min(),
                date_max=aligned.index.max(),
                frequency=frequency,
                missing_values=0,
                filled_values=0,
                duplicate_dates=0,
                non_positive_dropped=0,
                is_proxy=True,
                proxy_note=f"{float(cfg['liquidbees.proxy_annual_return']):.2%} p.a. total return proxy",
            )
            continue
        series, stats, filename, column = chosen[asset]
        series_reports[asset] = SeriesReport(
            asset=asset,
            source_file=filename,
            source_column=column,
            observations=len(series),
            date_min=series.index.min(),
            date_max=series.index.max(),
            frequency=infer_frequency(pd.DatetimeIndex(series.index)),
            missing_values=stats["missing_values"],
            filled_values=stats["filled_values"],
            duplicate_dates=stats["duplicate_dates"],
            non_positive_dropped=stats["non_positive_dropped"],
        )

    extra = {a: chosen[a][0] for a in (BANKNIFTY, SILVER) if a in chosen}
    ma_is_approximation = frequency != "daily"
    if ma_is_approximation:
        notes.append(
            f"Price data is {frequency}, not daily: the 200-DMA is APPROXIMATED by a "
            f"{cfg['signals.monthly_ma_months']}-month moving average (~200 trading days)."
        )

    provenance, detail = _read_provenance(raw_dir)
    if any("SYNTHETIC" in os.path.basename(f).upper() for f in files):
        provenance = "synthetic-demo"

    return DataBundle(
        prices=aligned,
        frequency=frequency,
        series_reports=series_reports,
        file_reports=file_reports,
        provenance=provenance,
        provenance_detail=detail,
        liquidbees_is_proxy=use_proxy,
        ma_is_approximation=ma_is_approximation,
        extra_series=extra,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Pre-flight validation output
# ---------------------------------------------------------------------------
def validation_report_text(bundle: DataBundle, cfg: Config) -> str:
    """The human-readable pre-flight report printed before any backtest runs."""
    out: list[str] = []
    add = out.append
    add("=" * 78)
    add("DATA VALIDATION REPORT")
    add("=" * 78)
    add(f"Raw directory      : {cfg.abspath('data.raw_dir')}")
    add(f"Provenance         : {bundle.provenance}")
    if bundle.provenance_detail:
        add(f"                     {bundle.provenance_detail}")
    if bundle.provenance == "synthetic-demo":
        add("")
        add("  *** SYNTHETIC DEMONSTRATION DATA — NOT REAL MARKET PRICES ***")
        add("  *** Every number downstream is a pipeline test, not a market result. ***")
    add("")

    add(f"Files discovered   : {len(bundle.file_reports)}")
    for rep in bundle.file_reports:
        add(f"  - {rep.filename}")
        if rep.parse_error:
            add(f"      SKIPPED: {rep.parse_error}")
            continue
        add(f"      rows={rep.rows}  date_column={rep.date_column!r}  "
            f"range={_d(rep.date_min)} -> {_d(rep.date_max)}  duplicate_dates={rep.duplicate_dates}")
        add(f"      columns: {', '.join(rep.columns)}")
        if rep.series_found:
            add("      detected series: " + ", ".join(f"{a} <- {c!r}" for a, c in sorted(rep.series_found.items())))
        if rep.unused_columns:
            add(f"      unused columns : {', '.join(rep.unused_columns)}")
    add("")

    add("Series selected for the backtest")
    add("-" * 78)
    header = f"{'asset':<12}{'file':<28}{'column':<18}{'obs':>7}{'freq':>10}"
    add(header)
    for asset in ASSETS:
        rep = bundle.series_reports[asset]
        add(f"{rep.asset:<12}{rep.source_file[:27]:<28}{rep.source_column[:17]:<18}"
            f"{rep.observations:>7}{rep.frequency:>10}")
        add(f"{'':<12}range={_d(rep.date_min)} -> {_d(rep.date_max)}  missing={rep.missing_values}  "
            f"forward_filled={rep.filled_values}  dup_dates={rep.duplicate_dates}  "
            f"non_positive_dropped={rep.non_positive_dropped}")
    add("")

    if bundle.extra_series:
        add("Other series detected but not used by these strategies: "
            + ", ".join(f"{a} ({len(s)} obs)" for a, s in sorted(bundle.extra_series.items())))
        add("")

    add(f"Aligned panel      : {len(bundle.prices)} observations, "
        f"{_d(bundle.prices.index.min())} -> {_d(bundle.prices.index.max())}, frequency={bundle.frequency}")
    add(f"Missing after align: {int(bundle.prices.isna().sum().sum())}")
    add(f"Duplicate dates    : {int(pd.Index(bundle.prices.index).duplicated().sum())}")
    add(f"Detected NIFTY     : {bundle.series_reports[NIFTY].source_file} :: {bundle.series_reports[NIFTY].source_column}")
    add(f"Detected GOLD      : {bundle.series_reports[GOLD].source_file} :: {bundle.series_reports[GOLD].source_column}")
    liq = bundle.series_reports[LIQUIDBEES]
    if bundle.liquidbees_is_proxy:
        add(f"LiquidBees         : NOT AVAILABLE in the data — using configurable proxy ({liq.proxy_note})")
    else:
        add(f"LiquidBees         : real series from {liq.source_file} :: {liq.source_column}")
    add(f"200-DMA            : {'APPROXIMATED (' + str(cfg['signals.monthly_ma_months']) + '-month MA)' if bundle.ma_is_approximation else 'true 200-day MA on daily data'}")
    add("")
    for note in bundle.notes:
        add(f"NOTE: {note}")
    add("=" * 78)
    return "\n".join(out)


def validation_frames(bundle: DataBundle) -> dict[str, pd.DataFrame]:
    """The same validation content as tidy frames, for the CSV/HTML outputs."""
    files = pd.DataFrame([{
        "file": r.filename,
        "rows": r.rows,
        "date_column": r.date_column,
        "date_min": r.date_min,
        "date_max": r.date_max,
        "duplicate_dates": r.duplicate_dates,
        "detected_series": ", ".join(f"{a}<-{c}" for a, c in sorted(r.series_found.items())),
        "unused_columns": ", ".join(r.unused_columns),
        "parse_error": r.parse_error or "",
        "all_columns": ", ".join(r.columns),
    } for r in bundle.file_reports])

    series = pd.DataFrame([{
        "asset": r.asset,
        "source_file": r.source_file,
        "source_column": r.source_column,
        "observations": r.observations,
        "date_min": r.date_min,
        "date_max": r.date_max,
        "frequency": r.frequency,
        "missing_values": r.missing_values,
        "forward_filled": r.filled_values,
        "duplicate_dates": r.duplicate_dates,
        "non_positive_dropped": r.non_positive_dropped,
        "is_proxy_assumption": r.is_proxy,
        "proxy_note": r.proxy_note,
    } for r in bundle.series_reports.values()])

    return {"data_validation_files": files, "data_validation_series": series}


def _d(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    try:
        return pd.Timestamp(value).date().isoformat()
    except Exception:
        return str(value)
