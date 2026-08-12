"""Charts.

House rules applied throughout: one axis per panel (never a second y-scale), a
fixed colour per strategy so a series never changes hue between charts, a legend
whenever more than one series is drawn, direct end-labels when there are four or
fewer, recessive grid and axes, and — because three palette slots sit below 3:1
contrast on a light surface — visible labels or an accompanying table for every
chart that uses them.
"""

from __future__ import annotations

import os
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .config import ASSETS, GOLD, LIQUIDBEES, NIFTY, Config
from .engine import BacktestResult
from .metrics import drawdown_series, rolling_cagr

# --- palette (validated categorical order, light surface) -------------------
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#7a7973"
GRID = "#e4e3df"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

#: Colour follows the entity, never its rank in the current chart.
STRATEGY_COLORS = {
    "nifty_sip": SERIES[0],
    "gold_only": SERIES[3],
    "nifty_gold_5050": SERIES[4],
    "static": SERIES[2],
    "tactical": SERIES[1],
    "tactical_drawdown": SERIES[6],
}
ASSET_COLORS = {NIFTY: SERIES[0], GOLD: SERIES[3], LIQUIDBEES: SERIES[2]}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": TEXT_SECONDARY,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "font.size": 10,
        "figure.autolayout": False,
    })


def _clean(ax: plt.Axes, ylabel: str = "") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="x", visible=False)
    if ylabel:
        ax.set_ylabel(ylabel)


def _rupees(value: float, _pos: int = 0) -> str:
    """Indian lakh/crore shorthand — the units the audience actually reads in."""
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e6:
        return f"₹{value / 1e5:,.0f} L"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:,.1f} L"
    if abs(value) >= 1e3:
        return f"₹{value / 1e3:,.0f} K"
    return f"₹{value:,.0f}"


def _pct(value: float, _pos: int = 0) -> str:
    return f"{value * 100:,.0f}%"


def _watermark(fig: plt.Figure, bundle_provenance: str) -> None:
    if bundle_provenance == "synthetic-demo":
        fig.text(0.5, 0.5, "SYNTHETIC DEMO DATA", fontsize=34, color="#e34948",
                 alpha=0.13, ha="center", va="center", rotation=24, weight="bold", zorder=10)


def _end_label(ax: plt.Axes, series: pd.Series, text: str, color: str, formatter=None) -> None:
    clean = series.dropna()
    if clean.empty:
        return
    value = clean.iloc[-1]
    label = f"{text}  {formatter(value)}" if formatter else text
    ax.annotate(label, xy=(clean.index[-1], value), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT_SECONDARY, clip_on=False)


def _save(fig: plt.Figure, path: str, dpi: int) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_portfolio_growth(results: dict[str, BacktestResult], cfg: Config, path: str,
                           provenance: str = "") -> str:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    n = len(results)
    for key, result in results.items():
        color = STRATEGY_COLORS.get(result.strategy_key, SERIES[0])
        ax.plot(result.monthly.index, result.monthly["value_post"], color=color,
                label=result.strategy_label)
        if n <= 4:
            _end_label(ax, result.monthly["value_post"], "", color, _rupees)

    first = next(iter(results.values()))
    ax.plot(first.monthly.index, first.monthly["cumulative_invested"], color=TEXT_MUTED,
            linewidth=1.4, linestyle=(0, (4, 3)), label="Cumulative amount invested")

    ax.set_title("Portfolio growth")
    ax.yaxis.set_major_formatter(FuncFormatter(_rupees))
    _clean(ax, "Portfolio value")
    ax.legend(loc="upper left", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_drawdown(results: dict[str, BacktestResult], cfg: Config, path: str,
                   provenance: str = "") -> str:
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for result in results.values():
        color = STRATEGY_COLORS.get(result.strategy_key, SERIES[0])
        dd = drawdown_series(result.monthly["twr_index"])
        ax.plot(dd.index, dd, color=color, label=result.strategy_label)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_title("Drawdown (time-weighted, contributions removed)")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    _clean(ax, "Drawdown from running peak")
    ax.legend(loc="lower left", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_allocation(results: dict[str, BacktestResult], asset: str, cfg: Config, path: str,
                     provenance: str = "") -> str:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    plotted = 0
    for result in results.values():
        weights = result.monthly[f"weight_{asset}"]
        if weights.max() <= 1e-9:
            continue                                   # a flat zero line is noise
        color = STRATEGY_COLORS.get(result.strategy_key, SERIES[0])
        ax.plot(weights.index, weights, color=color, label=result.strategy_label)
        plotted += 1
    ax.set_title(f"{asset.title()} allocation over time")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_ylim(0, 1.02)
    _clean(ax, "Portfolio weight")
    if plotted > 1:
        ax.legend(loc="upper right", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_allocation_stack(result: BacktestResult, cfg: Config, path: str,
                           provenance: str = "") -> str:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    monthly = result.monthly
    weights = [monthly[f"weight_{a}"].to_numpy() for a in ASSETS]
    ax.stackplot(monthly.index, *weights, colors=[ASSET_COLORS[a] for a in ASSETS],
                 labels=[a.title() for a in ASSETS], edgecolor=SURFACE, linewidth=1.5)
    ax.set_title(f"Allocation mix — {result.strategy_label} ({result.policy} rebalancing)")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_ylim(0, 1)
    ax.margins(x=0)
    _clean(ax, "Portfolio weight")
    ax.legend(loc="lower left", ncols=3)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_sip_deployment(result: BacktestResult, cfg: Config, path: str,
                         provenance: str = "") -> str:
    """Where each month's contribution actually went, in rupees."""
    monthly = result.monthly
    contribution = monthly["contribution"]
    split = {a: contribution * monthly[f"target_weight_{a}"] for a in ASSETS}

    fig, ax = plt.subplots(figsize=(11, 4.6))
    bottom = np.zeros(len(monthly))
    width = 22 if len(monthly) < 400 else 8
    for asset in ASSETS:
        values = split[asset].to_numpy()
        ax.bar(monthly.index, values, bottom=bottom, width=width,
               color=ASSET_COLORS[asset], label=asset.title(), linewidth=0)
        bottom += values
    ax.set_title(f"Monthly SIP deployment by asset — {result.strategy_label}")
    ax.yaxis.set_major_formatter(FuncFormatter(_rupees))
    _clean(ax, "Contribution deployed")
    ax.legend(loc="upper right", ncols=3)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_strategy_comparison(summary: pd.DataFrame, cfg: Config, path: str,
                              provenance: str = "") -> str:
    """Small multiples — three measures of different units, three separate axes."""
    frame = summary.sort_values("final_value", ascending=True)
    labels = frame["strategy_label"].str.replace(r"^\d+\. |^B\. ", "", regex=True)
    colors = [STRATEGY_COLORS.get(k, SERIES[0]) for k in frame["strategy"]]

    panels = [
        ("final_value", "Final portfolio value", _rupees),
        ("cagr_twr", "CAGR (time-weighted)", lambda v, _p=0: f"{v * 100:,.1f}%"),
        ("max_drawdown_twr", "Maximum drawdown", lambda v, _p=0: f"{v * 100:,.1f}%"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    y = np.arange(len(frame))
    for ax, (column, title, fmt) in zip(axes, panels):
        values = frame[column].to_numpy(dtype=float)
        ax.barh(y, values, color=colors, height=0.62, linewidth=0)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(frame), fontsize=9,
                           color=TEXT_SECONDARY)
        ax.set_title(title)
        # Every bar is directly labelled, so the value axis is redundant furniture.
        ax.grid(visible=False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=GRID, linewidth=1)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        span = (np.nanmax(values) - min(0, np.nanmin(values))) or 1.0
        for yi, value in zip(y, values):
            offset = 0.015 * span * (1 if value >= 0 else -1)
            ax.text(value + offset, yi, fmt(value), va="center",
                    ha="left" if value >= 0 else "right", fontsize=9, color=TEXT_SECONDARY)
        ax.margins(x=0.22)
    fig.suptitle(f"Strategy comparison — {frame['policy'].iloc[0]} rebalancing",
                 x=0.005, ha="left", fontsize=13, color=TEXT_PRIMARY, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_rolling_cagr(results: dict[str, BacktestResult], cfg: Config, path: str,
                       provenance: str = "") -> str:
    years = int(cfg["metrics.rolling_cagr_years"])
    fig, ax = plt.subplots(figsize=(11, 5.0))
    drew = False
    for result in results.values():
        series = rolling_cagr(result.monthly["twr_index"], years, int(cfg["metrics.periods_per_year"]))
        if series.dropna().empty:
            continue
        ax.plot(series.index, series, color=STRATEGY_COLORS.get(result.strategy_key, SERIES[0]),
                label=result.strategy_label)
        drew = True
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_title(f"Rolling {years}-year CAGR")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    _clean(ax, f"Trailing {years}y annualised return")
    if drew:
        ax.legend(loc="upper right", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_rolling_drawdown(results: dict[str, BacktestResult], cfg: Config, path: str,
                           window_months: int = 12, provenance: str = "") -> str:
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for result in results.values():
        index = result.monthly["twr_index"]
        rolling = index / index.rolling(window_months, min_periods=2).max() - 1.0
        ax.plot(rolling.index, rolling, color=STRATEGY_COLORS.get(result.strategy_key, SERIES[0]),
                label=result.strategy_label)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_title(f"Rolling {window_months}-month drawdown")
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    _clean(ax, "Drawdown within trailing window")
    ax.legend(loc="lower left", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_deployment_events(result: BacktestResult, prices: pd.Series, cfg: Config, path: str,
                            provenance: str = "") -> str:
    """Nifty with the reserve-deployment tranches marked, plus reserve value beneath."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1], "hspace": 0.28})
    ax = axes[0]
    ax.plot(prices.index, prices, color=SERIES[0], label="Nifty")
    events = result.deployments
    if not events.empty:
        dates = pd.to_datetime(events["date"])
        marks = prices.reindex(dates, method="ffill")
        ax.scatter(dates, marks, s=46, color=SERIES[7], zorder=5, edgecolor=SURFACE, linewidth=1.5,
                   label="Reserve tranche deployed")
    ax.set_title("Reserve deployment against the Nifty")
    _clean(ax, "Nifty level")
    ax.legend(loc="upper left")

    ax2 = axes[1]
    ax2.plot(result.monthly.index, result.monthly[f"value_{LIQUIDBEES}"], color=SERIES[2],
             label="LiquidBees reserve")
    ax2.yaxis.set_major_formatter(FuncFormatter(_rupees))
    ax2.set_title("Reserve balance")
    _clean(ax2, "Reserve value")
    ax2.legend(loc="upper left")
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_sensitivity(robustness: pd.DataFrame, cfg: Config, path: str,
                      provenance: str = "") -> str:
    """Mean rank vs rank dispersion — robust sets sit bottom-left."""
    if robustness.empty:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "Sensitivity analysis not run", ha="center", va="center",
                color=TEXT_SECONDARY)
        ax.axis("off")
        return _save(fig, path, cfg["output.chart_dpi"])

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    groups = sorted(robustness["first_threshold"].unique())
    for i, level in enumerate(groups):
        subset = robustness[robustness["first_threshold"] == level]
        ax.scatter(subset["mean_rank"], subset["rank_std"], s=34, alpha=0.85,
                   color=SERIES[i % len(SERIES)], edgecolor=SURFACE, linewidth=0.8,
                   label=f"first threshold {level:.1%}")
    best = robustness.iloc[0]
    ax.scatter([best["mean_rank"]], [best["rank_std"]], s=180, facecolor="none",
               edgecolor=TEXT_PRIMARY, linewidth=1.6, zorder=6)
    ax.annotate(f"most robust: {best['combo_id']}",
                xy=(best["mean_rank"], best["rank_std"]), xytext=(10, 12),
                textcoords="offset points", fontsize=9, color=TEXT_PRIMARY)
    ax.set_title("Parameter robustness — mean rank vs rank stability across sub-periods")
    ax.set_xlabel("Mean rank across sub-periods (lower is better)")
    _clean(ax, "Rank standard deviation (lower is steadier)")
    ax.legend(loc="upper right", ncols=2)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def chart_price_history(prices: pd.DataFrame, cfg: Config, path: str,
                        provenance: str = "") -> str:
    """Inputs, each rebased to 100 so one axis serves all three."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for asset in ASSETS:
        series = prices[asset] / prices[asset].iloc[0] * 100.0
        ax.plot(series.index, series, color=ASSET_COLORS[asset], label=asset.title())
        _end_label(ax, series, asset.title(), ASSET_COLORS[asset], lambda v: f"{v:,.0f}")
    ax.set_title("Input price series, rebased to 100 at the start of the backtest")
    _clean(ax, "Index (start = 100)")
    ax.legend(loc="upper left", ncols=3)
    _watermark(fig, provenance)
    return _save(fig, path, cfg["output.chart_dpi"])


def generate_all_charts(results: dict[str, BacktestResult], summary: pd.DataFrame,
                        robustness: pd.DataFrame, prices: pd.DataFrame, cfg: Config,
                        provenance: str = "") -> dict[str, str]:
    """Render every chart for the default rebalancing policy and return their paths."""
    apply_style()
    charts_dir = cfg.abspath("output.charts_dir")
    os.makedirs(charts_dir, exist_ok=True)
    ext = cfg["output.chart_format"]

    def out(name: str) -> str:
        return os.path.join(charts_dir, f"{name}.{ext}")

    paths: dict[str, str] = {}
    paths["price_history"] = chart_price_history(prices, cfg, out("00_price_history"), provenance)
    paths["portfolio_growth"] = chart_portfolio_growth(results, cfg, out("01_portfolio_growth"), provenance)
    paths["drawdown"] = chart_drawdown(results, cfg, out("02_drawdown"), provenance)
    paths["nifty_allocation"] = chart_allocation(results, NIFTY, cfg, out("03_nifty_allocation"), provenance)
    paths["gold_allocation"] = chart_allocation(results, GOLD, cfg, out("04_gold_allocation"), provenance)
    paths["liquidbees_allocation"] = chart_allocation(results, LIQUIDBEES, cfg, out("05_liquidbees_allocation"), provenance)

    focus = results.get("tactical_drawdown") or next(iter(results.values()))
    paths["allocation_mix"] = chart_allocation_stack(focus, cfg, out("06_allocation_mix"), provenance)
    paths["sip_deployment"] = chart_sip_deployment(focus, cfg, out("07_sip_deployment"), provenance)
    paths["strategy_comparison"] = chart_strategy_comparison(summary, cfg, out("08_strategy_comparison"), provenance)
    paths["rolling_cagr"] = chart_rolling_cagr(results, cfg, out("09_rolling_cagr"), provenance)
    paths["rolling_drawdown"] = chart_rolling_drawdown(results, cfg, out("10_rolling_drawdown"), 12, provenance)
    paths["deployment_events"] = chart_deployment_events(focus, prices[NIFTY], cfg, out("11_deployment_events"), provenance)
    paths["sensitivity"] = chart_sensitivity(robustness, cfg, out("12_parameter_robustness"), provenance)
    return paths
