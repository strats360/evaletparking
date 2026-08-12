"""HTML report generation.

Every sentence in the Findings section is derived from the computed tables — the
narrative is generated from the numbers, so it cannot drift away from them when
the config or the data changes.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import os
from typing import Any

import numpy as np
import pandas as pd

from .config import GOLD, LIQUIDBEES, NIFTY, Config
from .dataio import DataBundle
from .engine import BacktestResult

CURRENCY = "₹"


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt_money(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    value = float(value)
    if abs(value) >= 1e7:
        return f"{CURRENCY}{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e5:
        return f"{CURRENCY}{value / 1e5:,.2f} L"
    return f"{CURRENCY}{value:,.0f}"


def fmt_pct(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


_MONEY_COLS = {"total_invested", "final_value", "absolute_profit", "total_costs", "total_turnover",
               "cash_deployed_total", "cash_deployed_in_crashes", "reserve_before_value",
               "reserve_deployed", "portfolio_value_start", "portfolio_value_end"}
_PCT_COLS = {"cagr_twr", "xirr", "volatility_annual", "max_drawdown_twr", "max_drawdown_portfolio_value",
             "best_year", "worst_year", "win_rate", "avg_liquidbees_allocation",
             "max_liquidbees_allocation", "max_nifty_allocation", "avg_nifty_allocation",
             "max_gold_allocation", "avg_gold_allocation", "cost_drag_pct_of_invested",
             "nifty_drawdown_in_window", "portfolio_return_in_window", "portfolio_drawdown_in_window",
             "reserve_before_weight", "reserve_deployed_pct", "nifty_return_in_window",
             "min_liquidbees_weight_in_window", "max_nifty_weight_in_window",
             "mean_cagr", "mean_max_drawdown", "worst_max_drawdown", "base_nifty", "base_gold",
             "base_liquidbees", "first_threshold"}


def frame_to_html(frame: pd.DataFrame, index: bool = False, pct_digits: int = 2) -> str:
    """Render a frame with per-column formatting appropriate to its units."""
    if frame is None or frame.empty:
        return '<p class="muted">No rows.</p>'
    display = frame.copy()
    for column in display.columns:
        if column in _MONEY_COLS:
            display[column] = display[column].map(fmt_money)
        elif column in _PCT_COLS:
            display[column] = display[column].map(lambda v: fmt_pct(v, pct_digits))
        elif pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda v: fmt_num(v, 3))
    display.columns = [str(c).replace("_", " ") for c in display.columns]
    return display.to_html(index=index, border=0, classes="data", escape=True, na_rep="n/a")


def _img(path: str, cfg: Config, alt: str) -> str:
    if not path or not os.path.exists(path):
        return f'<p class="muted">chart missing: {html.escape(alt)}</p>'
    if cfg["output.embed_charts_in_html"]:
        with open(path, "rb") as fh:
            payload = base64.b64encode(fh.read()).decode("ascii")
        src = f"data:image/{cfg['output.chart_format']};base64,{payload}"
    else:
        src = os.path.relpath(path, cfg.abspath("output.results_dir"))
    return f'<figure><img src="{src}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


# ---------------------------------------------------------------------------
# Findings — generated from the tables
# ---------------------------------------------------------------------------
def _row(summary: pd.DataFrame, strategy: str, policy: str) -> pd.Series | None:
    match = summary[(summary["strategy"] == strategy) & (summary["policy"] == policy)]
    return match.iloc[0] if len(match) else None


def build_findings(summary: pd.DataFrame, policy: str, robustness: pd.DataFrame,
                   factors: pd.DataFrame, crash: pd.DataFrame, cfg: Config,
                   bundle: DataBundle) -> dict[str, str]:
    """Answer each question in the brief directly from the computed numbers."""
    scoped = summary[summary["policy"] == policy].copy()
    findings: dict[str, str] = {}

    best_value = scoped.loc[scoped["final_value"].idxmax()]
    best_xirr = scoped.loc[scoped["xirr"].idxmax()]
    lowest_dd = scoped.loc[scoped["max_drawdown_twr"].idxmax()]      # closest to zero
    best_sharpe = scoped.loc[scoped["sharpe"].idxmax()]
    best_calmar = scoped.loc[scoped["calmar"].idxmax()]

    findings["best_overall"] = (
        f"On {policy} rebalancing, <b>{html.escape(best_value['strategy_label'])}</b> ended with the "
        f"largest portfolio — {fmt_money(best_value['final_value'])} on "
        f"{fmt_money(best_value['total_invested'])} invested ({fmt_pct(best_value['xirr'])} XIRR, "
        f"{fmt_pct(best_value['cagr_twr'])} time-weighted CAGR). "
        f"The best money-weighted return belonged to <b>{html.escape(best_xirr['strategy_label'])}</b> "
        f"at {fmt_pct(best_xirr['xirr'])}."
    )
    findings["lowest_drawdown"] = (
        f"<b>{html.escape(lowest_dd['strategy_label'])}</b> had the shallowest maximum drawdown at "
        f"{fmt_pct(lowest_dd['max_drawdown_twr'])} (time-weighted), against "
        f"{fmt_pct(scoped['max_drawdown_twr'].min())} for the worst line in the table. "
        f"Best risk-adjusted returns: Sharpe — {html.escape(best_sharpe['strategy_label'])} "
        f"({fmt_num(best_sharpe['sharpe'])}); Calmar — {html.escape(best_calmar['strategy_label'])} "
        f"({fmt_num(best_calmar['calmar'])})."
    )

    tactical = _row(scoped, "tactical", policy)
    static = _row(scoped, "static", policy)
    nifty = _row(scoped, "nifty_sip", policy)
    deploy = _row(scoped, "tactical_drawdown", policy)

    if tactical is not None and static is not None:
        d_sharpe = tactical["sharpe"] - static["sharpe"]
        d_calmar = tactical["calmar"] - static["calmar"]
        d_dd = tactical["max_drawdown_twr"] - static["max_drawdown_twr"]
        d_cagr = tactical["cagr_twr"] - static["cagr_twr"]
        verdict = "improved" if (d_sharpe > 0 and d_calmar > 0) else (
            "did not improve" if (d_sharpe <= 0 and d_calmar <= 0) else "gave mixed evidence on")
        findings["tactical_worth_it"] = (
            f"Against the same base mix held statically, tactical tilting <b>{verdict}</b> risk-adjusted "
            f"returns: Sharpe {fmt_num(static['sharpe'])} → {fmt_num(tactical['sharpe'])} "
            f"({d_sharpe:+.3f}), Calmar {fmt_num(static['calmar'])} → {fmt_num(tactical['calmar'])} "
            f"({d_calmar:+.3f}), max drawdown {fmt_pct(static['max_drawdown_twr'])} → "
            f"{fmt_pct(tactical['max_drawdown_twr'])} ({d_dd * 100:+.2f} pp), CAGR "
            f"{fmt_pct(static['cagr_twr'])} → {fmt_pct(tactical['cagr_twr'])} ({d_cagr * 100:+.2f} pp)."
        )

    if deploy is not None and tactical is not None:
        d_value = deploy["final_value"] - tactical["final_value"]
        d_dd = deploy["max_drawdown_twr"] - tactical["max_drawdown_twr"]
        deployed = deploy["cash_deployed_total"]
        verdict = "added value" if d_value > 0 else "did not add value"
        findings["reserve_worth_it"] = (
            f"Staged deployment of the LiquidBees reserve <b>{verdict}</b> relative to plain tactical: "
            f"final value {fmt_money(tactical['final_value'])} → {fmt_money(deploy['final_value'])} "
            f"({fmt_money(d_value)}), max drawdown {fmt_pct(tactical['max_drawdown_twr'])} → "
            f"{fmt_pct(deploy['max_drawdown_twr'])} ({d_dd * 100:+.2f} pp). "
            f"{fmt_money(deployed)} was released across {int(deploy['n_deployment_events'])} tranche "
            f"events, of which {fmt_money(deploy['cash_deployed_in_crashes'])} fell inside the "
            f"analysed correction windows. The reserve averaged "
            f"{fmt_pct(deploy['avg_liquidbees_allocation'])} of the portfolio and peaked at "
            f"{fmt_pct(deploy['max_liquidbees_allocation'])}."
        )

    if nifty is not None:
        rows = []
        for candidate in ("static", "tactical", "tactical_drawdown"):
            other = _row(scoped, candidate, policy)
            if other is None:
                continue
            give_up = (nifty["cagr_twr"] - other["cagr_twr"]) * 100      # >0 = return sacrificed
            dd_saved = (other["max_drawdown_twr"] - nifty["max_drawdown_twr"]) * 100  # >0 = shallower
            ratio = give_up / dd_saved if abs(dd_saved) > 1e-9 else float("nan")
            verb = "cost" if give_up > 0 else "added"
            rows.append(
                f"<li><b>{html.escape(other['strategy_label'])}</b>: {verb} "
                f"{abs(give_up):.2f} pp of annual return and made the worst drawdown "
                f"{abs(dd_saved):.2f} pp {'shallower' if dd_saved > 0 else 'deeper'} — "
                f"{fmt_num(ratio)} pp of return given up per pp of drawdown removed "
                f"(final value {fmt_money(other['final_value'])} vs {fmt_money(nifty['final_value'])} "
                f"for 100% Nifty).</li>"
            )
        findings["return_sacrificed"] = (
            "Measured against a pure Nifty SIP over the same window (a positive ratio means return "
            "was traded away for calm; a negative one means the trade was free):<ul>"
            + "".join(rows) + "</ul>"
        )

    if robustness is not None and not robustness.empty:
        top = robustness.head(3)
        lines = []
        for _, row in top.iterrows():
            lines.append(
                f"<li><code>{html.escape(str(row['combo_id']))}</code> — mean rank "
                f"{fmt_num(row['mean_rank'], 1)} ± {fmt_num(row['rank_std'], 1)} across "
                f"{int(row['periods_tested'])} sub-periods (full-period rank "
                f"{fmt_num(row['full_period_rank'], 0)}); ladder {html.escape(str(row['ladder']))}, "
                f"{int(row['n_tranches'])} tranches, {fmt_num(row['rebalance_band_pp'], 0)}pp band, "
                f"base {fmt_pct(row['base_nifty'], 0)}/{fmt_pct(row['base_gold'], 0)}/"
                f"{fmt_pct(row['base_liquidbees'], 0)}.</li>"
            )
        best_full = robustness.sort_values("full_period_rank").iloc[0]
        gap = (
            "The single best full-period parameter set is also the most robust one."
            if best_full["combo_id"] == robustness.iloc[0]["combo_id"] else
            f"Note the gap between fitting and robustness: the best full-period set "
            f"(<code>{html.escape(str(best_full['combo_id']))}</code>) only ranks "
            f"{fmt_num(best_full['mean_rank'], 1)} on average across sub-periods, which is why it is "
            f"not the recommendation."
        )
        stable = []
        if factors is not None and not factors.empty:
            for factor in factors["factor"].unique():
                subset = factors[factors["factor"] == factor]
                spread = subset["mean_objective"].max() - subset["mean_objective"].min()
                best_level = subset.loc[subset["mean_objective"].idxmax(), "level"]
                stable.append(
                    f"<li><b>{html.escape(str(factor).replace('_', ' '))}</b>: best average level "
                    f"{fmt_num(best_level, 3)}, spread across levels {fmt_num(spread, 3)} "
                    f"{'(materially different)' if spread > 0.05 else '(essentially indistinguishable — the choice barely matters)'}.</li>"
                )
        findings["robust_parameters"] = (
            "Ranked by mean rank plus rank dispersion across every sub-period:<ul>"
            + "".join(lines) + "</ul><p>" + gap + "</p>"
            + ("<p>Marginal effect of each parameter, averaged over every other choice:</p><ul>"
               + "".join(stable) + "</ul>" if stable else "")
        )

    # ---- recommendation -----------------------------------------------------
    candidates = scoped[scoped["strategy"].isin(["nifty_sip", "static", "tactical", "tactical_drawdown"])]
    ranked = candidates.assign(
        rank_calmar=candidates["calmar"].rank(ascending=False),
        rank_sharpe=candidates["sharpe"].rank(ascending=False),
        rank_xirr=candidates["xirr"].rank(ascending=False),
    )
    ranked["blended"] = ranked[["rank_calmar", "rank_sharpe", "rank_xirr"]].mean(axis=1)
    pick = ranked.sort_values("blended").iloc[0]
    initial = float(cfg["backtest.initial_capital"])
    sip = float(cfg["backtest.monthly_sip"])
    findings["recommendation"] = (
        f"For a {fmt_money(initial)} portfolio with a {fmt_money(sip)} monthly SIP over this data, the "
        f"blended ranking on Calmar, Sharpe and XIRR points to "
        f"<b>{html.escape(pick['strategy_label'])}</b> under {policy} rebalancing: "
        f"{fmt_pct(pick['xirr'])} XIRR, {fmt_pct(pick['max_drawdown_twr'])} maximum drawdown, "
        f"Sharpe {fmt_num(pick['sharpe'])}, Calmar {fmt_num(pick['calmar'])}, ending at "
        f"{fmt_money(pick['final_value'])} on {fmt_money(pick['total_invested'])} invested."
    )
    return findings


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
_CSS = """
:root{--surface:#fcfcfb;--panel:#ffffff;--ink:#0b0b0b;--ink-2:#52514e;--muted:#7a7973;
--line:#e4e3df;--accent:#2a78d6;--warn:#e34948;--good:#1baf7a;--wash:#f5f4f1;}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--ink);
font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif;}
.wrap{max-width:1180px;margin:0 auto;padding:40px 24px 96px}
h1{font-size:32px;line-height:1.2;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:22px;margin:52px 0 14px;letter-spacing:-.01em;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:28px 0 8px;color:var(--ink)}
p,li{color:var(--ink-2)}
.sub{color:var(--muted);font-size:14px;margin:0 0 22px}
.banner{border-radius:10px;padding:16px 18px;margin:22px 0;border:1px solid var(--line);background:var(--wash)}
.banner.alert{border-color:var(--warn);background:#fdeceb}
.banner.alert strong{color:var(--warn)}
.banner.note{border-color:#cfe0f6;background:#eef4fd}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.tile .v{font-size:24px;font-weight:650;letter-spacing:-.02em;margin-top:4px;color:var(--ink)}
.tile .n{font-size:12px;color:var(--muted);margin-top:2px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:14px 0;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table.data{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
table.data th{position:sticky;top:0;background:var(--wash);color:var(--ink-2);text-align:right;
font-weight:600;padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
table.data td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;color:var(--ink-2)}
table.data td:first-child,table.data th:first-child{text-align:left;position:sticky;left:0;background:var(--panel)}
table.data th:first-child{background:var(--wash)}
table.data tr:last-child td{border-bottom:none}
figure{margin:20px 0;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
figure img{width:100%;height:auto;display:block;border-radius:6px}
figcaption{font-size:12.5px;color:var(--muted);margin-top:10px}
code{background:var(--wash);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:12.5px}
.finding{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:8px;padding:14px 18px;margin:14px 0}
.finding h3{margin:0 0 6px}
.muted{color:var(--muted)}
footer{margin-top:60px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:13px}
ul{padding-left:20px}
"""


def _exhausted_ladder_note(crash: pd.DataFrame, cfg: Config) -> str:
    """Flag corrections the ladder slept through because it was already spent.

    A tranche fires once per episode and only re-arms after Nifty recovers to
    within ``reset_recovery_drawdown`` of its peak.  A long, un-recovered decline
    can therefore consume the whole reserve before the *next* crash arrives —
    which is a property of the design worth naming, not hiding.
    """
    if crash.empty or "tranches_fired" not in crash.columns:
        return ""
    first_rung = min(cfg["strategy.drawdown_deployment.thresholds"])
    reset = cfg["strategy.drawdown_deployment.reset_recovery_drawdown"]

    deploying = crash[crash["strategy"] == "tactical_drawdown"] if "strategy" in crash.columns else crash
    if deploying.empty:
        return ""
    missed = deploying[(deploying["nifty_drawdown_in_window"] <= -first_rung)
                       & (deploying["tranches_fired"].fillna(0) == 0)]
    if missed.empty:
        return ""

    items = "".join(
        f"<li><b>{html.escape(str(row['crash']))}</b> — Nifty fell "
        f"{fmt_pct(row['nifty_drawdown_in_window'])} in the window and "
        f"{fmt_money(row['reserve_before_value'])} "
        f"({fmt_pct(row['reserve_before_weight'])} of the portfolio) sat in the reserve, but no "
        f"tranche fired.</li>"
        for _, row in missed.iterrows()
    )
    return (
        f'<div class="banner note"><strong>The ladder slept through '
        f'{len(missed)} correction{"s" if len(missed) > 1 else ""}.</strong><ul>{items}</ul>'
        f'<p>This is the tranche state machine behaving as configured, not a gap in the data. Each '
        f'rung fires once per <em>episode</em>, and an episode only ends when Nifty recovers to '
        f'within {fmt_pct(reset, 0)} of its peak. A long decline that never fully recovers can '
        f'therefore spend the entire reserve before the next crash arrives. If you want the reserve '
        f're-armed sooner, raise <code>reset_recovery_drawdown</code>; if you want it rationed '
        f'across episodes, use more tranches or a deeper first rung.</p></div>'
    )


def _tiles(pairs: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="tile"><div class="k">{html.escape(k)}</div>'
        f'<div class="v">{v}</div><div class="n">{html.escape(n)}</div></div>'
        for k, v, n in pairs
    )
    return f'<div class="grid">{cells}</div>'


def build_report(*, cfg: Config, bundle: DataBundle, results: dict[str, BacktestResult],
                 summary: pd.DataFrame, yearly: pd.DataFrame, crash: pd.DataFrame,
                 robustness: pd.DataFrame, factors: pd.DataFrame, liq_sensitivity: pd.DataFrame,
                 charts: dict[str, str], validation_text: str, policy: str,
                 runtime_seconds: float) -> str:
    findings = build_findings(summary, policy, robustness, factors, crash, cfg, bundle)
    scoped = summary[summary["policy"] == policy]
    default_run = results.get(f"tactical_drawdown__{policy}") or next(iter(results.values()))
    ma_label = default_run.meta.get("ma_label", "")

    synthetic = bundle.provenance == "synthetic-demo"
    banner = ""
    if synthetic:
        banner = (
            '<div class="banner alert"><strong>SYNTHETIC DEMONSTRATION DATA — NOT REAL MARKET '
            'PRICES.</strong><br>The Kaggle dataset could not be downloaded in this environment '
            '(kaggle.com was blocked by network policy), so the pipeline was exercised on a '
            'generated fixture. Every figure below is a test of the machinery, not a market result, '
            'and none of it should be used to make an investment decision. Drop the real Kaggle CSVs '
            'into <code>data/raw/</code> and re-run to replace all of it.</div>'
        )
    elif bundle.provenance == "local-unknown":
        banner = ('<div class="banner note">Data provenance could not be verified — no '
                  '<code>PROVENANCE.json</code> in the raw directory. Figures reflect whatever files '
                  'are present in <code>data/raw/</code>.</div>')

    proxy_banner = ""
    if bundle.liquidbees_is_proxy:
        rate = float(cfg["liquidbees.proxy_annual_return"])
        proxy_banner = (
            f'<div class="banner note"><strong>LiquidBees is a modelled assumption, not market data.'
            f'</strong> No LiquidBees series exists in the dataset, so the cash sleeve compounds at a '
            f'configurable <b>{rate:.2%} p.a.</b> (<code>liquidbees.proxy_annual_return</code>). '
            f'Sensitivity to that assumption is quantified in the LiquidBees section below.</div>'
        )

    ma_banner = ""
    if bundle.ma_is_approximation:
        ma_banner = (
            f'<div class="banner note"><strong>The 200-DMA is approximated.</strong> The price data is '
            f'<b>{bundle.frequency}</b>, not daily, so the tactical signal uses a '
            f'<b>{ma_label}</b>. Band boundaries therefore trigger on a coarser series than a true '
            f'200-day average would.</div>'
        )

    best = scoped.loc[scoped["final_value"].idxmax()]
    safest = scoped.loc[scoped["max_drawdown_twr"].idxmax()]
    tiles = _tiles([
        ("Backtest window", f"{scoped['start'].iloc[0]} → {scoped['end'].iloc[0]}",
         f"{int(scoped['months'].iloc[0])} monthly steps · {fmt_num(scoped['years'].iloc[0], 1)} years"),
        ("Invested", fmt_money(scoped["total_invested"].iloc[0]),
         f"{fmt_money(cfg['backtest.initial_capital'])} start + {fmt_money(cfg['backtest.monthly_sip'])}/mo"),
        ("Largest final value", fmt_money(best["final_value"]), str(best["strategy_label"])),
        ("Shallowest drawdown", fmt_pct(safest["max_drawdown_twr"]), str(safest["strategy_label"])),
        ("Data frequency", bundle.frequency, ma_label),
        ("LiquidBees", "proxy" if bundle.liquidbees_is_proxy else "market data",
         f"{float(cfg['liquidbees.proxy_annual_return']):.2%} p.a." if bundle.liquidbees_is_proxy else
         bundle.series_reports[LIQUIDBEES].source_file),
    ])

    summary_cols = ["strategy_label", "policy", "total_invested", "final_value", "absolute_profit",
                    "cagr_twr", "xirr", "volatility_annual", "max_drawdown_twr", "sharpe", "sortino",
                    "calmar", "best_year", "worst_year", "winning_months", "losing_months",
                    "nifty_purchases", "gold_purchases", "avg_liquidbees_allocation",
                    "max_liquidbees_allocation", "max_nifty_allocation", "max_gold_allocation",
                    "cash_deployed_in_crashes", "total_costs"]
    summary_cols = [c for c in summary_cols if c in summary.columns]

    crash_cols = ["crash", "strategy", "status", "nifty_drawdown_in_window",
                  "portfolio_drawdown_in_window", "portfolio_return_in_window",
                  "reserve_before_value", "reserve_before_weight", "reserve_deployed",
                  "reserve_deployed_pct", "tranches_fired"]
    crash_cols = [c for c in crash_cols if c in crash.columns]
    crash_default = crash[crash["policy"] == policy] if "policy" in crash.columns else crash

    robust_cols = ["combo_id", "first_threshold", "n_tranches", "rebalance_band_pp", "base_nifty",
                   "base_gold", "mean_rank", "rank_std", "robust_score", "worst_rank",
                   "mean_objective", "mean_cagr", "mean_max_drawdown", "mean_sharpe",
                   "full_period_rank"]
    robust_cols = [c for c in robust_cols if c in (robustness.columns if robustness is not None else [])]

    finding_blocks = [
        ("Which strategy performed best?", findings.get("best_overall", "")),
        ("Which strategy had the lowest drawdown?", findings.get("lowest_drawdown", "")),
        ("Did tactical allocation actually improve risk-adjusted returns?", findings.get("tactical_worth_it", "")),
        ("Was keeping a LiquidBees reserve beneficial?", findings.get("reserve_worth_it", "")),
        ("How much return was sacrificed for lower drawdown?", findings.get("return_sacrificed", "")),
        ("Which parameters appear robust?", findings.get("robust_parameters", "")),
        (f"What would you recommend for a {fmt_money(cfg['backtest.initial_capital'])} portfolio "
         f"with a {fmt_money(cfg['backtest.monthly_sip'])} monthly SIP?", findings.get("recommendation", "")),
    ]
    findings_html = "".join(
        f'<div class="finding"><h3>{html.escape(title)}</h3><p>{body}</p></div>'
        for title, body in finding_blocks if body
    )

    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts: list[str] = []
    add = parts.append

    add(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Indian ETF Tactical Allocation Backtest</title><style>{_CSS}</style></head><body><div class="wrap">""")

    add("<h1>Indian ETF Tactical Allocation Backtest</h1>")
    add(f'<p class="sub">Nifty · Gold · LiquidBees — {fmt_money(cfg["backtest.initial_capital"])} '
        f'starting capital, {fmt_money(cfg["backtest.monthly_sip"])} monthly SIP · '
        f'generated {generated} · {fmt_num(runtime_seconds, 1)}s runtime</p>')
    add(banner)
    add(proxy_banner)
    add(ma_banner)
    add(tiles)

    add("<h2>Findings</h2>")
    add(findings_html)

    add("<h2>Strategy comparison</h2>")
    add(f'<p>All strategies below run on identical data, identical execution dates '
        f'(<code>{cfg["backtest.sip_timing"]}</code>), identical costs '
        f'({fmt_num(cfg["costs.transaction_bps"], 1)} bps transaction + '
        f'{fmt_num(cfg["costs.slippage_bps"], 1)} bps slippage per side, plus each ETF\'s expense '
        f'ratio) and the <code>{policy}</code> rebalancing policy.</p>')
    add('<div class="scroll">' + frame_to_html(scoped[summary_cols]) + "</div>")
    add(_img(charts.get("strategy_comparison", ""), cfg, "Strategy comparison: final value, CAGR and maximum drawdown"))
    add(_img(charts.get("portfolio_growth", ""), cfg, "Portfolio value over time against cumulative amount invested"))
    add(_img(charts.get("drawdown", ""), cfg, "Time-weighted drawdown by strategy"))
    add(_img(charts.get("rolling_cagr", ""), cfg, f"Rolling {cfg['metrics.rolling_cagr_years']}-year CAGR"))
    add(_img(charts.get("rolling_drawdown", ""), cfg, "Rolling 12-month drawdown"))

    add("<h2>Rebalancing policies</h2>")
    add("<p>Monthly, quarterly and threshold-band rebalancing, run across every strategy. "
        f"The threshold policy rebalances only when an asset drifts more than "
        f"<b>{fmt_num(cfg['rebalancing.threshold_band_pp'], 0)} percentage points</b> from its target.</p>")
    pivot_cols = ["strategy_label", "policy", "final_value", "xirr", "cagr_twr",
                  "max_drawdown_twr", "sharpe", "calmar", "n_rebalances", "total_costs"]
    pivot_cols = [c for c in pivot_cols if c in summary.columns]
    add('<div class="scroll">' + frame_to_html(summary[pivot_cols].sort_values(
        ["strategy_label", "policy"])) + "</div>")

    add("<h2>Allocation behaviour</h2>")
    add(_img(charts.get("nifty_allocation", ""), cfg, "Nifty allocation over time"))
    add(_img(charts.get("gold_allocation", ""), cfg, "Gold allocation over time"))
    add(_img(charts.get("liquidbees_allocation", ""), cfg, "LiquidBees allocation over time"))
    add(_img(charts.get("allocation_mix", ""), cfg, "Full allocation mix for the tactical + deployment strategy"))
    add(_img(charts.get("sip_deployment", ""), cfg, "How each month's SIP contribution was split"))

    add("<h2>Crash analysis</h2>")
    add("<p>For each correction: the reserve available on the last execution date "
        "<em>before</em> the window opened, and how much of it the tranche ladder actually released "
        "inside it. Windows outside the data range are marked UNAVAILABLE rather than estimated. "
        "<em>reserve deployed pct</em> can exceed 100% in a long window, because the monthly SIP "
        "keeps refilling the sleeve while the ladder is draining it.</p>")
    add('<div class="scroll">' + frame_to_html(crash_default[crash_cols]) + "</div>")
    add(_exhausted_ladder_note(crash_default, cfg))
    add(_img(charts.get("deployment_events", ""), cfg, "Reserve tranches deployed against the Nifty, and the reserve balance"))

    add("<h2>Yearly performance</h2>")
    add("<p>Calendar-year time-weighted returns. The first and last rows are partial years "
        "where the data starts or ends mid-year — they are not annualised.</p>")
    yearly_display = (yearly * 100).round(2)
    yearly_display.columns = [c.replace("__", " · ") for c in yearly_display.columns]
    add('<div class="scroll">' + yearly_display.to_html(border=0, classes="data", na_rep="n/a") + "</div>")

    add("<h2>Parameter sensitivity and robustness</h2>")
    if robustness is None or robustness.empty:
        add('<p class="muted">Sensitivity analysis was disabled for this run '
            '(<code>sensitivity.run: false</code>).</p>')
    else:
        add(f"<p>Every combination of first drawdown threshold, tranche count, rebalance band and "
            f"base allocation was re-run inside each sub-period and ranked there. "
            f"<code>robust_score = mean_rank + rank_std</code>, so a low score means a set that is "
            f"both good on average and stable — deliberately not the single best backtest. "
            f"Objective: <b>{cfg['sensitivity.robustness.objective']}</b>.</p>")
        add('<div class="scroll">' + frame_to_html(robustness[robust_cols].head(20)) + "</div>")
        add(_img(charts.get("sensitivity", ""), cfg, "Mean rank versus rank stability across sub-periods"))
        add("<h3>Marginal effect of each parameter</h3>")
        add('<div class="scroll">' + frame_to_html(factors) + "</div>")

    if liq_sensitivity is not None and not liq_sensitivity.empty:
        add("<h2>Sensitivity to the LiquidBees assumption</h2>")
        add("<p>The cash sleeve's return is an assumption, so here is what the conclusions look like "
            "across the plausible range.</p>")
        cols = [c for c in ["liquidbees_proxy_rate", "strategy_label", "final_value", "xirr",
                            "cagr_twr", "max_drawdown_twr", "sharpe", "calmar"]
                if c in liq_sensitivity.columns]
        add('<div class="scroll">' + frame_to_html(liq_sensitivity[cols]) + "</div>")

    add("<h2>Data and method</h2>")
    add(_img(charts.get("price_history", ""), cfg, "Input price series, rebased to 100"))
    add("<h3>Method</h3>")
    add(f"""<ul>
<li><b>No look-ahead.</b> The signal for an execution date is computed from bars strictly earlier
than it (<code>signals.lag_bars = {cfg['signals.lag_bars']}</code>); the trade prints at the
execution date's price. Every signal row records the exact source bar it used, and
<code>tests/test_lookahead.py</code> asserts that mutating future prices leaves earlier signals
unchanged.</li>
<li><b>Execution.</b> One trade date per month, taken from the observed price calendar
(<code>{cfg['backtest.sip_timing']}</code>) — never a calendar date the market did not print.</li>
<li><b>Costs.</b> {fmt_num(cfg['costs.transaction_bps'], 1)} bps transaction + {fmt_num(cfg['costs.slippage_bps'], 1)} bps
slippage on every rupee traded, plus each ETF's annual expense ratio accrued against units held.
Costs shrink the investable pot, which shrinks the trades — the engine solves that fixed point
rather than ignoring it.</li>
<li><b>Constraints.</b> Weights are non-negative and sum to one: no leverage, no short selling.</li>
<li><b>Return measures.</b> Risk metrics use the time-weighted index (contributions removed) so
they measure the strategy rather than the contribution schedule; XIRR reports what the actual
cashflows earned.</li>
<li><b>Missing data.</b> Non-positive and non-numeric prices are dropped, duplicate dates keep the
last observation, and gaps are forward-filled at most
<code>{cfg['data.max_forward_fill']}</code> observations — a longer hole truncates the series
instead of being papered over.</li>
</ul>""")
    add("<h3>Pre-flight data validation</h3>")
    add(f"<pre style='overflow-x:auto;background:var(--wash);border:1px solid var(--line);"
        f"border-radius:8px;padding:14px;font-size:12px;color:var(--ink-2)'>"
        f"{html.escape(validation_text)}</pre>")

    add("<h2>Caveats</h2>")
    caveats = ["<li>Backtests describe one realised path of history. They are not forecasts, and "
               "parameter sets chosen on past data can fail on future data.</li>",
               "<li>Index levels are used as ETF proxies: real ETFs carry tracking error, and Indian "
               "gold ETFs price against domestic gold including import duty, which an index series "
               "may not capture.</li>",
               "<li>Taxes are not modelled. Indian equity STCG/LTCG and the taxation of gold and "
               "debt ETFs would materially reduce the value of high-turnover rebalancing.</li>",
               "<li>Dividends are included only to the extent the source series is total-return; a "
               "price-return index understates the Nifty's realised return.</li>"]
    if bundle.liquidbees_is_proxy:
        caveats.append("<li>The LiquidBees sleeve is a modelled constant-rate assumption. Real "
                       "overnight rates moved a great deal over this period, and a constant rate "
                       "understates both the good and the bad years for cash.</li>")
    if bundle.ma_is_approximation:
        caveats.append("<li>The 200-DMA is approximated on non-daily data, so band crossings happen "
                       "later and less often than they would on daily prices.</li>")
    if synthetic:
        caveats.append("<li><b>The underlying prices are synthetic.</b> No conclusion here says "
                       "anything about the actual Indian market.</li>")
    add("<ul>" + "".join(caveats) + "</ul>")

    add(f"<footer>Generated by <code>backtest.py</code> from <code>config.yaml</code>. "
        f"Provenance: {html.escape(bundle.provenance)}. "
        f"Reproduce with <code>python backtest.py --config config.yaml</code>.</footer>")
    add("</div></body></html>")
    return "".join(parts)


def write_report(html_text: str, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html_text)
    return path
