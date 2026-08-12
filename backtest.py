#!/usr/bin/env python3
"""Indian ETF tactical allocation backtest — command-line entry point.

    python backtest.py                       # full run from config.yaml
    python backtest.py --download            # fetch the Kaggle dataset first
    python backtest.py --make-synthetic-fixture   # labelled fixture, pipeline testing only
    python backtest.py --start 2010-01-01 --end 2020-12-31 --monthly-sip 50000
    python backtest.py --no-sensitivity      # skip the parameter sweep (much faster)

Outputs land in ``results/`` (CSVs + the HTML report) and ``charts/`` (PNGs).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from etfbacktest.config import ASSETS, LIQUIDBEES, NIFTY, load_config  # noqa: E402
from etfbacktest.crash import crash_analysis_all  # noqa: E402
from etfbacktest.dataio import load_data, validation_frames, validation_report_text  # noqa: E402
from etfbacktest.engine import run_matrix  # noqa: E402
from etfbacktest.metrics import (comparison_table, drawdown_table, summarise,  # noqa: E402
                                 yearly_table)
from etfbacktest.plots import generate_all_charts  # noqa: E402
from etfbacktest.report import build_report, write_report  # noqa: E402
from etfbacktest.sensitivity import liquidbees_rate_sensitivity, run_sensitivity  # noqa: E402
from etfbacktest.strategies import build_strategies  # noqa: E402
from etfbacktest.synthetic import generate_fixture  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--start", default=None, help="backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="backtest end date (YYYY-MM-DD)")
    parser.add_argument("--initial-capital", type=float, default=None)
    parser.add_argument("--monthly-sip", type=float, default=None)
    parser.add_argument("--sip-timing", choices=["month_end", "month_begin"], default=None)
    parser.add_argument("--policies", default=None,
                        help="comma-separated rebalancing policies (monthly,quarterly,threshold,none)")
    parser.add_argument("--liquidbees-rate", type=float, default=None,
                        help="override the LiquidBees proxy annual return, e.g. 0.04")
    parser.add_argument("--no-sensitivity", action="store_true", help="skip the parameter sweep")
    parser.add_argument("--download", action="store_true", help="download the Kaggle dataset first")
    parser.add_argument("--make-synthetic-fixture", action="store_true",
                        help="write a clearly-labelled synthetic dataset (pipeline testing only)")
    parser.add_argument("--validate-only", action="store_true",
                        help="print the data validation report and exit")
    return parser.parse_args(argv)


def download_kaggle(cfg) -> None:
    """Fetch and unzip the dataset with the Kaggle CLI."""
    dataset = cfg["data.kaggle_dataset"]
    raw_dir = cfg.abspath("data.raw_dir")
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Downloading {dataset} into {raw_dir} ...")
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", raw_dir, "--unzip"],
                       check=True)
    except FileNotFoundError:
        raise SystemExit("The `kaggle` CLI is not installed. `pip install kaggle`, then put your "
                         "API token at ~/.kaggle/kaggle.json.")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Kaggle download failed (exit {exc.returncode}).\n"
            f"Common causes: no API token at ~/.kaggle/kaggle.json, or kaggle.com is unreachable "
            f"from this network.\nWorkaround: download the dataset in a browser and unzip it into "
            f"{raw_dir} — file and column detection is name-agnostic."
        )
    with open(os.path.join(raw_dir, "PROVENANCE.json"), "w", encoding="utf-8") as fh:
        fh.write(f'{{"source": "kaggle", "detail": "kaggle datasets download -d {dataset}"}}\n')


def _write(frame: pd.DataFrame, path: str, index: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=index)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    overrides: dict = {}
    if args.start:
        overrides["backtest.start"] = args.start
    if args.end:
        overrides["backtest.end"] = args.end
    if args.initial_capital is not None:
        overrides["backtest.initial_capital"] = args.initial_capital
    if args.monthly_sip is not None:
        overrides["backtest.monthly_sip"] = args.monthly_sip
    if args.sip_timing:
        overrides["backtest.sip_timing"] = args.sip_timing
    if args.liquidbees_rate is not None:
        overrides["liquidbees.proxy_annual_return"] = args.liquidbees_rate
    if args.no_sensitivity:
        overrides["sensitivity.run"] = False
    cfg = load_config(args.config, overrides)

    policies = ([p.strip() for p in args.policies.split(",")] if args.policies
                else list(cfg["rebalancing.policies"]))
    default_policy = cfg["rebalancing.default_policy"]
    if default_policy not in policies:
        policies.append(default_policy)

    if args.make_synthetic_fixture:
        raw_dir = cfg.abspath("data.raw_dir")
        print("=" * 78)
        print("WRITING SYNTHETIC FIXTURE — this is NOT market data.")
        print("Use it only to exercise the pipeline; replace it with the real Kaggle dataset")
        print("before drawing any conclusion.")
        print("=" * 78)
        for path in generate_fixture(raw_dir):
            print(f"  wrote {os.path.relpath(path, os.path.dirname(os.path.abspath(__file__)))}")
        print()

    if args.download:
        download_kaggle(cfg)

    # ---------------------------------------------------------------- data ---
    bundle = load_data(cfg)
    validation_text = validation_report_text(bundle, cfg)
    print(validation_text)

    results_dir = cfg.abspath("output.results_dir")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "data_validation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(validation_text + "\n")
    for name, frame in validation_frames(bundle).items():
        _write(frame, os.path.join(results_dir, f"{name}.csv"))
    _write(bundle.prices, os.path.join(results_dir, "aligned_prices.csv"), index=True)

    if args.validate_only:
        print("\n--validate-only: stopping before the backtest.")
        return 0

    # ------------------------------------------------------------ backtests ---
    print(f"\nRunning strategies x policies ({policies}) ...")
    strategies = build_strategies(cfg)
    results = run_matrix(bundle, cfg, strategies, policies)
    print(f"  {len(results)} runs completed")

    summary = comparison_table(results, cfg)
    _write(summary, os.path.join(results_dir, "strategy_comparison.csv"))

    yearly = yearly_table(results)
    _write(yearly, os.path.join(results_dir, "yearly_performance.csv"), index=True)

    drawdowns = drawdown_table(results)
    _write(drawdowns, os.path.join(results_dir, "drawdowns.csv"), index=True)

    values = pd.DataFrame({name: r.monthly["value_post"] for name, r in results.items()})
    values.index.name = "date"
    _write(values, os.path.join(results_dir, "monthly_portfolio_value.csv"), index=True)

    contributions = pd.DataFrame({name: r.monthly["contribution"] for name, r in results.items()})
    contributions.index.name = "date"
    contributions["cumulative_invested"] = next(iter(results.values())).monthly["cumulative_invested"]
    _write(contributions, os.path.join(results_dir, "monthly_contributions.csv"), index=True)

    allocation_rows = []
    for name, result in results.items():
        for asset in ASSETS:
            block = pd.DataFrame({
                "date": result.monthly.index,
                "run": name,
                "strategy": result.strategy_key,
                "policy": result.policy,
                "asset": asset,
                "weight": result.monthly[f"weight_{asset}"].to_numpy(),
                "target_weight": result.monthly[f"target_weight_{asset}"].to_numpy(),
                "value": result.monthly[f"value_{asset}"].to_numpy(),
                "units": result.monthly[f"units_{asset}"].to_numpy(),
                "price": result.monthly[f"price_{asset}"].to_numpy(),
            })
            allocation_rows.append(block)
    _write(pd.concat(allocation_rows, ignore_index=True),
           os.path.join(results_dir, "asset_allocation.csv"))

    transactions = []
    for name, result in results.items():
        if result.trades.empty:
            continue
        block = result.trades.copy()
        block.insert(0, "run", name)
        transactions.append(block)
    _write(pd.concat(transactions, ignore_index=True) if transactions else pd.DataFrame(),
           os.path.join(results_dir, "transactions.csv"))

    first = next(iter(results.values()))
    signals_out = first.signals.copy()
    signals_out["ma_is_approximation"] = bundle.ma_is_approximation
    _write(signals_out, os.path.join(results_dir, "signals.csv"), index=True)

    deployments = []
    for name, result in results.items():
        if result.deployments.empty:
            continue
        block = result.deployments.copy()
        block.insert(0, "run", name)
        deployments.append(block)
    _write(pd.concat(deployments, ignore_index=True) if deployments else pd.DataFrame(
        columns=["run", "date", "threshold", "tranche_index", "fraction", "amount",
                 "reserve_before", "nifty_drawdown"]),
        os.path.join(results_dir, "deployments.csv"))

    crash = crash_analysis_all(results, bundle, cfg)
    _write(crash, os.path.join(results_dir, "crash_analysis.csv"))

    detail_dir = os.path.join(results_dir, "detail")
    for name, result in results.items():
        _write(result.monthly, os.path.join(detail_dir, f"{name}.csv"), index=True)

    # ---------------------------------------------------------- sensitivity ---
    robustness = pd.DataFrame()
    factors = pd.DataFrame()
    if cfg["sensitivity.run"]:
        print("\nRunning parameter sensitivity and robustness analysis ...")
        sweep = run_sensitivity(bundle, cfg, progress=print)
        for name, frame in sweep.items():
            _write(frame, os.path.join(results_dir, f"{name}.csv"))
        robustness = sweep["sensitivity_robustness"]
        factors = sweep["sensitivity_by_factor"]
        print(f"  wrote {len(sweep['sensitivity_detail'])} sensitivity rows")
    else:
        print("\nSkipping parameter sensitivity (sensitivity.run = false).")

    liq_sensitivity = pd.DataFrame()
    if bundle.liquidbees_is_proxy:
        print("Testing sensitivity to the LiquidBees proxy assumption ...")
        liq_sensitivity = liquidbees_rate_sensitivity(load_data, cfg, policy=default_policy)
        _write(liq_sensitivity, os.path.join(results_dir, "sensitivity_liquidbees_rate.csv"))

    # --------------------------------------------------------------- output ---
    print("\nRendering charts ...")
    default_results = {k: v for k, v in results.items() if v.policy == default_policy}
    keyed = {v.strategy_key: v for v in default_results.values()}
    charts = generate_all_charts(keyed, summary[summary["policy"] == default_policy],
                                 robustness, bundle.prices, cfg, bundle.provenance)
    for name, path in charts.items():
        print(f"  {name}: {os.path.relpath(path)}")

    print("\nBuilding HTML report ...")
    html_text = build_report(
        cfg=cfg, bundle=bundle, results=keyed, summary=summary, yearly=yearly, crash=crash,
        robustness=robustness, factors=factors, liq_sensitivity=liq_sensitivity, charts=charts,
        validation_text=validation_text, policy=default_policy,
        runtime_seconds=time.time() - started,
    )
    report_path = write_report(html_text, cfg.abspath("output.html_report"))

    print("\n" + "=" * 78)
    print("HEADLINE (default policy: %s)" % default_policy)
    print("=" * 78)
    scoped = summary[summary["policy"] == default_policy]
    header = f"{'strategy':<44}{'final value':>16}{'XIRR':>9}{'max DD':>9}{'Sharpe':>8}{'Calmar':>8}"
    print(header)
    for _, row in scoped.sort_values("final_value", ascending=False).iterrows():
        print(f"{row['strategy_label'][:43]:<44}{row['final_value']:>16,.0f}"
              f"{row['xirr'] * 100:>8.2f}%{row['max_drawdown_twr'] * 100:>8.2f}%"
              f"{row['sharpe']:>8.2f}{row['calmar']:>8.2f}")
    print("=" * 78)
    if bundle.provenance == "synthetic-demo":
        print("REMINDER: this run used SYNTHETIC data. The numbers above test the pipeline,")
        print("not the market. Replace data/raw/ with the real Kaggle dataset and re-run.")
        print("=" * 78)
    print(f"\nReport : {report_path}")
    print(f"CSVs   : {results_dir}")
    print(f"Charts : {cfg.abspath('output.charts_dir')}")
    print(f"Runtime: {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
