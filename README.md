# Indian ETF Tactical Allocation Backtest

A backtester for a monthly-SIP tactical allocation strategy across **Nifty**, **Gold** and a
**LiquidBees / cash** sleeve, built around the Kaggle dataset
[`vivek468/sip-dataset-nifty-banknifty-gold-and-silver`](https://www.kaggle.com/datasets/vivek468/sip-dataset-nifty-banknifty-gold-and-silver).

Starting capital and SIP amount are configurable; the defaults are **₹5,00,000** and
**₹25,000/month**. Everything is driven by `config.yaml` — no strategy parameter is hard-coded
in the source.

---

## ⚠️ Read this before trusting any number in `results/`

The committed run in `results/` was produced from a **synthetic fixture, not market data**.
`kaggle.com` was unreachable from the machine this was built on (blocked by network policy —
`CONNECT tunnel failed, 403`), as were every fallback price source (Yahoo Finance, so `yfinance`
cannot fetch either; stooq; NSE; FRED). Rather than invent numbers and present them as the Indian
market, the project ships a clearly-labelled fixture generator so the pipeline can be run,
reviewed and tested end-to-end.

Every artefact from a synthetic run is stamped: files are named `SYNTHETIC_*`, `data/raw/PROVENANCE.json`
records the source, charts carry a `SYNTHETIC DEMO DATA` watermark, and the HTML report opens with a
red banner. **No conclusion in that report says anything about the actual Indian market.**

To get real results:

```bash
# Option A — Kaggle API (needs ~/.kaggle/kaggle.json)
rm -f data/raw/*                 # clear the synthetic fixture first
python backtest.py --download

# Option B — download the dataset in a browser and unzip it into data/raw/
#            Filenames do not matter; detection is name-agnostic.
python backtest.py
```

Everything else — detection, cleaning, signals, the engine, metrics, crash analysis, the sweep,
the charts and the report — runs unchanged on the real files.

---

## Quick start

```bash
pip install -r requirements.txt

python backtest.py --make-synthetic-fixture   # only if you have no real data yet
python backtest.py                            # full run: backtests + sweep + charts + report
open results/backtest_report.html
```

Useful flags:

```bash
python backtest.py --validate-only                       # print the data validation report and stop
python backtest.py --no-sensitivity                      # skip the parameter sweep (~15s vs ~4min)
python backtest.py --start 2010-01-01 --end 2020-12-31   # custom window
python backtest.py --initial-capital 1000000 --monthly-sip 50000
python backtest.py --sip-timing month_begin              # default is month_end
python backtest.py --policies monthly,quarterly,threshold
python backtest.py --liquidbees-rate 0.04                # stress the cash-sleeve assumption
pytest                                                   # 136 unit tests
```

---

## What it does

### Data handling

The loader **never assumes a filename or a column name**. It opens every table under `data/raw/`,
infers the date column, and classifies each numeric column into an asset by keyword-scoring the
column name first and the filename second:

- `Bank Nifty` / `NIFTY BANK` / `BNF` → BankNifty (tested explicitly — the one misdetection that
  would silently corrupt the whole study)
- `Nifty 50` / `NIFTY` / `^NSEI` → Nifty
- `Gold` / `GOLDBEES` / `XAU` → Gold, `Silver` / `XAG` → Silver, `Liquid*` → LiquidBees
- `Adj Close` beats `Close` beats `Price` (`data.price_column_priority`); `Volume`, `Turnover`,
  `% Change` and friends are never treated as prices

Cleaning is conservative and reported rather than silent: non-numeric and non-positive prices are
dropped, duplicate dates keep the last observation, and gaps are forward-filled at most
`data.max_forward_fill` observations — a longer hole truncates the series instead of being papered
over. Series are then aligned and clipped to the span where every required asset is observed.

Before any backtest runs, the pre-flight report prints filenames, every detected column, date
ranges, observation counts, missing values, duplicate dates, which file/column became Nifty and
Gold, and whether LiquidBees exists at all. It is echoed to
`results/data_validation_report.txt` and `results/data_validation_*.csv`.

### The LiquidBees proxy

The Kaggle dataset has no LiquidBees series. If none is detected, the cash sleeve becomes a
**total-return index compounding at a configurable rate** (`liquidbees.proxy_annual_return`,
default **3.5% p.a.**, inside the 3–4% band). This is an assumption, kept structurally separate
from market data: it is flagged in the validation report, in `data_validation_series.csv`
(`is_proxy_assumption`), in the HTML banner, and it is re-run at 3% / 3.5% / 4% in
`results/sensitivity_liquidbees_rate.csv` so its effect on the conclusions is visible rather than
asserted.

`liquidbees.mode` is `proxy` (always model it), `data` (require a real series; fail loudly if
absent) or `auto` (use real data when present).

Note that the proxy rate is a **net** return, which is why `costs.expense_ratio_annual.LIQUIDBEES`
defaults to 0 — charging a TER on top would double-count the fee.

### The 200-DMA signal

With daily data the signal is a true 200-day moving average. If the dataset is monthly, the engine
uses a **10-month moving average (~200 trading days) and says so** — in the validation report, in
`signals.csv` (`ma_is_approximation`), and in a banner in the HTML report. It never silently calls
a monthly average a 200-DMA.

### No look-ahead, structurally

For an execution date, the signal is computed from bars **strictly earlier** than it
(`signals.lag_bars`, default 1 — yesterday's close decides, today's close fills). Every signal row
records the exact `signal_date` it used. `tests/test_lookahead.py` proves it by mutation: change
prices after a cut-off by 3×, and every signal, target weight, unit count, portfolio value and
deployment event at or before that cut-off must be bit-for-bit identical.

### Strategies

| # | Strategy | Allocation |
|---|----------|-----------|
| 1 | Nifty SIP | 100% Nifty |
| 2 | Static | 50% Nifty / 20% Gold / 30% LiquidBees |
| 3 | Tactical | Nifty weight from distance to the 200-DMA; remainder split Gold:LiquidBees in the base 20:30 ratio |
| 4 | Tactical + drawdown deployment | Strategy 3, plus a reserve released in tranches as Nifty's drawdown deepens |

Benchmarks: 100% Nifty, 100% Gold, 50/50 Nifty+Gold, plus strategies 2–4.

Tactical bands (`strategy.tactical_bands`, fully editable):

| Distance from 200-DMA | Nifty weight |
|---|---|
| > +10% | 30% |
| +5% to +10% | 40% |
| −5% to +5% | 50% |
| −5% to −10% | 60% |
| −10% to −15% | 70% |
| < −15% | 80% |

Deployment ladder (`strategy.drawdown_deployment`): at −10%, −12.5%, −15%, −20% and −25% Nifty
drawdown, each rung releases 20% of the reserve **measured when the episode started**
(`tranche_base: episode_start` — "divide the emergency capital into 5 tranches"; switch to
`current` for 20% of whatever remains). A tranche fires once per episode; the ladder re-arms only
after Nifty recovers to within `reset_recovery_drawdown` of its peak, so a choppy market cannot
re-fire the same tranche every month.

### Rebalancing

`monthly`, `quarterly` (calendar quarter-ends), `threshold` (only when an asset deviates more than
`rebalancing.threshold_band_pp` — default 10 pp — from target) and `none`. All strategies are run
under all configured policies. Between rebalances only the new SIP money is deployed, at target
weights, buy-only.

### Costs and constraints

`costs.transaction_bps` (10) + `costs.slippage_bps` (5) per side on every rupee traded, overridable
per asset, plus each ETF's annual expense ratio accrued continuously against units. Costs shrink
the investable pot, which shrinks the trades, which shrinks the costs — the engine solves that
fixed point instead of ignoring it. Weights are non-negative and sum to one: **no leverage, no
short selling**, enforced and unit-tested.

### Metrics

Two return notions are kept apart, because a SIP backtest makes them easy to conflate:

- **Time-weighted (TWR)** — contributions removed. Volatility, drawdown, Sharpe, Sortino and Calmar
  are computed on this, so they measure the strategy rather than the shape of the contribution
  schedule.
- **XIRR** — money-weighted; what the actual cashflows earned. This is what a saver feels.

Also reported: total invested, final value, absolute profit, CAGR, annualised volatility, max
drawdown (TWR *and* raw portfolio value, labelled), best/worst calendar year, winning/losing months,
Nifty and Gold purchase counts, average and maximum LiquidBees allocation, maximum Nifty and Gold
allocation, turnover, total costs, and cash deployed during the analysed corrections.

### Crash analysis

2008, 2011, 2015–16, 2020 COVID, 2022 and 2024–25 (`crash_windows`). For each: Nifty's drawdown in
the window, the portfolio's return and drawdown, **the reserve available on the last execution date
before the window opened**, how much of it was deployed, and how many tranches fired. Windows
outside the data range are marked `UNAVAILABLE` — never estimated.

### Parameter sensitivity — robustness, not maximisation

The sweep is a full factorial over drawdown thresholds (5/10/15/20% first rung), tranche counts
(3/4/5/6), rebalance bands (5/10/15 pp) and six Nifty/Gold base allocations — 288 combinations.
Each is re-run inside **every sub-period** (halves, thirds and rolling 5-year windows) and ranked
*within* each one. The headline ranking is

```
robust_score = mean_rank + rank_std
```

so what surfaces is the set that is both good on average and stable across periods, not the one
that fits the full history best. The report explicitly prints the gap between the best full-period
set and the most robust one, plus the marginal effect of each parameter averaged over every other
choice — the honest way to see whether a knob matters at all.

---

## Output

```
results/
  backtest_report.html            # the report: tables, charts, generated findings
  strategy_comparison.csv         # every strategy x policy, all metrics
  monthly_portfolio_value.csv     # month-end value per run
  monthly_contributions.csv       # contributions + cumulative invested
  asset_allocation.csv            # long: date, run, asset, weight, target, value, units, price
  transactions.csv                # every trade: date, asset, side, notional, price, units, cost
  signals.csv                     # signal_date, price, MA, dist_pct, peak, drawdown per month
  drawdowns.csv                   # TWR drawdown series per run
  yearly_performance.csv          # calendar-year TWR per run
  crash_analysis.csv              # per crash window x run
  deployments.csv                 # every tranche fired
  sensitivity_detail.csv          # every combination x sub-period
  sensitivity_full_period.csv     # full-period ranking
  sensitivity_robustness.csv      # mean rank, rank std, robust_score
  sensitivity_by_factor.csv       # marginal effect of each parameter
  sensitivity_liquidbees_rate.csv # sensitivity to the cash-sleeve assumption
  data_validation_*.csv/.txt      # the pre-flight report
  aligned_prices.csv              # the cleaned price panel actually used
  detail/<run>_monthly.csv        # full per-month state for every run
charts/
  00_price_history · 01_portfolio_growth · 02_drawdown · 03_nifty_allocation
  04_gold_allocation · 05_liquidbees_allocation · 06_allocation_mix · 07_sip_deployment
  08_strategy_comparison · 09_rolling_cagr · 10_rolling_drawdown · 11_deployment_events
  12_parameter_robustness
```

---

## Layout

```
backtest.py                 CLI entry point / orchestration
config.yaml                 every tunable parameter
config.py                   programmatic front door to config.yaml
src/etfbacktest/
  config.py                 loading, validation, dotted access, derive()
  dataio.py                 discovery, detection, cleaning, validation report
  schedule.py               monthly execution calendar
  signals.py                point-in-time 200-DMA distance and drawdown
  strategies.py             allocation policies + tranche state machine
  engine.py                 the monthly simulation loop
  metrics.py                CAGR, XIRR, Sharpe, Sortino, Calmar, drawdowns
  crash.py                  per-correction reserve availability and deployment
  sensitivity.py            sweeps and cross-period robustness ranking
  plots.py                  charts
  report.py                 HTML report
  synthetic.py              labelled fixture generator (pipeline testing only)
tests/                      136 tests: allocation, drawdown/metrics, SIP/costs,
                            look-ahead, data detection
```

### Extending it

- **New strategy**: add a `Strategy` in `strategies.py::build_strategies`. `kind="fixed"` takes
  static weights; `kind="tactical"` gets the signal row. Nothing else changes.
- **New signal**: add a column in `signals.py::compute_signals`, reading only `prices.iloc[:src+1]`
  where `src = pos - lag`. The look-ahead tests will hold you to it.
- **New metric**: add it to `metrics.py::summarise`; it flows into the comparison CSV, the
  sensitivity sweep and the report automatically.
- **New cost model**: `engine.py::_cost_rates` and `_turnover_cost`.

---

## Known limitations

- Backtests describe one realised path of history. They are not forecasts, and parameters chosen
  on past data can fail on future data — which is exactly why the sweep reports robustness across
  sub-periods instead of a single winner.
- Index levels stand in for ETFs: real ETFs have tracking error, and Indian gold ETFs price against
  domestic gold including import duty.
- **Taxes are not modelled.** Indian equity STCG/LTCG and the taxation of gold and debt ETFs would
  materially reduce the value of high-turnover rebalancing — the monthly-rebalancing results are
  flattered accordingly.
- Dividends are included only to the extent the source series is total-return; a price-return index
  understates the Nifty.
- The LiquidBees proxy is a constant rate. Real overnight rates moved a great deal over any long
  window.
- `yfinance` is listed in `requirements.txt` only as an optional hook for extending the loader with
  an online source; nothing in `src/` imports it, and the Kaggle dataset is the input of record.

This is research code, not investment advice.
