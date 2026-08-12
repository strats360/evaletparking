"""Indian ETF tactical allocation backtester.

Modules
-------
``config``       configuration loading and validation
``dataio``       dataset discovery, column detection, cleaning, validation report
``schedule``     monthly execution calendar
``signals``      point-in-time 200-DMA distance and drawdown signals
``strategies``   allocation policies and the staged deployment state machine
``engine``       the monthly simulation loop
``metrics``      CAGR, XIRR, Sharpe, Sortino, Calmar, drawdowns, allocation stats
``crash``        per-correction reserve availability and deployment
``sensitivity``  parameter sweeps and cross-period robustness ranking
``plots``        charts
``report``       HTML report
``synthetic``    clearly-labelled synthetic fixture generator (pipeline testing only)
"""

__version__ = "1.0.0"

from .config import ASSETS, GOLD, LIQUIDBEES, NIFTY, Config, load_config  # noqa: F401
