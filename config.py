"""Configuration entry point.

All tunable values live in ``config.yaml`` (a data file is easier to diff, sweep
and version than Python).  This module is the programmatic front door to it, so
either style works:

    from config import CONFIG, load
    CONFIG["backtest.monthly_sip"]
    load(overrides={"backtest.monthly_sip": 50000})

``Config.derive`` returns a deep copy with leaves replaced, which is how the
sensitivity sweeps vary parameters without mutating shared state.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from etfbacktest.config import (ASSETS, DEFAULT_CONFIG_PATH, GOLD, LIQUIDBEES,  # noqa: E402
                                NIFTY, Config, ConfigError, load_config, resolve_ladder)

__all__ = ["CONFIG", "load", "Config", "ConfigError", "load_config", "resolve_ladder",
           "ASSETS", "NIFTY", "GOLD", "LIQUIDBEES", "DEFAULT_CONFIG_PATH"]


def load(path: str | None = None, overrides: dict | None = None) -> Config:
    """Load and validate the configuration."""
    return load_config(path, overrides)


#: The default configuration, loaded from ``config.yaml`` next to this file.
CONFIG = load()
