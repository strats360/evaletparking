"""Configuration loading.

The whole backtest is a pure function of ``config.yaml`` plus the data in
``data/raw``.  This module loads that YAML into a light wrapper that supports
dotted lookups and deep overrides (used heavily by the sensitivity sweeps, which
clone a base config and poke a handful of leaves).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")

#: Canonical asset keys used everywhere in the engine.
NIFTY = "NIFTY"
GOLD = "GOLD"
LIQUIDBEES = "LIQUIDBEES"
ASSETS = (NIFTY, GOLD, LIQUIDBEES)


class ConfigError(ValueError):
    """Raised when the configuration is internally inconsistent."""


@dataclass
class Config:
    """Dict-backed config with dotted access.

    ``cfg["backtest.monthly_sip"]`` and ``cfg.get("a.b.c", default)`` both work;
    ``cfg.derive({"backtest.monthly_sip": 50000})`` returns a deep copy with
    those leaves replaced, which keeps sweeps from mutating shared state.
    """

    data: dict = field(default_factory=dict)
    path: str | None = None

    # -- access ------------------------------------------------------------
    def __getitem__(self, dotted: str) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise KeyError(f"config key not found: {dotted!r}")
            node = node[part]
        return node

    def get(self, dotted: str, default: Any = None) -> Any:
        try:
            return self[dotted]
        except KeyError:
            return default

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def derive(self, overrides: Mapping[str, Any]) -> "Config":
        clone = Config(copy.deepcopy(self.data), self.path)
        for dotted, value in overrides.items():
            clone.set(dotted, copy.deepcopy(value))
        clone.validate()
        return clone

    def abspath(self, dotted: str) -> str:
        """Resolve a path-valued config entry relative to the project root."""
        raw = self[dotted]
        return raw if os.path.isabs(raw) else os.path.join(PROJECT_ROOT, raw)

    # -- validation --------------------------------------------------------
    def validate(self) -> None:
        base = self["strategy.base_allocation"]
        missing = [a for a in ASSETS if a not in base]
        if missing:
            raise ConfigError(f"strategy.base_allocation is missing {missing}")
        total = sum(base[a] for a in ASSETS)
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(f"strategy.base_allocation must sum to 1.0, got {total:.6f}")
        if any(base[a] < 0 for a in ASSETS):
            raise ConfigError("strategy.base_allocation must be non-negative (no short selling)")

        bands = self["strategy.tactical_bands"]
        if not bands:
            raise ConfigError("strategy.tactical_bands must not be empty")
        for band in bands:
            w = band["nifty_weight"]
            if not 0.0 <= w <= 1.0:
                raise ConfigError(f"tactical band weight out of [0,1]: {band}")

        dd = self["strategy.drawdown_deployment"]
        if len(dd["thresholds"]) != len(dd["tranche_fractions"]):
            raise ConfigError("drawdown_deployment thresholds and tranche_fractions differ in length")
        if any(t <= 0 for t in dd["thresholds"]):
            raise ConfigError("drawdown thresholds must be positive fractions, e.g. 0.10 for -10%")
        if sorted(dd["thresholds"]) != list(dd["thresholds"]):
            raise ConfigError("drawdown thresholds must be sorted shallow -> deep")
        if sum(dd["tranche_fractions"]) > 1.0 + 1e-9:
            raise ConfigError("tranche_fractions sum to more than the whole reserve")

        if self["signals.lag_bars"] < 0:
            raise ConfigError("signals.lag_bars must be >= 0 (negative would be look-ahead)")
        if self["backtest.sip_timing"] not in ("month_end", "month_begin"):
            raise ConfigError("backtest.sip_timing must be 'month_end' or 'month_begin'")
        if self["backtest.initial_capital"] < 0 or self["backtest.monthly_sip"] < 0:
            raise ConfigError("capital and SIP must be non-negative (no leverage)")
        if self["liquidbees.mode"] not in ("proxy", "data", "auto"):
            raise ConfigError("liquidbees.mode must be proxy | data | auto")

    # -- convenience -------------------------------------------------------
    @property
    def base_weights(self) -> dict[str, float]:
        base = self["strategy.base_allocation"]
        return {a: float(base[a]) for a in ASSETS}


def load_config(path: str | None = None, overrides: Mapping[str, Any] | None = None) -> Config:
    """Read ``config.yaml`` (or *path*) and return a validated :class:`Config`."""
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = Config(raw, path)
    if overrides:
        cfg = cfg.derive(overrides)
    cfg.validate()
    return cfg


def resolve_ladder(first_threshold: float, n_tranches: int, offsets_pp: Iterable[float]) -> list[float]:
    """Build a deployment ladder from a first rung and a list of offsets.

    ``resolve_ladder(0.10, 5, [0, 2.5, 5, 10, 15]) -> [0.10, 0.125, 0.15, 0.20, 0.25]``
    which reproduces the ladder specified in ``config.yaml``.
    """
    offsets = list(offsets_pp)
    if n_tranches > len(offsets):
        raise ConfigError(f"need at least {n_tranches} ladder offsets, have {len(offsets)}")
    return [round(first_threshold + offsets[i] / 100.0, 6) for i in range(n_tranches)]
