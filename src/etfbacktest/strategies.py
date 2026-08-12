"""Allocation policies and the staged drawdown-deployment overlay.

Every strategy answers one question — *given the information available at the
decision point, what are the target weights?* — and the engine does the rest.
All weights are non-negative and sum to 1: no leverage, no shorting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ASSETS, GOLD, LIQUIDBEES, NIFTY, Config


# ---------------------------------------------------------------------------
# Weight helpers
# ---------------------------------------------------------------------------
def tactical_nifty_weight(dist_pct: float, cfg: Config) -> tuple[float, str]:
    """Map distance-from-MA (in percent) onto the tactical Nifty weight.

    Bands are half-open ``[min_pct, max_pct)`` with ``null`` meaning unbounded, so
    they tile the real line and every input lands in exactly one band.
    """
    if dist_pct is None or not np.isfinite(dist_pct):
        base = cfg["strategy.base_allocation"][NIFTY]
        return float(base), "base allocation (MA not yet available)"

    for band in cfg["strategy.tactical_bands"]:
        lo, hi = band["min_pct"], band["max_pct"]
        if (lo is None or dist_pct >= lo) and (hi is None or dist_pct < hi):
            return float(band["nifty_weight"]), str(band["label"])

    raise ValueError(f"tactical bands do not cover dist_pct={dist_pct!r}; fix strategy.tactical_bands")


def split_remainder(nifty_weight: float, cfg: Config) -> dict[str, float]:
    """Divide whatever Nifty does not take between Gold and LiquidBees."""
    base = cfg.base_weights
    remainder = max(0.0, 1.0 - nifty_weight)

    if cfg["strategy.remainder_split"] == "fixed_gold":
        gold = min(float(cfg["strategy.fixed_gold_weight"]), remainder)
    else:
        base_rest = base[GOLD] + base[LIQUIDBEES]
        share = base[GOLD] / base_rest if base_rest > 0 else 0.0
        gold = remainder * share

    return {NIFTY: nifty_weight, GOLD: gold, LIQUIDBEES: remainder - gold}


def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Clip to [0, 1] and renormalise — the engine's no-leverage/no-short guard."""
    clipped = {a: max(0.0, float(weights.get(a, 0.0))) for a in ASSETS}
    total = sum(clipped.values())
    if total <= 0:
        raise ValueError("target weights collapsed to zero")
    return {a: w / total for a, w in clipped.items()}


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------
@dataclass
class Strategy:
    key: str
    label: str
    kind: str                       # 'fixed' | 'tactical'
    fixed_weights: dict[str, float] | None = None
    use_deployment: bool = False
    is_benchmark: bool = False
    description: str = ""

    def target_weights(self, signal: pd.Series | None, cfg: Config) -> tuple[dict[str, float], str]:
        if self.kind == "fixed":
            return normalise_weights(dict(self.fixed_weights or {})), "fixed allocation"
        dist = None if signal is None else signal.get("dist_pct")
        nifty_w, label = tactical_nifty_weight(dist, cfg)
        return normalise_weights(split_remainder(nifty_w, cfg)), label


def build_strategies(cfg: Config) -> dict[str, Strategy]:
    """The six comparison lines: three benchmarks plus the three tested strategies."""
    base = cfg.base_weights
    base_label = f"{base[NIFTY]:.0%}/{base[GOLD]:.0%}/{base[LIQUIDBEES]:.0%}"
    deployment_targets = set(cfg["strategy.drawdown_deployment.enabled_for"])

    strategies = [
        Strategy("nifty_sip", "1. Nifty SIP (100% Nifty)", "fixed",
                 {NIFTY: 1.0, GOLD: 0.0, LIQUIDBEES: 0.0}, is_benchmark=True,
                 description="Whole SIP into Nifty every month. Also the 100% Nifty benchmark."),
        Strategy("gold_only", "B. 100% Gold", "fixed",
                 {NIFTY: 0.0, GOLD: 1.0, LIQUIDBEES: 0.0}, is_benchmark=True,
                 description="Benchmark: whole SIP into Gold."),
        Strategy("nifty_gold_5050", "B. 50/50 Nifty + Gold", "fixed",
                 {NIFTY: 0.5, GOLD: 0.5, LIQUIDBEES: 0.0}, is_benchmark=True,
                 description="Benchmark: equal-weight Nifty and Gold, no cash sleeve."),
        Strategy("static", f"2. Static {base_label} (Nifty/Gold/LiquidBees)", "fixed", dict(base),
                 description="Constant base allocation, rebalanced per the active policy."),
        Strategy("tactical", "3. Tactical (200-DMA bands)", "tactical",
                 description="Nifty weight set by distance from the 200-DMA; remainder split "
                             "between Gold and LiquidBees in the base ratio."),
        Strategy("tactical_drawdown", "4. Tactical + staged drawdown deployment", "tactical",
                 use_deployment=True,
                 description="Tactical weights plus a LiquidBees reserve released in tranches "
                             "as Nifty's drawdown deepens."),
    ]
    for strategy in strategies:
        strategy.use_deployment = strategy.key in deployment_targets
    return {s.key: s for s in strategies}


# ---------------------------------------------------------------------------
# Staged drawdown deployment
# ---------------------------------------------------------------------------
@dataclass
class DeploymentEvent:
    date: pd.Timestamp
    threshold: float
    tranche_index: int
    fraction: float
    amount: float
    reserve_before: float
    nifty_drawdown: float


@dataclass
class DeploymentState:
    """Tranche ladder state machine.

    One *episode* spans a single correction: tranches fire once each as the
    drawdown deepens, and only re-arm after Nifty recovers to within
    ``reset_recovery_drawdown`` of its peak.  Without that reset a choppy market
    would re-fire the same tranche every month.
    """

    thresholds: list[float]
    fractions: list[float]
    tranche_base: str = "episode_start"
    reset_recovery: float = 0.05
    min_liq_weight_after: float = 0.0

    tranches_fired: int = 0
    in_episode: bool = False
    episode_reserve: float = 0.0
    events: list[DeploymentEvent] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: Config) -> "DeploymentState":
        dd = cfg["strategy.drawdown_deployment"]
        return cls(
            thresholds=[float(t) for t in dd["thresholds"]],
            fractions=[float(f) for f in dd["tranche_fractions"]],
            tranche_base=str(dd["tranche_base"]),
            reset_recovery=float(dd["reset_recovery_drawdown"]),
            min_liq_weight_after=float(dd["min_liquidbees_weight_after_deploy"]),
        )

    def step(self, date: pd.Timestamp, nifty_drawdown: float, reserve_value: float,
             portfolio_value: float) -> float:
        """Return the rupee amount to move out of LiquidBees on this date."""
        if not np.isfinite(nifty_drawdown):
            return 0.0
        depth = max(0.0, -float(nifty_drawdown))       # 0.13 == 13% below the peak

        if self.in_episode and depth < self.reset_recovery:
            self.in_episode = False
            self.tranches_fired = 0
            self.episode_reserve = 0.0

        floor = self.min_liq_weight_after * portfolio_value
        available = max(0.0, reserve_value - floor)
        if available <= 0:
            return 0.0

        deployed = 0.0
        for i in range(self.tranches_fired, len(self.thresholds)):
            if depth < self.thresholds[i]:
                break
            if not self.in_episode:
                self.in_episode = True
                self.episode_reserve = reserve_value
            basis = self.episode_reserve if self.tranche_base == "episode_start" else (reserve_value - deployed)
            amount = min(self.fractions[i] * basis, available - deployed)
            self.tranches_fired = i + 1
            if amount <= 0:
                continue
            deployed += amount
            self.events.append(DeploymentEvent(
                date=date, threshold=self.thresholds[i], tranche_index=i + 1,
                fraction=self.fractions[i], amount=amount,
                reserve_before=reserve_value, nifty_drawdown=float(nifty_drawdown),
            ))
        return deployed

    def events_frame(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame(columns=["date", "threshold", "tranche_index", "fraction",
                                         "amount", "reserve_before", "nifty_drawdown"])
        return pd.DataFrame([vars(e) for e in self.events])


def describe_parameters(cfg: Config) -> dict[str, Any]:
    """Flat parameter snapshot recorded alongside every result set."""
    dd = cfg["strategy.drawdown_deployment"]
    base = cfg.base_weights
    return {
        "base_nifty": base[NIFTY],
        "base_gold": base[GOLD],
        "base_liquidbees": base[LIQUIDBEES],
        "dd_thresholds": ",".join(f"{t:.4g}" for t in dd["thresholds"]),
        "n_tranches": len(dd["thresholds"]),
        "tranche_base": dd["tranche_base"],
        "reset_recovery_drawdown": dd["reset_recovery_drawdown"],
        "rebalance_band_pp": cfg["rebalancing.threshold_band_pp"],
        "liquidbees_proxy_rate": cfg["liquidbees.proxy_annual_return"],
        "transaction_bps": cfg["costs.transaction_bps"],
        "slippage_bps": cfg["costs.slippage_bps"],
        "sip_timing": cfg["backtest.sip_timing"],
        "signal_lag_bars": cfg["signals.lag_bars"],
    }
