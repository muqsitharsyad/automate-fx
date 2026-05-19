"""
Drawdown Recovery & Compounding Boost — Risk Multiplier Engine

Tracks two opposing risk-adjustment forces and combines them into a single
multiplier that sizes lots/risk per trade:

  DRAWDOWN RECOVERY (defensive)
    Watch peak balance per UTC day. When equity drops > THRESHOLD% from peak,
    cut risk to DRAWDOWN_RISK_MULTIPLIER (default 0.5x). Restore when equity
    recovers to RECOVERY_THRESHOLD_PERCENT of peak.

  COMPOUNDING BOOST (offensive)
    Watch growth from initial baseline. As balance grows past tier thresholds
    (20%, 40%, 60%, 100%), add a small risk bonus (e.g. +0.5%, +1.0%, etc.).
    The bonus is added to RISK_PER_TRADE inside the position-size calc.

Combined multiplier = drawdown_multiplier × compounding_multiplier.

State persists to data/drawdown_state.json so a restart doesn't reset peaks.
Updated each signal cycle from the live MT5 balance.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from loguru import logger

from ..config import DATA_DIR, get_settings

STATE_FILE = DATA_DIR / "drawdown_state.json"


class DrawdownRecoveryTracker:
    """Tracks peak balance, drawdown state, and compounding tier."""

    def __init__(self):
        self.peak_balance: float = 0.0
        self.initial_balance: float = 0.0
        self.current_balance: float = 0.0
        self.in_drawdown_mode: bool = False
        self.compounding_tier: int = 0
        self.last_update: Optional[datetime] = None
        self._load_state()

    # --------- persistence ---------

    def _load_state(self) -> None:
        if not STATE_FILE.exists():
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.peak_balance = float(d.get("peak_balance", 0.0) or 0.0)
            self.initial_balance = float(d.get("initial_balance", 0.0) or 0.0)
            self.current_balance = float(d.get("current_balance", 0.0) or 0.0)
            self.in_drawdown_mode = bool(d.get("in_drawdown_mode", False))
            self.compounding_tier = int(d.get("compounding_tier", 0) or 0)
            ts = d.get("last_update")
            if ts:
                try:
                    self.last_update = datetime.fromisoformat(ts)
                except Exception:
                    self.last_update = None
        except Exception as e:
            logger.warning(f"[drawdown_recovery] Failed to load state: {e}")

    def _save_state(self) -> None:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "peak_balance": self.peak_balance,
                "initial_balance": self.initial_balance,
                "current_balance": self.current_balance,
                "in_drawdown_mode": self.in_drawdown_mode,
                "compounding_tier": self.compounding_tier,
                "last_update": (self.last_update or datetime.now()).isoformat(),
            }
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            logger.warning(f"[drawdown_recovery] Failed to save state: {e}")

    # --------- main update ---------

    def update(self, balance: float) -> Dict[str, float]:
        """Update tracker with latest balance and return current state.

        Returns dict with: drawdown_pct, in_drawdown_mode, compounding_tier,
        risk_multiplier (combined), risk_bonus (compounding flat add).
        """
        settings = get_settings()
        if balance <= 0:
            return self._snapshot(0.0, 1.0, 0.0)

        self.current_balance = balance
        self.last_update = datetime.now()

        # Initial baseline (set once)
        if self.initial_balance <= 0:
            cfg_initial = float(getattr(settings, "COMPOUNDING_INITIAL_BALANCE", 0.0) or 0.0)
            self.initial_balance = cfg_initial if cfg_initial > 0 else balance
            logger.info(f"[drawdown_recovery] Initial baseline set: ${self.initial_balance:.2f}")

        # Track peak (only goes up)
        if balance > self.peak_balance:
            self.peak_balance = balance

        # ---------- Drawdown logic ----------
        drawdown_pct = 0.0
        if self.peak_balance > 0:
            drawdown_pct = max(0.0, (self.peak_balance - balance) / self.peak_balance * 100.0)

        threshold = float(getattr(settings, "DRAWDOWN_THRESHOLD_PERCENT", 5.0))
        recovery_pct = float(getattr(settings, "RECOVERY_THRESHOLD_PERCENT", 98.0))
        dd_mult = float(getattr(settings, "DRAWDOWN_RISK_MULTIPLIER", 0.5))
        enable_dd = bool(getattr(settings, "ENABLE_DRAWDOWN_RECOVERY", True))

        was_in_dd = self.in_drawdown_mode
        if enable_dd:
            if drawdown_pct >= threshold:
                self.in_drawdown_mode = True
            elif self.peak_balance > 0 and (balance / self.peak_balance) >= (recovery_pct / 100.0):
                self.in_drawdown_mode = False

        if not was_in_dd and self.in_drawdown_mode:
            logger.warning(
                f"⚠️ DRAWDOWN MODE ACTIVATED — equity ${balance:.2f} / peak ${self.peak_balance:.2f} "
                f"(-{drawdown_pct:.1f}%) → risk × {dd_mult:.2f}"
            )
        elif was_in_dd and not self.in_drawdown_mode:
            logger.info(
                f"✅ Drawdown recovered — equity ${balance:.2f} / peak ${self.peak_balance:.2f} "
                f"→ risk back to normal"
            )

        drawdown_multiplier = dd_mult if (enable_dd and self.in_drawdown_mode) else 1.0

        # ---------- Compounding logic ----------
        risk_bonus = 0.0
        if bool(getattr(settings, "ENABLE_COMPOUNDING_BOOST", True)) and self.initial_balance > 0:
            growth_pct = (balance - self.initial_balance) / self.initial_balance * 100.0
            tiers = self._parse_csv_floats(getattr(settings, "COMPOUNDING_GROWTH_TIERS", "20,40,60,100"))
            bonuses = self._parse_csv_floats(getattr(settings, "COMPOUNDING_RISK_BONUS", "0.005,0.010,0.015,0.020"))

            new_tier = 0
            for i, t in enumerate(tiers):
                if growth_pct >= t:
                    new_tier = i + 1

            if new_tier != self.compounding_tier:
                if new_tier > self.compounding_tier:
                    logger.info(
                        f"🚀 COMPOUNDING TIER UP → tier {new_tier} (growth {growth_pct:+.1f}% from "
                        f"${self.initial_balance:.2f})"
                    )
                else:
                    logger.warning(
                        f"📉 Compounding tier down → tier {new_tier} (growth {growth_pct:+.1f}%)"
                    )
                self.compounding_tier = new_tier

            if new_tier > 0 and (new_tier - 1) < len(bonuses):
                risk_bonus = bonuses[new_tier - 1]

            # Top tier reached → reset baseline (lock profit & restart compounding)
            if tiers and growth_pct >= tiers[-1]:
                old_initial = self.initial_balance
                self.initial_balance = balance
                self.compounding_tier = 0
                logger.info(
                    f"🏆 TOP TIER REACHED — locking profit. Baseline ${old_initial:.2f} → ${balance:.2f}"
                )

        self._save_state()
        # Compounding adds a flat bonus to RISK_PER_TRADE (not multiplicative).
        return self._snapshot(drawdown_pct, drawdown_multiplier, risk_bonus)

    def _snapshot(self, drawdown_pct: float, dd_mult: float, risk_bonus: float) -> Dict[str, float]:
        return {
            "drawdown_pct": drawdown_pct,
            "in_drawdown_mode": float(self.in_drawdown_mode),
            "compounding_tier": float(self.compounding_tier),
            "risk_multiplier": dd_mult,        # use this in lot calc
            "risk_bonus": risk_bonus,           # add this to RISK_PER_TRADE
            "peak_balance": self.peak_balance,
            "initial_balance": self.initial_balance,
            "current_balance": self.current_balance,
        }

    @staticmethod
    def _parse_csv_floats(raw: str) -> list:
        out = []
        for x in str(raw or "").split(","):
            x = x.strip()
            if not x:
                continue
            try:
                out.append(float(x))
            except ValueError:
                continue
        return out


# Singleton instance
drawdown_tracker = DrawdownRecoveryTracker()


def get_risk_adjustment(balance: float) -> Tuple[float, float, Dict[str, float]]:
    """Update tracker and return (risk_multiplier, risk_bonus, full_snapshot).

    Use risk_multiplier as a flat factor on lot size, and risk_bonus as
    additive to RISK_PER_TRADE before computing position size.
    """
    snap = drawdown_tracker.update(balance)
    return snap["risk_multiplier"], snap["risk_bonus"], snap
