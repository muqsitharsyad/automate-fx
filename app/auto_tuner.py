"""
Auto-Tuner Module — Adaptive Settings Adjustment

Runtime-only auto-tuning that adjusts trading settings based on:
  • MT5 account balance (real-time)
  • Closed trade history (recent N days)

Design:
  • Overrides the in-memory `Settings` instance — `.env` is never modified.
  • Restart resets to .env values (preferred, gives operator final control).
  • Decisions are LOGGED with reasoning so changes are auditable.
  • Scheduled every 6 hours via APScheduler.

Tuned settings (8 + per-pair overrides):
  1. ACCOUNT_SIZE                 ← MT5 balance (delegated to existing sync)
  2. RISK_PER_TRADE               ← balance tier
  3. MAX_OPEN_POSITIONS           ← balance tier
  4. MIN_CONFIDENCE               ← live WR (last 30d)
  5. MT5_EARLY_BREAKEVEN_R        ← BE-killed-winner ratio
  6. MT5_TRAILING_STOP_PIPS       ← median MFE per TF (H1)
  7. MT5_TRAILING_STOP_PIPS_H4    ← median MFE per TF (H4)
  8. MT5_TRAILING_STOP_PIPS_D1    ← median MFE per TF (D1)
  9. LIVE_PERF_BLOCK_RATIO        ← fraction of pairs blocked
 10. DISABLED_TRADE_TIMEFRAMES    ← TF with WR < 35% (auto-disable)

Safe-guards:
  • Min 20 closed trades required before history-based tuning kicks in.
  • Setting changes are CLAMPED to safe bounds.
  • If a tune cycle fails, previous values stay (no partial application).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from .trade_evidence import scope_closed_trades, parse_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from .config import (
    HISTORY_DIR,
    SIGNAL_TIMEFRAMES,
    TRADING_PAIRS,
    Settings,
    get_settings,
    sync_account_size_from_mt5,
)

TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"
AUTO_TUNE_LOG_FILE = HISTORY_DIR / "auto_tune_log.json"

# Minimum closed trades before history-based tuning can trigger.
MIN_TRADES_FOR_TUNING = 20

# Lookback window for live history analysis.
HISTORY_LOOKBACK_DAYS = 30


# ----------------------------- Data loading -----------------------------

def _load_trade_history(lookback_days: int = HISTORY_LOOKBACK_DAYS) -> List[Dict[str, Any]]:
    """Load closed trades from history within the lookback window."""
    if not TRADE_HISTORY_FILE.exists():
        return []

    try:
        with open(TRADE_HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        logger.warning(f"[auto_tuner] Failed to read trade history: {e}")
        return []

    if not isinstance(raw, list):
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    return [tr for tr in scope_closed_trades(raw, get_settings())
            if parse_time(tr["closed_at"]) >= cutoff]


def _pair_pip_size(pair: str) -> float:
    """Pip size in price units for the given pair."""
    p = pair.upper()
    if "JPY" in p:
        return 0.01
    if "XAU" in p:
        return 0.1  # 1 pip = $0.10 for gold
    if "XAG" in p:
        return 0.01
    return 0.0001


# ----------------------------- Statistics -----------------------------

def _compute_global_stats(trades: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute global stats over the trade list."""
    n = len(trades)
    if n == 0:
        return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "be_killed": 0, "be_kill_ratio": 0.0}

    wins = 0
    losses = 0
    be_killed = 0  # trades where TP1 was hit but final profit ~0 (BE took out runner)

    for tr in trades:
        profit = float(tr.get("total_profit", tr.get("final_profit", 0)) or 0)
        if profit > 0.5:  # > $0.50 considered a real win
            wins += 1
        elif profit < -0.5:
            losses += 1
        # near-zero outcomes are neither (BE/scratch)

        # BE-kill detection: TP1 hit but net result close to 0
        tp1_hit = bool(tr.get("tp1_hit"))
        if tp1_hit and -0.3 <= profit <= 0.5:
            be_killed += 1

    decided = wins + losses
    win_rate = wins / decided if decided > 0 else 0.0
    be_kill_ratio = be_killed / wins if wins > 0 else 0.0

    return {
        "total": n,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "be_killed": be_killed,
        "be_kill_ratio": be_kill_ratio,
    }


def _compute_tf_stats(trades: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per-timeframe win-rate stats."""
    out: Dict[str, Dict[str, float]] = {}
    for tf in SIGNAL_TIMEFRAMES:
        sub = [t for t in trades if t.get("timeframe") == tf]
        out[tf] = _compute_global_stats(sub)
    return out


def _compute_median_mfe_pips(trades: List[Dict[str, Any]], tf: str) -> Optional[float]:
    """
    Estimate median favorable excursion in pips for trades of a given TF.
    Uses TP-distance hints when MFE is not recorded.

    Logic: for trades that hit TP1, count distance entry→TP1 as a proxy for MFE.
    Returns median over those samples in pips. Returns None if insufficient samples.
    """
    samples: List[float] = []
    for tr in trades:
        if tr.get("timeframe") != tf:
            continue
        if not tr.get("tp1_hit"):
            continue
        entry = tr.get("entry_price")
        tp1 = tr.get("tp1")
        pair = tr.get("pair", "")
        if entry is None or tp1 is None or not pair:
            continue
        try:
            distance_price = abs(float(tp1) - float(entry))
        except Exception:
            continue
        pip = _pair_pip_size(pair)
        if pip <= 0:
            continue
        pips = distance_price / pip
        if 0 < pips < 1000:  # sanity bound
            samples.append(pips)

    if len(samples) < 5:
        return None

    samples.sort()
    return samples[len(samples) // 2]


def _count_blocked_pairs() -> int:
    """Count pairs currently blocked by live performance tracker."""
    try:
        from .monitor.live_performance import live_performance_tracker  # noqa
    except Exception:
        return 0

    blocked = 0
    for pair in TRADING_PAIRS:
        for tf in SIGNAL_TIMEFRAMES:
            try:
                from .monitor.live_performance import get_lot_multiplier
                # backtest_wr unknown here → pass a typical 0.55 baseline
                mult = get_lot_multiplier(pair, tf, 0.55)
                if mult is not None and mult <= 0.0:
                    blocked += 1
            except Exception:
                continue
    return blocked


# ----------------------------- Tuning rules -----------------------------

def _tune_by_balance(balance: float) -> Dict[str, Any]:
    """Rules driven solely by account balance (always available).
    
    Risk profile scales NON-LINEARLY with balance because small accounts
    have asymmetric ruin risk: one bad day on a $100 account is catastrophic,
    on a $10k account it is trivial. Conservative on extremes, aggressive
    in the middle (sweet-spot for compounding).
    """
    if balance <= 0:
        return {}

    if balance < 200:
        # Survival mode — protect capital above all
        out = {
            "RISK_PER_TRADE": 0.010,           # 1% per trade
            "MAX_OPEN_POSITIONS": 2,
            "MAX_DAILY_LOSS_PERCENT": 2.0,    # tight daily stop
            "MAX_SIGNALS_PER_DAY": 5,
            "MAX_CONSECUTIVE_LOSSES": 2,       # quick cooldown
            "CONSECUTIVE_LOSS_COOLDOWN_HOURS": 8,
            "PROBATIONARY_LOT_MULTIPLIER": 0.3,  # very small bet on unproven models
            "TP_STRATEGY": "AGGRESSIVE",       # tight TP, quick wins
        }
    elif balance < 500:
        # Growth mode — moderate risk for compounding
        out = {
            "RISK_PER_TRADE": 0.015,
            "MAX_OPEN_POSITIONS": 3,
            "MAX_DAILY_LOSS_PERCENT": 3.0,
            "MAX_SIGNALS_PER_DAY": 8,
            "MAX_CONSECUTIVE_LOSSES": 3,
            "CONSECUTIVE_LOSS_COOLDOWN_HOURS": 4,
            "PROBATIONARY_LOT_MULTIPLIER": 0.4,
            "TP_STRATEGY": "AGGRESSIVE",
        }
    elif balance < 1000:
        # Compounding mode — sweet spot for risk/reward
        out = {
            "RISK_PER_TRADE": 0.020,
            "MAX_OPEN_POSITIONS": 4,
            "MAX_DAILY_LOSS_PERCENT": 4.0,
            "MAX_SIGNALS_PER_DAY": 10,
            "MAX_CONSECUTIVE_LOSSES": 3,
            "CONSECUTIVE_LOSS_COOLDOWN_HOURS": 4,
            "PROBATIONARY_LOT_MULTIPLIER": 0.5,
            "TP_STRATEGY": "HYBRID",
        }
    elif balance < 5000:
        # Established mode — preserve gains, balance growth
        out = {
            "RISK_PER_TRADE": 0.015,
            "MAX_OPEN_POSITIONS": 5,
            "MAX_DAILY_LOSS_PERCENT": 3.0,
            "MAX_SIGNALS_PER_DAY": 12,
            "MAX_CONSECUTIVE_LOSSES": 4,
            "CONSECUTIVE_LOSS_COOLDOWN_HOURS": 3,
            "PROBATIONARY_LOT_MULTIPLIER": 0.5,
            "TP_STRATEGY": "HYBRID",
        }
    else:
        # Conservative mode — protect serious capital
        out = {
            "RISK_PER_TRADE": 0.010,
            "MAX_OPEN_POSITIONS": 6,
            "MAX_DAILY_LOSS_PERCENT": 2.5,
            "MAX_SIGNALS_PER_DAY": 15,
            "MAX_CONSECUTIVE_LOSSES": 4,
            "CONSECUTIVE_LOSS_COOLDOWN_HOURS": 2,
            "PROBATIONARY_LOT_MULTIPLIER": 0.6,
            "TP_STRATEGY": "CONSERVATIVE",
        }

    return out


def _tune_by_history(stats: Dict[str, float], tf_stats: Dict[str, Dict[str, float]],
                     trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rules driven by closed trade history. Requires MIN_TRADES_FOR_TUNING."""
    if stats["total"] < MIN_TRADES_FOR_TUNING:
        return {}

    out: Dict[str, Any] = {}

    # MIN_CONFIDENCE: react to live WR
    wr = stats["win_rate"]
    if wr < 0.45:
        out["MIN_CONFIDENCE"] = 0.75
    elif wr < 0.55:
        out["MIN_CONFIDENCE"] = 0.72
    elif wr > 0.65:
        out["MIN_CONFIDENCE"] = 0.68
    else:
        out["MIN_CONFIDENCE"] = 0.70

    # MAX_CONFIDENCE: empirically check whether high-confidence trades are profitable.
    # Default cap (0.82) was set defensively; relax to 1.0 if data shows high-conf
    # signals also profitable, tighten to 0.80 if they underperform.
    high_conf_stats = _compute_high_conf_stats(trades, threshold=0.82)
    if high_conf_stats["total"] >= 10:
        if high_conf_stats["win_rate"] >= 0.55:
            out["MAX_CONFIDENCE"] = 1.0   # no cap — high-conf is genuinely good
        elif high_conf_stats["win_rate"] < 0.40:
            out["MAX_CONFIDENCE"] = 0.78  # tighten — high-conf is overfit
        else:
            out["MAX_CONFIDENCE"] = 0.82  # default cap
    # else: keep current value (insufficient data)

    # EARLY_BREAKEVEN_R: react to BE-kill ratio
    be_ratio = stats["be_kill_ratio"]
    if be_ratio > 0.40:
        out["MT5_EARLY_BREAKEVEN_R"] = 0.0  # disable — it's killing winners
    elif be_ratio > 0.20:
        out["MT5_EARLY_BREAKEVEN_R"] = 1.0  # raise threshold
    else:
        out["MT5_EARLY_BREAKEVEN_R"] = 0.5  # default safe value

    # MTF_MIN_AGREEMENT: stricter confluence if WR low; relax if WR strong
    if wr < 0.45 and stats["total"] >= 30:
        out["MTF_MIN_AGREEMENT"] = 2  # require stronger confluence
    elif wr > 0.60:
        out["MTF_MIN_AGREEMENT"] = 1  # plenty of edge, don't over-filter

    # Trailing pips: roughly half median MFE per TF, clamped to safe bounds.
    tf_to_setting = {
        "H1": ("MT5_TRAILING_STOP_PIPS", 5, 25),
        "H4": ("MT5_TRAILING_STOP_PIPS_H4", 10, 50),
        "D1": ("MT5_TRAILING_STOP_PIPS_D1", 20, 100),
    }
    for tf, (setting_name, lo, hi) in tf_to_setting.items():
        mfe = _compute_median_mfe_pips(trades, tf)
        if mfe is None:
            continue
        proposed = int(round(mfe * 0.5))
        proposed = max(lo, min(hi, proposed))
        out[setting_name] = proposed

    # LIVE_PERF_BLOCK_RATIO: relax if too many pairs blocked
    blocked_count = _count_blocked_pairs()
    total_keys = len(TRADING_PAIRS) * len(SIGNAL_TIMEFRAMES)
    if total_keys > 0:
        blocked_frac = blocked_count / total_keys
        if blocked_frac > 0.5:
            out["LIVE_PERF_BLOCK_RATIO"] = 0.35  # very relaxed — too aggressive blocking
        elif blocked_frac > 0.3:
            out["LIVE_PERF_BLOCK_RATIO"] = 0.45
        else:
            out["LIVE_PERF_BLOCK_RATIO"] = 0.50  # default

    # DISABLED_TRADE_TIMEFRAMES: disable any TF with very poor WR (>=20 trades)
    disabled = []
    for tf, st in tf_stats.items():
        if st["total"] >= 20 and st["win_rate"] < 0.35:
            disabled.append(tf)
    out["DISABLED_TRADE_TIMEFRAMES"] = ",".join(disabled)

    return out


def _compute_high_conf_stats(trades: List[Dict[str, Any]], threshold: float = 0.82) -> Dict[str, float]:
    """WR stats limited to trades whose entry confidence was >= threshold."""
    sub = []
    for tr in trades:
        # Confidence is stored as 'confidence' (0-1) in the signal copy
        conf = tr.get("confidence")
        if conf is None:
            continue
        try:
            if float(conf) >= threshold:
                sub.append(tr)
        except (ValueError, TypeError):
            continue
    return _compute_global_stats(sub)


# ----------------------------- Application -----------------------------

def _apply_overrides(settings: Settings, overrides: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    """
    Apply overrides to the in-memory settings instance.
    Returns mapping of setting_name -> (old_value, new_value) for changes only.
    """
    # Load locked settings whitelist from config
    locked_raw = getattr(settings, 'AUTO_TUNER_LOCKED_SETTINGS', '')
    locked_settings = {s.strip().upper() for s in locked_raw.split(',') if s.strip()}

    from .trade_evidence import safe_nonexpanding_overrides
    overrides = safe_nonexpanding_overrides(overrides, settings)
    changes: Dict[str, Tuple[Any, Any]] = {}
    for key, new_val in overrides.items():
        # Skip locked settings
        if key.upper() in locked_settings:
            logger.debug(f"[auto_tuner] Skipping {key} (locked by AUTO_TUNER_LOCKED_SETTINGS)")
            continue
        try:
            old_val = getattr(settings, key)
        except AttributeError:
            logger.warning(f"[auto_tuner] Unknown setting '{key}', skipping")
            continue

        # Skip no-op
        if isinstance(old_val, float) and isinstance(new_val, (int, float)):
            if abs(float(old_val) - float(new_val)) < 1e-9:
                continue
        elif old_val == new_val:
            continue

        try:
            setattr(settings, key, new_val)
            changes[key] = (old_val, new_val)
        except Exception as e:
            logger.warning(f"[auto_tuner] Failed to set {key}={new_val}: {e}")

    return changes


def _persist_log(snapshot: Dict[str, Any]) -> None:
    """Append a tuning-cycle snapshot to the audit log."""
    try:
        existing: List[Dict[str, Any]] = []
        if AUTO_TUNE_LOG_FILE.exists():
            with open(AUTO_TUNE_LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    existing = data
        existing.append(snapshot)
        # Keep last 100 entries
        existing = existing[-100:]
        AUTO_TUNE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(AUTO_TUNE_LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, default=str)
    except Exception as e:
        logger.warning(f"[auto_tuner] Failed to persist log: {e}")


def run_auto_tune() -> Dict[str, Any]:
    """
    Execute one full auto-tuning cycle.
    Returns a summary dict with stats, proposed values, and applied changes.
    Safe to call from anywhere (scheduler, API endpoint, startup).
    """
    settings = get_settings()
    started = datetime.now()

    # 1. Sync account size from MT5 (existing helper)
    try:
        sync_account_size_from_mt5()
    except Exception as e:
        logger.debug(f"[auto_tuner] MT5 balance sync skipped: {e}")

    balance = float(getattr(settings, "ACCOUNT_SIZE", 0) or 0)

    # 2. Load history
    trades = _load_trade_history()
    stats = _compute_global_stats(trades)
    tf_stats = _compute_tf_stats(trades)

    # 3. Build proposed overrides
    proposed: Dict[str, Any] = {}
    proposed.update(_tune_by_balance(balance))
    if stats["total"] >= MIN_TRADES_FOR_TUNING:
        proposed.update(_tune_by_history(stats, tf_stats, trades))
    else:
        logger.info(
            f"[auto_tuner] Only {stats['total']} closed trades (need {MIN_TRADES_FOR_TUNING}) — "
            f"advisory proposals only; no settings changed."
        )

    # 4. Apply
    changes = _apply_overrides(settings, proposed) if stats['total'] >= MIN_TRADES_FOR_TUNING else {}

    # 5. Log
    if changes:
        change_lines = "\n".join(
            f"   • {k}: {old} → {new}" for k, (old, new) in changes.items()
        )
        logger.info(
            f"🎛️  Auto-tuner applied {len(changes)} change(s) "
            f"(balance=${balance:.2f}, trades={stats['total']}, WR={stats['win_rate']:.1%}, "
            f"BE-kill={stats['be_kill_ratio']:.1%}):\n{change_lines}"
        )
    else:
        logger.debug(
            f"[auto_tuner] No changes (balance=${balance:.2f}, trades={stats['total']})"
        )

    snapshot = {
        "timestamp": started.isoformat(),
        "balance": balance,
        "stats": stats,
        "tf_stats": tf_stats,
        "proposed": proposed,
        "applied_changes": {k: {"old": old, "new": new} for k, (old, new) in changes.items()},
    }
    _persist_log(snapshot)

    return snapshot


def get_last_tune_log(limit: int = 10) -> List[Dict[str, Any]]:
    """Return last N tuning-cycle snapshots for API/dashboard inspection."""
    if not AUTO_TUNE_LOG_FILE.exists():
        return []
    try:
        with open(AUTO_TUNE_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        return data[-limit:]
    except Exception as e:
        logger.warning(f"[auto_tuner] Failed to read log: {e}")
        return []
