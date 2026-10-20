"""
Time-of-Day Performance Tracker

Tracks win rate per UTC hour per pair from trade history.
Used to weight signal confidence based on historical hour performance.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

from loguru import logger

from ..config import get_settings, DATA_DIR, HISTORY_DIR
from ..trade_evidence import account_scope, scope_closed_trades, parse_time

HOUR_PERF_FILE = DATA_DIR / "hour_performance.json"
TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"


class TimeOfDayTracker:
    def __init__(self):
        self.settings = get_settings()
        self._hour_stats: Dict[str, Dict[str, Dict]] = {}  # pair -> hour -> {trades, wins, wr}
        self._last_computed: Optional[datetime] = None
        self._scope = None
        self._load()

    def _load(self):
        """Load cached hour performance from disk."""
        if HOUR_PERF_FILE.exists():
            try:
                with open(HOUR_PERF_FILE, "r") as f:
                    data = json.load(f)
                scope = account_scope(get_settings())
                if scope is None or data.get("scope") != scope:
                    return
                self._scope = scope
                self._hour_stats = data.get("stats", {})
                computed = data.get("computed_at")
                if computed:
                    self._last_computed = datetime.fromisoformat(computed)
            except Exception as e:
                logger.warning(f"[time_tracker] Failed to load: {e}")

    def _save(self):
        """Save hour performance to disk."""
        try:
            data = {
                "scope": self._scope,
                "computed_at": datetime.now(timezone.utc).isoformat(),
                "stats": self._hour_stats
            }
            with open(HOUR_PERF_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"[time_tracker] Failed to save: {e}")

    def compute(self, lookback_days: int = 30):
        """Recompute hour performance from trade history."""
        if not TRADE_HISTORY_FILE.exists():
            return

        try:
            with open(TRADE_HISTORY_FILE, "r") as f:
                trades = json.load(f)
        except Exception as e:
            logger.warning(f"[time_tracker] Failed to read history: {e}")
            return

        if not isinstance(trades, list):
            return

        settings = get_settings()
        trades = scope_closed_trades(trades, settings)
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        # Aggregate: pair -> hour -> [wins, total]
        agg: Dict[str, Dict[int, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

        for trade in trades:
            opened_at = trade.get("opened_at")
            if not opened_at:
                continue
            try:
                dt = parse_time(opened_at)
            except Exception:
                continue

            if dt < cutoff:
                continue

            pair = trade.get("pair", "").upper().replace("/", "")
            hour = dt.hour
            profit = trade.get("total_profit", trade.get("profit", 0))

            agg[pair][hour][1] += 1  # total
            if profit > 0:
                agg[pair][hour][0] += 1  # wins

        # Convert to stats format
        self._hour_stats = {}
        for pair, hours in agg.items():
            self._hour_stats[pair] = {}
            for hour, (wins, total) in hours.items():
                wr = wins / total if total > 0 else 0.0
                self._hour_stats[pair][str(hour)] = {
                    "trades": total,
                    "wins": wins,
                    "wr": round(wr, 3)
                }

        self._scope = account_scope(settings)
        self._last_computed = datetime.now(timezone.utc)
        self._save()
        logger.info(f"[time_tracker] Computed hour performance for {len(self._hour_stats)} pairs")

    def get_hour_multiplier(self, pair: str, hour: Optional[int] = None) -> Tuple[float, Optional[str]]:
        """Get confidence multiplier based on hour performance.

        Returns:
            (multiplier, reason) — multiplier 0.0-1.0, reason if adjusted
        """
        settings = get_settings()
        if (not settings.ENABLE_TIME_OF_DAY_FILTER or self._scope is None
                or self._scope != account_scope(settings)):
            return 1.0, None

        if hour is None:
            hour = datetime.now(timezone.utc).hour

        pair_upper = pair.upper().replace("/", "")
        pair_stats = self._hour_stats.get(pair_upper, {})
        hour_data = pair_stats.get(str(hour))

        if not hour_data:
            return 1.0, None

        trades = hour_data.get("trades", 0)
        wr = hour_data.get("wr", 0.5)
        min_trades = settings.TIME_TRACKER_MIN_TRADES

        if trades < min_trades:
            return 1.0, None

        block_threshold = settings.TIME_TRACKER_BLOCK_THRESHOLD
        boost_threshold = getattr(settings, 'TIME_TRACKER_BOOST_THRESHOLD', 0.65)

        if wr < block_threshold:
            reason = f"Hour {hour} UTC: WR {wr:.0%} < {block_threshold:.0%} ({trades} trades)"
            return 0.0, reason
        elif wr < 0.45:
            reason = f"Hour {hour} UTC: WR {wr:.0%} weak ({trades} trades)"
            return 0.7, reason
        elif wr >= boost_threshold:
            return 1.0, None  # No penalty for good hours
        else:
            return 1.0, None

    def get_stats_for_pair(self, pair: str) -> Dict[str, Dict]:
        """Get all hour stats for a pair."""
        if self._scope is None or self._scope != account_scope(get_settings()):
            return {}
        pair_upper = pair.upper().replace("/", "")
        return self._hour_stats.get(pair_upper, {})

    def needs_recompute(self, max_age_hours: int = 24) -> bool:
        """Check if stats need recomputation."""
        if (self._last_computed is None or self._scope is None
                or self._scope != account_scope(get_settings())):
            return True
        elapsed = (datetime.now(timezone.utc) - self._last_computed).total_seconds() / 3600
        return elapsed > max_age_hours


# Singleton
_tracker: Optional[TimeOfDayTracker] = None

def get_time_tracker() -> TimeOfDayTracker:
    global _tracker
    if _tracker is None:
        _tracker = TimeOfDayTracker()
    return _tracker
