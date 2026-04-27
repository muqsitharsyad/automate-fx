"""Live Performance Tracker.

Reads completed trades from ``history/trade_history.json`` and computes
per-(pair, timeframe) live trading statistics. Used by the signal generator
to dynamically scale lot size based on REAL live performance vs the model's
backtest expectation.

This complements the static backtest-based reliability gate by adding a
self-correcting feedback loop:

    backtest WR     = expectation
    live WR         = reality
    ratio = live/backtest  →  0..1+  →  lot multiplier

Behaviour (with defaults):
    ratio >= 0.90        → full lot (model meets expectations)
    0.70 <= ratio < 0.90 → 70% lot (mild underperformance)
    0.50 <= ratio < 0.70 → 40% lot (significant underperformance)
    ratio < 0.50         → BLOCK (model failing live)

Only models with at least ``MIN_LIVE_TRADES_FOR_ADJUSTMENT`` recent closed
trades will be evaluated; below that threshold the multiplier is 1.0 (no
adjustment, trust backtest).
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from loguru import logger

from ..config import HISTORY_DIR, get_settings

TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"

# Cache for parsed history (refreshed every CACHE_TTL seconds)
_CACHE_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {
    'mtime': 0.0,
    'stats_at': 0.0,
    'by_key': {},  # (pair, tf) -> stats dict
}
_CACHE_TTL_SECONDS = 60  # Refresh stats at most once per minute


def _parse_iso(ts: str) -> Optional[datetime]:
    """Parse ISO8601 timestamp robustly (handles trailing Z and microseconds)."""
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace('Z', '+00:00').split('+')[0])
    except (ValueError, AttributeError):
        return None


def _load_trade_history() -> List[Dict[str, Any]]:
    """Load raw trade history JSON. Returns empty list if missing/invalid."""
    if not TRADE_HISTORY_FILE.exists():
        return []
    try:
        with open(TRADE_HISTORY_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"LivePerformance: failed to load {TRADE_HISTORY_FILE}: {e}")
        return []


def _compute_stats_for_key(
    trades: List[Dict[str, Any]],
    pair: str,
    timeframe: str,
    lookback_days: int,
) -> Dict[str, Any]:
    """Compute live stats for a single (pair, timeframe) over the lookback window."""
    cutoff = datetime.now() - timedelta(days=lookback_days)
    pair_u = pair.upper()
    tf_u = timeframe.upper()

    matched: List[Dict[str, Any]] = []
    for t in trades:
        if str(t.get('pair', '')).upper() != pair_u:
            continue
        if str(t.get('timeframe', '')).upper() != tf_u:
            continue
        # Only consider CLOSED trades (have a close_reason and closed_at)
        if not t.get('close_reason'):
            continue
        closed_at = _parse_iso(t.get('closed_at') or t.get('opened_at'))
        if closed_at is None or closed_at < cutoff:
            continue
        matched.append(t)

    n = len(matched)
    if n == 0:
        return {
            'live_trades': 0,
            'live_wins': 0,
            'live_losses': 0,
            'live_win_rate': 0.0,
            'live_total_profit': 0.0,
            'live_avg_profit': 0.0,
            'lookback_days': lookback_days,
        }

    wins = 0
    losses = 0
    total_profit = 0.0
    for t in matched:
        profit = float(t.get('total_profit', 0) or 0)
        total_profit += profit
        # A trade is a "win" if it's profitable. SL after BE that banked TP1
        # may still be slightly positive — that counts as a win.
        # Use close_reason for clearer logic: SL with no TP hit = loss
        close_reason = str(t.get('close_reason', '')).upper()
        if close_reason == 'SL' and not t.get('tp1_hit', False):
            losses += 1
        elif profit > 0:
            wins += 1
        elif profit < 0:
            losses += 1
        # profit == 0 (rare BE) counts as neither

    decided = wins + losses
    win_rate = (wins / decided) if decided > 0 else 0.0

    return {
        'live_trades': n,
        'live_wins': wins,
        'live_losses': losses,
        'live_win_rate': float(win_rate),
        'live_total_profit': round(float(total_profit), 2),
        'live_avg_profit': round(float(total_profit / n), 3) if n > 0 else 0.0,
        'lookback_days': lookback_days,
    }


def _refresh_cache_if_needed(lookback_days: int) -> None:
    """Refresh in-memory cache when file mtime changes or TTL elapsed."""
    try:
        mtime = TRADE_HISTORY_FILE.stat().st_mtime if TRADE_HISTORY_FILE.exists() else 0.0
    except OSError:
        mtime = 0.0
    now = datetime.now().timestamp()
    with _CACHE_LOCK:
        cache_age = now - _CACHE.get('stats_at', 0.0)
        cache_mtime = _CACHE.get('mtime', 0.0)
        if mtime == cache_mtime and cache_age < _CACHE_TTL_SECONDS and _CACHE.get('by_key'):
            return  # Cache fresh
        # Reload + recompute lazily; clear so that get_live_stats recomputes per key
        _CACHE['mtime'] = mtime
        _CACHE['stats_at'] = now
        _CACHE['by_key'] = {}
        _CACHE['lookback_days'] = lookback_days
        _CACHE['raw'] = _load_trade_history()


def get_live_stats(pair: str, timeframe: str, lookback_days: Optional[int] = None) -> Dict[str, Any]:
    """Public API: returns live trading stats for (pair, timeframe).

    Args:
        pair: e.g. 'EURUSD'
        timeframe: e.g. 'H1'
        lookback_days: window size; default from settings.LIVE_PERFORMANCE_LOOKBACK_DAYS

    Returns:
        dict with live_trades, live_wins, live_losses, live_win_rate,
        live_total_profit, live_avg_profit, lookback_days.
    """
    settings = get_settings()
    if lookback_days is None:
        lookback_days = int(getattr(settings, 'LIVE_PERFORMANCE_LOOKBACK_DAYS', 30))

    _refresh_cache_if_needed(lookback_days)

    key = (pair.upper(), timeframe.upper())
    with _CACHE_LOCK:
        # Recompute if lookback_days changed since cache was built
        if _CACHE.get('lookback_days') != lookback_days:
            _CACHE['by_key'] = {}
            _CACHE['lookback_days'] = lookback_days
        if key in _CACHE['by_key']:
            return _CACHE['by_key'][key]
        trades = _CACHE.get('raw', [])
    stats = _compute_stats_for_key(trades, pair, timeframe, lookback_days)
    with _CACHE_LOCK:
        _CACHE['by_key'][key] = stats
    return stats


def evaluate_live_performance(
    pair: str,
    timeframe: str,
    backtest_win_rate: float,
) -> Dict[str, Any]:
    """Evaluate live performance vs backtest expectation and return a decision.

    Args:
        pair: trading pair
        timeframe: timeframe string (H1/H4/D1)
        backtest_win_rate: model's expected WR from backtest (0..1)

    Returns:
        dict with:
            applicable:    bool — True if we have enough live trades to adjust
            live_stats:    dict — raw stats from get_live_stats()
            ratio:         float — live_wr / backtest_wr (or 1.0 if N/A)
            lot_multiplier:float — multiplier to apply to lot size (0..1)
            should_block:  bool — True if model is failing too badly to trade
            reason:        str  — human-readable explanation
    """
    settings = get_settings()
    enabled = bool(getattr(settings, 'ENABLE_LIVE_PERFORMANCE_ADJUSTMENT', True))
    min_trades = int(getattr(settings, 'MIN_LIVE_TRADES_FOR_ADJUSTMENT', 10))
    block_threshold = float(getattr(settings, 'LIVE_PERF_BLOCK_RATIO', 0.50))
    lookback_days = int(getattr(settings, 'LIVE_PERFORMANCE_LOOKBACK_DAYS', 30))

    live_stats = get_live_stats(pair, timeframe, lookback_days=lookback_days)
    n_live = live_stats['live_trades']

    if not enabled:
        return {
            'applicable': False,
            'live_stats': live_stats,
            'ratio': 1.0,
            'lot_multiplier': 1.0,
            'should_block': False,
            'reason': 'live performance adjustment disabled',
        }

    if n_live < min_trades:
        return {
            'applicable': False,
            'live_stats': live_stats,
            'ratio': 1.0,
            'lot_multiplier': 1.0,
            'should_block': False,
            'reason': f"only {n_live} live trades (need {min_trades}) — trusting backtest",
        }

    # Sanity: avoid divide-by-zero / negative
    if backtest_win_rate <= 0:
        # No backtest WR but we have live data — base decision purely on live PnL/WR
        if live_stats['live_avg_profit'] <= 0:
            return {
                'applicable': True,
                'live_stats': live_stats,
                'ratio': 0.0,
                'lot_multiplier': 0.0,
                'should_block': True,
                'reason': f"no backtest baseline + live avg PnL ${live_stats['live_avg_profit']:+.2f} (losing money)",
            }
        return {
            'applicable': True,
            'live_stats': live_stats,
            'ratio': 1.0,
            'lot_multiplier': 1.0,
            'should_block': False,
            'reason': f"no backtest baseline but live looks healthy (WR {live_stats['live_win_rate']:.1%}, avg ${live_stats['live_avg_profit']:+.2f})",
        }

    live_wr = live_stats['live_win_rate']
    ratio = live_wr / backtest_win_rate if backtest_win_rate > 0 else 0.0

    # Decision tiers (configurable via .env if needed)
    if ratio < block_threshold:
        # Live performance < 50% of backtest expectation → block
        return {
            'applicable': True,
            'live_stats': live_stats,
            'ratio': ratio,
            'lot_multiplier': 0.0,
            'should_block': True,
            'reason': (
                f"LIVE FAILING: live WR {live_wr:.1%} is only {ratio:.0%} of backtest "
                f"{backtest_win_rate:.1%} (n={n_live}, threshold {block_threshold:.0%})"
            ),
        }
    if ratio < 0.70:
        # 50-70% — significant underperformance, reduce lot to 40%
        mult = 0.4
    elif ratio < 0.90:
        # 70-90% — mild underperformance, reduce lot to 70%
        mult = 0.7
    elif ratio < 1.10:
        # 90-110% — meets expectations, full lot
        mult = 1.0
    else:
        # >110% — outperforming! Cap at 1.0 (don't increase risk)
        mult = 1.0

    return {
        'applicable': True,
        'live_stats': live_stats,
        'ratio': float(ratio),
        'lot_multiplier': float(mult),
        'should_block': False,
        'reason': (
            f"live WR {live_wr:.1%} vs backtest {backtest_win_rate:.1%} "
            f"= {ratio:.0%} (n={n_live}) → lot {mult:.0%}"
        ),
    }


def invalidate_cache() -> None:
    """Force the next call to re-read trade_history.json."""
    with _CACHE_LOCK:
        _CACHE['mtime'] = 0.0
        _CACHE['stats_at'] = 0.0
        _CACHE['by_key'] = {}
