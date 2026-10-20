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
        from ..trade_evidence import parse_time
        return parse_time(ts.replace('Z', '+00:00')).astimezone().replace(tzinfo=None)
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
            from ..trade_evidence import scope_closed_trades
            return scope_closed_trades(data, get_settings())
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
        # Exit mechanism does not determine the economic outcome.
        if profit > 0:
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
        from ..trade_evidence import account_scope
        scope = account_scope(get_settings())
        if mtime == cache_mtime and cache_age < _CACHE_TTL_SECONDS and _CACHE.get('by_key') and _CACHE.get('scope') == scope:
            return  # Cache fresh
        # Reload + recompute lazily; clear so that get_live_stats recomputes per key
        _CACHE['mtime'] = mtime
        _CACHE['scope'] = scope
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


# =============================================================================
# Pair Performance Blacklist
# =============================================================================

BLACKLIST_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "pair_blacklist.json"


def _load_blacklist() -> Dict[str, Any]:
    """Load the persisted blacklist from disk."""
    if not BLACKLIST_FILE.exists():
        return {"blacklisted_pairs": [], "last_updated": None, "reasons": {}}
    try:
        with open(BLACKLIST_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        from ..trade_evidence import account_scope
        scope = account_scope(get_settings())
        if not scope or not isinstance(data, dict) or data.get('scope') != scope:
            return {"blacklisted_pairs": [], "last_updated": None, "reasons": {}}
        return data
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"PairBlacklist: failed to load {BLACKLIST_FILE}: {e}")
        return {"blacklisted_pairs": [], "last_updated": None, "reasons": {}}


def _save_blacklist(data: Dict[str, Any]) -> None:
    """Persist blacklist to disk."""
    try:
        from ..trade_evidence import account_scope
        data = {**data, 'scope': account_scope(get_settings())}
        BLACKLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(BLACKLIST_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
    except OSError as e:
        logger.error(f"PairBlacklist: failed to save {BLACKLIST_FILE}: {e}")


def get_pair_performance_stats(pair: str, lookback_days: Optional[int] = None) -> Dict[str, Any]:
    """Get detailed performance stats for a single pair across ALL timeframes.

    Unlike get_live_stats() which is per (pair, timeframe), this aggregates
    all timeframes for the pair to give an overall pair-level view.

    Args:
        pair: e.g. 'NZDUSD'
        lookback_days: evaluation window (default from settings)

    Returns:
        dict with: total_trades, wins, losses, win_rate, total_pnl, avg_pnl,
                   lookback_days, trades_by_tf
    """
    settings = get_settings()
    if lookback_days is None:
        lookback_days = int(getattr(settings, 'BLACKLIST_LOOKBACK_DAYS', 30))

    trades = _load_trade_history()
    cutoff = datetime.now() - timedelta(days=lookback_days)
    pair_u = pair.upper()

    matched: List[Dict[str, Any]] = []
    for t in trades:
        if str(t.get('pair', '')).upper() != pair_u:
            continue
        if not t.get('close_reason'):
            continue
        closed_at = _parse_iso(t.get('closed_at') or t.get('opened_at'))
        if closed_at is None or closed_at < cutoff:
            continue
        matched.append(t)

    n = len(matched)
    if n == 0:
        return {
            'pair': pair_u,
            'total_trades': 0,
            'wins': 0,
            'losses': 0,
            'win_rate': 0.0,
            'total_pnl': 0.0,
            'avg_pnl': 0.0,
            'lookback_days': lookback_days,
            'trades_by_tf': {},
        }

    wins = 0
    losses = 0
    total_pnl = 0.0
    trades_by_tf: Dict[str, int] = {}

    for t in matched:
        profit = float(t.get('total_profit', 0) or 0)
        total_pnl += profit

        tf = str(t.get('timeframe', 'unknown')).upper()
        trades_by_tf[tf] = trades_by_tf.get(tf, 0) + 1

        if profit > 0:
            wins += 1
        elif profit < 0:
            losses += 1

    decided = wins + losses
    win_rate = (wins / decided) if decided > 0 else 0.0

    return {
        'pair': pair_u,
        'total_trades': n,
        'wins': wins,
        'losses': losses,
        'win_rate': float(win_rate),
        'total_pnl': round(float(total_pnl), 2),
        'avg_pnl': round(float(total_pnl / n), 3) if n > 0 else 0.0,
        'lookback_days': lookback_days,
        'trades_by_tf': trades_by_tf,
    }


def evaluate_pair_blacklist() -> Dict[str, Any]:
    """Evaluate all trading pairs and determine which should be blacklisted.

    Criteria for blacklisting:
    - At least BLACKLIST_MIN_TRADES trades in the lookback window
    - Win rate < BLACKLIST_WIN_RATE_THRESHOLD (default 45%)
    - OR total PnL < BLACKLIST_PNL_THRESHOLD (default -$10)

    Criteria for recovery (removal from blacklist):
    - Win rate > BLACKLIST_RECOVERY_WIN_RATE (default 50%)
    - AND total PnL > BLACKLIST_RECOVERY_PNL (default $0)

    Returns:
        dict with:
            blacklisted_pairs: list of pair names
            removed_pairs: list of pairs removed from blacklist this cycle
            added_pairs: list of pairs added to blacklist this cycle
            reasons: dict of pair -> reason string
            all_stats: dict of pair -> performance stats
    """
    settings = get_settings()

    if not getattr(settings, 'ENABLE_PAIR_BLACKLIST', True):
        return {
            'blacklisted_pairs': [],
            'removed_pairs': [],
            'added_pairs': [],
            'reasons': {},
            'all_stats': {},
        }

    lookback_days = int(getattr(settings, 'BLACKLIST_LOOKBACK_DAYS', 30))
    min_trades = int(getattr(settings, 'BLACKLIST_MIN_TRADES', 5))
    wr_threshold = float(getattr(settings, 'BLACKLIST_WIN_RATE_THRESHOLD', 0.45))
    pnl_threshold = float(getattr(settings, 'BLACKLIST_PNL_THRESHOLD', -10.0))
    recovery_wr = float(getattr(settings, 'BLACKLIST_RECOVERY_WIN_RATE', 0.50))
    recovery_pnl = float(getattr(settings, 'BLACKLIST_RECOVERY_PNL', 0.0))

    # Parse exempt pairs
    exempt_str = getattr(settings, 'BLACKLIST_EXEMPT_PAIRS', 'XAUUSD')
    exempt_pairs = {p.strip().upper() for p in exempt_str.split(',') if p.strip()}

    # Load current blacklist
    current_bl = _load_blacklist()
    current_blacklisted = set(current_bl.get('blacklisted_pairs', []))

    # Get all trading pairs
    from ..config import TRADING_PAIRS

    new_blacklisted = set()
    reasons: Dict[str, str] = {}
    all_stats: Dict[str, Dict[str, Any]] = {}
    added_pairs: List[str] = []
    removed_pairs: List[str] = []

    for pair in TRADING_PAIRS:
        pair_u = pair.upper()

        # Skip exempt pairs
        if pair_u in exempt_pairs:
            continue

        stats = get_pair_performance_stats(pair_u, lookback_days=lookback_days)
        all_stats[pair_u] = stats

        # Not enough trades to evaluate
        if stats['total_trades'] < min_trades:
            # If currently blacklisted but no longer enough data, keep blacklisted
            # (don't remove without evidence of recovery)
            if pair_u in current_blacklisted:
                new_blacklisted.add(pair_u)
                reasons[pair_u] = current_bl.get('reasons', {}).get(pair_u, 'insufficient data to re-evaluate')
            continue

        # Check if pair should be REMOVED from blacklist (recovery)
        if pair_u in current_blacklisted:
            if stats['win_rate'] > recovery_wr and stats['total_pnl'] > recovery_pnl:
                # Recovered! Remove from blacklist
                removed_pairs.append(pair_u)
                logger.info(
                    f"✅ BLACKLIST REMOVED: {pair_u} recovered — "
                    f"WR {stats['win_rate']:.1%} > {recovery_wr:.0%}, "
                    f"PnL ${stats['total_pnl']:.2f} > ${recovery_pnl:.2f}"
                )
            else:
                # Still underperforming, keep blacklisted
                new_blacklisted.add(pair_u)
                reason_parts = []
                if stats['win_rate'] < wr_threshold:
                    reason_parts.append(f"WR {stats['win_rate']:.0%} < {wr_threshold:.0%} threshold")
                if stats['total_pnl'] < pnl_threshold:
                    reason_parts.append(f"PnL ${stats['total_pnl']:.2f} < ${pnl_threshold:.2f} threshold")
                reasons[pair_u] = ', '.join(reason_parts) if reason_parts else 'still underperforming'
            continue

        # Check if pair should be ADDED to blacklist
        should_blacklist = False
        reason_parts = []

        if stats['win_rate'] < wr_threshold:
            should_blacklist = True
            reason_parts.append(f"WR {stats['win_rate']:.0%} < {wr_threshold:.0%} threshold")

        if stats['total_pnl'] < pnl_threshold:
            should_blacklist = True
            reason_parts.append(f"PnL ${stats['total_pnl']:.2f} < ${pnl_threshold:.2f} threshold")

        if should_blacklist:
            new_blacklisted.add(pair_u)
            reasons[pair_u] = ', '.join(reason_parts)
            added_pairs.append(pair_u)
            logger.warning(
                f"🚫 BLACKLISTED: {pair_u} — {reasons[pair_u]} "
                f"(trades={stats['total_trades']}, last {lookback_days}d)"
            )

    # Save updated blacklist
    blacklist_data = {
        'blacklisted_pairs': sorted(list(new_blacklisted)),
        'last_updated': datetime.now().isoformat(),
        'reasons': reasons,
    }
    _save_blacklist(blacklist_data)

    return {
        'blacklisted_pairs': sorted(list(new_blacklisted)),
        'removed_pairs': removed_pairs,
        'added_pairs': added_pairs,
        'reasons': reasons,
        'all_stats': all_stats,
    }


def get_blacklisted_pairs() -> set:
    """Get the current set of blacklisted pairs (from persisted file).

    This is a fast read-only check used by the monitor before signal generation.
    Does NOT re-evaluate — just reads the last saved state.

    Returns:
        set of blacklisted pair names (uppercase)
    """
    settings = get_settings()
    if not getattr(settings, 'ENABLE_PAIR_BLACKLIST', True):
        return set()

    data = _load_blacklist()
    return set(data.get('blacklisted_pairs', []))


def get_blacklist_info() -> Dict[str, Any]:
    """Get full blacklist info for API/dashboard display."""
    data = _load_blacklist()
    settings = get_settings()
    exempt_str = getattr(settings, 'BLACKLIST_EXEMPT_PAIRS', 'XAUUSD')
    exempt_pairs = [p.strip().upper() for p in exempt_str.split(',') if p.strip()]

    return {
        'enabled': getattr(settings, 'ENABLE_PAIR_BLACKLIST', True),
        'blacklisted_pairs': data.get('blacklisted_pairs', []),
        'last_updated': data.get('last_updated'),
        'reasons': data.get('reasons', {}),
        'exempt_pairs': exempt_pairs,
        'config': {
            'lookback_days': getattr(settings, 'BLACKLIST_LOOKBACK_DAYS', 30),
            'min_trades': getattr(settings, 'BLACKLIST_MIN_TRADES', 5),
            'win_rate_threshold': getattr(settings, 'BLACKLIST_WIN_RATE_THRESHOLD', 0.45),
            'pnl_threshold': getattr(settings, 'BLACKLIST_PNL_THRESHOLD', -10.0),
            'recovery_win_rate': getattr(settings, 'BLACKLIST_RECOVERY_WIN_RATE', 0.50),
            'recovery_pnl': getattr(settings, 'BLACKLIST_RECOVERY_PNL', 0.0),
        },
    }
