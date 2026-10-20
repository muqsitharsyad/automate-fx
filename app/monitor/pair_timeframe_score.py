"""Pair-timeframe scoring and blocking.

Combines recent live trade history with model backtest metadata to produce a
simple operational score for each pair/timeframe. The monitor uses this as an
extra guard so new entries favor combinations that have either proven live
performance or strong model evidence.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from loguru import logger

from ..config import HISTORY_DIR, MODELS_DIR, DATA_DIR, TRADING_PAIRS, SIGNAL_TIMEFRAMES, get_settings
from ..trade_evidence import account_scope, scope_closed_trades


TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"
SCORE_FILE = DATA_DIR / "pair_timeframe_scores.json"


def _parse_dt(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00").split("+")[0])
    except Exception:
        return None


def _load_history() -> List[Dict[str, Any]]:
    if not TRADE_HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(TRADE_HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning(f"Failed to load trade history for pair-timeframe scoring: {e}")
        return []


def _model_score(pair: str, timeframe: str) -> Dict[str, Any]:
    path = MODELS_DIR / f"{pair}_{timeframe}.joblib"
    if not path.exists():
        return {"exists": False, "score": 0.0, "win_rate": 0.0, "trades": 0, "avg_pnl_r": 0.0}

    try:
        artifact = joblib.load(path, mmap_mode=None)
        bt = artifact.get("backtest_results", {}) or {}
        sim = bt.get("trading_simulation", {}) or {}
        trades = int(sim.get("executed_trades", sim.get("total_trades", bt.get("total_trades", 0))) or 0)
        win_rate = float(sim.get("win_rate", sim.get("realistic_win_rate", 0)) or 0)
        if win_rate > 1:
            win_rate = win_rate / 100.0
        avg_pnl_r = float(sim.get("avg_pnl_r", sim.get("expectancy_r", 0)) or 0)
        profit_factor = float(sim.get("profit_factor", 0) or 0)

        score = 50.0
        score += (win_rate - 0.45) * 100.0
        score += min(trades, 80) * 0.20
        score += max(-20.0, min(20.0, avg_pnl_r * 20.0))
        if profit_factor:
            score += max(-10.0, min(15.0, (profit_factor - 1.0) * 15.0))

        return {
            "exists": True,
            "score": round(max(0.0, min(100.0, score)), 1),
            "win_rate": round(win_rate, 4),
            "trades": trades,
            "avg_pnl_r": round(avg_pnl_r, 4),
            "profit_factor": round(profit_factor, 3) if profit_factor else 0.0,
        }
    except Exception as e:
        logger.warning(f"Failed to score model {pair}_{timeframe}: {e}")
        return {"exists": False, "score": 0.0, "win_rate": 0.0, "trades": 0, "avg_pnl_r": 0.0}


def _live_score(pair: str, timeframe: str, trades: List[Dict[str, Any]], lookback_days: int) -> Dict[str, Any]:
    cutoff = datetime.now() - timedelta(days=lookback_days)
    pair_u = pair.upper()
    tf_u = timeframe.upper()
    matched = []

    for trade in trades:
        if str(trade.get("pair", "")).upper() != pair_u:
            continue
        if str(trade.get("timeframe", "")).upper() != tf_u:
            continue
        closed_at = _parse_dt(trade.get("closed_at") or trade.get("opened_at") or trade.get("created_at"))
        if closed_at is None or closed_at < cutoff:
            continue
        if not trade.get("close_reason") and "total_profit" not in trade:
            continue
        matched.append(trade)

    n = len(matched)
    if n == 0:
        return {"trades": 0, "wins": 0, "win_rate": 0.0, "total_profit": 0.0, "avg_profit": 0.0, "score": None}

    wins = 0
    total_profit = 0.0
    for trade in matched:
        profit = float(trade.get("total_profit", trade.get("final_profit", trade.get("profit", 0))) or 0)
        total_profit += profit
        if profit > 0:
            wins += 1

    win_rate = wins / n if n else 0.0
    avg_profit = total_profit / n if n else 0.0
    score = 50.0 + (win_rate - 0.45) * 100.0 + max(-25.0, min(25.0, avg_profit * 3.0))
    score += min(n, 30) * 0.5

    return {
        "trades": n,
        "wins": wins,
        "win_rate": round(win_rate, 4),
        "total_profit": round(total_profit, 2),
        "avg_profit": round(avg_profit, 3),
        "score": round(max(0.0, min(100.0, score)), 1),
    }


def evaluate_pair_timeframe_scores() -> Dict[str, Any]:
    settings = get_settings()
    lookback_days = int(getattr(settings, "LIVE_PERFORMANCE_LOOKBACK_DAYS", 14))
    min_live_trades = int(getattr(settings, "PAIR_TF_MIN_LIVE_TRADES", 4))
    min_score = float(getattr(settings, "PAIR_TF_MIN_SCORE", 45.0))

    history = scope_closed_trades(_load_history(), settings)
    scores: Dict[str, Any] = {}
    blocked = []

    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            key = f"{pair}_{timeframe}"
            model = _model_score(pair, timeframe)
            live = _live_score(pair, timeframe, history, lookback_days)

            if live["score"] is not None and live["trades"] >= min_live_trades:
                score = live["score"]
                source = "live"
            else:
                score = model["score"]
                source = "model"

            reason = "ok"
            should_block = False
            if not model["exists"]:
                should_block = True
                reason = "missing_model"
            elif live["trades"] >= min_live_trades and live["total_profit"] < 0 and live["win_rate"] < 0.40:
                should_block = True
                reason = "poor_live_performance"
            elif score < min_score:
                should_block = True
                reason = "low_score"

            record = {
                "pair": pair,
                "timeframe": timeframe,
                "score": round(float(score or 0), 1),
                "source": source,
                "blocked": should_block,
                "reason": reason,
                "model": model,
                "live": live,
            }
            scores[key] = record
            if should_block:
                blocked.append(key)

    result = {
        "scope": account_scope(settings),
        "updated_at": datetime.now().isoformat(),
        "lookback_days": lookback_days,
        "min_score": min_score,
        "min_live_trades": min_live_trades,
        "blocked": blocked,
        "scores": scores,
    }
    SCORE_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_pair_timeframe_scores() -> Dict[str, Any]:
    if not SCORE_FILE.exists():
        return evaluate_pair_timeframe_scores()
    try:
        data = json.loads(SCORE_FILE.read_text(encoding="utf-8"))
        scope = account_scope(get_settings())
        if scope is not None and isinstance(data, dict) and data.get("scope") == scope:
            return data
    except Exception:
        pass
    return evaluate_pair_timeframe_scores()


def should_block_pair_timeframe(pair: str, timeframe: str) -> Dict[str, Any]:
    settings = get_settings()
    if not bool(getattr(settings, "ENABLE_PAIR_TIMEFRAME_SCORING", True)):
        return {"blocked": False, "reason": "scoring_disabled"}
    scores = load_pair_timeframe_scores()
    record = scores.get("scores", {}).get(f"{pair.upper()}_{timeframe.upper()}")
    if not record:
        return {"blocked": False, "reason": "no_score"}
    return record
