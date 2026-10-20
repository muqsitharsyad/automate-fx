"""
Signal Postmortem Module — Auto-review closed trades

Analyzes every closed trade to understand WHY it won or lost:
- Which features contributed to the signal
- Was the market regime favorable
- Was spread/slippage a factor
- Pattern recognition across wins vs losses

Results saved to history/postmortem_log.json and fed to AI Supervisor
for smarter future decisions.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from threading import RLock
from ..trade_evidence import scope_closed_trades, evidence_id, account_scope, parse_time, atomic_json

_POSTMORTEM_LOCK = RLock()
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from ..config import HISTORY_DIR, get_settings

TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"
POSTMORTEM_LOG_FILE = HISTORY_DIR / "postmortem_log.json"

# Only analyze trades not yet reviewed
_REVIEWED_TICKETS_FILE = HISTORY_DIR / "postmortem_reviewed.json"


def _load_reviewed_tickets() -> set:
    """Load set of already-reviewed trade tickets."""
    if not _REVIEWED_TICKETS_FILE.exists():
        return set()
    try:
        with open(_REVIEWED_TICKETS_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    except Exception:
        return set()


def _save_reviewed_tickets(tickets: set):
    """Persist reviewed ticket set."""
    with open(_REVIEWED_TICKETS_FILE, "w") as f:
        json.dump(list(tickets), f)


def _load_trade_history() -> List[Dict[str, Any]]:
    """Load all trades from history."""
    if not TRADE_HISTORY_FILE.exists():
        return []
    try:
        with open(TRADE_HISTORY_FILE, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"[postmortem] Failed to read trade history: {e}")
        return []


def _load_postmortem_log(strict=False) -> List[Dict[str, Any]]:
    """Load existing postmortem log."""
    if not POSTMORTEM_LOG_FILE.exists():
        return []
    try:
        with open(POSTMORTEM_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or any(not isinstance(r, dict) for r in data):
            raise ValueError("Invalid postmortem store")
        return data
    except (OSError, ValueError):
        if strict:
            raise
        return []


def _save_postmortem_log(log: List[Dict[str, Any]]):
    """Save postmortem log, keeping last 200 entries."""
    atomic_json(POSTMORTEM_LOG_FILE, log)


def analyze_trade(trade: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze a single closed trade and produce a postmortem report.
    
    Returns a dict with:
    - ticket, pair, timeframe, side
    - outcome: WIN/LOSS/BREAKEVEN
    - profit_usd, profit_r (R-multiple)
    - close_reason
    - duration_hours
    - insights: list of strings explaining what happened
    - issues: list of detected problems
    - score: 0-100 quality score for this trade
    """
    ticket = trade.get("ticket")
    pair = trade.get("pair", "UNKNOWN")
    timeframe = trade.get("timeframe", "H1")
    side = trade.get("side", "unknown")
    
    # Profit calculation
    total_profit = trade.get("total_profit", trade.get("profit", 0)) or 0
    entry_price = trade.get("entry_price", 0) or 0
    close_price = trade.get("close_price", 0) or 0
    stop_loss = trade.get("stop_loss", 0) or 0
    close_reason = trade.get("close_reason", "unknown")
    
    # TP hit tracking
    tp1_hit = trade.get("tp1_hit", False)
    tp2_hit = trade.get("tp2_hit", False)
    tp3_hit = trade.get("tp3_hit", False)
    sl_hit = trade.get("sl_hit", False)
    
    # Duration
    opened_at = trade.get("opened_at")
    closed_at = trade.get("closed_at")
    duration_hours = 0
    if opened_at and closed_at:
        try:
            dt_open = datetime.fromisoformat(opened_at)
            dt_close = datetime.fromisoformat(closed_at)
            duration_hours = round((dt_close - dt_open).total_seconds() / 3600, 1)
        except Exception:
            pass
    
    # R-multiple calculation from price movement (not USD / price distance).
    risk = abs(entry_price - stop_loss) if entry_price and stop_loss else 0
    profit_r = 0.0
    if risk > 0 and entry_price and close_price:
        s = str(side).upper()
        if s in ("BUY", "LONG"):
            profit_r = (close_price - entry_price) / risk
        elif s in ("SELL", "SHORT"):
            profit_r = (entry_price - close_price) / risk
        else:
            profit_r = abs(close_price - entry_price) / risk
            if total_profit < 0:
                profit_r = -profit_r
    # ponytail: partial-close R is approximate; exact R needs per-deal volume splits
    
    # Determine outcome
    if total_profit > 0.01:
        outcome = "WIN"
    elif total_profit < -0.01:
        outcome = "LOSS"
    else:
        outcome = "BREAKEVEN"
    
    # Build insights
    insights = []
    issues = []
    score = 50  # Start neutral
    
    # --- Close reason analysis ---
    if close_reason == "TP3":
        insights.append("Full TP3 hit — maximum profit extracted")
        score += 30
    elif close_reason == "TP2":
        insights.append("TP2 hit — good profit, TP3 not reached")
        score += 20
    elif close_reason == "TP1":
        insights.append("Only TP1 hit — price reversed after partial profit")
        score += 5
    elif close_reason == "SL":
        insights.append("Stop-loss close recorded; signal quality and execution causes are unproven")
        score -= 20
    elif close_reason == "TRAILING":
        insights.append("Trailing stop closed — captured partial move")
        score += 10
    elif close_reason == "BREAKEVEN":
        insights.append("Closed at breakeven — price reached TP1 then reversed")
        score += 0
    elif close_reason == "TIMEOUT":
        insights.append("Timeout close — price didn't move enough within holding period")
        issues.append("Timeout suggests weak signal or ranging market")
        score -= 5
    
    # --- Duration analysis ---
    if duration_hours > 0:
        if duration_hours < 0.5:
            insights.append(f"Very fast trade ({duration_hours}h) — could be noise/spike")
            if outcome == "LOSS":
                issues.append("Fast SL hit — possible spread/spike casualty")
                score -= 10
        elif duration_hours > 72:
            insights.append(f"Extended hold ({duration_hours}h) — check if timeframe appropriate")
            issues.append("Long hold time — capital tied up, opportunity cost")
            score -= 5
    
    # --- Partial TP analysis ---
    if tp1_hit and not tp2_hit and outcome == "LOSS":
        issues.append("TP1 hit but ended in loss — breakeven mechanism may have failed")
        score -= 15
    
    if tp1_hit and tp2_hit and not tp3_hit:
        insights.append("TP2 hit but TP3 missed — trailing stop working correctly")
    
    # --- Profit quality ---
    if profit_r > 2.0:
        insights.append(f"Excellent R-multiple: {profit_r:.1f}R")
        score += 15
    elif profit_r > 1.0:
        insights.append(f"Good R-multiple: {profit_r:.1f}R")
        score += 5
    elif profit_r < -0.5 and profit_r > -1.0:
        insights.append(f"Partial loss: {profit_r:.1f}R (not full SL)")
    elif profit_r <= -1.0:
        insights.append(f"Full SL loss: {profit_r:.1f}R")
        score -= 10
    
    # --- Pair-specific insights ---
    if "XAU" in pair.upper():
        if outcome == "LOSS" and duration_hours < 1:
            issues.append("Gold fast SL — high volatility + spread may be too aggressive for timeframe")
    
    # Clamp score
    score = max(0, min(100, score))
    
    return {
        "ticket": ticket,
        "account_login": str(trade.get("account_login", "")),
        "account_server": trade.get("account_server"),
        "evidence_id": evidence_id(trade),
        "closed_at": trade.get("closed_at"),
        "total_profit": total_profit,
        "lessons": [{"rule": ("Stop-loss close observed; investigate entry and execution, not proven causes"
                             if close_reason == "SL" else
                             "Realized " + outcome.lower() + " observed; compare matching setups before changing risk"),
                     "outcome": outcome, "close_reason": close_reason,
                     "evidence_ids": [evidence_id(trade)]}],
        "pair": pair,
        "timeframe": timeframe,
        "side": side,
        "outcome": outcome,
        "profit_usd": round(total_profit, 2),
        "profit_r": round(profit_r, 2),
        "r_method": "approximate price-movement R; partial deal volumes not modeled",
        "close_reason": close_reason,
        "duration_hours": duration_hours,
        "tp1_hit": tp1_hit,
        "tp2_hit": tp2_hit,
        "tp3_hit": tp3_hit,
        "insights": insights,
        "issues": issues,
        "score": score,
        "analyzed_at": datetime.now().isoformat(),
    }


def run_postmortem(lookback_days: int = 7) -> Dict[str, Any]:
    """Run postmortem analysis on all un-reviewed closed trades.
    
    Returns summary with:
    - total_analyzed: number of new trades analyzed
    - summary: aggregate stats (win_rate, avg_r, worst patterns)
    - reports: individual trade reports
    """
    with _POSTMORTEM_LOCK:
        trades = scope_closed_trades(_load_trade_history(), get_settings())
        log = _load_postmortem_log(strict=True)
        reviewed = {r.get("evidence_id") for r in log if isinstance(r, dict)}
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        new_trades = [t for t in trades if evidence_id(t) not in reviewed
                      and parse_time(t["closed_at"]) >= cutoff]
        if not new_trades:
            return {"total_analyzed": 0, "summary": {}, "reports": []}
        reports = [analyze_trade(t) for t in new_trades]
        # The reports ARE the reviewed marker: one atomic commit, no crash gap.
        _save_postmortem_log(log + reports)
    
    # Build summary
    wins = [r for r in reports if r["outcome"] == "WIN"]
    losses = [r for r in reports if r["outcome"] == "LOSS"]
    be = [r for r in reports if r["outcome"] == "BREAKEVEN"]
    
    avg_r = sum(r["profit_r"] for r in reports) / len(reports) if reports else 0
    avg_score = sum(r["score"] for r in reports) / len(reports) if reports else 0
    
    # Find worst patterns
    issue_counts: Dict[str, int] = {}
    for r in reports:
        for issue in r["issues"]:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    top_issues = sorted(issue_counts.items(), key=lambda x: -x[1])[:5]
    
    # Pair breakdown
    pair_stats: Dict[str, Dict] = {}
    for r in reports:
        p = r["pair"]
        if p not in pair_stats:
            pair_stats[p] = {"wins": 0, "losses": 0, "total_r": 0}
        if r["outcome"] == "WIN":
            pair_stats[p]["wins"] += 1
        elif r["outcome"] == "LOSS":
            pair_stats[p]["losses"] += 1
        pair_stats[p]["total_r"] += r["profit_r"]
    
    # Timeframe breakdown
    tf_stats: Dict[str, Dict] = {}
    for r in reports:
        tf = r["timeframe"]
        if tf not in tf_stats:
            tf_stats[tf] = {"wins": 0, "losses": 0, "total_r": 0}
        if r["outcome"] == "WIN":
            tf_stats[tf]["wins"] += 1
        elif r["outcome"] == "LOSS":
            tf_stats[tf]["losses"] += 1
        tf_stats[tf]["total_r"] += r["profit_r"]
    
    summary = {
        "total_trades": len(reports),
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(be),
        "win_rate": round(len(wins) / max(1, len(wins) + len(losses)) * 100, 1),
        "avg_r": round(avg_r, 2),
        "avg_score": round(avg_score, 1),
        "total_profit_usd": round(sum(r["profit_usd"] for r in reports), 2),
        "best_trade": max(reports, key=lambda r: r["profit_r"]) if reports else None,
        "worst_trade": min(reports, key=lambda r: r["profit_r"]) if reports else None,
        "top_issues": top_issues,
        "pair_breakdown": pair_stats,
        "timeframe_breakdown": tf_stats,
    }
    
    logger.info(
        f"📊 Postmortem: {len(reports)} trades analyzed | "
        f"WR={summary['win_rate']}% | Avg R={avg_r:.2f} | "
        f"P&L=${summary['total_profit_usd']:.2f} | "
        f"Avg Score={avg_score:.0f}/100"
    )
    
    if top_issues:
        logger.warning(f"⚠️ Top issues: {', '.join(f'{issue} ({count}x)' for issue, count in top_issues[:3])}")
    
    return {
        "total_analyzed": len(reports),
        "summary": summary,
        "reports": reports,
    }


def get_postmortem_summary(lookback_days: int = 30) -> Dict[str, Any]:
    """Get aggregate postmortem stats from log (no new analysis).
    
    Used by AI Supervisor to get insights for review.
    """
    log = _load_postmortem_log()
    if not log:
        return {"total_trades": 0, "message": "No postmortem data yet"}
    
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    recent = [r for r in scope_closed_trades(log, get_settings())
              if r.get("evidence_id") == evidence_id(r)
              and parse_time(r["closed_at"]) >= cutoff]
    
    if not recent:
        return {"total_trades": 0, "message": "No recent postmortem data"}
    
    wins = [r for r in recent if r.get("outcome") == "WIN"]
    losses = [r for r in recent if r.get("outcome") == "LOSS"]
    
    # Collect all issues
    issue_counts: Dict[str, int] = {}
    for r in recent:
        for issue in r.get("issues", []):
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    
    # Worst pairs
    pair_r: Dict[str, List[float]] = {}
    for r in recent:
        p = r.get("pair", "?")
        pair_r.setdefault(p, []).append(r.get("profit_r", 0))
    pair_avg_r = {p: round(sum(rs) / len(rs), 2) for p, rs in pair_r.items()}
    
    return {
        "total_trades": len(recent),
        "win_rate": round(len(wins) / max(1, len(wins) + len(losses)) * 100, 1),
        "avg_r": round(sum(r.get("profit_r", 0) for r in recent) / len(recent), 2),
        "avg_score": round(sum(r.get("score", 50) for r in recent) / len(recent), 1),
        "top_issues": sorted(issue_counts.items(), key=lambda x: -x[1])[:5],
        "pair_avg_r": pair_avg_r,
        "worst_pair": min(pair_avg_r, key=pair_avg_r.get) if pair_avg_r else None,
        "best_pair": max(pair_avg_r, key=pair_avg_r.get) if pair_avg_r else None,
    }
