"""
AI Supervisor Module — LLM-based sanity check for auto-tuner decisions.

Purpose:
  • Read current stats (balance, WR, PnL, blocked pairs, recent trades)
  • Ask an LLM to review the auto-tuner's recent changes
  • Get structured verdict: OK / WARN / OVERRIDE with reasoning
  • Auto-apply low-risk overrides, notify Telegram for high-risk ones
  • Track all decisions in history/ai_supervisor_log.json for audit

The LLM never places trades or touches MT5 directly. It only:
  1. Adjusts in-memory settings (like auto-tuner does)
  2. Sends Telegram notification with reasoning

Design:
  • Runs 30 min AFTER auto-tuner (so it reviews the freshest state)
  • Uses OpenAI-compatible API (works with OpenAI, Claude, OpenRouter, local LM)
  • Fail-safe: if LLM API down, log warning and skip cycle (no changes)
  • All LLM responses parsed as JSON — enforced schema
  • Rate-limited: max 4 calls/day to control cost
"""
from __future__ import annotations

import json
import ssl
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
from loguru import logger

from .config import HISTORY_DIR, Settings, get_settings
from .auto_tuner import (
    _load_trade_history,
    _compute_global_stats,
    _compute_tf_stats,
    get_last_tune_log,
    _apply_overrides,
)

AI_SUPERVISOR_LOG_FILE = HISTORY_DIR / "ai_supervisor_log.json"
_OVERRIDES_FILE = HISTORY_DIR / "ai_supervisor_overrides.json"

# Settings the AI is allowed to override (whitelist for safety)
ALLOWED_OVERRIDES = {
    "MIN_CONFIDENCE",
    "MAX_CONFIDENCE",
    "MTF_MIN_AGREEMENT",
    "MAX_OPEN_POSITIONS",
    "MAX_DAILY_LOSS_PERCENT",
    "MAX_SIGNALS_PER_DAY",
    "RISK_PER_TRADE",
    "DISABLED_TRADE_TIMEFRAMES",
    "TP_STRATEGY",
    "MT5_EARLY_BREAKEVEN_R",
    "MT5_TP1_LOCK_R_H1",
    "MT5_TP1_LOCK_R_H4",
    "MT5_TP1_LOCK_R_D1",
    "MT5_TRAILING_STOP_PIPS",
    "PROBATIONARY_LOT_MULTIPLIER",
    "LIVE_PERF_BLOCK_RATIO",
    "POST_TARGET_MIN_CONFIDENCE",
    "POST_TARGET_RISK_MULTIPLIER",
}

# Cost/rate control
MAX_CALLS_PER_DAY = 4
DEFAULT_MODEL = "gpt-4o-mini"


async def test_connection(settings: Settings | None = None) -> bool:
    """Ping LLM API to verify AI Supervisor can connect.
    Returns True if API responds with valid content."""
    if settings is None:
        settings = get_settings()
    api_url = getattr(settings, "AI_SUPERVISOR_API_URL", "").strip()
    api_key = getattr(settings, "AI_SUPERVISOR_API_KEY", "").strip()
    model = getattr(settings, "AI_SUPERVISOR_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not api_url:
        logger.warning("[ai_supervisor] AI_SUPERVISOR_API_URL not set")
        return False
    if not api_url.endswith("/chat/completions"):
        api_url = api_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                raw = await resp.text()
                if "data: [DONE]" in raw:
                    raw = raw.split("data:")[0].strip()
                data = json.loads(raw) if raw else {}
                ok = resp.status == 200 and data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if ok:
                    logger.info("[ai_supervisor] Connection test OK")
                else:
                    logger.warning(f"[ai_supervisor] Connection test failed: HTTP {resp.status}")
                return ok
    except Exception as e:
        logger.warning(f"[ai_supervisor] Connection test failed: {e}")
        return False


def _ssl_ctx():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _load_supervisor_log() -> List[Dict[str, Any]]:
    if not AI_SUPERVISOR_LOG_FILE.exists():
        return []
    try:
        with open(AI_SUPERVISOR_LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_supervisor_log(entry: Dict[str, Any]) -> None:
    log = _load_supervisor_log()
    log.append(entry)
    log = log[-100:]  # keep last 100
    AI_SUPERVISOR_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(AI_SUPERVISOR_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)


def _daily_call_count() -> int:
    """How many times AI supervisor was called today."""
    today = datetime.now().strftime("%Y-%m-%d")
    log = _load_supervisor_log()
    return sum(1 for e in log if e.get("timestamp", "").startswith(today))


def _build_context(settings: Settings) -> Dict[str, Any]:
    """Assemble current state snapshot for the LLM."""
    trades = _load_trade_history(lookback_days=30)
    stats = _compute_global_stats(trades)
    tf_stats = _compute_tf_stats(trades)

    # Recent 20 trades summary
    recent = sorted(trades, key=lambda t: t.get("closed_at", ""))[-20:]
    recent_summary = []
    for t in recent:
        recent_summary.append({
            "pair": t.get("pair"),
            "tf": t.get("timeframe"),
            "side": t.get("side"),
            "profit": round(float(t.get("total_profit", 0) or 0), 2),
            "close_reason": t.get("close_reason"),
            "confidence": round(float(t.get("confidence", 0) or 0), 3),
            "hour_utc": (t.get("opened_at") or "")[11:13],
        })

    # Per-pair aggregation
    pair_stats = {}
    for t in trades:
        p = t.get("pair", "?")
        if p not in pair_stats:
            pair_stats[p] = {"trades": 0, "wins": 0, "pnl": 0.0}
        pair_stats[p]["trades"] += 1
        profit = float(t.get("total_profit", 0) or 0)
        pair_stats[p]["pnl"] = round(pair_stats[p]["pnl"] + profit, 2)
        if profit > 0:
            pair_stats[p]["wins"] += 1
    for p in pair_stats:
        pair_stats[p]["wr"] = round(pair_stats[p]["wins"] / pair_stats[p]["trades"], 3)

    # Get last auto-tune
    tune_log = get_last_tune_log(limit=1)
    last_tune = tune_log[-1] if tune_log else {}

    current_settings = {
        k: getattr(settings, k, None) for k in ALLOWED_OVERRIDES
    }

    return {
        "timestamp": datetime.now().isoformat(),
        "account": {
            "balance": float(getattr(settings, "ACCOUNT_SIZE", 0)),
            "daily_target": float(getattr(settings, "DAILY_PROFIT_TARGET_USD", 10)),
        },
        "stats_30d": stats,
        "tf_stats_30d": tf_stats,
        "pair_stats_30d": pair_stats,
        "recent_20_trades": recent_summary,
        "last_auto_tune": {
            "timestamp": last_tune.get("timestamp"),
            "applied_changes": last_tune.get("applied_changes", {}),
        },
        "current_settings": current_settings,
    }


def _build_prompt(context: Dict[str, Any]) -> List[Dict[str, str]]:
    system = """You are a senior forex trading risk supervisor for an automated ML trading bot.

Your job: review the bot's current state and recent auto-tuner decisions.
Decide if any SETTINGS need OVERRIDE for the next 6 hours.

Rules:
1. Prefer NO CHANGE unless you see clear evidence (min 10 trades sample).
2. Be conservative — small accounts have asymmetric ruin risk.
3. Focus on: pair blacklist, disabled timeframes, min_confidence, position limits.
4. Never override RISK_PER_TRADE upward — only downward when clear evidence of loss.
5. If sample size < 10, output verdict "OK" with empty overrides.

Output STRICT JSON only:
{
  "verdict": "OK" | "WARN" | "OVERRIDE",
  "confidence": 0.0-1.0,
  "reasoning": "1-2 sentence explanation",
  "insights": ["key observation 1", "key observation 2"],
  "overrides": {"SETTING_NAME": value},
  "recommendation": "human-readable action for the trader",
  "auto_apply": true|false
}

Only include settings you want changed in overrides.
Set auto_apply=true only if change is CLEARLY safe (e.g., tightening min_confidence when WR<40%).
Set auto_apply=false for risky changes — user will approve via Telegram.
"""

    user = f"""Review this trading bot state:

BALANCE: ${context['account']['balance']:.2f}
DAILY TARGET: ${context['account']['daily_target']:.2f}

STATS (last 30 days): {json.dumps(context['stats_30d'])}

BY TIMEFRAME: {json.dumps(context['tf_stats_30d'])}

BY PAIR: {json.dumps(context['pair_stats_30d'])}

RECENT 20 TRADES: {json.dumps(context['recent_20_trades'])}

LAST AUTO-TUNE CHANGES: {json.dumps(context['last_auto_tune'])}

CURRENT SETTINGS: {json.dumps(context['current_settings'], default=str)}

Now output your JSON verdict."""

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


async def _call_llm(messages: List[Dict[str, str]], settings: Settings) -> Optional[Dict[str, Any]]:
    """Call OpenAI-compatible LLM API. Returns parsed JSON or None on error."""
    api_url = getattr(settings, "AI_SUPERVISOR_API_URL", "").strip()
    api_key = getattr(settings, "AI_SUPERVISOR_API_KEY", "").strip()
    model = getattr(settings, "AI_SUPERVISOR_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    if not api_url:
        logger.warning("[ai_supervisor] AI_SUPERVISOR_API_URL not set")
        return None

    # Ensure /chat/completions endpoint
    if not api_url.endswith("/chat/completions"):
        api_url = api_url.rstrip("/") + "/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1000,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                api_url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60),
                ssl=_ssl_ctx(),
            ) as resp:
                raw = await resp.text()
                # Some proxies append streaming end marker — strip it
                if "data: [DONE]" in raw:
                    raw = raw.split("data:")[0].strip()
                if not raw:
                    logger.error("[ai_supervisor] Empty response body")
                    return None
                data = json.loads(raw)
                if resp.status != 200:
                    logger.error(f"[ai_supervisor] LLM API {resp.status}: {data}")
                    return None
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not content:
                    logger.warning("[ai_supervisor] Empty LLM response")
                    return None
                # Parse JSON
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    # Try to extract JSON from markdown code blocks
                    import re
                    match = re.search(r'\{[\s\S]*\}', content)
                    if match:
                        return json.loads(match.group(0))
                    logger.error(f"[ai_supervisor] Failed to parse LLM JSON: {content[:300]}")
                    return None
    except Exception as e:
        logger.error(f"[ai_supervisor] LLM call failed: {e}")
        return None


def _filter_safe_overrides(overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Only keep overrides for whitelisted settings."""
    return {k: v for k, v in overrides.items() if k in ALLOWED_OVERRIDES}


def _persist_overrides(overrides: Dict[str, Any]) -> None:
    """Save applied overrides to disk so they survive restart."""
    try:
        _OVERRIDES_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_OVERRIDES_FILE, "w", encoding="utf-8") as f:
            json.dump(overrides, f, indent=2, default=str)
        logger.debug(f"[ai_supervisor] Persisted {len(overrides)} override(s)")
    except Exception as e:
        logger.warning(f"[ai_supervisor] Failed to persist overrides: {e}")


def restore_overrides() -> int:
    """Re-apply persisted overrides after restart.
    
    Call once on app startup (after settings are loaded).
    Returns count of restored settings. Fail-safe: if file missing/corrupt, 0.
    """
    if not _OVERRIDES_FILE.exists():
        return 0
    try:
        with open(_OVERRIDES_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if not isinstance(saved, dict) or not saved:
            return 0
        settings = get_settings()
        changes = _apply_overrides(settings, saved)
        if changes:
            logger.info(f"🔁 Restored {len(changes)} AI Supervisor override(s) from {_OVERRIDES_FILE.name}")
            for k, (old, new) in changes.items():
                logger.info(f"   • {k}: {old} → {new}")
        return len(changes)
    except Exception as e:
        logger.warning(f"[ai_supervisor] Failed to restore overrides: {e}")
        return 0


async def run_ai_supervisor() -> Dict[str, Any]:
    """Run one AI supervisor cycle. Returns snapshot dict."""
    settings = get_settings()

    if not bool(getattr(settings, "ENABLE_AI_SUPERVISOR", False)):
        logger.debug("[ai_supervisor] Disabled via ENABLE_AI_SUPERVISOR")
        return {"skipped": "disabled"}

    # Rate limit
    calls_today = _daily_call_count()
    if calls_today >= MAX_CALLS_PER_DAY:
        logger.info(f"[ai_supervisor] Rate limit reached ({calls_today}/{MAX_CALLS_PER_DAY} today)")
        return {"skipped": "rate_limit", "calls_today": calls_today}

    started = datetime.now()
    context = _build_context(settings)
    messages = _build_prompt(context)

    logger.info(f"[ai_supervisor] Calling LLM (balance=${context['account']['balance']:.2f}, "
                f"trades={context['stats_30d']['total']})")

    llm_response = await _call_llm(messages, settings)
    if llm_response is None:
        entry = {
            "timestamp": started.isoformat(),
            "verdict": "ERROR",
            "reasoning": "LLM call failed",
            "context_summary": {
                "balance": context['account']['balance'],
                "trades_30d": context['stats_30d']['total'],
            },
        }
        _save_supervisor_log(entry)
        return entry

    # Parse & filter
    verdict = str(llm_response.get("verdict", "OK")).upper()
    confidence = float(llm_response.get("confidence", 0.5))
    reasoning = str(llm_response.get("reasoning", ""))
    insights = llm_response.get("insights", [])
    raw_overrides = llm_response.get("overrides", {})
    recommendation = str(llm_response.get("recommendation", ""))
    auto_apply = bool(llm_response.get("auto_apply", False))

    overrides = _filter_safe_overrides(raw_overrides)
    applied_changes = {}

    # Apply if auto_apply=true AND verdict is OVERRIDE AND confidence >= 0.7
    if verdict == "OVERRIDE" and auto_apply and confidence >= 0.7 and overrides:
        changes = _apply_overrides(settings, overrides)
        applied_changes = {k: {"old": old, "new": new} for k, (old, new) in changes.items()}
        if applied_changes:
            logger.info(f"🤖 AI Supervisor applied {len(applied_changes)} override(s) "
                        f"(conf={confidence:.2f}): {list(applied_changes.keys())}")
            # Persist ke disk biar survive restart
            _persist_overrides({k: v["new"] for k, v in applied_changes.items()})
    elif applied_changes:
        # Overrides were reverted — clear file
        _persist_overrides({})

    # Notify Telegram
    try:
        from .notifications.telegram import telegram_notifier
        if telegram_notifier._connected:
            msg = _format_telegram_message(
                verdict, confidence, reasoning, insights,
                overrides, applied_changes, recommendation, context,
            )
            await telegram_notifier.send_message(msg)
    except Exception as e:
        logger.warning(f"[ai_supervisor] Telegram notify failed: {e}")

    entry = {
        "timestamp": started.isoformat(),
        "verdict": verdict,
        "confidence": confidence,
        "reasoning": reasoning,
        "insights": insights,
        "recommendation": recommendation,
        "proposed_overrides": overrides,
        "applied_changes": applied_changes,
        "auto_applied": bool(applied_changes),
        "context_summary": {
            "balance": context['account']['balance'],
            "trades_30d": context['stats_30d']['total'],
            "win_rate_30d": context['stats_30d']['win_rate'],
        },
    }
    _save_supervisor_log(entry)
    return entry


def _format_telegram_message(
    verdict: str,
    confidence: float,
    reasoning: str,
    insights: List[str],
    overrides: Dict[str, Any],
    applied: Dict[str, Any],
    recommendation: str,
    context: Dict[str, Any],
) -> str:
    """Format supervisor review as Telegram message."""
    emoji = {"OK": "✅", "WARN": "⚠️", "OVERRIDE": "🎛️", "ERROR": "❌"}.get(verdict, "🤖")

    lines = [
        f"{emoji} *AI Supervisor Review*",
        f"Verdict: `{verdict}` (conf {confidence:.0%})",
        f"Balance: ${context['account']['balance']:.2f} | Trades 30d: {context['stats_30d']['total']} | WR: {context['stats_30d']['win_rate']*100:.1f}%",
        "",
        f"_{reasoning}_",
    ]

    if insights:
        lines.append("")
        lines.append("*Insights:*")
        for i in insights[:5]:
            lines.append(f"• {i}")

    if applied:
        lines.append("")
        lines.append("*🎛️ Auto-Applied:*")
        for k, v in applied.items():
            lines.append(f"• `{k}`: `{v['old']}` → `{v['new']}`")
    elif overrides:
        lines.append("")
        lines.append("*💡 Suggested (not applied):*")
        for k, v in overrides.items():
            lines.append(f"• `{k}` → `{v}`")

    if recommendation:
        lines.append("")
        lines.append(f"📋 *Action:* {recommendation}")

    return "\n".join(lines)


def get_last_supervisor_log(limit: int = 10) -> List[Dict[str, Any]]:
    """Return last N supervisor snapshots for dashboard."""
    log = _load_supervisor_log()
    return log[-limit:]
