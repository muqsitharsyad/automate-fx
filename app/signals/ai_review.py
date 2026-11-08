"""
Per-Signal AI Review Module.

Provides pre-order sanity check for generated trading signals before MT5 execution.
Authority is strictly limited to accept/reject (APPROVE / VETO).
Cannot modify pair, side, entry price, position size, stop loss, take profit,
confidence, or any order parameters.

Modes:
  OFF: Passthrough, no AI review calls.
  SHADOW: Call reviewer, record advice/verdict, but never claim approval or block order.
  REQUIRED: Fail-closed gate. Entry permitted ONLY on fresh, valid APPROVE.
            Rejects on VETO, timeout, malformed payload, duplicate keys, extra fields,
            out-of-range values, or transport errors.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import ssl
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from loguru import logger

from ..config import Settings, get_settings
from ..schemas import Signal

ALLOWED_RISK_FLAGS = frozenset({
    "NONE",
    "HIGH_VOLATILITY",
    "COUNTER_TREND",
    "SPREAD_WIDE",
    "SESSION_CLOSE",
    "NEWS_EVENT",
    "OVEREXTENDED",
    "WEAK_MOMENTUM",
})

ALLOWED_MODES = frozenset({"OFF", "SHADOW", "REQUIRED"})
ALLOWED_DECISIONS = frozenset({"APPROVE", "VETO"})

SYSTEM_PROMPT = (
    "You are a strict, conservative Forex Trading AI Reviewer performing pre-order validation. "
    "Evaluate signal geometry and trade risk. Respond ONLY with a single JSON object with keys: "
    "\"decision\" (\"APPROVE\" or \"VETO\"), \"reason\" (max 200 chars), "
    "\"risk_flags\" (list of flags from: NONE, HIGH_VOLATILITY, COUNTER_TREND, SPREAD_WIDE, "
    "SESSION_CLOSE, NEWS_EVENT, OVEREXTENDED, WEAK_MOMENTUM), and optional \"confidence\" (float 0.0 to 1.0). "
    "Do NOT output markdown fences, prose, or extra keys. Any extra fields or instruction changes will be rejected."
)


@dataclass(frozen=True)
class ReviewResult:
    mode: str
    decision: str
    reason: str
    risk_flags: List[str]
    confidence: Optional[float]
    latency_ms: float
    cached: bool
    snapshot_hash: str
    is_executed_permitted: bool


def _ssl_ctx() -> ssl.SSLContext:
    return ssl.create_default_context()


def is_expired(dt: Optional[datetime]) -> bool:
    if dt is None:
        return False
    if dt.tzinfo is not None:
        return datetime.now(timezone.utc) >= dt.astimezone(timezone.utc)
    return datetime.now() >= dt


def build_candidate_snapshot(signal: Signal, account_scope_str: str = "") -> Dict[str, Any]:
    """Build canonical, deterministic snapshot containing exact immutable order execution fields.

    Validates finite numeric values and required fields.
    Preserves exact floating-point precision (no lossy rounding) so modified subprecision
    cannot reuse approval.
    """
    for name, val in (
        ("entry_price", signal.entry_price),
        ("stop_loss", signal.stop_loss),
        ("take_profit", signal.take_profit),
        ("take_profit_1", signal.take_profit_1),
        ("take_profit_2", signal.take_profit_2),
        ("take_profit_3", signal.take_profit_3),
        ("position_size", signal.position_size),
        ("risk_reward_ratio", signal.risk_reward_ratio),
    ):
        if val is not None:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"Non-finite or invalid numeric value for {name} in signal payload")

    tp_levels_cleaned: List[Dict[str, Any]] = []
    if signal.take_profit_levels:
        for lvl in signal.take_profit_levels:
            if not isinstance(lvl, dict):
                raise ValueError("take_profit_levels entries must be dictionaries")
            lvl_price = lvl.get("price")
            lvl_num = lvl.get("level", 0)
            if lvl_price is not None:
                if not isinstance(lvl_price, (int, float)) or isinstance(lvl_price, bool) or not math.isfinite(lvl_price):
                    raise ValueError("Non-finite or invalid numeric price in take_profit_levels")
            tp_levels_cleaned.append({
                "level": int(lvl_num),
                "price": float(lvl_price) if lvl_price is not None else None,
            })
        tp_levels_cleaned.sort(key=lambda x: x["level"])

    side_str = signal.side.value if hasattr(signal.side, "value") else str(signal.side)

    # Technical context from signal (bounded and verified, never fabricated)
    ta = signal.technical_analysis
    mh = signal.market_health
    ind = signal.indicators

    trend_dir = str(ta.trend_direction).strip() if ta and ta.trend_direction else "unknown"
    trend_str = str(ta.trend_strength).strip() if ta and ta.trend_strength else "unknown"
    momentum = str(ta.momentum).strip() if ta and ta.momentum else (str(mh.momentum).strip() if mh and mh.momentum else "unknown")
    volatility = str(mh.volatility).strip() if mh and mh.volatility else "unknown"

    rsi = float(ind.rsi14) if ind and ind.rsi14 is not None and isinstance(ind.rsi14, (int, float)) and math.isfinite(ind.rsi14) and not isinstance(ind.rsi14, bool) else None
    adx = float(ind.adx) if ind and ind.adx is not None and isinstance(ind.adx, (int, float)) and math.isfinite(ind.adx) and not isinstance(ind.adx, bool) else None
    atr = float(ind.atr14) if ind and ind.atr14 is not None and isinstance(ind.atr14, (int, float)) and math.isfinite(ind.atr14) and not isinstance(ind.atr14, bool) else None

    # Expiry and creation timestamps (ISO string)
    valid_until_str = None
    if signal.valid_until is not None:
        valid_until_str = signal.valid_until.isoformat()

    created_at_str = None
    if signal.created_at is not None:
        created_at_str = signal.created_at.isoformat()

    return {
        "signal_id": str(signal.id or ""),
        "pair": str(signal.pair),
        "timeframe": str(signal.timeframe),
        "side": str(side_str),
        "entry_price": float(signal.entry_price),
        "stop_loss": float(signal.stop_loss) if signal.stop_loss is not None else None,
        "take_profit": float(signal.take_profit) if signal.take_profit is not None else None,
        "take_profit_1": float(signal.take_profit_1) if signal.take_profit_1 is not None else None,
        "take_profit_2": float(signal.take_profit_2) if signal.take_profit_2 is not None else None,
        "take_profit_3": float(signal.take_profit_3) if signal.take_profit_3 is not None else None,
        "take_profit_levels": tp_levels_cleaned,
        "position_size": float(signal.position_size) if signal.position_size is not None else None,
        "risk_reward_ratio": float(signal.risk_reward_ratio) if signal.risk_reward_ratio is not None else None,
        "valid_until": valid_until_str,
        "created_at": created_at_str,
        "trend_direction": trend_dir,
        "trend_strength": trend_str,
        "momentum": momentum,
        "volatility": volatility,
        "rsi14": rsi,
        "adx": adx,
        "atr14": atr,
        "news_event": "unknown",
        "account_scope": str(account_scope_str),
    }


def hash_candidate_snapshot(snapshot: Dict[str, Any]) -> str:
    """Deterministic hash of candidate snapshot using sorted canonical JSON."""
    raw = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_review_response(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strict JSON parser: rejects markdown fences, extra keys, duplicate keys, non-finite values, and leading/trailing prose."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    if len(raw_text) > 4096:
        return None

    content = raw_text.strip()
    # Reject markdown fences strictly per exact JSON contract
    if content.startswith("```") or "```" in content:
        return None

    def reject_constant(val):
        raise ValueError("Non-finite JSON constants prohibited")

    def unique_object(pairs):
        obj = {}
        for k, v in pairs:
            if not isinstance(k, str):
                raise ValueError("JSON keys must be strings")
            if k in obj:
                raise ValueError(f"Duplicate key: {k}")
            obj[k] = v
        return obj

    try:
        data = json.loads(
            content,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (ValueError, TypeError, RecursionError):
        return None

    if not isinstance(data, dict):
        return None

    # Strict key check: extra keys strictly rejected!
    allowed_keys = {"decision", "reason", "risk_flags", "confidence"}
    required_keys = {"decision", "reason", "risk_flags"}
    data_keys = set(data.keys())
    if not required_keys.issubset(data_keys) or not data_keys.issubset(allowed_keys):
        return None

    decision = data.get("decision")
    if decision not in ALLOWED_DECISIONS:
        return None

    reason = data.get("reason")
    if not isinstance(reason, str) or not (0 < len(reason) <= 200):
        return None

    flags = data.get("risk_flags")
    if not isinstance(flags, list) or len(flags) > 5:
        return None
    for f in flags:
        if not isinstance(f, str) or f not in ALLOWED_RISK_FLAGS:
            return None

    confidence = data.get("confidence")
    if confidence is not None:
        if type(confidence) not in (int, float) or isinstance(confidence, bool):
            return None
        if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
            return None

    return {
        "decision": decision,
        "reason": reason,
        "risk_flags": list(flags),
        "confidence": float(confidence) if confidence is not None else None,
    }


def _clean_str(val: Any) -> str:
    s = str(val or "unknown").strip()
    return re.sub(r"[^\w.-]", "", s)[:32] or "unknown"


def format_user_prompt(snapshot: Dict[str, Any]) -> str:
    """Format user prompt including verified bounded technical context.
    
    Untrusted strings are sanitized.
    Account scope is kept locally and NEVER sent in prompt.
    Missing fields like news are declared as explicit unknown.
    """
    clean_pair = _clean_str(snapshot.get("pair"))
    clean_tf = _clean_str(snapshot.get("timeframe"))
    clean_side = _clean_str(snapshot.get("side"))
    clean_trend_dir = _clean_str(snapshot.get("trend_direction"))
    clean_trend_str = _clean_str(snapshot.get("trend_strength"))
    clean_momentum = _clean_str(snapshot.get("momentum"))
    clean_volatility = _clean_str(snapshot.get("volatility"))

    return (
        f"Pair: {clean_pair}\n"
        f"Timeframe: {clean_tf}\n"
        f"Side: {clean_side}\n"
        f"Entry: {snapshot.get('entry_price')}\n"
        f"Stop Loss: {snapshot.get('stop_loss')}\n"
        f"Take Profit: {snapshot.get('take_profit')}\n"
        f"TP1: {snapshot.get('take_profit_1')}\n"
        f"TP2: {snapshot.get('take_profit_2')}\n"
        f"TP3: {snapshot.get('take_profit_3')}\n"
        f"Risk/Reward: {snapshot.get('risk_reward_ratio')}\n"
        f"Position Size: {snapshot.get('position_size')}\n"
        f"Trend: {clean_trend_dir} (strength: {clean_trend_str})\n"
        f"Momentum: {clean_momentum}\n"
        f"Volatility: {clean_volatility}\n"
        f"RSI14: {snapshot.get('rsi14', 'unknown')}\n"
        f"ADX: {snapshot.get('adx', 'unknown')}\n"
        f"ATR14: {snapshot.get('atr14', 'unknown')}\n"
        f"News Event: unknown\n"
        "Output JSON verdict:"
    )


class SignalAIReviewer:
    """Bounded, thread-safe AI Review service for trading signals."""

    def __init__(self, max_cache_entries: int = 100, default_ttl_seconds: int = 180):
        # ponytail: in-memory dict cache suffices; add SQLite when persistent review replay requested.
        self._max_cache_entries = max(10, min(1000, max_cache_entries))
        self._default_ttl = max(10, min(600, default_ttl_seconds))
        self._cache: Dict[str, Tuple[Dict[str, Any], float, Optional[datetime]]] = {}
        self._inflight: Dict[str, asyncio.Future] = {}
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._lock = asyncio.Lock()

    def _get_semaphore(self, concurrency: int) -> asyncio.Semaphore:
        bounded_limit = max(1, min(5, concurrency))
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(bounded_limit)
        return self._semaphore

    def clear_cache(self) -> None:
        self._cache.clear()
        self._inflight.clear()

    async def review_signal(
        self,
        signal: Signal,
        settings: Optional[Settings] = None,
        account_scope_str: str = "",
    ) -> ReviewResult:
        """Review candidate signal under configured mode."""
        if settings is None:
            settings = get_settings()

        raw_mode = getattr(settings, "SIGNAL_AI_REVIEW_MODE", "OFF")
        if not isinstance(raw_mode, str):
            logger.error(f"[signal_ai_review] Invalid review mode type: {type(raw_mode)}")
            return ReviewResult(
                mode=str(raw_mode),
                decision="ERROR",
                reason="invalid_configured_mode",
                risk_flags=[],
                confidence=None,
                latency_ms=0.0,
                cached=False,
                snapshot_hash="",
                is_executed_permitted=False,
            )
        mode = raw_mode.upper().strip()
        if mode not in ALLOWED_MODES:
            logger.error(f"[signal_ai_review] Unknown review mode '{raw_mode}'; failing closed")
            return ReviewResult(
                mode=mode,
                decision="ERROR",
                reason="invalid_configured_mode",
                risk_flags=[],
                confidence=None,
                latency_ms=0.0,
                cached=False,
                snapshot_hash="",
                is_executed_permitted=False,
            )

        if mode == "OFF":
            return ReviewResult(
                mode="OFF",
                decision="SKIPPED",
                reason="review_disabled",
                risk_flags=[],
                confidence=None,
                latency_ms=0.0,
                cached=False,
                snapshot_hash="",
                is_executed_permitted=True,
            )

        start_time = time.monotonic()
        try:
            snapshot = build_candidate_snapshot(signal, account_scope_str)
            snapshot_hash = hash_candidate_snapshot(snapshot)
        except Exception as e:
            logger.error(f"[signal_ai_review] Snapshot validation error: {e}")
            return ReviewResult(
                mode=mode,
                decision="ERROR",
                reason="invalid_signal_payload",
                risk_flags=[],
                confidence=None,
                latency_ms=0.0,
                cached=False,
                snapshot_hash="",
                is_executed_permitted=(mode != "REQUIRED"),
            )

        cache_key = f"{snapshot['pair']}:{snapshot['timeframe']}:{snapshot_hash}"
        now_mono = time.monotonic()
        now_utc = datetime.now(timezone.utc)

        # Check in-memory bounded cache
        async with self._lock:
            if cache_key in self._cache:
                verdict, cached_mono, valid_until = self._cache[cache_key]
                is_valid = True
                if valid_until is not None and is_expired(valid_until):
                    is_valid = False

                if (now_mono - cached_mono <= self._default_ttl) and is_valid:
                    latency_ms = (time.monotonic() - start_time) * 1000.0
                    return ReviewResult(
                        mode=mode,
                        decision=verdict["decision"],
                        reason=verdict["reason"],
                        risk_flags=verdict["risk_flags"],
                        confidence=verdict.get("confidence"),
                        latency_ms=latency_ms,
                        cached=True,
                        snapshot_hash=snapshot_hash,
                        is_executed_permitted=(mode != "REQUIRED" or verdict["decision"] == "APPROVE"),
                    )
                else:
                    self._cache.pop(cache_key, None)

        # Single-flight deduplication
        async with self._lock:
            if cache_key in self._inflight:
                fut = self._inflight[cache_key]
                is_owner = False
            else:
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                self._inflight[cache_key] = fut
                is_owner = True

        verdict_dict: Optional[Dict[str, Any]] = None
        timeout_sec = float(getattr(settings, "SIGNAL_AI_REVIEW_TIMEOUT_SECONDS", 10.0))
        timeout_sec = max(1.0, min(30.0, timeout_sec))

        try:
            if not is_owner:
                try:
                    verdict_dict = await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_sec)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    verdict_dict = None
            else:
                try:
                    verdict_dict = await asyncio.wait_for(
                        self._execute_network_call(snapshot, settings, timeout_sec),
                        timeout=timeout_sec,
                    )
                    if not fut.done():
                        fut.set_result(verdict_dict)
                except asyncio.CancelledError:
                    if not fut.done():
                        fut.cancel()
                    raise
                except Exception as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                    verdict_dict = None
        finally:
            if is_owner:
                async with self._lock:
                    self._inflight.pop(cache_key, None)
                if fut.done() and not fut.cancelled():
                    _ = fut.exception()

        latency_ms = (time.monotonic() - start_time) * 1000.0

        if verdict_dict is not None and verdict_dict.get("decision") == "APPROVE":
            async with self._lock:
                if len(self._cache) >= self._max_cache_entries:
                    oldest_key = next(iter(self._cache))
                    self._cache.pop(oldest_key, None)
                self._cache[cache_key] = (verdict_dict, time.monotonic(), signal.valid_until)

        if verdict_dict is None:
            return ReviewResult(
                mode=mode,
                decision="ERROR",
                reason="ai_review_failed",
                risk_flags=[],
                confidence=None,
                latency_ms=latency_ms,
                cached=False,
                snapshot_hash=snapshot_hash,
                is_executed_permitted=(mode != "REQUIRED"),
            )

        decision = verdict_dict["decision"]
        reason = verdict_dict["reason"]
        risk_flags = verdict_dict["risk_flags"]
        confidence = verdict_dict.get("confidence")

        # In REQUIRED mode, ONLY fresh APPROVE permits order.
        # In SHADOW mode, orders always proceed (advice recorded).
        is_permitted = (mode != "REQUIRED") or (decision == "APPROVE")
        if mode == "REQUIRED" and decision != "APPROVE":
            reason = "ai_veto"

        return ReviewResult(
            mode=mode,
            decision=decision,
            reason=reason,
            risk_flags=risk_flags,
            confidence=confidence,
            latency_ms=latency_ms,
            cached=False,
            snapshot_hash=snapshot_hash,
            is_executed_permitted=is_permitted,
        )

    async def _execute_network_call(
        self,
        snapshot: Dict[str, Any],
        settings: Settings,
        timeout_seconds: float,
    ) -> Optional[Dict[str, Any]]:
        """Call OpenAI-compatible completion endpoint under bounded timeout and concurrency."""
        api_url = (
            getattr(settings, "SIGNAL_AI_REVIEW_API_URL", None)
            or getattr(settings, "AI_SUPERVISOR_API_URL", "")
        )
        api_url = str(api_url).strip() if api_url else ""

        api_key = (
            getattr(settings, "SIGNAL_AI_REVIEW_API_KEY", None)
            or getattr(settings, "AI_SUPERVISOR_API_KEY", "")
        )
        api_key = str(api_key).strip() if api_key else ""

        # DO NOT fallback to guess alias 'cx/gpt-5.4-mini'; inherit existing supervisor or fail missing model
        model = (
            getattr(settings, "SIGNAL_AI_REVIEW_MODEL", None)
            or getattr(settings, "AI_SUPERVISOR_MODEL", "")
        )
        model = str(model).strip() if model else ""

        if not api_url:
            logger.warning("[signal_ai_review] API URL not configured")
            return None

        if not model:
            logger.warning("[signal_ai_review] Model not configured (no SIGNAL_AI_REVIEW_MODEL or AI_SUPERVISOR_MODEL)")
            return None

        if not api_url.endswith("/chat/completions"):
            api_url = api_url.rstrip("/") + "/chat/completions"

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_prompt(snapshot)},
            ],
            "temperature": 0.1,
            "max_tokens": 150,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        concurrency = getattr(settings, "SIGNAL_AI_REVIEW_MAX_CONCURRENCY", 2)
        sem = self._get_semaphore(concurrency)

        async with sem:
            try:
                client_timeout = aiohttp.ClientTimeout(total=timeout_seconds)
                async with aiohttp.ClientSession(timeout=client_timeout) as session:
                    async with session.post(
                        api_url,
                        json=payload,
                        headers=headers,
                        ssl=_ssl_ctx(),
                    ) as resp:
                        if resp.status != 200:
                            logger.warning(f"[signal_ai_review] HTTP status {resp.status}")
                            return None

                        # Cap body safely on chunked or streaming HTTP
                        chunks = []
                        total_bytes = 0
                        max_bytes = 4096
                        while True:
                            chunk = await resp.content.read(min(1024, max_bytes - total_bytes + 1))
                            if not chunk:
                                break
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                logger.warning("[signal_ai_review] Response exceeds 4096 bytes limit")
                                resp.close()
                                return None
                            chunks.append(chunk)

                        content_bytes = b"".join(chunks)
                        try:
                            outer = json.loads(content_bytes.decode("utf-8", errors="replace"))
                        except Exception:
                            return None

                        if not isinstance(outer, dict):
                            return None

                        choices = outer.get("choices")
                        if not isinstance(choices, list) or len(choices) == 0:
                            return None

                        first_choice = choices[0]
                        if not isinstance(first_choice, dict):
                            return None

                        finish_reason = first_choice.get("finish_reason")
                        if finish_reason is not None and finish_reason not in ("stop", "end_turn", "length"):
                            logger.warning(f"[signal_ai_review] Non-stop finish_reason: {finish_reason}")
                            return None

                        message = first_choice.get("message")
                        if not isinstance(message, dict):
                            return None

                        content = message.get("content")
                        if not isinstance(content, str) or not content.strip():
                            rc = message.get("reasoning_content")
                            if isinstance(rc, str) and rc.strip():
                                content = rc
                            else:
                                return None

                        return parse_review_response(content)
            except asyncio.TimeoutError:
                logger.warning("[signal_ai_review] Review call timed out")
                return None
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[signal_ai_review] Review call failed: {type(e).__name__}")
                return None


_GLOBAL_REVIEWER: Optional[SignalAIReviewer] = None


def get_signal_ai_reviewer(settings: Optional[Settings] = None) -> SignalAIReviewer:
    global _GLOBAL_REVIEWER
    if _GLOBAL_REVIEWER is None:
        ttl = getattr(settings, "SIGNAL_AI_REVIEW_CACHE_TTL_SECONDS", 180) if settings else 180
        max_entries = getattr(settings, "SIGNAL_AI_REVIEW_MAX_CACHE_ENTRIES", 100) if settings else 100
        _GLOBAL_REVIEWER = SignalAIReviewer(max_cache_entries=max_entries, default_ttl_seconds=ttl)
    return _GLOBAL_REVIEWER
