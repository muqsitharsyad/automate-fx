import asyncio
from datetime import datetime, timedelta, timezone
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas import Signal, SignalSide, ConfidenceLevel, TechnicalAnalysis, MarketHealth, IndicatorValues
from app.monitor import monitor as monitor_module
from app.signals.ai_review import (
    SignalAIReviewer,
    build_candidate_snapshot,
    hash_candidate_snapshot,
    parse_review_response,
    format_user_prompt,
    ALLOWED_RISK_FLAGS,
)


def create_test_signal(
    pair: str = "EURUSD",
    tf: str = "H1",
    confidence: float = 0.82,
    valid_seconds: int = 300,
    entry_price: float = 1.1000,
    stop_loss: float = 1.0950,
    take_profit: float = 1.1100,
    take_profit_1: float = 1.1050,
    take_profit_2: float = 1.1100,
    take_profit_3: float = 1.1150,
    position_size: float = 0.1,
) -> Signal:
    return Signal(
        id=f"sig_{pair}_{tf}",
        pair=pair,
        timeframe=tf,
        side=SignalSide.LONG,
        confidence=confidence,
        confidence_level=ConfidenceLevel.HIGH,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        take_profit_1=take_profit_1,
        take_profit_2=take_profit_2,
        take_profit_3=take_profit_3,
        take_profit_levels=[
            {"level": 1, "price": take_profit_1},
            {"level": 2, "price": take_profit_2},
            {"level": 3, "price": take_profit_3},
        ],
        risk_reward_ratio=2.0,
        position_size=position_size,
        technical_analysis=TechnicalAnalysis(
            trend_direction="bullish",
            trend_strength="strong",
            momentum="bullish",
            price_position="above_ema",
        ),
        market_health=MarketHealth(
            score=80.0,
            trend_strength=75.0,
            volatility="normal",
            momentum="bullish",
            recommendation="favorable",
        ),
        indicators=IndicatorValues(
            rsi14=55.5,
            adx=28.0,
            atr14=0.0035,
        ),
        notified=True,
        traded=False,
        created_at=datetime.now(timezone.utc),
        valid_until=datetime.now(timezone.utc) + timedelta(seconds=valid_seconds),
    )


def mock_monitor(monkeypatch, review_mode="REQUIRED"):
    obj = monitor_module.MarketMonitor.__new__(monitor_module.MarketMonitor)
    obj.settings = SimpleNamespace(
        MT5_AUTO_TRADE=True,
        MT5_ACCOUNT=12345,
        MT5_SERVER="DemoServer",
        SIGNAL_AI_REVIEW_MODE=review_mode,
        SIGNAL_AI_REVIEW_API_URL="http://mock-llm.local",
        SIGNAL_AI_REVIEW_API_KEY="mock-key",
        SIGNAL_AI_REVIEW_MODEL="test-supervisor-model",
        SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=5.0,
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
        SIGNAL_AI_REVIEW_CACHE_TTL_SECONDS=180,
        SIGNAL_AI_REVIEW_MAX_CACHE_ENTRIES=100,
        RISK_PER_TRADE=0.015,
        MIN_CONFIDENCE=0.60,
    )
    obj.last_signals = {}
    obj.signals_sent_today = 0
    obj._risk_multiplier = 1.0
    obj._risk_bonus = 0.0

    # Mock helpers
    obj._is_market_open = Mock(return_value=True)
    obj._check_post_loss_cooldown = Mock(return_value=(True, ""))
    obj._should_send_signal = Mock(return_value=True)
    obj._save_active_signals = Mock()
    obj._update_signal_history_traded = Mock()
    obj._save_signal_history = Mock()
    obj._set_signal_cooldown = Mock()
    obj._record_decision = Mock()
    obj._get_effective_limits = Mock(return_value={
        "max_open_positions": 5,
        "max_daily_risk_percent": 5.0,
        "strategy_mode": "PRO_TRADER",
    })
    obj._get_open_positions_count = Mock(return_value=0)
    obj._get_daily_risk_exposure = Mock(return_value=1.0)
    obj._check_daily_loss_limit = Mock(return_value=True)

    monkeypatch.setattr(monitor_module.mt5_trader, "connected", True)
    monkeypatch.setattr(monitor_module.mt5_trader, "get_account_info", Mock(return_value={
        "login": 12345,
        "name": "Test User",
        "balance": 10000.0,
        "equity": 10000.0,
        "margin": 0.0,
        "free_margin": 10000.0,
        "leverage": 100,
        "profit": 0.0,
        "server": "DemoServer",
    }))
    monkeypatch.setattr(monitor_module.mt5_trader, "get_existing_position_for_symbol", Mock(return_value=None))
    monkeypatch.setattr(monitor_module.mt5_trader, "get_current_price", Mock(return_value=1.1001))
    monkeypatch.setattr(monitor_module.mt5_trader, "_validate_stops", Mock(return_value=(1.0950, 1.1150, False)))
    monkeypatch.setattr(
        monitor_module.mt5_trader,
        "execute_signal",
        AsyncMock(return_value={"success": True, "ticket": 1001, "price": 1.1001}),
    )
    return obj


# ==============================================================================
# 1. PARSER & SCHEMA VALIDATION TESTS
# ==============================================================================

def test_parse_valid_review_response():
    raw = json.dumps({
        "decision": "APPROVE",
        "reason": "Clear breakout with low spread and aligned momentum",
        "risk_flags": ["NONE"],
        "confidence": 0.85,
    })
    parsed = parse_review_response(raw)
    assert parsed is not None
    assert parsed["decision"] == "APPROVE"
    assert parsed["confidence"] == 0.85
    assert parsed["risk_flags"] == ["NONE"]


def test_parse_rejects_markdown_fences():
    """Parser must strictly reject markdown fences per exact JSON contract."""
    raw_fenced = (
        "```json\n"
        "{\n"
        '  "decision": "VETO",\n'
        '  "reason": "Approaching major resistance during session close",\n'
        '  "risk_flags": ["SESSION_CLOSE", "OVEREXTENDED"]\n'
        "}\n"
        "```"
    )
    assert parse_review_response(raw_fenced) is None

    raw_bare_fenced = "```\n{\"decision\": \"APPROVE\", \"reason\": \"ok\", \"risk_flags\": [\"NONE\"]}\n```"
    assert parse_review_response(raw_bare_fenced) is None


def test_parse_rejects_duplicate_keys():
    # Duplicate key "decision"
    raw = '{"decision": "VETO", "decision": "APPROVE", "reason": "ok", "risk_flags": ["NONE"]}'
    parsed = parse_review_response(raw)
    assert parsed is None


def test_parse_rejects_non_finite_constants():
    raw = '{"decision": "APPROVE", "reason": "ok", "risk_flags": ["NONE"], "confidence": NaN}'
    parsed = parse_review_response(raw)
    assert parsed is None

    raw_inf = '{"decision": "APPROVE", "reason": "ok", "risk_flags": ["NONE"], "confidence": Infinity}'
    assert parse_review_response(raw_inf) is None


def test_parse_rejects_extra_keys():
    # LLM attempts to inject order modifications or prompt injection
    raw = json.dumps({
        "decision": "APPROVE",
        "reason": "looks good",
        "risk_flags": ["NONE"],
        "pair": "GBPUSD",
        "side": "sell",
        "position_size": 5.0,
    })
    parsed = parse_review_response(raw)
    assert parsed is None


def test_parse_rejects_invalid_risk_flags_or_out_of_range():
    raw_bad_flag = json.dumps({
        "decision": "APPROVE",
        "reason": "ok",
        "risk_flags": ["UNKNOWN_RISK_FLAG"],
    })
    assert parse_review_response(raw_bad_flag) is None

    raw_bad_conf = json.dumps({
        "decision": "APPROVE",
        "reason": "ok",
        "risk_flags": ["NONE"],
        "confidence": 1.5,
    })
    assert parse_review_response(raw_bad_conf) is None


def test_parse_rejects_oversized_payload():
    huge_reason = "A" * 4500
    assert parse_review_response(huge_reason) is None


# ==============================================================================
# 2. IMMUTABLE SNAPSHOT & CASH INTEGRITY TESTS
# ==============================================================================

def test_snapshot_subprecision_changes_hash():
    """Subprecision price differences must alter snapshot hash and prevent reuse of approval."""
    sig1 = create_test_signal(entry_price=1.1000001, stop_loss=1.0950)
    sig2 = create_test_signal(entry_price=1.1000004, stop_loss=1.0950)

    snap1 = build_candidate_snapshot(sig1, "123:Demo")
    snap2 = build_candidate_snapshot(sig2, "123:Demo")

    h1 = hash_candidate_snapshot(snap1)
    h2 = hash_candidate_snapshot(snap2)

    assert h1 != h2, "Modified subprecision must change snapshot hash"


def test_snapshot_includes_tp_tiers_and_levels():
    """Snapshot must include exact TP tiers and levels; mutating any tier changes hash."""
    sig1 = create_test_signal(take_profit_1=1.1050, take_profit_2=1.1100, take_profit_3=1.1150)
    sig2 = create_test_signal(take_profit_1=1.1051, take_profit_2=1.1100, take_profit_3=1.1150)

    snap1 = build_candidate_snapshot(sig1, "123:Demo")
    snap2 = build_candidate_snapshot(sig2, "123:Demo")

    assert snap1["take_profit_1"] == 1.1050
    assert snap2["take_profit_1"] == 1.1051
    assert hash_candidate_snapshot(snap1) != hash_candidate_snapshot(snap2)


def test_snapshot_rejects_non_finite_signal_values():
    sig = create_test_signal()
    sig.entry_price = float("nan")
    with pytest.raises(ValueError, match="Non-finite or invalid numeric value"):
        build_candidate_snapshot(sig)


def test_prompt_includes_verified_technical_context_and_no_account():
    """Prompt must include bounded verified technical context and exclude raw account credentials."""
    sig = create_test_signal()
    snap = build_candidate_snapshot(sig, "account_12345:DemoServer")
    prompt = format_user_prompt(snap)

    assert "Trend: bullish (strength: strong)" in prompt
    assert "Momentum: bullish" in prompt
    assert "Volatility: normal" in prompt
    assert "RSI14: 55.5" in prompt
    assert "ADX: 28.0" in prompt
    assert "ATR14: 0.0035" in prompt
    assert "News Event: unknown" in prompt
    assert "account_12345" not in prompt, "Raw account ID must never be sent in LLM prompt"
    assert "DemoServer" not in prompt


# ==============================================================================
# 3. MODE CONFIGURATION & FAIL-CLOSED TESTS
# ==============================================================================

def test_startup_validation_rejects_invalid_mode():
    """Settings validation must raise error on invalid review mode (fail closed)."""
    with pytest.raises(ValidationError):
        Settings(SIGNAL_AI_REVIEW_MODE="INVALID_MODE")


@pytest.mark.asyncio
async def test_runtime_unknown_mode_fails_closed():
    """Runtime unknown review mode must fail closed instead of silently defaulting to OFF."""
    reviewer = SignalAIReviewer()
    sig = create_test_signal()
    bad_settings = SimpleNamespace(SIGNAL_AI_REVIEW_MODE="INVALID_MODE")

    result = await reviewer.review_signal(sig, bad_settings, "123:Demo")
    assert result.decision == "ERROR"
    assert result.reason == "invalid_configured_mode"
    assert result.is_executed_permitted is False


@pytest.mark.asyncio
async def test_monitor_gate_fails_closed_on_unknown_mode(monkeypatch):
    """Monitor gate must return False and fail closed when review mode is unknown."""
    mon = mock_monitor(monkeypatch, review_mode="UNKNOWN_XYZ")
    sig = create_test_signal()

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "invalid_configured_mode"


@pytest.mark.asyncio
async def test_no_model_fallback_fails_closed():
    """Missing model must fail closed without guessing aliases like cx/gpt-5.4-mini."""
    reviewer = SignalAIReviewer()
    empty_settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_API_URL="http://mock.local",
        SIGNAL_AI_REVIEW_API_KEY="key",
        SIGNAL_AI_REVIEW_MODEL="",
        AI_SUPERVISOR_MODEL="",
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )
    sig = create_test_signal()
    snap = build_candidate_snapshot(sig, "123:Demo")

    res = await reviewer._execute_network_call(snap, empty_settings, 5.0)
    assert res is None


@pytest.mark.asyncio
async def test_inherits_supervisor_model_when_review_model_unset(monkeypatch):
    """When SIGNAL_AI_REVIEW_MODEL is empty, it inherits AI_SUPERVISOR_MODEL."""
    reviewer = SignalAIReviewer()
    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_API_URL="http://mock.local",
        SIGNAL_AI_REVIEW_API_KEY="key",
        SIGNAL_AI_REVIEW_MODEL="",
        AI_SUPERVISOR_MODEL="inherited-supervisor-model",
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )
    captured_payload = None

    class MockResponse:
        status = 200
        def __init__(self):
            self.content = AsyncMock()
            resp_json = json.dumps({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps({
                            "decision": "APPROVE",
                            "reason": "inherited model ok",
                            "risk_flags": ["NONE"]
                        })
                    }
                }]
            }).encode("utf-8")
            self.content.read = AsyncMock(side_effect=[resp_json, b""])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def close(self):
            pass

    class MockSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def post(self, url, **kwargs):
            nonlocal captured_payload
            captured_payload = kwargs.get("json")
            return MockResponse()

    monkeypatch.setattr("aiohttp.ClientSession", MockSession)

    sig = create_test_signal()
    snap = build_candidate_snapshot(sig, "123:Demo")
    res = await reviewer._execute_network_call(snap, settings, 5.0)
    assert res is not None
    assert captured_payload is not None
    assert captured_payload["model"] == "inherited-supervisor-model"


# ==============================================================================
# 4. NETWORK BOUNDS & CONCURRENCY TESTS
# ==============================================================================

@pytest.mark.asyncio
async def test_total_timeout_covers_semaphore_queue():
    """Total timeout must bound time spent waiting in semaphore queue."""
    reviewer = SignalAIReviewer()
    # Force semaphore capacity to 1
    reviewer._semaphore = asyncio.Semaphore(1)
    # Acquire semaphore and hold it
    await reviewer._semaphore.acquire()

    sig = create_test_signal()
    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_MODE="REQUIRED",
        SIGNAL_AI_REVIEW_API_URL="http://mock.local",
        SIGNAL_AI_REVIEW_MODEL="test-model",
        SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=1.0,
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=1,
    )

    try:
        t0 = time.monotonic()
        result = await reviewer.review_signal(sig, settings, "123:Demo")
        elapsed = time.monotonic() - t0

        assert result.decision == "ERROR"
        assert result.reason == "ai_review_failed"
        assert 0.9 <= elapsed < 2.5, "Timeout must abort queue wait under configured timeout bound"
    finally:
        reviewer._semaphore.release()


@pytest.mark.asyncio
async def test_total_timeout_covers_single_flight_wait(monkeypatch):
    """Total timeout must bound time spent waiting for an in-flight owner."""
    reviewer = SignalAIReviewer()
    sig = create_test_signal()

    async def mock_network_slow(*args, **kwargs):
        await asyncio.sleep(5.0)
        return {"decision": "APPROVE", "reason": "ok", "risk_flags": ["NONE"]}

    monkeypatch.setattr(reviewer, "_execute_network_call", mock_network_slow)
    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_MODE="REQUIRED",
        SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=1.0,
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )

    t0 = time.monotonic()
    res1, res2 = await asyncio.gather(
        reviewer.review_signal(sig, settings, "123:Demo"),
        reviewer.review_signal(sig, settings, "123:Demo"),
    )
    elapsed = time.monotonic() - t0

    assert res1.decision == "ERROR"
    assert res2.decision == "ERROR"
    assert 0.9 <= elapsed < 2.5


@pytest.mark.asyncio
async def test_chunked_body_cap_safely_closes_response(monkeypatch):
    """Body exceeding 4096 bytes must be capped, closing response safely without buffering."""
    reviewer = SignalAIReviewer()
    closed = False

    class MockOversizedResponse:
        status = 200
        def __init__(self):
            self.content = AsyncMock()
            # Feed chunks that exceed 4096 bytes
            self.content.read = AsyncMock(return_value=b"X" * 1024)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def close(self):
            nonlocal closed
            closed = True

    class MockSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def post(self, url, **kwargs):
            return MockOversizedResponse()

    monkeypatch.setattr("aiohttp.ClientSession", MockSession)

    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_API_URL="http://mock.local",
        SIGNAL_AI_REVIEW_MODEL="test-model",
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )
    sig = create_test_signal()
    snap = build_candidate_snapshot(sig, "123:Demo")

    result = await reviewer._execute_network_call(snap, settings, 2.0)
    assert result is None
    assert closed is True, "Oversized response must be safely closed"


@pytest.mark.asyncio
async def test_strict_output_choice_content(monkeypatch):
    """Router output choice content must strictly validate shape and finish reason."""
    reviewer = SignalAIReviewer()

    def make_mock_session(outer_dict):
        class MockResp:
            status = 200
            def __init__(self):
                self.content = AsyncMock()
                data = json.dumps(outer_dict).encode("utf-8")
                self.content.read = AsyncMock(side_effect=[data, b""])

            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            def close(self):
                pass

        class MockSess:
            def __init__(self, *args, **kwargs):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            def post(self, url, **kwargs):
                return MockResp()
        return MockSess

    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_API_URL="http://mock.local",
        SIGNAL_AI_REVIEW_MODEL="test-model",
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )
    sig = create_test_signal()
    snap = build_candidate_snapshot(sig, "123:Demo")

    # 1. Non-list choices
    monkeypatch.setattr("aiohttp.ClientSession", make_mock_session({"choices": "bad"}))
    assert await reviewer._execute_network_call(snap, settings, 2.0) is None

    # 2. Empty choices
    monkeypatch.setattr("aiohttp.ClientSession", make_mock_session({"choices": []}))
    assert await reviewer._execute_network_call(snap, settings, 2.0) is None

    # 3. Non-stop finish_reason
    monkeypatch.setattr("aiohttp.ClientSession", make_mock_session({
        "choices": [{
            "finish_reason": "content_filter",
            "message": {"content": "{\"decision\":\"APPROVE\",\"reason\":\"ok\",\"risk_flags\":[\"NONE\"]}"}
        }]
    }))
    assert await reviewer._execute_network_call(snap, settings, 2.0) is None

    # 4. Non-dict message
    monkeypatch.setattr("aiohttp.ClientSession", make_mock_session({
        "choices": [{
            "finish_reason": "stop",
            "message": "not a dict"
        }]
    }))
    assert await reviewer._execute_network_call(snap, settings, 2.0) is None

@pytest.mark.asyncio
async def test_single_flight_deduplication(monkeypatch):
    """Concurrent review calls for the identical snapshot share one flight."""
    reviewer = SignalAIReviewer()
    sig = create_test_signal()
    call_count = 0

    async def mock_network(snapshot, settings, timeout):
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.05)
        return {
            "decision": "APPROVE",
            "reason": "dedup test",
            "risk_flags": ["NONE"],
            "confidence": 0.8,
        }

    monkeypatch.setattr(reviewer, "_execute_network_call", mock_network)
    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_MODE="REQUIRED",
        SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=5.0,
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )

    res1, res2 = await asyncio.gather(
        reviewer.review_signal(sig, settings, "123:Demo"),
        reviewer.review_signal(sig, settings, "123:Demo"),
    )

    assert res1.decision == "APPROVE"
    assert res2.decision == "APPROVE"
    assert call_count == 1


@pytest.mark.asyncio
async def test_cancellation_clears_inflight():
    """Cancellation of review task must clear inflight map and cancel future."""
    reviewer = SignalAIReviewer()
    sig = create_test_signal()

    async def mock_network_slow(*args, **kwargs):
        await asyncio.sleep(10.0)
        return None

    reviewer._execute_network_call = mock_network_slow
    settings = SimpleNamespace(
        SIGNAL_AI_REVIEW_MODE="REQUIRED",
        SIGNAL_AI_REVIEW_TIMEOUT_SECONDS=5.0,
        SIGNAL_AI_REVIEW_MAX_CONCURRENCY=2,
    )

    task = asyncio.create_task(reviewer.review_signal(sig, settings, "123:Demo"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(reviewer._inflight) == 0, "Inflight map must be empty after cancellation"


# ==============================================================================
# 5. POST-AWAIT BROKER BOUNDARY GUARDS
# ==============================================================================

@pytest.mark.asyncio
async def test_post_await_account_switch_blocks_order(monkeypatch):
    """If configured account scope changes during await, post-await guard rejects execution."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    scopes = [
        {"account_login": "12345", "account_server": "DemoServer"},
        {"account_login": "99999", "account_server": "DemoServer"},  # switched account
    ]
    call_idx = 0

    def mock_account_scope(settings):
        nonlocal call_idx
        res = scopes[min(call_idx, len(scopes) - 1)]
        call_idx += 1
        return res

    monkeypatch.setattr("app.trade_evidence.account_scope", mock_account_scope)

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "account_switched"


@pytest.mark.asyncio
async def test_post_await_broker_switched_while_settings_unchanged(monkeypatch):
    """If broker terminal switches account during await while settings remain unchanged, reject."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    broker_accounts = [
        {"login": 12345, "server": "DemoServer", "balance": 10000.0, "equity": 10000.0},
        {"login": 99999, "server": "DemoServer", "balance": 5000.0, "equity": 5000.0},  # switched terminal
    ]
    idx = 0

    def mock_broker_info():
        nonlocal idx
        res = broker_accounts[min(idx, len(broker_accounts) - 1)]
        idx += 1
        return res

    monkeypatch.setattr(monitor_module.mt5_trader, "get_account_info", mock_broker_info)

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "account_switched"


@pytest.mark.asyncio
async def test_post_await_tp_tiers_mutation_blocks_order(monkeypatch):
    """If TP tiers mutate during await, post-await guard rejects execution."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal(take_profit_1=1.1050)

    async def mutating_review(s, settings, scope):
        # Malicious or async mutation of TP1
        sig.take_profit_1 = 1.1200
        return SimpleNamespace(
            mode="REQUIRED",
            decision="APPROVE",
            reason="approved",
            risk_flags=["NONE"],
            confidence=0.9,
            cached=False,
            latency_ms=20.0,
            is_executed_permitted=True,
        )

    mock_reviewer = Mock()
    mock_reviewer.review_signal = mutating_review
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "signal_mutated"


@pytest.mark.asyncio
async def test_post_await_parameter_change_blocks_order(monkeypatch):
    """If candidate execution parameters mutate during review await, post-await guard rejects."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal(entry_price=1.1000, stop_loss=1.0950)

    async def mutating_review(s, settings, scope):
        sig.entry_price = 1.1080  # mutated entry price
        return SimpleNamespace(
            mode="REQUIRED",
            decision="APPROVE",
            reason="approved",
            risk_flags=["NONE"],
            confidence=0.9,
            cached=False,
            latency_ms=20.0,
            is_executed_permitted=True,
        )

    mock_reviewer = Mock()
    mock_reviewer.review_signal = mutating_review
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "signal_mutated"


@pytest.mark.asyncio
async def test_post_await_stale_quote_blocks_order(monkeypatch):
    """If market price breaches candidate stops (wrong side), post-await guard rejects as stale."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal(entry_price=1.1000, stop_loss=1.0950, take_profit=1.1100, take_profit_3=1.1150)

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    # Current price dropped to 1.0940 (below SL 1.0950 for BUY signal)
    monkeypatch.setattr(monitor_module.mt5_trader, "get_current_price", Mock(return_value=1.0940))

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "stale_quote"


@pytest.mark.asyncio
async def test_post_await_unknown_quote_fails_closed(monkeypatch):
    """If current price is unavailable (None or invalid) in REQUIRED mode, fails closed."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    # Price None
    monkeypatch.setattr(monitor_module.mt5_trader, "get_current_price", Mock(return_value=None))
    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "unknown_quote"

    # Price 0.0 or negative
    monkeypatch.setattr(monitor_module.mt5_trader, "get_current_price", Mock(return_value=0.0))
    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "unknown_quote"


@pytest.mark.asyncio
async def test_post_await_unknown_positions_fails_closed(monkeypatch):
    """If position lookup fails/raises exception in REQUIRED mode, fails closed."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    monkeypatch.setattr(
        monitor_module.mt5_trader,
        "get_existing_position_for_symbol",
        Mock(side_effect=RuntimeError("Broker snapshot unavailable")),
    )

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "unknown_positions"


@pytest.mark.asyncio
async def test_timezone_near_expiry_clock_contract(monkeypatch):
    """Expiry helpers and monitor gate must share actual project clock contract without mislabeling."""
    from app.monitor.monitor import _is_expired, _is_still_valid

    # 1. Naive local datetimes (producer convention)
    now_local = datetime.now()
    future_naive = now_local + timedelta(seconds=10)
    past_naive = now_local - timedelta(seconds=2)
    assert not _is_expired(future_naive)
    assert _is_still_valid(future_naive)
    assert _is_expired(past_naive)
    assert not _is_still_valid(past_naive)

    # 2. Aware UTC datetimes
    now_utc = datetime.now(timezone.utc)
    future_utc = now_utc + timedelta(seconds=10)
    past_utc = now_utc - timedelta(seconds=2)
    assert not _is_expired(future_utc)
    assert _is_still_valid(future_utc)
    assert _is_expired(past_utc)
    assert not _is_still_valid(past_utc)

    # 3. Aware non-UTC timezone (e.g. UTC+7) near expiry
    tz_se_asia = timezone(timedelta(hours=7))
    now_tz7 = datetime.now(tz_se_asia)
    future_tz7 = now_tz7 + timedelta(seconds=10)
    past_tz7 = now_tz7 - timedelta(seconds=2)
    assert not _is_expired(future_tz7)
    assert _is_still_valid(future_tz7)
    assert _is_expired(past_tz7)
    assert not _is_still_valid(past_tz7)

    # 4. Monitor gate rejects near-expired signal
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()
    sig.valid_until = past_tz7

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=10.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is False
    assert reason == "signal_expired"


@pytest.mark.asyncio
async def test_off_mode_existing_behavior(monkeypatch):
    """When SIGNAL_AI_REVIEW_MODE='OFF', gate immediately passes with review_disabled, ignoring broker unknowns."""
    mon = mock_monitor(monkeypatch, review_mode="OFF")
    sig = create_test_signal()

    # Even if quote is None, broker account info is None, and positions raise error:
    monkeypatch.setattr(monitor_module.mt5_trader, "get_current_price", Mock(return_value=None))
    monkeypatch.setattr(monitor_module.mt5_trader, "get_account_info", Mock(return_value=None))
    monkeypatch.setattr(
        monitor_module.mt5_trader,
        "get_existing_position_for_symbol",
        Mock(side_effect=RuntimeError("Broker snapshot unavailable")),
    )

    permitted, reason, review = await mon._gate_signal_with_ai(sig)
    assert permitted is True
    assert reason == "review_disabled"
    assert review is None


# ==============================================================================
# 6. PRODUCTION CALLERS END-TO-END TESTS (_process_signal, _analyze_pair, _retry)
# ==============================================================================

@pytest.mark.asyncio
async def test_process_signal_success_path(monkeypatch):
    """_process_signal with REQUIRED mode and APPROVE verdict successfully executes trade."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.9,
        cached=False,
        latency_ms=25.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._process_signal(sig)

    mock_reviewer.review_signal.assert_awaited_once()
    monitor_module.mt5_trader.execute_signal.assert_awaited_once_with(sig)
    assert sig.traded is True
    assert sig.trade_ticket == 1001


@pytest.mark.asyncio
async def test_process_signal_reject_path(monkeypatch):
    """_process_signal with REQUIRED mode and VETO verdict blocks trade and records rejection."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="VETO",
        reason="ai_veto",
        risk_flags=["HIGH_VOLATILITY"],
        confidence=0.2,
        cached=False,
        latency_ms=15.0,
        is_executed_permitted=False,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._process_signal(sig)

    mock_reviewer.review_signal.assert_awaited_once()
    monitor_module.mt5_trader.execute_signal.assert_not_awaited()
    mon._record_decision.assert_any_call(sig.pair, sig.timeframe, "rejected", "ai_veto")
    assert sig.traded is False


@pytest.mark.asyncio
async def test_analyze_pair_success_path(monkeypatch):
    """_analyze_pair generating actionable signal with AI approval executes trade."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    monkeypatch.setattr(monitor_module.signal_generator, "generate_signal", Mock(return_value=sig))
    monkeypatch.setattr(monitor_module, "send_signal_notification", AsyncMock(return_value=True))

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.88,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._analyze_pair("EURUSD", "H1")

    monitor_module.mt5_trader.execute_signal.assert_awaited_once_with(sig)
    assert sig.traded is True


@pytest.mark.asyncio
async def test_analyze_pair_reject_path(monkeypatch):
    """_analyze_pair generating actionable signal with AI veto rejects trade."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()

    monkeypatch.setattr(monitor_module.signal_generator, "generate_signal", Mock(return_value=sig))
    monkeypatch.setattr(monitor_module, "send_signal_notification", AsyncMock(return_value=True))

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="VETO",
        reason="ai_veto",
        risk_flags=["WEAK_MOMENTUM"],
        confidence=0.3,
        cached=False,
        latency_ms=18.0,
        is_executed_permitted=False,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._analyze_pair("EURUSD", "H1")

    monitor_module.mt5_trader.execute_signal.assert_not_awaited()
    mon._record_decision.assert_any_call("EURUSD", "H1", "rejected", "ai_veto")


@pytest.mark.asyncio
async def test_analyze_pair_untraded_retry_reject_path(monkeypatch):
    """Untraded retry branch in _analyze_pair is gated by AI review and rejects on veto."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    existing_sig = create_test_signal(entry_price=1.0990)
    existing_sig.notified = True
    existing_sig.traded = False
    mon.last_signals["EURUSD_H1"] = existing_sig

    fresh_sig = create_test_signal(entry_price=1.1000)
    monkeypatch.setattr(monitor_module.signal_generator, "generate_signal", Mock(return_value=fresh_sig))

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="VETO",
        reason="ai_veto",
        risk_flags=["SPREAD_WIDE"],
        confidence=0.4,
        cached=False,
        latency_ms=15.0,
        is_executed_permitted=False,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._analyze_pair("EURUSD", "H1")

    monitor_module.mt5_trader.execute_signal.assert_not_awaited()
    mon._record_decision.assert_any_call("EURUSD", "H1", "rejected", "ai_veto")


@pytest.mark.asyncio
async def test_retry_untraded_signals_success_path(monkeypatch):
    """_retry_untraded_signals with AI approval executes pending trade."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()
    sig.notified = True
    sig.traded = False
    mon.last_signals["EURUSD_H1"] = sig

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="APPROVE",
        reason="approved",
        risk_flags=["NONE"],
        confidence=0.85,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._retry_untraded_signals()

    monitor_module.mt5_trader.execute_signal.assert_awaited_once_with(sig)
    assert sig.traded is True


@pytest.mark.asyncio
async def test_retry_untraded_signals_reject_path(monkeypatch):
    """_retry_untraded_signals with AI veto skips trade and records decision."""
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    sig = create_test_signal()
    sig.notified = True
    sig.traded = False
    mon.last_signals["EURUSD_H1"] = sig

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="REQUIRED",
        decision="VETO",
        reason="ai_veto",
        risk_flags=["NEWS_EVENT"],
        confidence=0.2,
        cached=False,
        latency_ms=20.0,
        is_executed_permitted=False,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._retry_untraded_signals()

    monitor_module.mt5_trader.execute_signal.assert_not_awaited()
    mon._record_decision.assert_any_call(sig.pair, "H1", "rejected", "ai_veto")
    assert sig.traded is False


@pytest.mark.asyncio
async def test_shadow_mode_records_advice_and_permits_order(monkeypatch):
    mon = mock_monitor(monkeypatch, review_mode="SHADOW")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock(return_value=SimpleNamespace(
        mode="SHADOW",
        decision="VETO",
        reason="shadow_advisory",
        risk_flags=["OVEREXTENDED"],
        confidence=0.4,
        cached=False,
        latency_ms=25.0,
        is_executed_permitted=True,
    ))
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._process_signal(sig)

    mock_reviewer.review_signal.assert_awaited_once()
    monitor_module.mt5_trader.execute_signal.assert_awaited_once_with(sig)
    assert sig.ai_review is not None
    assert sig.ai_review["mode"] == "SHADOW"
    assert sig.ai_review["decision"] == "VETO"


@pytest.mark.asyncio
async def test_disabled_mode_parity(monkeypatch):
    mon = mock_monitor(monkeypatch, review_mode="OFF")
    sig = create_test_signal()

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock()
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._process_signal(sig)

    mock_reviewer.review_signal.assert_not_awaited()
    monitor_module.mt5_trader.execute_signal.assert_awaited_once_with(sig)


@pytest.mark.asyncio
async def test_position_management_unaffected(monkeypatch):
    mon = mock_monitor(monkeypatch, review_mode="REQUIRED")
    monkeypatch.setattr(monitor_module.mt5_trader, "check_and_manage_positions", AsyncMock())
    monkeypatch.setattr(monitor_module.mt5_trader, "get_positions", Mock(return_value=[]))

    mock_reviewer = Mock()
    mock_reviewer.review_signal = AsyncMock()
    monkeypatch.setattr("app.signals.ai_review.get_signal_ai_reviewer", lambda _: mock_reviewer)

    await mon._position_monitoring_loop()

    monitor_module.mt5_trader.check_and_manage_positions.assert_awaited_once()
    mock_reviewer.review_signal.assert_not_awaited()

