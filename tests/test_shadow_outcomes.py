"""Hermetic hypothetical-outcome tests; no terminal, model, or network calls."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.monitor.shadow import ShadowOutcomeEngine

T = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)
SCOPE = {"account_login": "123", "account_server": "demo"}


def engine(tmp_path: Path, **kwargs: Any) -> ShadowOutcomeEngine:
    return ShadowOutcomeEngine(tmp_path / "shadow.json", SCOPE, **kwargs)


def signal(**kwargs: Any) -> dict[str, Any]:
    return dict(id="sig-1", pair="EURUSD", timeframe="H1", side="long",
                created_at=T, entry_price=100.0, stop_loss=90.0,
                take_profit=120.0, confidence=0.8, **kwargs)


def record(e: ShadowOutcomeEngine, data: Any = ..., **kwargs: Any) -> dict[str, Any]:
    args = dict(scan_id="scan-1", pair="EURUSD", timeframe="H1",
                closed_bar_at=T, expires_at=T + timedelta(hours=4),
                block_reason="confidence_policy", model_metadata={"version": "v2"})
    args.update(kwargs)
    return e.record(signal() if data is ... else data, **args)


def candles(*values: tuple[float, float, float, float], start: datetime = T,
            naive: bool = False) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(values), freq="h")
    if naive:
        index = index.tz_localize(None)
    return pd.DataFrame(values, index=index, columns=["open", "high", "low", "close"])


def settle(e: ShadowOutcomeEngine, frame: pd.DataFrame,
           now: datetime = T + timedelta(hours=1)) -> list[dict[str, Any]]:
    return e.settle("EURUSD", "H1", frame, as_of=now)


@pytest.mark.parametrize("side,sl,tp,bar", [
    ("long", 90, 120, (100, 121, 99, 115)),
    ("short", 110, 80, (100, 101, 79, 85)),
])
def test_both_directions_costs_and_reference_entry(tmp_path: Path, side: str,
        sl: float, tp: float, bar: tuple[float, float, float, float]) -> None:
    e = engine(tmp_path)
    data = signal()
    data.update(side=side, stop_loss=sl, take_profit=tp)
    row = record(e, data, spread_price=1, slippage_price=0.5, commission_price=0.5)
    assert row["entry_price"] == 100
    assert row["model_metadata"] == {"version": "v2"}
    done = settle(e, candles(bar))[0]
    assert done["status"] == "tp"
    assert done["gross_r"] == 2
    assert done["hypothetical_r"] == pytest.approx(1.75)
    assert "profit" not in done and "trade_ticket" not in done


@pytest.mark.parametrize("short", [False, True])
def test_same_bar_is_stop_first(tmp_path: Path, short: bool) -> None:
    e = engine(tmp_path)
    data = signal()
    if short:
        data.update(side="short", stop_loss=110, take_profit=80)
    record(e, data)
    row = settle(e, candles((100, 125, 75, 100)))[0]
    assert row["status"] == "sl"
    assert row["hypothetical_r"] == -1
    assert row["evaluation_reason"] == "same_bar_sl_first"


def test_signal_bar_and_unclosed_future_bars_cannot_leak(tmp_path: Path) -> None:
    e = engine(tmp_path)
    data = signal()
    data["created_at"] = T + timedelta(minutes=30)
    record(e, data)
    assert settle(e, candles((100, 200, 1, 100))) == []
    assert settle(e, candles((100, 121, 99, 115), start=T + timedelta(hours=1)),
                  T + timedelta(hours=1, minutes=59)) == []
    result = settle(e, candles((100, 121, 99, 115), start=T + timedelta(hours=1)),
                    T + timedelta(hours=2))[0]
    assert result["status"] == "tp"
    assert result["filled_at"] == (T + timedelta(hours=1)).isoformat()


def test_naive_ohlc_means_utc_not_host_local(tmp_path: Path) -> None:
    e = engine(tmp_path)
    data = signal()
    data["created_at"] = T.astimezone(timezone(timedelta(hours=7)))
    record(e, data)
    assert settle(e, candles((100, 121, 99, 115), naive=True))[0]["status"] == "tp"


def test_duplicate_and_restart_terminal_immutable(tmp_path: Path) -> None:
    e = engine(tmp_path)
    first = record(e)
    assert record(e, block_reason="different") == first
    e = engine(tmp_path)
    assert record(e) == first
    done = settle(e, candles((100, 121, 99, 115)))[0]
    e = engine(tmp_path)
    assert record(e) == done
    assert settle(e, candles((100, 100, 80, 90))) == []
    assert len(e.snapshot()["records"]) == 1
    record(e, scan_id="scan-2")
    data = signal()
    data["id"] = "sig-2"
    record(e, data)
    assert len(e.snapshot()["records"]) == 3


def test_progress_restart_does_not_replay_earlier_bars(tmp_path: Path) -> None:
    e = engine(tmp_path)
    record(e)
    assert settle(e, candles((101, 110, 95, 105)))[0]["fill_price"] == 101
    e = engine(tmp_path)
    frame = candles((101, 200, 1, 100), (105, 121, 100, 120))
    row = settle(e, frame, T + timedelta(hours=2))[0]
    assert row["status"] == "tp"
    assert row["gross_r"] == pytest.approx(19 / 11)


@pytest.mark.parametrize("changes", [
    {"entry_price": float("nan")}, {"stop_loss": float("inf")},
    {"take_profit": 0}, {"stop_loss": -1}, {"entry_price": True},
    {"side": "wait"}, {"stop_loss": 101}, {"take_profit": 99},
    {"pair": "GBPUSD"}, {"timeframe": "H4"},
    {"created_at": T.replace(tzinfo=None)},
])
def test_invalid_signals_unevaluable(tmp_path: Path, changes: dict[str, Any]) -> None:
    e = engine(tmp_path)
    data = signal()
    data.update(changes)
    row = record(e, data)
    assert row["status"] == "unevaluable"
    assert row["hypothetical_r"] is None
    assert settle(e, candles((100, 200, 1, 100))) == []


def test_missing_signal_does_not_create_trade(tmp_path: Path) -> None:
    row = record(engine(tmp_path), None)
    assert row["status"] == "unevaluable"
    assert row["evaluation_reason"] == "no_signal"
    assert row["fill_price"] is None


@pytest.mark.parametrize("kwargs", [
    {"closed_bar_at": T + timedelta(seconds=1)},
    {"closed_bar_at": T - timedelta(hours=2)},
    {"closed_bar_at": T.replace(tzinfo=None)},
    {"expires_at": T}, {"expires_at": T + timedelta(days=31)},
    {"spread_price": -1}, {"slippage_price": float("nan")},
    {"commission_price": float("inf")}, {"spread_price": True},
])
def test_invalid_context_and_costs(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    assert record(engine(tmp_path), **kwargs)["status"] == "unevaluable"


@pytest.mark.parametrize("bar", [
    (100, 99, 95, 100), (100, 121, float("nan"), 115),
    (100, float("inf"), 90, 100), (0, 121, 90, 100),
])
def test_invalid_future_data_never_skips_to_win(tmp_path: Path,
        bar: tuple[float, float, float, float]) -> None:
    e = engine(tmp_path)
    record(e)
    row = settle(e, candles(bar, (100, 121, 99, 115)), T + timedelta(hours=2))[0]
    assert row["status"] == "unevaluable"
    assert row["hypothetical_r"] is None


def test_missing_and_duplicate_bars_fail_closed(tmp_path: Path) -> None:
    e = engine(tmp_path)
    record(e)
    row = settle(e, candles((100, 121, 99, 115), start=T + timedelta(hours=1)),
                 T + timedelta(hours=2))[0]
    assert row["evaluation_reason"] == "missing_future_bars"
    record(e, scan_id="next")
    frame = candles((100, 121, 99, 115), (100, 121, 99, 115))
    frame.index = [T, T]
    assert settle(e, frame)[0]["evaluation_reason"] == "invalid_future_bar"


def test_expiry_no_invented_mark_to_market_or_late_tp(tmp_path: Path) -> None:
    e = engine(tmp_path)
    record(e, expires_at=T + timedelta(minutes=30))
    row = settle(e, candles((100, 121, 99, 115)), T + timedelta(hours=1))[0]
    assert row["status"] == "expired"
    assert row["hypothetical_r"] is None
    assert row["fill_price"] is None
    record(e, scan_id="empty")
    assert settle(e, candles(), T + timedelta(hours=5))[0]["status"] == "expired"


@pytest.mark.parametrize("short", [False, True])
def test_adverse_stop_gap_not_optimistic(tmp_path: Path, short: bool) -> None:
    e = engine(tmp_path)
    data = signal()
    if short:
        data.update(side="short", stop_loss=110, take_profit=80)
    record(e, data)
    frame = candles((100, 105, 95, 100),
                    (115, 120, 114, 118) if short else (85, 86, 80, 82))
    row = settle(e, frame, T + timedelta(hours=2))[0]
    assert row["status"] == "sl"
    assert row["hypothetical_r"] == -1.5


def test_entry_gap_cannot_invent_fill(tmp_path: Path) -> None:
    e = engine(tmp_path)
    record(e)
    row = settle(e, candles((125, 130, 124, 128)))[0]
    assert row["evaluation_reason"] == "unexecutable_entry"
    assert row["fill_price"] is None


def test_account_switch_files_isolated(tmp_path: Path) -> None:
    first = engine(tmp_path)
    record(first)
    other = ShadowOutcomeEngine(tmp_path / "shadow.json",
                                {**SCOPE, "account_server": "live"})
    assert other.path != first.path
    assert other.snapshot()["records"] == []
    assert settle(other, candles((100, 121, 99, 115))) == []
    assert len(engine(tmp_path).snapshot()["records"]) == 1
    with pytest.raises(ValueError):
        ShadowOutcomeEngine(tmp_path / "shadow.json", {})


@pytest.mark.parametrize("damage", ["truncated", "shape", "tampered"])
def test_corruption_is_not_silently_overwritten(tmp_path: Path, damage: str) -> None:
    e = engine(tmp_path)
    record(e)
    content = json.loads(e.path.read_text())
    if damage == "truncated":
        text = '{"records":'
    elif damage == "shape":
        text = '{"version":1,"records":[]}'
    else:
        content["records"][0]["take_profit"] = 1
        text = json.dumps(content)
    e.path.write_text(text)
    with pytest.raises(ValueError, match="Corrupt shadow state"):
        engine(tmp_path)
    assert e.path.read_text() == text


def test_capacity_caps_processing_and_retention(tmp_path: Path) -> None:
    e = engine(tmp_path, max_records=2, max_pending_per_call=1, max_candles=1)
    record(e)
    record(e, scan_id="scan-2")
    with pytest.raises(BufferError):
        record(e, scan_id="scan-3")
    assert len(settle(e, candles((100, 121, 99, 115)))) == 1
    assert [r["status"] for r in e.snapshot()["records"]] == ["tp", "pending"]
    record(e, scan_id="scan-3")
    assert len(e.snapshot()["records"]) == 2
    with pytest.raises(ValueError, match="cap exceeded"):
        settle(e, candles((100, 110, 95, 100), (100, 121, 99, 115)))
    with pytest.raises(ValueError):
        engine(tmp_path, max_records=0)


def test_snapshot_detached_and_atomic_write_failure_rolls_back(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import app.monitor.shadow as module
    e = engine(tmp_path, max_records=1)
    record(e, None)
    before = e.snapshot()
    modified = e.snapshot()
    modified["records"][0]["status"] = "tp"
    assert e.snapshot() == before
    disk = e.path.read_text()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(module, "atomic_json", fail)
    with pytest.raises(OSError):
        record(e, scan_id="next")
    assert e.snapshot() == before
    assert e.path.read_text() == disk


def test_settle_atomic_failure_rolls_back(tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import app.monitor.shadow as module
    e = engine(tmp_path)
    record(e)
    before = e.snapshot()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(module, "atomic_json", fail)
    with pytest.raises(OSError):
        settle(e, candles((100, 121, 99, 115)))
    assert e.snapshot() == before


@pytest.mark.parametrize("timeframe,hours", [("H4", 4), ("D1", 24)])
def test_broker_bar_grid_not_forced_to_utc_midnight(tmp_path: Path,
        timeframe: str, hours: int) -> None:
    e = engine(tmp_path)
    data = signal()
    data.update(timeframe=timeframe)
    record(e, data, timeframe=timeframe, expires_at=T + timedelta(hours=hours * 2))
    row = e.settle("EURUSD", timeframe, candles((100, 121, 99, 115)),
                   as_of=T + timedelta(hours=hours))[0]
    assert row["status"] == "tp"
    assert row["filled_at"] == T.isoformat()


def test_real_signal_schema_and_cost_can_make_tp_net_negative(tmp_path: Path) -> None:
    from app.schemas import Signal

    data = signal()
    data.update(confidence_level="medium", risk_reward_ratio=2)
    real_signal = Signal(**data)
    e = engine(tmp_path)
    record(e, real_signal, spread_price=25)
    result = settle(e, candles((100, 121, 99, 115)))[0]
    assert result["status"] == "tp"
    assert result["hypothetical_r"] == -0.5


def test_tp_gap_is_capped_and_no_clock_lookahead(tmp_path: Path) -> None:
    e = engine(tmp_path)
    record(e)
    frame = candles((100, 110, 95, 105), (125, 130, 124, 128))
    assert settle(e, frame, T - timedelta(seconds=1)) == []
    result = settle(e, frame, T + timedelta(hours=2))[0]
    assert result["exit_price"] == 120
    assert result["gross_r"] == 2


def test_bounded_metadata_and_explicit_clock(tmp_path: Path) -> None:
    e = engine(tmp_path)
    with pytest.raises(ValueError):
        record(e, model_metadata={"large": "x" * 5000})
    with pytest.raises(ValueError):
        record(e, model_metadata={"bad": float("nan")})
    with pytest.raises(ValueError):
        record(e, scan_id="")
    with pytest.raises(ValueError):
        e.settle("EURUSD", "H1", candles(), as_of=T.replace(tzinfo=None))
