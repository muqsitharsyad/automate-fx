from types import SimpleNamespace
import json

import pytest
from fastapi import HTTPException


@pytest.mark.asyncio
async def test_dashboard_signals_endpoint_is_read_only(monkeypatch):
    import app.main as main

    monkeypatch.setattr(
        main.market_monitor,
        "get_last_signals",
        lambda: {"EURUSD_H1": SimpleNamespace(model_dump=lambda: {"pair": "EURUSD"})},
    )
    monkeypatch.setattr(
        main.signal_generator,
        "generate_signal",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not generate")),
    )

    assert await main.get_all_signals() == {"EURUSD_H1": {"pair": "EURUSD"}}


@pytest.mark.asyncio
async def test_manual_signal_endpoint_pauses_during_cloud_training(monkeypatch):
    import app.main as main

    monkeypatch.setattr(
        main.market_monitor,
        "get_cloud_training_status",
        lambda: {"in_progress": True},
    )
    monkeypatch.setattr(
        main.signal_generator,
        "generate_signal",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not generate")),
    )

    with pytest.raises(HTTPException) as exc:
        await main.get_signal("EURUSD", "H1")

    assert exc.value.status_code == 409


def test_format_human_datetime_keeps_invalid_values():
    import app.main as main

    assert main.format_human_datetime("2026-07-07T15:04:05") == "07 Jul 2026 15:04"
    assert main.format_human_datetime("2026-07-07 15:04:05") == "07 Jul 2026 15:04"
    assert main.format_human_datetime("not-a-date") == "not-a-date"


@pytest.mark.asyncio
async def test_trade_history_adds_human_time_fields(monkeypatch, tmp_path):
    import app.config as config
    import app.main as main

    history_dir = tmp_path / "history"
    data_dir = tmp_path / "data"
    history_dir.mkdir()
    data_dir.mkdir()
    (history_dir / "trade_history.json").write_text(json.dumps([{
        "ticket": 1,
        "pair": "EURUSD",
        "side": "long",
        "opened_at": "2026-07-07T14:00:00",
        "closed_at": "2026-07-07T15:04:05",
        "entry_price": 1.1,
        "close_price": 1.2,
        "total_profit": 1.5,
    }]), encoding="utf-8")
    monkeypatch.setattr(config, "HISTORY_DIR", history_dir)
    monkeypatch.setattr(config, "DATA_DIR", data_dir)

    result = await main.get_trade_history(limit=10)

    trade = result["history"][0]
    assert trade["opened_at_human"] == "07 Jul 2026 14:00"
    assert trade["closed_at_human"] == "07 Jul 2026 15:04"


@pytest.mark.asyncio
async def test_recent_logs_redacts_and_filters(monkeypatch, tmp_path):
    import app.main as main

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "app.log").write_text(
        "2026-07-07 10:00:00 | INFO     | app:run:1 - heartbeat ok\n"
        "2026-07-07 10:01:00 | WARNING  | app:run:2 - MT5 failed token=secret123\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "LOGS_DIR", logs_dir)

    result = await main.get_recent_logs(limit=10)

    assert len(result["entries"]) == 1
    entry = result["entries"][0]
    assert entry["level"] == "WARNING"
    assert "[REDACTED]" in entry["message"]
    assert "secret123" not in entry["message"]
