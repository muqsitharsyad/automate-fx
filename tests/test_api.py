from types import SimpleNamespace

import pytest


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
