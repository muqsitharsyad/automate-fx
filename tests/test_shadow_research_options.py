"""Generated OHLC fixtures, not market evidence."""
from datetime import timedelta

import pytest

from tests.test_shadow_outcomes import T, SCOPE, candles, engine, record, settle
from app.monitor.shadow import ShadowOutcomeEngine


def test_memory_only_never_reads_or_writes(tmp_path, monkeypatch):
    disk = engine(tmp_path)
    record(disk)
    original = type(disk.path).exists
    def exists(path):
        if path == disk.path:
            pytest.fail("filesystem read")
        return original(path)
    monkeypatch.setattr(type(disk.path), "exists", exists)
    monkeypatch.setattr("app.monitor.shadow.atomic_json", lambda *_: pytest.fail("filesystem write"))
    memory = engine(tmp_path, persist=False)
    assert memory.snapshot()["records"] == []
    record(memory)
    settle(memory, candles((100, 121, 99, 115)))
    assert memory.snapshot()["records"][0]["status"] == "tp"


def test_timeout_policy_survives_reload_and_cost_once(tmp_path):
    e = engine(tmp_path, timeout_mark_to_market=True)
    row = record(e, expires_at=T + timedelta(hours=2), spread_price=1)
    assert row["timeout_policy"] == "mark_to_market"
    e = engine(tmp_path)
    settle(e, candles((100, 106, 99, 105)))
    row = settle(e, candles((105, 107, 104, 106), start=T + timedelta(hours=1)),
                 T + timedelta(hours=2))[0]
    assert row["status"] == "expired"
    assert row["gross_r"] == pytest.approx(.6)
    assert row["hypothetical_r"] == pytest.approx(.5)


@pytest.mark.parametrize("kind", ["missing", "gap", "partial", "invalid"])
def test_timeout_requires_exact_observed_horizon(tmp_path, kind):
    e = engine(tmp_path, persist=False, timeout_mark_to_market=True)
    expiry = T + timedelta(hours=2, minutes=30 if kind == "partial" else 0)
    record(e, expires_at=expiry)
    bars = candles((100, 106, 99, 105), (105, 107, 104, 106))
    if kind == "missing":
        bars = bars.iloc[:1]
    if kind == "gap":
        bars = bars.iloc[1:]
    if kind == "invalid":
        bars.iloc[-1, bars.columns.get_loc("close")] = float("nan")
    settle(e, bars, expiry)
    assert e.snapshot()["records"][0]["hypothetical_r"] is None
