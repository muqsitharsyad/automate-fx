"""Explicit synthetic outcomes and generated bars; no broker/network/model."""
import json

import numpy as np
import pandas as pd
import pytest


def test_summary_empty_and_group_isolation():
    from app.research.validation import summarize_records
    empty = summarize_records([])
    for key in ("mean_net_r", "median_net_r", "profit_factor", "max_drawdown_r", "win_rate", "wilson_95", "mean_net_r_ci_95"):
        assert empty[key] is None
    rows = [dict(status="tp", hypothetical_r=2, model_metadata=dict(setup_type="a", regime="trend", session="asia")),
            dict(status="sl", hypothetical_r=-1, model_metadata=dict(setup_type="b", regime="range", session="london")),
            dict(status="pending", hypothetical_r=None), dict(status="expired", hypothetical_r=None)]
    result = summarize_records(rows)
    assert result["sample_size"] == 2
    assert result["pending_count"] == 1 and result["unknown_count"] == 1
    assert result["terminal_count"] == 3
    assert result["mean_net_r"] == .5
    assert result["profit_factor"] == 2
    assert result["max_drawdown_r"] == 1
    assert result["groups"]["setup_type"]["a"]["mean_net_r"] == 2
    assert result["groups"]["regime"]["range"]["mean_net_r"] == -1
    json.dumps(result, allow_nan=False)


def history(n=8):
    frame = pd.DataFrame(dict(open=[100.] * n, high=[102.] * n,
                              low=[99.] * n, close=[101.] * n),
                         index=pd.date_range("2026-01-05", periods=n, freq="h", tz="UTC"))
    frame.attrs["data_source"] = "mt5_csv_export"
    return frame


def fake_setup(frame, pair, timeframe, *, as_of, regime_memory=None):
    assert as_of == frame.index[-1] + pd.Timedelta(hours=1)
    assert regime_memory == (len(frame)-1 or None)
    return dict(status="candidate", setup_type="synthetic", direction="long", regime="trend",
                regime_memory=len(frame), reference_entry=101., stop_loss=90., take_profit=120.,
                signal_at=as_of.isoformat(), strategy_version="fixture-v1", data_source="mt5_csv_export")


def test_replay_prefix_causality_nonoverlap_pending_and_metadata(monkeypatch):
    from app.research import validation
    monkeypatch.setattr(validation, "evaluate_setup", fake_setup)
    scope = dict(account_login="123", account_server="demo")
    a = validation.validate_history(history(6), "EURUSD", "H1", scope=scope, cost_price=1, max_hold_bars=2)
    b = validation.validate_history(history(8), "EURUSD", "H1", scope=scope, cost_price=1, max_hold_bars=2)
    assert a["records"][:-1] == b["records"][:2]
    assert [r["status"] for r in a["records"]] == ["expired", "expired", "pending"]
    assert a["summary"]["sample_size"] == 2
    assert a["summary"]["pending_count"] == 1
    first = a["records"][0]
    assert first["fill_price"] == 100
    assert first["hypothetical_r"] == 0
    assert first["model_metadata"]["setup_type"] == "synthetic"
    assert first["model_metadata"]["session"] == "asia"
    assert "not ML-refit walk-forward" in " ".join(a["assumptions"])


@pytest.mark.parametrize("cost", [-1, float("nan"), float("inf"), True, "1"])
def test_strict_costs(cost):
    from app.research.validation import validate_history
    with pytest.raises(ValueError):
        validate_history(history(), "EURUSD", "H1", scope={}, cost_price=cost)


def test_history_bounds_and_provenance(monkeypatch):
    from app.research import validation
    with pytest.raises(ValueError):
        validation.validate_history(history(5001), "EURUSD", "H1", scope={}, cost_price=0)
    frame = history()
    frame.attrs["data_source"] = "synthetic"
    result = validation.validate_history(frame, "EURUSD", "H1", scope=dict(account_login="1", account_server="demo"), cost_price=0)
    assert result["status"] == "unavailable"
    assert result["records"] == []


def test_changed_future_cannot_rewrite_terminal_records(monkeypatch):
    from app.research import validation
    monkeypatch.setattr(validation, "evaluate_setup", fake_setup)
    frame = history(8)
    scope = dict(account_login="123", account_server="demo")
    before = validation.validate_history(frame, "EURUSD", "H1", scope=scope, cost_price=0, max_hold_bars=2)
    frame.iloc[5:, frame.columns.get_loc("high")] = 130
    after = validation.validate_history(frame, "EURUSD", "H1", scope=scope, cost_price=0, max_hold_bars=2)
    assert before["records"][:2] == after["records"][:2]
    assert after["records"][2]["status"] == "tp"


def test_moving_block_bootstrap_is_deterministic_and_bounded():
    from app.research.validation import summarize_records
    rows = [dict(status="expired", hypothetical_r=x) for x in [1.] * 20 + [-1.] * 20]
    a = summarize_records(rows, seed=9, bootstrap_samples=200)
    assert a == summarize_records(rows, seed=9, bootstrap_samples=200)
    assert a["bootstrap_method"] == "moving_block"
    assert a["bootstrap_block_length"] > 1
    assert a["mean_net_r_ci_95"][0] < 0 < a["mean_net_r_ci_95"][1]
    with pytest.raises(ValueError):
        summarize_records(rows, bootstrap_samples=5001)


@pytest.mark.parametrize('n', [2, 29])
def test_small_samples_do_not_claim_degenerate_confidence_interval(n):
    from app.research.validation import summarize_records
    rows = [dict(status='tp' if i % 2 else 'sl', hypothetical_r=2. if i % 2 else -1.)
            for i in range(n)]
    summary = summarize_records(rows)
    assert summary['sample_size'] == n
    assert summary['mean_net_r_ci_95'] is None
    assert 'minimum_sample_30' in summary['warnings']
