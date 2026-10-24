"""Deterministic fixtures exercise rules, not evidence of trading returns."""
import importlib

import numpy as np
import pandas as pd
import pytest


def test_future_append_and_timezone_invariance():
    frame = bars()
    cutoff = frame.index[-1] + pd.Timedelta(hours=1)
    expected = evaluate(frame, as_of=cutoff)
    future = bars(150)
    future.loc[future.index >= cutoff, "close"] = float("nan")
    assert evaluate(future, as_of=cutoff) == expected
    aware = frame.copy()
    aware.index = aware.index.tz_localize("UTC").tz_convert("Asia/Jakarta")
    assert evaluate(aware, as_of=cutoff.tz_localize("UTC").tz_convert("US/Eastern")) == expected
    pd.testing.assert_frame_equal(frame, bars())


@pytest.mark.parametrize("fault", ["source_missing", "yahoo", "synthetic", "unknown", "few",
                                   "nan", "infinity", "zero", "negative", "bad_high", "bad_low",
                                   "duplicate", "unsorted", "missing_close", "bad_index", "nat_index",
                                   "stale", "future_only", "bad_as_of", "bad_timeframe"])
def test_invalid_data_fails_closed(fault):
    frame = bars()
    kwargs = {}
    if fault == "source_missing":
        frame.attrs.clear()
    elif fault in {"yahoo", "synthetic", "unknown"}:
        frame.attrs["data_source"] = fault
    elif fault == "few":
        frame = frame.iloc[-99:]
    elif fault in {"nan", "infinity", "zero", "negative"}:
        frame.iloc[5, frame.columns.get_loc("close")] = {
            "nan": float("nan"), "infinity": float("inf"), "zero": 0, "negative": -1}[fault]
    elif fault == "bad_high":
        frame.iloc[5, frame.columns.get_loc("high")] = 1.0
    elif fault == "bad_low":
        frame.iloc[5, frame.columns.get_loc("low")] = 1.2
    elif fault == "duplicate":
        frame.index = list(frame.index[:-1]) + [frame.index[-2]]
    elif fault == "unsorted":
        frame = frame.iloc[::-1]
        kwargs["as_of"] = pd.Timestamp("2026-10-06")
    elif fault == "missing_close":
        frame = frame.drop(columns="close")
    elif fault == "bad_index":
        frame.index = range(len(frame))
    elif fault == "nat_index":
        frame.index = list(frame.index[:-1]) + [pd.NaT]
        kwargs["as_of"] = pd.Timestamp("2026-10-06")
    elif fault == "stale":
        kwargs["as_of"] = frame.index[-1] + pd.Timedelta(hours=3, seconds=1)
    elif fault == "future_only":
        kwargs["as_of"] = frame.index[0]
    elif fault == "bad_as_of":
        kwargs["as_of"] = "not-a-time"
    elif fault == "bad_timeframe":
        result = importlib.import_module("app.research.setups").evaluate_setup(
            frame, "EURUSD", "H2", as_of=frame.index[-1])
        assert result["status"] == "unavailable"
        return
    result = evaluate(frame, **kwargs)
    assert result["status"] == "unavailable"
    assert result["direction"] == "none"
    assert result["reference_entry"] is None
    assert result["stop_loss"] is None
    assert result["signal_at"] is None
    assert result["reasons"]


@pytest.mark.parametrize("timeframe,minutes", [("M5", 5), ("M15", 15), ("M30", 30),
                                               ("H1", 60), ("H4", 240), ("D1", 1440)])
def test_closed_boundary_and_config_durations(timeframe, minutes):
    frame = bars(101)
    duration = pd.Timedelta(minutes=minutes)
    frame.index = pd.date_range("2026-01-01", periods=101, freq=duration)
    frame.attrs["data_source"] = "mt5_csv_export"
    cutoff = frame.index[-1]
    result = importlib.import_module("app.research.setups").evaluate_setup(
        frame, "EURUSD", timeframe, as_of=cutoff)
    assert result["status"] == "no_setup"
    assert result["bar_open"] == frame.index[-2].tz_localize("UTC").isoformat()
    assert result["signal_at"] == cutoff.tz_localize("UTC").isoformat()
    assert result["data_source"] == "mt5_csv_export"
    assert evaluate(bars(), as_of=bars().index[-1] + pd.Timedelta(hours=3))["status"] == "no_setup"


@pytest.mark.parametrize("sign,expected", [(1, "trend_up"), (-1, "trend_down")])
def test_regime_requires_two_distinct_closed_bars(sign, expected):
    frame = trending(sign, 125)
    first = evaluate(frame.iloc[:120])
    assert first["raw_regime"] == expected
    assert first["regime"] == "unknown"
    memory = first["regime_memory"].copy()
    repeated = evaluate(frame.iloc[:120], regime_memory=memory)
    assert repeated == first
    assert memory == first["regime_memory"]  # caller memory not mutated
    second = evaluate(frame.iloc[:121], regime_memory=memory)
    assert second["regime"] == expected
    assert second["regime_memory"]["pending_count"] == 0
    assert evaluate(frame.iloc[:120], regime_memory=second["regime_memory"])["status"] == "unavailable"


def test_range_and_high_volatility_hysteresis():
    frame = bars(125)
    first = evaluate(frame.iloc[:120])
    second = evaluate(frame.iloc[:121], regime_memory=first["regime_memory"])
    assert second["regime"] == "range"
    frame.iloc[121:, frame.columns.get_loc("high")] += .02
    frame.iloc[121:, frame.columns.get_loc("low")] -= .02
    third = evaluate(frame.iloc[:122], regime_memory=second["regime_memory"])
    assert third["raw_regime"] == "high_volatility"
    assert third["regime"] == "range"
    assert evaluate(frame.iloc[:122], regime_memory=third["regime_memory"]) == third
    fourth = evaluate(frame.iloc[:123], regime_memory=third["regime_memory"])
    assert fourth["regime"] == "high_volatility"


@pytest.mark.parametrize("sign,direction", [(1, "long"), (-1, "short")])
def test_breakout_uses_prior_structure_not_signal_bar_extreme(sign, direction):
    frame = bars()
    frame.iloc[-1] = [1.1, 1.105 if sign == 1 else 1.101,
                      1.099 if sign == 1 else 1.095, 1.102 if sign == 1 else 1.098, 0]
    result = evaluate(frame)
    assert result["status"] == "candidate"
    assert result["setup_type"] == "breakout"
    assert result["direction"] == direction
    assert 0 < result["setup_quality"] <= 100
    assert result["reference_entry"] == frame.close.iloc[-1]
    entry, stop, target = (result[k] for k in ("reference_entry", "stop_loss", "take_profit"))
    assert (stop < entry < target) if sign == 1 else (target < entry < stop)
    assert abs(target - entry) == pytest.approx(2 * abs(entry - stop))
    extended = pd.concat([frame, bars(125).iloc[120:]])
    extended.attrs = frame.attrs.copy()
    assert evaluate(extended, as_of=frame.index[-1] + pd.Timedelta(hours=1)) == result
    # A wick through the prior high/low without a closing break is not a breakout.
    frame.loc[frame.index[-1], "close"] = 1.1
    assert evaluate(frame)["setup_type"] == "no_clear_setup"


@pytest.mark.parametrize("sign", [1, -1])
def test_pullback_and_confirmed_swing_continuations(sign):
    frame = trending(sign)
    # Establish a trend using two preceding observed closes.
    first = evaluate(frame.iloc[:118])
    memory = evaluate(frame.iloc[:119], regime_memory=first["regime_memory"])["regime_memory"]
    ema = frame.close.iloc[:-1].ewm(span=20, adjust=False).mean().iloc[-1]
    touch = "low" if sign == 1 else "high"
    frame.loc[frame.index[-1], touch] = ema
    result = evaluate(frame, regime_memory=memory)
    assert result["status"] == "candidate"
    assert result["setup_type"] == "pullback_continuation"
    assert result["direction"] == ("long" if sign == 1 else "short")
    frame = trending(sign)
    for i in (103, 112):
        frame.iloc[i, frame.columns.get_loc(touch)] = frame.close.iloc[i] - sign * .001
    result = evaluate(frame, regime_memory=memory)
    assert result["status"] == "candidate"
    assert result["setup_type"] == ("higher_low_continuation" if sign == 1 else "lower_high_rejection")
    # A new extreme on the current bar is not a confirmed pivot.
    frame = trending(sign)
    frame.iloc[-1, frame.columns.get_loc(touch)] -= sign * .0005
    assert evaluate(frame, regime_memory=memory)["setup_type"] == "no_clear_setup"


def test_classifier_import_is_offline_without_execution_or_training_modules():
    import os
    from pathlib import Path
    import subprocess
    import sys
    code = """
import sys
sys.modules['MetaTrader5'] = None
import app.research.setups
for name in ('app.config', 'app.monitor.monitor', 'app.ml.trainer', 'app.trading.mt5_trader'):
    assert name not in sys.modules, name
"""
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def trending(sign=1, n=120):
    frame = bars(n)
    close = 1.1 + sign * np.arange(n) * .0002
    frame["close"] = close
    frame["open"] = close - sign * .0001
    frame["high"] = close + .0004
    frame["low"] = close - .0004
    return frame


def bars(n=120):
    close = np.full(n, 1.1)
    frame = pd.DataFrame({"open": close, "high": close + .001,
                          "low": close - .001, "close": close, "volume": 0.0},
                         index=pd.date_range("2026-10-01", periods=n, freq="h"))
    frame.attrs["data_source"] = "mt5"
    return frame


def evaluate(frame, **kwargs):
    module = importlib.import_module("app.research.setups")
    if "as_of" not in kwargs:
        kwargs["as_of"] = (frame.index[-1] + pd.Timedelta(hours=1)
                           if isinstance(frame.index, pd.DatetimeIndex) else pd.Timestamp("2026-10-06"))
    return module.evaluate_setup(frame, "EURUSD", "H1", **kwargs)


@pytest.mark.parametrize("cutoff", [None, pd.NaT, 123, True])
def test_cutoff_must_be_explicit_datetime(cutoff):
    assert evaluate(bars(), as_of=cutoff)["status"] == "unavailable"


@pytest.mark.parametrize("fault", ["pair", "timeframe", "strategy_version", "pending_count",
                                  "pending_regime", "regime", "last_bar_close", "inconsistent"])
def test_malformed_or_cross_scope_regime_memory_fails_closed(fault):
    frame = bars(121)
    memory = evaluate(frame.iloc[:120])["regime_memory"]
    if fault == "pending_count":
        memory[fault] = 99
    elif fault == "last_bar_close":
        memory[fault] = None
    elif fault == "inconsistent":
        memory["pending_count"] = 0  # pending_regime remains range
    else:
        memory[fault] = "invalid"
    result = evaluate(frame, regime_memory=memory)
    assert result["status"] == "unavailable"
    assert result["reasons"]


def test_degenerate_and_overflow_atr_fail_closed():
    frame = bars()
    frame[["open", "high", "low", "close"]] = 1.1
    assert evaluate(frame)["status"] == "unavailable"
    frame = bars()
    frame["high"] = 1.7e308
    assert evaluate(frame)["status"] == "unavailable"


def test_weekend_is_stale_not_fabricated_bars():
    frame = bars()
    assert evaluate(frame, as_of=frame.index[-1] + pd.Timedelta(days=2))["status"] == "unavailable"


def test_flat_series_fixed_schema_no_setup():
    result = evaluate(bars())
    assert set(result) == {"status", "pair", "timeframe", "strategy_version", "setup_type",
                           "direction", "regime", "raw_regime", "regime_memory", "setup_quality",
                           "signal_at", "bar_open", "reference_entry", "stop_loss", "take_profit",
                           "reasons", "data_source"}
    assert result["status"] == "no_setup"
    assert result["setup_type"] == "no_clear_setup"
    assert result["strategy_version"] == "ForexSetupResearch_v1"
    assert result["direction"] == "none"
    assert result["raw_regime"] == "range"
    assert result["signal_at"] == "2026-10-06T00:00:00+00:00"
    assert result["bar_open"] == "2026-10-05T23:00:00+00:00"
    assert result["stop_loss"] is None
    assert result["take_profit"] is None
    assert result["setup_quality"] == 0
    assert result["reasons"]
