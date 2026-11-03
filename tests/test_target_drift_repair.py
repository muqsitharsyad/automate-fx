"""Tests verifying elimination of duplicated TP-target drift between live generator and label generation.

RED on unpatched code (features uses 0.5/0.6/0.7 while generator uses 1.0/0.9/0.8).
GREEN on repaired code sharing pure mode_policy helper.
"""
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from app.schemas import SignalSide
from app.signals.generator import SignalGenerator
from app.ml.features import _get_label_sl_tp_params
from app.mode_policy import (
    resolve_strategy_mode,
    get_tp_r_multiples,
    get_target_tp1_r,
)


def _make_df(n_bars: int = 100, base_price: float = 1.1000) -> pd.DataFrame:
    """Deterministic synthetic OHLCV bars without network or random seeding."""
    index = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    closes = [base_price + 0.0005 * np.sin(i / 5.0) for i in range(n_bars)]
    highs = [c + 0.0010 for c in closes]
    lows = [c - 0.0010 for c in closes]
    opens = [c - 0.0002 for c in closes]
    volumes = [1000.0] * n_bars
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=index,
    )


def _make_settings(strategy_mode: str, account_size: float = 1000.0) -> SimpleNamespace:
    return SimpleNamespace(
        TP_STRATEGY=strategy_mode,
        ACCOUNT_SIZE=account_size,
        AGGRESSIVE_THRESHOLD=500.0,
        PRO_TRADER_THRESHOLD=1000.0,
        ATR_MULT_JPY_BONUS=1.20,
        ATR_MULT_GOLD_BONUS=1.0,
        JPY_RR_ADJUSTMENT=0.85,
        MIN_SL_DISTANCE_GOLD_H1=6.0,
    )


@pytest.mark.parametrize("mode,expected_tp1_r", [
    ("AGGRESSIVE", 1.0),
    ("HYBRID", 0.9),
    ("PRO_TRADER", 0.8),
])
@pytest.mark.parametrize("side", [SignalSide.LONG, SignalSide.SHORT])
@pytest.mark.parametrize("pair,timeframe", [
    ("EURUSD", "H1"),   # Regular forex
    ("USDJPY", "H1"),   # JPY family
    ("XAUUSD", "H1"),   # Gold commodity
    ("EURUSD", "M15"),  # Lower timeframe
    ("EURUSD", "H4"),   # Higher timeframe
])
def test_generator_and_label_tp1_parity_across_modes_pairs_tfs(
    mode, expected_tp1_r, side, pair, timeframe
):
    """Parity test: label generation target MUST match live generator TP1 R-multiple."""
    settings = _make_settings(mode)

    # 1. Live generator calculation (isolated instance, NO global mutation)
    gen = SignalGenerator.__new__(SignalGenerator)
    gen.settings = settings
    df = _make_df(100, base_price=150.0 if "JPY" in pair else (2000.0 if "XAU" in pair else 1.1000))
    gen_result = gen._calculate_sl_tp(df, side, timeframe, pair=pair)

    # Live generator TP1 R-multiple
    gen_tp1_r = gen_result["tp_levels"][0]["r"]
    assert gen_tp1_r == expected_tp1_r, f"Generator live TP1 R-multiple was {gen_tp1_r}, expected {expected_tp1_r}"

    # 2. Label parameter helper
    label_params = _get_label_sl_tp_params(pair=pair, timeframe=timeframe, settings=settings)
    label_tp1_r = label_params["tp1_r"]

    # 3. Target parity invariant: label target MUST match live TP1 exactly
    assert label_tp1_r == gen_tp1_r, (
        f"Target drift detected for {mode} {pair} {timeframe}: "
        f"label tp1_r={label_tp1_r} != generator tp1_r={gen_tp1_r}"
    )


@pytest.mark.parametrize("account_size,expected_mode,expected_tp1_r", [
    (100.0, "AGGRESSIVE", 1.0),
    (499.99, "AGGRESSIVE", 1.0),
    (500.0, "HYBRID", 0.9),
    (750.0, "HYBRID", 0.9),
    (999.99, "HYBRID", 0.9),
    (1000.0, "PRO_TRADER", 0.8),
    (5000.0, "PRO_TRADER", 0.8),
])
def test_auto_threshold_boundaries_generator_and_label_parity(
    account_size, expected_mode, expected_tp1_r
):
    """AUTO mode boundary test: verify generator and label helper resolve identically."""
    settings = _make_settings("AUTO", account_size=account_size)

    gen = SignalGenerator.__new__(SignalGenerator)
    gen.settings = settings
    df = _make_df(100)
    gen_result = gen._calculate_sl_tp(df, SignalSide.LONG, "H1", pair="EURUSD")

    assert gen_result["strategy_mode"] == expected_mode
    assert gen_result["tp_levels"][0]["r"] == expected_tp1_r

    label_params = _get_label_sl_tp_params(pair="EURUSD", timeframe="H1", settings=settings)
    assert label_params["tp1_r"] == expected_tp1_r


def test_mode_policy_import_boundary_isolated():
    """Verify importing app.mode_policy in fresh interpreter does not import heavy modules."""
    script = """
import sys
import app.mode_policy

forbidden = ["app.signals.generator", "app.signals", "app.ml.trainer", "MetaTrader5"]
loaded = [mod for mod in forbidden if mod in sys.modules]
if loaded:
    sys.exit(f"Forbidden modules loaded: {loaded}")
print("OK_IMPORT_BOUNDARY")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"Import boundary failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    assert "OK_IMPORT_BOUNDARY" in proc.stdout


def test_train_first_imports_with_network_blocked():
    """Verify training label helper can import and resolve with network blocked and no MT5."""
    script = """
import sys
import socket

# Block network calls at socket level
def _blocked(*args, **kwargs):
    raise RuntimeError("Network calls blocked in training environment")
socket.socket.connect = _blocked
socket.create_connection = _blocked

# Training import path
from app.ml.features import _get_label_sl_tp_params
from app.mode_policy import resolve_strategy_mode, get_target_tp1_r

params = _get_label_sl_tp_params(pair="EURUSD", timeframe="H1")
assert "tp1_r" in params
assert params["tp1_r"] in (0.8, 0.9, 1.0)

# Verify MetaTrader5 was not imported
assert "MetaTrader5" not in sys.modules
print("OK_NETWORK_BLOCKED")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"Network-blocked train-first import failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    assert "OK_NETWORK_BLOCKED" in proc.stdout


def test_valid_zero_thresholds_preserved():
    """Verify valid zero thresholds in settings are preserved, not silently replaced by defaults."""
    # Case 1: AGGRESSIVE_THRESHOLD is 0.0; account_size 100.0 is >= 0.0 and < 1000.0 -> HYBRID
    # If helper used `or 500.0`, aggressive_threshold would be 500.0 and 100 < 500 -> AGGRESSIVE (corrupt)
    settings_zero_agg = SimpleNamespace(
        TP_STRATEGY="AUTO",
        ACCOUNT_SIZE=100.0,
        AGGRESSIVE_THRESHOLD=0.0,
        PRO_TRADER_THRESHOLD=1000.0,
    )
    assert resolve_strategy_mode(settings_zero_agg) == "HYBRID"

    # Case 2: Dict representation with 0.0
    dict_zero_agg = {
        "TP_STRATEGY": "AUTO",
        "ACCOUNT_SIZE": 100.0,
        "AGGRESSIVE_THRESHOLD": 0.0,
        "PRO_TRADER_THRESHOLD": 1000.0,
    }
    assert resolve_strategy_mode(dict_zero_agg) == "HYBRID"

    # Case 3: Both thresholds 0.0 with account_size 0.0: account_size >= pro_trader_threshold (0.0 >= 0.0) -> PRO_TRADER
    settings_zero_all = SimpleNamespace(
        TP_STRATEGY="AUTO",
        ACCOUNT_SIZE=0.0,
        AGGRESSIVE_THRESHOLD=0.0,
        PRO_TRADER_THRESHOLD=0.0,
    )
    assert resolve_strategy_mode(settings_zero_all) == "PRO_TRADER"

    # Case 4: Zero account_size with standard thresholds -> AGGRESSIVE (0.0 < 500.0)
    settings_zero_balance = SimpleNamespace(
        TP_STRATEGY="AUTO",
        ACCOUNT_SIZE=0.0,
        AGGRESSIVE_THRESHOLD=500.0,
        PRO_TRADER_THRESHOLD=1000.0,
    )
    assert resolve_strategy_mode(settings_zero_balance) == "AGGRESSIVE"


def test_docphrase_guaranteed_min_win_removed():
    """Docstrings must not promise 'guaranteed min win' (gross TP multiple != guaranteed net profit)."""
    assert "guaranteed min win" not in (get_tp_r_multiples.__doc__ or "").lower()
    assert "guaranteed min win" not in (resolve_strategy_mode.__doc__ or "").lower()
    assert "guaranteed min win" not in (get_target_tp1_r.__doc__ or "").lower()
