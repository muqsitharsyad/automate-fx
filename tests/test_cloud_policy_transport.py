"""Tests for cloud training evaluation policy transport and binding."""
import io
import json
import math
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import get_settings, Settings
from app.ml.evaluation import replay_execution_contract
from app.ml.trainer import replay_confidence_bounds
from download_cloud_models import _confidence_policy_matches
from app.ml.training_policy import (
    POLICY_FILENAME,
    export_training_policy,
    validate_and_apply_policy,
    bootstrap_cloud_training_policy,
)


@pytest.fixture(autouse=True)
def reset_settings():
    """Ensure each test runs with isolated settings singleton state and restores after."""
    get_settings.cache_clear()
    original_dict = get_settings().model_dump()
    yield
    get_settings.cache_clear()
    singleton = get_settings()
    for k, v in original_dict.items():
        setattr(singleton, k, v)


@pytest.fixture
def tiny_csv_dir(tmp_path):
    """Deterministic tiny CSV dataset fixture for fast portable unit tests."""
    data_dir = tmp_path / "cloud_training"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_content = (
        "time,open,high,low,close,tick_volume\n"
        "2026-10-01 00:00:00,1.1000,1.1020,1.0980,1.1010,100\n"
        "2026-10-01 01:00:00,1.1010,1.1030,1.0990,1.1020,120\n"
    )
    for pair_tf in ("EURUSD_H1", "NZDUSD_H1", "USDJPY_H1", "XAUUSD_H1"):
        (data_dir / f"{pair_tf}.csv").write_text(csv_content, encoding="utf-8")
    return data_dir


def test_cloud_csv_mode_without_policy_fails_closed(tiny_csv_dir, monkeypatch):
    """Cloud CSV mode without training_policy.json must fail closed."""
    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tiny_csv_dir))
    with pytest.raises(FileNotFoundError, match="Missing required training evaluation policy"):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)


def test_cloud_policy_export_import_roundtrip_with_isolated_settings(tiny_csv_dir, monkeypatch):
    """Host MT5 evaluation policy round-trips into cloud runner with identical contracts."""
    # 1. Distinct host settings instance (small account with AUTO -> AGGRESSIVE)
    host_settings = Settings()
    host_settings.TP_STRATEGY = "AUTO"
    host_settings.ACCOUNT_SIZE = 100.0
    host_settings.AGGRESSIVE_THRESHOLD = 500.0
    host_settings.PRO_TRADER_THRESHOLD = 1000.0
    host_settings.MIN_CONFIDENCE = 0.70
    host_settings.MAX_CONFIDENCE = 0.95
    host_settings.REAL_TRADING_SAFETY_MODE = True
    host_settings.SAFETY_MODE_AUTO_SCALE = False
    host_settings.SAFETY_MIN_CONFIDENCE = 0.70
    host_settings.ONLY_TRADE_TRENDING = True
    host_settings.REQUIRE_TREND_ALIGNMENT = False
    host_settings.ENABLE_MTF_CONFLUENCE = True
    host_settings.MTF_MIN_AGREEMENT = 1

    host_contract = replay_execution_contract(host_settings, "H1", "NZDUSD")
    assert host_contract["strategy_mode"] == "AGGRESSIVE"
    host_bounds = replay_confidence_bounds(host_settings, "H1")
    from app.ml.features import _get_label_sl_tp_params, _get_spread_cost
    host_label_params = _get_label_sl_tp_params("NZDUSD", "H1", settings=host_settings)
    host_spread = _get_spread_cost("NZDUSD", settings=host_settings)

    # 2. Export policy into CSV directory
    policy_path = export_training_policy(tiny_csv_dir, settings=host_settings)
    assert policy_path.exists()

    # 3. Distinct cloud settings instance starting with defaults (ACCOUNT_SIZE=10000 -> PRO_TRADER)
    cloud_settings = Settings()
    cloud_settings.TP_STRATEGY = "AUTO"
    cloud_settings.ACCOUNT_SIZE = 10000.0  # Cloud default
    assert host_settings is not cloud_settings
    default_contract = replay_execution_contract(cloud_settings, "H1", "NZDUSD")
    assert default_contract["strategy_mode"] == "PRO_TRADER"  # Drift before policy binding

    # 4. Bootstrap policy in cloud runner
    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tiny_csv_dir))
    applied = bootstrap_cloud_training_policy(data_dir=tiny_csv_dir, target_settings=cloud_settings)
    assert applied is True

    # 5. Verify cloud settings now match host settings exactly
    assert cloud_settings.ACCOUNT_SIZE == 100.0
    assert cloud_settings.TP_STRATEGY == "AUTO"
    cloud_contract = replay_execution_contract(cloud_settings, "H1", "NZDUSD")
    assert cloud_contract == host_contract
    assert cloud_contract["strategy_mode"] == "AGGRESSIVE"

    cloud_bounds = replay_confidence_bounds(cloud_settings, "H1")
    assert cloud_bounds == host_bounds

    cloud_label_params = _get_label_sl_tp_params("NZDUSD", "H1", settings=cloud_settings)
    assert cloud_label_params == host_label_params

    cloud_spread = _get_spread_cost("NZDUSD", settings=cloud_settings)
    assert cloud_spread == host_spread

    # 6. Verify candidate generated with these settings passes receiver _confidence_policy_matches
    candidate = {
        "evaluation_protocol": {
            "qualification_eligible": True,
            "execution_contract": cloud_contract,
            "quality_filters_disabled": False,
            "only_trade_trending": cloud_settings.ONLY_TRADE_TRENDING,
            "require_trend_alignment": cloud_settings.REQUIRE_TREND_ALIGNMENT,
            "enable_mtf_confluence": cloud_settings.ENABLE_MTF_CONFLUENCE,
            "mtf_min_agreement": cloud_settings.MTF_MIN_AGREEMENT,
            "next_bar_open": cloud_settings.BACKTEST_USE_NEXT_BAR_OPEN,
        },
        "simulation_protocol": {
            "timeframe": "H1",
            "min_confidence_used": cloud_bounds[0],
            "max_confidence_used": cloud_bounds[1],
        },
    }
    assert _confidence_policy_matches(candidate, host_settings) is True


def test_missing_mandatory_setting_fails_closed(tiny_csv_dir):
    """Empty or incomplete settings in policy must fail closed rather than fall back to defaults."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME
    data = json.loads(policy_file.read_text(encoding="utf-8"))

    # 1. Entirely empty settings dict
    data["settings"] = {}
    with pytest.raises(ValueError, match="missing mandatory keys"):
        validate_and_apply_policy(data, tiny_csv_dir)

    # 2. Missing critical ACCOUNT_SIZE
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    del data["settings"]["ACCOUNT_SIZE"]
    with pytest.raises(ValueError, match="missing mandatory keys.*ACCOUNT_SIZE"):
        validate_and_apply_policy(data, tiny_csv_dir)

    # 3. Missing critical TP_STRATEGY
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    del data["settings"]["TP_STRATEGY"]
    with pytest.raises(ValueError, match="missing mandatory keys.*TP_STRATEGY"):
        validate_and_apply_policy(data, tiny_csv_dir)


def test_schema_version_boolean_rejected(tiny_csv_dir):
    """schema_version=True (which equals 1 in Python) must be rejected with ValueError."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["schema_version"] = True
    with pytest.raises(ValueError, match="Unsupported policy schema_version"):
        validate_and_apply_policy(data, tiny_csv_dir)


def test_export_fails_if_mandatory_setting_missing(tiny_csv_dir):
    """Exporting policy must fail if a required setting is missing or None on settings."""
    s = Settings()
    # Test missing attribute
    delattr(s, "ACCOUNT_SIZE")
    with pytest.raises(ValueError, match="Mandatory policy setting 'ACCOUNT_SIZE' missing"):
        export_training_policy(tiny_csv_dir, settings=s)

    # Test None value
    s2 = Settings()
    s2.TP_STRATEGY = None
    with pytest.raises(ValueError, match="Mandatory policy setting 'TP_STRATEGY' is None"):
        export_training_policy(tiny_csv_dir, settings=s2)


def test_cross_field_validation_fails_closed(tiny_csv_dir):
    """Cross-field invariants (min_conf <= max_conf, aggressive <= pro) must fail closed."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME

    # 1. MIN_CONFIDENCE > MAX_CONFIDENCE
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["settings"]["MIN_CONFIDENCE"] = 0.90
    data["settings"]["MAX_CONFIDENCE"] = 0.70
    with pytest.raises(ValueError, match="Invalid confidence bounds"):
        validate_and_apply_policy(data, tiny_csv_dir)

    # 2. AGGRESSIVE_THRESHOLD > PRO_TRADER_THRESHOLD
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["settings"]["AGGRESSIVE_THRESHOLD"] = 2000.0
    data["settings"]["PRO_TRADER_THRESHOLD"] = 1000.0
    with pytest.raises(ValueError, match="Invalid account thresholds"):
        validate_and_apply_policy(data, tiny_csv_dir)


def test_atomic_no_mutation_on_validation_failure(tiny_csv_dir):
    """If validation or derived contract fails, neither singleton nor target are mutated."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME
    data = json.loads(policy_file.read_text(encoding="utf-8"))

    # Alter ACCOUNT_SIZE but make cross-field invalid
    data["settings"]["ACCOUNT_SIZE"] = 999.0
    data["settings"]["MIN_CONFIDENCE"] = 0.95
    data["settings"]["MAX_CONFIDENCE"] = 0.50

    target = Settings()
    target.ACCOUNT_SIZE = 1234.0

    singleton = get_settings()
    orig_singleton_size = singleton.ACCOUNT_SIZE

    with pytest.raises(ValueError, match="Invalid confidence bounds"):
        validate_and_apply_policy(data, tiny_csv_dir, target_settings=target)

    # Assert no mutation occurred
    assert target.ACCOUNT_SIZE == 1234.0
    assert singleton.ACCOUNT_SIZE == orig_singleton_size


def test_explicit_cloud_data_dir_missing_or_empty_fails_closed(tmp_path, monkeypatch):
    """Explicit CLOUD_TRAINING_DATA_DIR or data_dir must fail closed if absent or empty."""
    # 1. Nonexistent directory
    absent = tmp_path / "absent_dir"
    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(absent))
    with pytest.raises(FileNotFoundError, match="Explicit cloud training data directory .* does not exist"):
        bootstrap_cloud_training_policy()

    # 2. Empty directory
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(empty))
    with pytest.raises(ValueError, match="Explicit cloud training data directory .* contains no CSV files"):
        bootstrap_cloud_training_policy()


def test_local_source_mode_preserved(tmp_path, monkeypatch):
    """Default absent local path without explicit env var returns False quietly."""
    monkeypatch.delenv("CLOUD_TRAINING_DATA_DIR", raising=False)
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert bootstrap_cloud_training_policy(data_dir=empty_dir) is False

    non_existent = tmp_path / "does_not_exist"
    assert bootstrap_cloud_training_policy(data_dir=non_existent) is False


def test_all_timeframes_contract_and_nondefault_settings(tiny_csv_dir):
    """Test policy export and contract verification across all timeframes with non-default settings."""
    s = Settings()
    s.TP_STRATEGY = "AGGRESSIVE"
    s.ACCOUNT_SIZE = 250.0
    s.ATR_MULT_JPY_BONUS = 1.35
    s.ATR_MULT_GOLD_BONUS = 1.25
    s.JPY_RR_ADJUSTMENT = 0.80
    s.MIN_SL_DISTANCE_GOLD_H1 = 8.0
    s.MT5_TP1_LOCK_R_H1 = 0.35
    s.MT5_TP1_LOCK_R_H4 = 0.45
    s.MT5_TP1_LOCK_R_D1 = 0.55
    s.MT5_TRAIL_PHASE1_R = 0.25
    s.MT5_TRAIL_PHASE2_R = 0.55
    s.MT5_TRAIL_PHASE3_R = 0.35

    policy_path = export_training_policy(tiny_csv_dir, settings=s)
    assert policy_path.exists()

    receiver = Settings()
    applied = validate_and_apply_policy(json.loads(policy_path.read_text(encoding="utf-8")), tiny_csv_dir, target_settings=receiver)

    for tf in ("M5", "M15", "M30", "H1", "H4", "D1"):
        host_contract = replay_execution_contract(s, tf, "EURUSD")
        cloud_contract = replay_execution_contract(receiver, tf, "EURUSD")
        assert host_contract == cloud_contract


def test_tampered_csv_dataset_fails_closed(tiny_csv_dir, monkeypatch):
    """Tampering with a CSV file after policy export must cause verification failure."""
    export_training_policy(tiny_csv_dir)

    # Tamper with one CSV file
    sample_csv = next(tiny_csv_dir.glob("*.csv"))
    sample_csv.write_text(sample_csv.read_text(encoding="utf-8") + "\n9999,0,0,0,0,0\n", encoding="utf-8")

    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tiny_csv_dir))
    with pytest.raises(ValueError, match="Dataset .* mismatch"):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)


def test_tampered_policy_hash_fails_closed(tiny_csv_dir, monkeypatch):
    """Tampering with dataset_hash in training_policy.json must fail closed."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["dataset_hash"] = "0" * 64
    policy_file.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tiny_csv_dir))
    with pytest.raises(ValueError, match="Dataset hash mismatch"):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)


def test_unknown_or_unauthorized_fields_fail_closed(tiny_csv_dir, monkeypatch):
    """Policy with unknown root fields or unwhitelisted settings must be rejected."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME

    # 1. Unknown root field
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["unauthorized_field"] = "bad"
    policy_file.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tiny_csv_dir))
    with pytest.raises(ValueError, match="unauthorized root fields"):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)

    # 2. Secret / unwhitelisted setting key
    export_training_policy(tiny_csv_dir)
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["settings"]["TELEGRAM_BOT_TOKEN"] = "secret_token_123"
    policy_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unwhitelisted settings"):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)


@pytest.mark.parametrize("bad_key,bad_val,exc_type", [
    ("ACCOUNT_SIZE", float("nan"), ValueError),
    ("ACCOUNT_SIZE", float("inf"), ValueError),
    ("ACCOUNT_SIZE", "100.0", TypeError),
    ("ACCOUNT_SIZE", True, TypeError),
    ("ACCOUNT_SIZE", -50.0, ValueError),
    ("TP_STRATEGY", "UNSUPPORTED_MODE", ValueError),
    ("TP_STRATEGY", 123, TypeError),
    ("MT5_TRAILING_STOP", 1, TypeError),
    ("MT5_TRAILING_STOP", "true", TypeError),
    ("MTF_MIN_AGREEMENT", True, TypeError),
    ("MTF_MIN_AGREEMENT", 0, ValueError),
])
def test_invalid_types_and_values_fail_closed(tiny_csv_dir, bad_key, bad_val, exc_type):
    """Strict type, finiteness, and range validation rejects invalid payloads."""
    export_training_policy(tiny_csv_dir)
    policy_file = tiny_csv_dir / POLICY_FILENAME
    data = json.loads(policy_file.read_text(encoding="utf-8"))
    data["settings"][bad_key] = bad_val
    policy_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(exc_type):
        bootstrap_cloud_training_policy(data_dir=tiny_csv_dir)


def test_zip_and_unzip_packages_and_restores_policy(tiny_csv_dir, tmp_path):
    """zip_directory bundles training_policy.json with CSVs and extractall unpacks it."""
    from upload_mt5_training_data import zip_directory

    export_training_policy(tiny_csv_dir)
    target_zip = tmp_path / "exported.zip"
    zip_directory(tiny_csv_dir, target_zip)

    # Check zip contents
    with zipfile.ZipFile(target_zip) as zf:
        namelist = zf.namelist()
        assert POLICY_FILENAME in namelist
        assert any(n.endswith(".csv") for n in namelist)

    # Simulate cloud runner download extraction
    extracted_dir = tmp_path / "cloud_extracted"
    extracted_dir.mkdir()
    with zipfile.ZipFile(target_zip) as zf:
        zf.extractall(extracted_dir)

    assert (extracted_dir / POLICY_FILENAME).exists()
    assert bootstrap_cloud_training_policy(data_dir=extracted_dir) is True
