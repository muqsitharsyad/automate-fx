"""Evaluation policy binding and drift detection for cloud training.

Exports and binds host MT5 evaluation and replay policies into cloud training archives,
preventing execution contract drift between training and promotion receivers.

Integrity model:
SHA-256 dataset checksum provides tamper/drift detection across pipeline stages from
trusted upstream, NOT cryptographic authentication or adversarial protection against
malicious recomputation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Set

from loguru import logger

from app.config import get_settings

POLICY_FILENAME = "training_policy.json"
POLICY_SCHEMA_VERSION = 1

ALLOWED_ROOT_KEYS: Set[str] = {
    "schema_version",
    "created_at",
    "dataset_hash",
    "dataset_files",
    "settings",
}

# Strict whitelist: field -> (type_check, min_val, max_val, allowed_choices)
# Types: 'bool', 'int', 'float', 'str'
SETTINGS_ALLOWLIST: Dict[str, dict[str, Any]] = {
    # Exit / execution contract
    "TP_STRATEGY": {"type": "str", "choices": {"AUTO", "AGGRESSIVE", "HYBRID", "CONSERVATIVE", "PRO_TRADER"}},
    "ACCOUNT_SIZE": {"type": "float", "min": 1.0, "max": 10_000_000.0},
    "AGGRESSIVE_THRESHOLD": {"type": "float", "min": 1.0, "max": 10_000_000.0},
    "PRO_TRADER_THRESHOLD": {"type": "float", "min": 1.0, "max": 10_000_000.0},
    "ATR_MULT_JPY_BONUS": {"type": "float", "min": 0.0, "max": 10.0},
    "ATR_MULT_GOLD_BONUS": {"type": "float", "min": 0.0, "max": 10.0},
    "JPY_RR_ADJUSTMENT": {"type": "float", "min": 0.0, "max": 5.0},
    "MIN_SL_DISTANCE_GOLD_H1": {"type": "float", "min": 0.0, "max": 100.0},
    "BACKTEST_SPREAD_PIPS_DEFAULT": {"type": "float", "min": 0.0, "max": 50.0},
    "BACKTEST_SPREAD_PIPS_JPY": {"type": "float", "min": 0.0, "max": 50.0},
    "BACKTEST_SPREAD_PIPS_GOLD": {"type": "float", "min": 0.0, "max": 100.0},
    "BACKTEST_SLIPPAGE_PIPS": {"type": "float", "min": 0.0, "max": 50.0},
    "BACKTEST_USE_NEXT_BAR_OPEN": {"type": "bool"},
    "MT5_TRAILING_STOP": {"type": "bool"},
    "MT5_TP1_LOCK_R_H1": {"type": "float", "min": 0.0, "max": 10.0},
    "MT5_TP1_LOCK_R_H4": {"type": "float", "min": 0.0, "max": 10.0},
    "MT5_TP1_LOCK_R_D1": {"type": "float", "min": 0.0, "max": 10.0},
    "MT5_TRAIL_PHASE1_R": {"type": "float", "min": 0.0, "max": 10.0},
    "MT5_TRAIL_PHASE2_R": {"type": "float", "min": 0.0, "max": 10.0},
    "MT5_TRAIL_PHASE3_R": {"type": "float", "min": 0.0, "max": 10.0},
    # Confidence and safety bounds
    "MIN_CONFIDENCE": {"type": "float", "min": 0.1, "max": 1.0},
    "MAX_CONFIDENCE": {"type": "float", "min": 0.1, "max": 1.0},
    "REAL_TRADING_SAFETY_MODE": {"type": "bool"},
    "SAFETY_MODE_AUTO_SCALE": {"type": "bool"},
    "SAFETY_MIN_CONFIDENCE": {"type": "float", "min": 0.1, "max": 1.0},
    "MT5_CENT_ACCOUNT": {"type": "bool"},
    # Quality filters
    "ONLY_TRADE_TRENDING": {"type": "bool"},
    "REQUIRE_TREND_ALIGNMENT": {"type": "bool"},
    "ENABLE_MTF_CONFLUENCE": {"type": "bool"},
    "MTF_MIN_AGREEMENT": {"type": "int", "min": 1, "max": 10},
    # Backtest and model qualification quality gates
    "MIN_BACKTEST_TRADES": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_M5": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_M15": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_M30": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_H1": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_H4": {"type": "int", "min": 1, "max": 1000},
    "MIN_BACKTEST_TRADES_D1": {"type": "int", "min": 1, "max": 1000},
    "MIN_CV_ACCURACY": {"type": "float", "min": 0.0, "max": 1.0},
    "MIN_REALISTIC_WIN_RATE": {"type": "float", "min": 0.0, "max": 1.0},
    "ENABLE_MODEL_PROMOTION": {"type": "bool"},
    "MODEL_PROMOTION_MIN_SCORE_DELTA": {"type": "float", "min": -100.0, "max": 100.0},
    "USE_WILSON_LOWER_BOUND": {"type": "bool"},
    "BACKTEST_WALK_FORWARD_WINDOWS": {"type": "int", "min": 2, "max": 20},
    "ENABLE_PROBATIONARY_MODE": {"type": "bool"},
    "PROBATIONARY_MIN_CV_ACCURACY": {"type": "float", "min": 0.0, "max": 1.0},
    "PROBATIONARY_ALLOW_NEGATIVE_PNL": {"type": "bool"},
    # Training / calibration
    "ENABLE_PROBABILITY_CALIBRATION": {"type": "bool"},
    "CALIBRATION_HOLDOUT_FRACTION": {"type": "float", "min": 0.01, "max": 0.90},
    "BALANCE_CLASS_SAMPLE_WEIGHT": {"type": "bool"},
    # Backtest horizon days
    "BACKTEST_DAYS_M5": {"type": "int", "min": 1, "max": 365},
    "BACKTEST_DAYS_M15": {"type": "int", "min": 1, "max": 365},
    "BACKTEST_DAYS_M30": {"type": "int", "min": 1, "max": 365},
    "BACKTEST_DAYS_H1": {"type": "int", "min": 1, "max": 365},
    "BACKTEST_DAYS_H4": {"type": "int", "min": 1, "max": 365},
    "BACKTEST_DAYS_D1": {"type": "int", "min": 1, "max": 730},
}

MANDATORY_SETTINGS_KEYS: Set[str] = set(SETTINGS_ALLOWLIST.keys())


def compute_dataset_manifest(data_dir: Path) -> tuple[str, dict[str, str]]:
    """Compute deterministic SHA-256 manifest of all CSV files in data_dir."""
    csv_files = sorted(data_dir.glob("*.csv"), key=lambda p: p.name)
    if not csv_files:
        raise ValueError(f"No CSV files found in dataset directory: {data_dir}")

    manifest: dict[str, str] = {}
    for path in csv_files:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[path.name] = h

    summary_str = ";".join(f"{name}:{manifest[name]}" for name in sorted(manifest.keys()))
    overall_hash = hashlib.sha256(summary_str.encode("utf-8")).hexdigest()
    return overall_hash, manifest


def validate_setting_value(key: str, value: Any) -> Any:
    """Strict type, finiteness, and range validation for a whitelisted setting."""
    rule = SETTINGS_ALLOWLIST.get(key)
    if rule is None:
        raise ValueError(f"Unknown or unwhitelisted setting key: {key}")

    expected_type = rule["type"]
    if expected_type == "bool":
        if type(value) is not bool:
            raise TypeError(f"Setting '{key}' must be boolean, got {type(value).__name__}: {value}")
        return value

    if expected_type == "int":
        if type(value) is not int or type(value) is bool:
            raise TypeError(f"Setting '{key}' must be integer, got {type(value).__name__}: {value}")
        if value < rule["min"] or value > rule["max"]:
            raise ValueError(f"Setting '{key}'={value} outside allowed range [{rule['min']}, {rule['max']}]")
        return value

    if expected_type == "float":
        if type(value) not in (int, float) or type(value) is bool:
            raise TypeError(f"Setting '{key}' must be float/number, got {type(value).__name__}: {value}")
        float_val = float(value)
        if not math.isfinite(float_val):
            raise ValueError(f"Setting '{key}' must be finite, got: {value}")
        if float_val < rule["min"] or float_val > rule["max"]:
            raise ValueError(f"Setting '{key}'={float_val} outside allowed range [{rule['min']}, {rule['max']}]")
        return float_val

    if expected_type == "str":
        if type(value) is not str:
            raise TypeError(f"Setting '{key}' must be string, got {type(value).__name__}: {value}")
        choices = rule["choices"]
        if value.upper() not in choices:
            raise ValueError(f"Setting '{key}'='{value}' not in allowed choices {sorted(choices)}")
        return value.upper()

    raise ValueError(f"Unsupported rule type '{expected_type}' for '{key}'")


def validate_cross_field_constraints(settings_map: dict[str, Any]) -> None:
    """Validate logical relationships between interdependent settings."""
    min_conf = settings_map.get("MIN_CONFIDENCE")
    max_conf = settings_map.get("MAX_CONFIDENCE")
    if min_conf is not None and max_conf is not None:
        if min_conf > max_conf:
            raise ValueError(f"Invalid confidence bounds: MIN_CONFIDENCE ({min_conf}) > MAX_CONFIDENCE ({max_conf})")

    safety_min_conf = settings_map.get("SAFETY_MIN_CONFIDENCE")
    if safety_min_conf is not None and max_conf is not None:
        if safety_min_conf > max_conf:
            raise ValueError(f"Invalid confidence bounds: SAFETY_MIN_CONFIDENCE ({safety_min_conf}) > MAX_CONFIDENCE ({max_conf})")

    aggr_thresh = settings_map.get("AGGRESSIVE_THRESHOLD")
    pro_thresh = settings_map.get("PRO_TRADER_THRESHOLD")
    if aggr_thresh is not None and pro_thresh is not None:
        if aggr_thresh > pro_thresh:
            raise ValueError(
                f"Invalid account thresholds: AGGRESSIVE_THRESHOLD ({aggr_thresh}) > PRO_TRADER_THRESHOLD ({pro_thresh})"
            )


def verify_derived_contracts(settings_obj: object) -> None:
    """Re-verify execution contract and confidence bounds across timeframes."""
    from app.ml.evaluation import replay_execution_contract
    from app.ml.trainer import replay_confidence_bounds

    for tf in ("M5", "M15", "M30", "H1", "H4", "D1"):
        replay_execution_contract(settings_obj, tf, "EURUSD")
        replay_execution_contract(settings_obj, tf, "USDJPY")
        replay_execution_contract(settings_obj, tf, "XAUUSD")
        replay_confidence_bounds(settings_obj, tf)


def export_training_policy(output_dir: Path, settings: object = None) -> Path:
    """Export host evaluation policy bound to the exported CSV dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if settings is None:
        settings = get_settings()

    overall_hash, files_manifest = compute_dataset_manifest(output_dir)

    extracted_settings: dict[str, Any] = {}
    for key in sorted(SETTINGS_ALLOWLIST.keys()):
        if not hasattr(settings, key):
            if key in MANDATORY_SETTINGS_KEYS:
                raise ValueError(f"Mandatory policy setting '{key}' missing on settings object")
            continue
        raw_val = getattr(settings, key)
        if raw_val is None:
            if key in MANDATORY_SETTINGS_KEYS:
                raise ValueError(f"Mandatory policy setting '{key}' is None on settings object")
            continue
        extracted_settings[key] = validate_setting_value(key, raw_val)

    missing_mandatory = MANDATORY_SETTINGS_KEYS - set(extracted_settings.keys())
    if missing_mandatory:
        raise ValueError(f"Export failed: missing mandatory policy settings {sorted(missing_mandatory)}")

    validate_cross_field_constraints(extracted_settings)
    verify_derived_contracts(SimpleNamespace(**extracted_settings))

    payload = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_hash": overall_hash,
        "dataset_files": files_manifest,
        "settings": extracted_settings,
    }

    policy_path = output_dir / POLICY_FILENAME
    policy_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"Exported training evaluation policy to {policy_path} ({len(extracted_settings)} settings, {len(files_manifest)} CSVs)")
    return policy_path


def validate_and_apply_policy(policy_data: dict, data_dir: Path, target_settings: object = None) -> dict[str, Any]:
    """Validate policy JSON strictly and apply bound values to target settings."""
    if not isinstance(policy_data, dict):
        raise ValueError("Policy payload must be a JSON object")

    extra_root_keys = set(policy_data.keys()) - ALLOWED_ROOT_KEYS
    if extra_root_keys:
        raise ValueError(f"Policy contains unauthorized root fields: {sorted(extra_root_keys)}")

    raw_schema_version = policy_data.get("schema_version")
    if type(raw_schema_version) is not int or raw_schema_version != POLICY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported policy schema_version: {raw_schema_version}")

    expected_hash = policy_data.get("dataset_hash")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError(f"Invalid dataset_hash in policy: {expected_hash}")

    dataset_files = policy_data.get("dataset_files")
    if not isinstance(dataset_files, dict) or not dataset_files:
        raise ValueError("Invalid or empty dataset_files in policy")

    actual_hash, actual_manifest = compute_dataset_manifest(data_dir)
    if actual_manifest != dataset_files:
        raise ValueError("Dataset files manifest mismatch: CSVs on disk differ from policy binding")
    if actual_hash != expected_hash:
        raise ValueError(f"Dataset hash mismatch: calculated {actual_hash} != expected {expected_hash}")

    raw_settings = policy_data.get("settings")
    if not isinstance(raw_settings, dict):
        raise ValueError("Policy 'settings' must be a dictionary")

    extra_settings_keys = set(raw_settings.keys()) - set(SETTINGS_ALLOWLIST.keys())
    if extra_settings_keys:
        raise ValueError(f"Policy contains unwhitelisted settings keys: {sorted(extra_settings_keys)}")

    missing_mandatory = MANDATORY_SETTINGS_KEYS - set(raw_settings.keys())
    if missing_mandatory:
        raise ValueError(f"Policy settings missing mandatory keys: {sorted(missing_mandatory)}")

    validated_settings: dict[str, Any] = {}
    for key, val in raw_settings.items():
        validated_settings[key] = validate_setting_value(key, val)

    validate_cross_field_constraints(validated_settings)

    # Ensure NO mutation until all validation incl derived contracts passes
    singleton = get_settings()
    base_target = target_settings if target_settings is not None else singleton
    staging_settings = copy.copy(base_target)
    for key, val in validated_settings.items():
        setattr(staging_settings, key, val)

    verify_derived_contracts(staging_settings)

    # All validations passed; apply atomically to singleton and target_settings
    for key, val in validated_settings.items():
        setattr(singleton, key, val)
        if target_settings is not None and target_settings is not singleton:
            setattr(target_settings, key, val)

    logger.info(f"Successfully bound {len(validated_settings)} cloud training evaluation settings from {POLICY_FILENAME}")
    return validated_settings


def bootstrap_cloud_training_policy(data_dir: Path | str | None = None, target_settings: object = None) -> bool:
    """Bootstrap policy at import time when running in cloud CSV training mode.

    Fails closed if running in cloud CSV mode but policy is missing, malformed, or tampered.
    Explicit CLOUD_TRAINING_DATA_DIR fails closed if missing or empty.
    Default absent local path remains supported and returns False.
    """
    env_data_dir = os.getenv("CLOUD_TRAINING_DATA_DIR")
    is_explicit_env = env_data_dir is not None and env_data_dir.strip() != ""

    if data_dir is not None:
        target_dir = Path(data_dir)
    elif is_explicit_env:
        target_dir = Path(env_data_dir)
    else:
        target_dir = Path("data/cloud_training")

    if not target_dir.exists():
        if is_explicit_env:
            raise FileNotFoundError(f"Explicit cloud training data directory '{target_dir}' does not exist")
        return False

    csv_files = list(target_dir.glob("*.csv"))
    if not csv_files:
        if is_explicit_env:
            raise ValueError(f"Explicit cloud training data directory '{target_dir}' contains no CSV files")
        return False

    policy_path = target_dir / POLICY_FILENAME
    if not policy_path.exists():
        raise FileNotFoundError(
            f"Missing required training evaluation policy '{POLICY_FILENAME}' in cloud training dir '{target_dir}'. "
            f"Cloud CSV training requires a bound policy exported from host MT5."
        )

    try:
        content = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed training policy file '{policy_path}': {exc}") from exc

    validate_and_apply_policy(content, target_dir, target_settings=target_settings)
    return True
