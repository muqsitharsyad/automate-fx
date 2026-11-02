# Cloud Training Evaluation Policy Transport Alignment (2026-11-02)

## Problem Root Cause
Host MT5 (ASUS) runs with `TP_STRATEGY=AUTO` and `ACCOUNT_SIZE=100.0`, resolving `replay_execution_contract` to `strategy_mode="AGGRESSIVE"`.
Cloud GitHub Actions runner has no local `.env` and defaults to `ACCOUNT_SIZE=10000.0` (`strategy_mode="PRO_TRADER"`).
Prior export `upload_mt5_training_data.py` exported only raw CSV files into `latest_mt5_data.zip`, without transmitting host evaluation policy.
Receiver `_confidence_policy_matches` in `download_cloud_models.py` validates `execution_contract == replay_execution_contract(settings, timeframe, pair)`.
Candidate models trained in cloud carried `PRO_TRADER` execution contracts, causing `evaluation_policy_mismatch` rejection upon promotion evaluation.

## Solution Architecture
1. **Module `app/ml/training_policy.py`**:
   - Strict allowlist of evaluation/training settings (no secrets, finite numbers, explicit type validation, no arbitrary dynamic setattr).
   - Cryptographic SHA-256 binding: manifest of all exported CSVs and overall dataset hash saved in `training_policy.json`.
   - Fail-closed in cloud CSV mode if policy missing, malformed, or CSV data hash tampered.
   - Preserves local source training mode when no CSV export directory is active.
2. **Export Binding (`upload_mt5_training_data.py` & `workflow_runtime.py`)**:
   - `upload_mt5_training_data.py`: exports `training_policy.json` into output dir before zipping.
   - `workflow_runtime.py:atomic_zip_directory`: includes `training_policy.json` with `.csv` files.
   - `REMOTE_SYNC_FILES`: includes `app/ml/training_policy.py`.
3. **Runner Binding (`train_models_manual.py`)**:
   - Calls `bootstrap_cloud_training_policy()` before importing training/fetch dependencies (`retrain_all_models`), binding settings singleton to host policy.
   - `install_cloud_data_fetcher()` verifies dataset hash against bound policy.

## Activation Boundary & Invariants
- Zero modification to production horizon (baseline adaptive defaults unchanged across all timeframes), quality thresholds, or risk gates.
- No network/remote mutations or live order execution performed.
- Activation takes effect on next automated or manual cloud training export. Local source training paths remain identical.
