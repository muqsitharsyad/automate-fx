# Execution-Outcome Training Pipeline Integration

## Overview
Integrates the execution-outcome training target and validation pipeline into the production Forex trading system (`automate_analysis_forex`).

## Core Components
1. **Simulation Engine (`app/ml/execution_outcome.py`):**
   - Pure outcome simulation engine implementing the exact replay execution contract used by `EnsembleTrainer.backtest`.
   - Explicit trade side representation (`BUY`/`SELL` strings or `SignalSide` enum). Rejects numeric 0/1/2/-1 and boolean inputs.
   - Sliced history SL/TP calculation (`history_start = max(0, pos - 260)`), matching live signal generation.
   - Intrabar stop-loss priority (SL checked before TP on same candle).
   - 3-tier partial TP (TP1 40%, TP2 35%, TP3 25%) with breakeven lock at TP1 and optional trailing.
   - Unobservable incomplete horizon tail marked `np.nan` (never usable as neutral class 0).

2. **Feature Preparation (`app/ml/features.py`):**
   - `prepare_training_data` supports `use_execution_outcomes: bool = False` (default False for raw features, True when invoked from `EnsembleTrainer.train`).
   - Slices trailing unobservable rows strictly by `effective_horizon`.

3. **Ensemble Trainer (`app/ml/trainer.py`):**
   - Propagates custom `settings` and `execution_contract` across all 3 training stages (fit, holdout backtest replay, promotion evaluation).
   - Enforces fail-closed horizon protection: rejects `n_bars` conflicting with contract `max_hold_bars` unless explicitly tagged `research_target`.
   - Strict input validation rejecting boolean, non-integer, or `<= 0` horizons.
   - Holdout purge boundary strictly enforced at `fit_frame = df.iloc[:split - horizon].copy()` where `eval_start - train_end = horizon + 1 > horizon`.
   - Settings resolution failure fails closed without unhandled exception.

4. **Cloud Model Downloader & Gate (`download_cloud_models.py`):**
   - Evaluates promotion comparability requiring matching `target_type` and `execution_contract` between candidate and incumbent.
   - Incomparable models undergo absolute qualification rather than delta scoring.

5. **Cloud Training Sync (`upload_mt5_training_data.py`):**
   - Added `"app/ml/execution_outcome.py"` to `REMOTE_SYNC_FILES`.

## Verification & Acceptance
- Full application test suite run from target repository: 914 passed, 6 skipped.
- Production integration test: `tests/test_execution_outcome_training.py` (13 passed).
- Single trial qualification state preserved: USDJPY_H1 candidate was evaluated under 48-field ASUS broker policy (CV=0.5197, 0 holdout executed trades at 0.70 confidence floor -> `promoted=False, reason="unverified_evaluation"`). Active models untouched.
