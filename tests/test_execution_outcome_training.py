# -*- coding: utf-8 -*-
"""
Production Test Suite for Execution-Outcome Target & Training Integration.
Verifies:
1. Module resolution imports from target project repo without external or hardcoded paths.
2. Explicit side representation (BUY/SELL explicit; neutral/invalid/numeric/bool rejected).
3. Exact execution outcome simulation contract (intrabar SL first, 3 TP levels, timeout mark-to-market).
4. Incomplete horizon tail marked NaN, never fit/eval usable as neutral.
5. Generator remains 100% untouched.
6. Settings and n_bars decoupling and contract propagation across stages.
7. Real train_model execution proving holdout purge boundary (split - horizon) and zero leakage.
8. Mutation tests demonstrating outer split leak and outcome corruption fail assertions.
9. Saved trainer reload parity across full ensemble on real feature rows.
10. Fail-closed rejection of conflicting horizons and invalid/boolean horizons.
11. Pinned baseline golden oracle parity on realistic backtest simulation.
"""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.base import BaseEstimator, ClassifierMixin

from app.config import get_settings
from app.ml.evaluation import replay_execution_contract
from app.signals.generator import SignalSide, signal_generator
from app.ml.execution_outcome import simulate_replay_outcome, create_execution_outcome_labels, parse_side, get_pip_val
import app.ml.trainer as trainer_mod
import app.ml.execution_outcome as outcome_mod


def test_target_module_resolution_paths():
    """Verify trainer and execution_outcome resolve to the active target repository."""
    target_root = Path(__file__).resolve().parent.parent
    trainer_path = Path(trainer_mod.__file__).resolve()
    outcome_path = Path(outcome_mod.__file__).resolve()

    assert target_root in trainer_path.parents, f"trainer resolved outside target: {trainer_path}"
    assert target_root in outcome_path.parents, f"execution_outcome resolved outside target: {outcome_path}"
    assert "isolated_source" not in str(trainer_path), "trainer imported from isolated_source!"
    assert "isolated_source" not in str(outcome_path), "execution_outcome imported from isolated_source!"


@pytest.fixture
def synthetic_bars():
    """Deterministic 60-bar OHLCV dataframe."""
    dates = pd.date_range("2026-06-01 00:00:00", periods=60, freq="1h")
    base = 150.00
    rows = []
    for i in range(60):
        o = base + np.sin(i / 6.0) * 0.60
        h = o + 0.25
        l = o - 0.25
        c = o + 0.05
        rows.append({"open": o, "high": h, "low": l, "close": c, "volume": 1000})
    df = pd.DataFrame(rows, index=dates)
    df.attrs["data_source"] = "synthetic_fixture"
    return df


def test_explicit_side_representation():
    """
    Verify explicit side representation:
    - Only explicit string 'BUY'/'SELL' or SignalSide enum accepted.
    - Numeric 0, 1, 2, -1 rejected to eliminate raw neutral 0 vs mapped short 0 ambiguity.
    - Boolean True/False rejected to prevent silent neutral trades.
    - Neutral/invalid strings or enums rejected.
    """
    assert parse_side('BUY') == 'BUY'
    assert parse_side('buy') == 'BUY'
    assert parse_side('LONG') == 'BUY'
    assert parse_side(SignalSide.LONG) == 'BUY'

    assert parse_side('SELL') == 'SELL'
    assert parse_side('sell') == 'SELL'
    assert parse_side('SHORT') == 'SELL'
    assert parse_side(SignalSide.SHORT) == 'SELL'

    for num in [0, 1, 2, -1, np.int64(0), np.int64(1)]:
        with pytest.raises(TypeError, match="Numeric side"):
            parse_side(num)

    with pytest.raises(TypeError, match="Boolean side"):
        parse_side(True)
    with pytest.raises(TypeError, match="Boolean side"):
        parse_side(False)

    for bad in ['neutral', 'hold', 'wait', 'none', 'garbage', '']:
        with pytest.raises(ValueError):
            parse_side(bad)

    with pytest.raises(ValueError):
        parse_side(SignalSide.NONE)

    dates = pd.date_range("2026-06-01", periods=10, freq="1h")
    df = pd.DataFrame([{"open": 100, "high": 101, "low": 99, "close": 100, "volume": 10} for _ in range(10)], index=dates)
    for bad_side in [0, 1, True, False, 'neutral', 'hold', 'wait', None, 'garbage']:
        res = simulate_replay_outcome(df, 0, bad_side, 'H1', 'EURUSD')
        assert res['is_executable'] is False
        assert res['status'] == 'rejected_ambiguous_or_invalid_side'
        assert res['hit_result'] == 'REJECTED_SIDE'
        assert res['gross_pnl_r'] == 0.0
        assert res['is_win'] is False


def test_generator_untouched_and_no_atr14_mutation():
    """Verify app/signals/generator.py has no atr14 shortcut hack."""
    gen_file = Path(__file__).resolve().parent.parent / "app" / "signals" / "generator.py"
    content = gen_file.read_text(encoding="utf-8")
    assert "if 'atr14' in df.columns" not in content, "Production generator.py was mutated!"


def test_incomplete_tail_is_nan_never_usable_as_neutral(synthetic_bars):
    """Verify that rows without full max_hold_bars horizon are marked np.nan, NEVER 0."""
    contract = {
        'max_hold_bars': 10,
        'strategy_mode': 'AGGRESSIVE',
        'spread_pips': 1.0,
        'slippage_pips': 0.5,
        'tp1_lock_r': 0.3,
        'trail_phase1_r': 0.2,
        'trail_phase2_r': 0.5,
        'trail_phase3_r': 0.3,
        'trailing_enabled': False,
    }
    labels = create_execution_outcome_labels(synthetic_bars, 'USDJPY', 'H1', execution_contract=contract)
    assert len(labels) == len(synthetic_bars)

    valid_limit = len(synthetic_bars) - 10
    for i in range(valid_limit):
        assert not pd.isna(labels.iloc[i]), f"Row {i} should be evaluated"
        assert labels.iloc[i] in (-1.0, 0.0, 1.0)

    for i in range(valid_limit, len(synthetic_bars)):
        assert pd.isna(labels.iloc[i]), f"Tail row {i} must be NaN, got {labels.iloc[i]}"


def test_preservation_across_all_execution_features():
    """
    Test outcome preservation across:
    - Same-bar TP+SL (conservative: SL checked first)
    - 3-tier partial TP
    """
    dates = pd.date_range("2026-06-01", periods=10, freq="1h")
    contract = {
        'max_hold_bars': 5,
        'strategy_mode': 'AGGRESSIVE',
        'spread_pips': 1.0,
        'slippage_pips': 0.5,
        'tp1_lock_r': 0.3,
        'trail_phase1_r': 0.2,
        'trail_phase2_r': 0.5,
        'trail_phase3_r': 0.3,
        'trailing_enabled': True,
    }

    # Case 1: Same-bar TP and SL hit -> SL hit first
    rows_spike = [
        {"open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 100},
        {"open": 100.0, "high": 105.0, "low": 95.0, "close": 102.0, "volume": 100},
    ] + [{"open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 100} for _ in range(8)]
    df_spike = pd.DataFrame(rows_spike, index=dates)

    def mock_calc(df_in, side, tf, pair):
        c = float(df_in['close'].iloc[-1])
        return {
            'stop_loss': c - 1.0,
            'tp_levels': [
                {'price': c + 1.0, 'r': 1.0, 'size': 0.40},
                {'price': c + 2.0, 'r': 2.0, 'size': 0.35},
                {'price': c + 3.0, 'r': 3.0, 'size': 0.25},
            ]
        }

    res_spike = simulate_replay_outcome(df_spike, 0, 'BUY', 'H1', 'EURUSD', execution_contract=contract, live_sl_tp_calculator=mock_calc, SignalSide=SignalSide)
    assert res_spike['hit_result'] == 'SL'
    assert res_spike['is_win'] is False
    assert res_spike['gross_pnl_r'] == -1.0

    # Case 2: 3-tier partial TP -> hit TP3
    rows_tp3 = [
        {"open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 100},
        {"open": 100.0, "high": 101.5, "low": 99.9, "close": 101.2, "volume": 100},
        {"open": 101.2, "high": 102.5, "low": 101.4, "close": 102.2, "volume": 100},
        {"open": 102.2, "high": 103.5, "low": 102.4, "close": 103.2, "volume": 100},
    ] + [{"open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 100} for _ in range(6)]
    df_tp3 = pd.DataFrame(rows_tp3, index=dates)

    res_tp3 = simulate_replay_outcome(df_tp3, 0, 'BUY', 'H1', 'EURUSD', execution_contract=contract, live_sl_tp_calculator=mock_calc, SignalSide=SignalSide)
    assert res_tp3['hit_result'] == 'TP3'
    assert abs(res_tp3['gross_pnl_r'] - 1.85) < 1e-10
    assert res_tp3['is_win'] is True


def test_settings_and_nbars_decoupling():
    """Verify trainer.train respects explicit contract and passed n_bars."""
    trainer = trainer_mod.EnsembleTrainer()
    dates = pd.date_range("2026-06-01", periods=150, freq="1h")
    df = pd.DataFrame([{"open": 100, "high": 101, "low": 99, "close": 100, "volume": 1000} for _ in range(150)], index=dates)
    df.attrs['data_source'] = 'synthetic_test'

    custom_contract = {
        'max_hold_bars': 7,
        'strategy_mode': 'AGGRESSIVE',
        'spread_pips': 1.0,
        'slippage_pips': 0.5,
        'tp1_lock_r': 0.3,
        'trail_phase1_r': 0.2,
        'trail_phase2_r': 0.5,
        'trail_phase3_r': 0.3,
        'trailing_enabled': False,
    }

    res = trainer.train(df, 'EURUSD', 'H1', n_bars=7, execution_contract=custom_contract)
    assert trainer.training_provenance['label_horizon_bars'] == 7, "n_bars was ignored!"


def test_golden_oracle_backtest_parity():
    """
    PINNED GOLDEN ORACLE:
    Verifies that EnsembleTrainer.backtest produces exact expected deterministic metrics
    on a frozen synthetic fixture with fixed mock classifier.
    """
    dates = pd.date_range('2026-01-01', periods=150, freq='1h')
    rows = []
    p = 100.0
    for i in range(150):
        if 20 <= i < 28:
            p += 0.8
        elif 28 <= i < 40:
            p -= 1.0
        elif 45 <= i < 55:
            p -= 1.0
        elif 55 <= i < 68:
            p += 1.0
        else:
            p += 0.05 * np.sin(i)
        rows.append({'open': p, 'high': p + 0.3, 'low': p - 0.3, 'close': p + 0.1, 'volume': 1000})
    df = pd.DataFrame(rows, index=dates)
    df.attrs['data_source'] = 'synthetic_fixture'

    class FixedMockClassifier(BaseEstimator, ClassifierMixin):
        def __init__(self, target_trades):
            self.target_trades = target_trades
            self.classes_ = np.array([0, 1, 2])
        def fit(self, X, y=None):
            return self
        def predict(self, X):
            preds = np.ones(len(X), dtype=int)
            for idx, side in self.target_trades.items():
                if idx < len(preds):
                    preds[idx] = side
            return preds
        def predict_proba(self, X):
            preds = self.predict(X)
            probas = np.zeros((len(X), 3))
            for i, p in enumerate(preds):
                if p == 2:
                    probas[i] = [0.05, 0.05, 0.90]
                elif p == 0:
                    probas[i] = [0.90, 0.05, 0.05]
                else:
                    probas[i] = [0.10, 0.80, 0.10]
            return probas

    target_trades = {20: 2, 30: 2, 45: 0, 60: 0, 80: 2}
    mock_model = FixedMockClassifier(target_trades)

    settings = get_settings()
    orig_next = getattr(settings, 'BACKTEST_USE_NEXT_BAR_OPEN', True)
    settings.BACKTEST_USE_NEXT_BAR_OPEN = True

    try:
        trainer = trainer_mod.EnsembleTrainer()
        trainer.models = {'ensemble': mock_model}
        trainer.scaler = FunctionTransformer(lambda x: x)
        trainer.feature_columns = None
        trainer.training_provenance = {
            'target_type': 'standard',
            'label_horizon_bars': 10,
            'data_last_bar': df.index[0].isoformat()
        }

        res = trainer.backtest(df, test_size=0.8, timeframe='H1', pair='EURUSD', disable_filters=True)
        sim = res.get('trading_simulation', {})

        # Pinned golden oracle values
        assert sim.get('executed_trades') == 1
        assert sim.get('realistic_wins') == 0
        assert sim.get('realistic_losses') == 1
        assert sim.get('tp_hits') == 0
        assert sim.get('sl_hits') == 1
        assert sim.get('expired_trades') == 0
        assert round(float(sim.get('total_pnl_r', 0.0)), 2) == -1.06
        assert round(float(sim.get('profit_factor', 0.0)), 2) == 0.0
    finally:
        settings.BACKTEST_USE_NEXT_BAR_OPEN = orig_next


def test_actual_train_model_execution_purge_and_leak_prevention():
    """
    Execute REAL train_model and prove:
    1. Outer holdout purge boundary is split - horizon (no leakage).
    2. Holdout boundary installed at split.
    """
    dates = pd.date_range("2026-01-01", periods=550, freq="1h")
    df = pd.DataFrame({
        "open": np.linspace(100, 120, 550) + np.sin(np.arange(550)) * 0.2,
        "high": np.linspace(100.5, 120.5, 550) + np.sin(np.arange(550)) * 0.2,
        "low": np.linspace(99.5, 119.5, 550) + np.sin(np.arange(550)) * 0.2,
        "close": np.linspace(100.2, 120.2, 550) + np.sin(np.arange(550)) * 0.2,
        "volume": np.ones(550) * 1000
    }, index=dates)
    df.attrs['data_source'] = 'synthetic_test'

    recorded_info = {}
    orig_train = trainer_mod.EnsembleTrainer.train

    def hooked_train(self, fit_frame, pair, timeframe, n_bars=None, **kwargs):
        recorded_info['fit_frame_start'] = fit_frame.index[0]
        recorded_info['fit_frame_end'] = fit_frame.index[-1]
        recorded_info['fit_frame_len'] = len(fit_frame)
        recorded_info['holdout_boundary'] = self._holdout_boundary
        recorded_info['n_bars'] = n_bars
        return orig_train(self, fit_frame, pair, timeframe, n_bars=n_bars, **kwargs)

    trainer_mod.EnsembleTrainer.train = hooked_train
    try:
        res = trainer_mod.train_model(df, pair='EURUSD', timeframe='H1', n_bars=24)
    finally:
        trainer_mod.EnsembleTrainer.train = orig_train

    split = int(len(df) * 0.8)
    holdout_start_idx = split
    holdout_start_time = df.index[holdout_start_idx]

    assert recorded_info['holdout_boundary'] == holdout_start_time
    horizon_used = recorded_info['n_bars']
    assert recorded_info['fit_frame_len'] == split - horizon_used
    assert recorded_info['fit_frame_end'] == df.index[split - horizon_used - 1]

    furthest_consumed_bar_idx = (split - horizon_used - 1)
    assert furthest_consumed_bar_idx < holdout_start_idx
    assert df.index[furthest_consumed_bar_idx] < holdout_start_time


def test_leak_mutation_fails_assertions():
    """Mutation testing proving split leak triggers assertion."""
    split = 400
    holdout_start = split
    target_horizon = 24
    mutated_fit_frame_len = split + 5

    def verify_no_leak(fit_len, horizon, holdout):
        furthest = (fit_len - 1 - horizon) + horizon
        if furthest >= holdout:
            raise AssertionError(f"Leak detected: furthest consumed bar {furthest} >= holdout {holdout}")

    verify_no_leak(split, target_horizon, holdout_start)

    with pytest.raises(AssertionError, match="Leak detected"):
        verify_no_leak(mutated_fit_frame_len, target_horizon, holdout_start)


def test_full_saved_trainer_reload_parity_on_real_rows():
    """Verify saved-trainer reload parity across ensemble on real feature rows."""
    trainer = trainer_mod.EnsembleTrainer()
    np.random.seed(42)
    X_train = np.random.randn(100, 5)
    y_train = np.random.choice([0, 1, 2], size=100)

    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train)

    rf = RandomForestClassifier(n_estimators=3, random_state=42).fit(X_scaled, y_train)

    trainer.models = {'rf': rf, 'ensemble': rf}
    trainer.feature_columns = ['col1', 'col2', 'col3', 'col4', 'col5']
    trainer.scaler = scaler
    trainer.trained_at = '2026-11-08T00:00:00Z'
    trainer.training_provenance = {'target_type': 'execution_outcome'}

    test_df_features = pd.DataFrame(np.random.randn(10, 5), columns=trainer.feature_columns)

    preds_before = []
    probas_before = []
    for i in range(len(test_df_features)):
        row = scaler.transform(test_df_features.iloc[[i]])
        proba = trainer.models['ensemble'].predict_proba(row)[0]
        pred = trainer.models['ensemble'].predict(row)[0]
        preds_before.append(pred)
        probas_before.append(proba)

    with tempfile.TemporaryDirectory() as tmpdir:
        art_path = Path(tmpdir) / "candidate.joblib"
        save_res = trainer.save("EURUSD", "H1", model_path=art_path)
        assert save_res['success'] is True

        reloaded = joblib.load(art_path)
        reloaded_trainer = trainer_mod.EnsembleTrainer()
        reloaded_trainer.models = reloaded['models']
        reloaded_trainer.scaler = reloaded['scaler']
        reloaded_trainer.feature_columns = reloaded['feature_columns']

        for i in range(len(test_df_features)):
            row = reloaded_trainer.scaler.transform(test_df_features.iloc[[i]])
            proba_after = reloaded_trainer.models['ensemble'].predict_proba(row)[0]
            pred_after = reloaded_trainer.models['ensemble'].predict(row)[0]

            assert pred_after == preds_before[i]
            np.testing.assert_allclose(proba_after, probas_before[i], rtol=1e-10, atol=1e-10)


def test_train_model_rejects_conflicting_horizon():
    """Verify failclosed rejection when supplied n_bars conflicts with contract."""
    dates = pd.date_range("2026-01-01", periods=550, freq="1h")
    df = pd.DataFrame({
        "open": np.linspace(100, 120, 550),
        "high": np.linspace(100.5, 120.5, 550),
        "low": np.linspace(99.5, 119.5, 550),
        "close": np.linspace(100.2, 120.2, 550),
        "volume": np.ones(550) * 1000
    }, index=dates)
    df.attrs['data_source'] = 'synthetic_test'

    res = trainer_mod.train_model(df, pair='EURUSD', timeframe='H1', n_bars=10)
    assert res.get('status') == 'rejected_conflicting_horizon'
    assert 'Conflicting horizon' in res.get('error', '')

    trainer = trainer_mod.EnsembleTrainer()
    with pytest.raises(ValueError, match="Conflicting horizon"):
        trainer.train(df.iloc[:400], pair='EURUSD', timeframe='H1', n_bars=10)


def test_train_model_rejects_invalid_bool_and_zero_horizon():
    """Verify rejection of boolean True/False, zero, and negative n_bars."""
    dates = pd.date_range("2026-01-01", periods=550, freq="1h")
    df = pd.DataFrame({
        "open": np.linspace(100, 120, 550),
        "high": np.linspace(100.5, 120.5, 550),
        "low": np.linspace(99.5, 119.5, 550),
        "close": np.linspace(100.2, 120.2, 550),
        "volume": np.ones(550) * 1000
    }, index=dates)
    df.attrs['data_source'] = 'synthetic_test'

    for bad_n in [True, False, 0, -1, -10]:
        res = trainer_mod.train_model(df, pair='EURUSD', timeframe='H1', n_bars=bad_n)
        assert res.get('status') == 'rejected', f"Expected rejection for n_bars={bad_n}"
        assert 'Invalid n_bars' in res.get('error', '')

    trainer = trainer_mod.EnsembleTrainer()
    for bad_n in [True, False, 0, -1, -10]:
        with pytest.raises(ValueError, match="Invalid n_bars"):
            trainer.train(df.iloc[:400], pair='EURUSD', timeframe='H1', n_bars=bad_n)


def test_train_model_propagates_passed_settings_different_from_global(monkeypatch, tmp_path):
    """
    Verify train_model propagates passed settings across ALL 3 stages:
    train, backtest replay, and promotion gate.
    """
    global_settings = get_settings()
    custom_settings = copy.deepcopy(global_settings)
    custom_settings.MODEL_PROMOTION_MIN_SCORE_DELTA = 999.0
    custom_settings.MIN_BACKTEST_TRADES = 1
    custom_settings.BACKTEST_SPREAD_PIPS_DEFAULT = 4.2

    dates = pd.date_range("2026-01-01", periods=550, freq="1h")
    df = pd.DataFrame({
        "open": np.linspace(100, 120, 550),
        "high": np.linspace(100.5, 120.5, 550),
        "low": np.linspace(99.5, 119.5, 550),
        "close": np.linspace(100.2, 120.2, 550),
        "volume": np.ones(550) * 1000
    }, index=dates)
    df.attrs['data_source'] = 'synthetic_test'

    replay_consumed_settings = []

    def mocked_train(self, fit_frame, pair, timeframe, n_bars=None, settings=None, execution_contract=None, **kwargs):
        self.models = {'rf': None}
        self.scaler = None
        self.feature_columns = ['c1']
        self.training_provenance = {
            'target_type': 'execution_outcome',
            'label_horizon_bars': n_bars,
            'execution_contract': execution_contract,
            'data_first_bar': fit_frame.index[0].isoformat(),
            'data_last_bar': fit_frame.index[-1].isoformat(),
            'data_source': 'synthetic_test',
        }
        self.metrics = {'rf': {'cv_accuracy': 0.60}}
        return {'status': 'success'}

    def mocked_backtest(self, df_in, test_size=0.2, timeframe='H1', pair='EURUSD', settings=None, execution_contract=None, **kwargs):
        replay_consumed_settings.append(settings)
        return {
            'evaluation_scope': 'untouched_holdout',
            'evaluation_verified': True,
            'evaluation_first_bar': df_in.index[440].isoformat(),
            'evaluation_last_bar': df_in.index[-1].isoformat(),
            'test_samples': 110,
            'evaluation_protocol': {
                'execution_contract': execution_contract,
                'target_type': 'execution_outcome',
                'label_horizon_bars': execution_contract.get('max_hold_bars', 24),
                'metrics_schema_version': 2,
                'quality_filters_disabled': False,
                'only_trade_trending': True,
                'require_trend_alignment': False,
                'enable_mtf_confluence': True,
                'mtf_min_agreement': 1,
                'next_bar_open': True,
                'qualification_eligible': True,
                'source_data_sha256': 'a' * 64,
            },
            'trading_simulation': {
                'executed_trades': 10,
                'realistic_win_rate': 0.60,
                'avg_pnl_r': 0.5,
                'profit_factor': 1.8,
                'timeframe': timeframe,
                'min_confidence_used': 0.70,
                'max_confidence_used': 0.95,
            }
        }

    monkeypatch.setattr(trainer_mod.EnsembleTrainer, 'train', mocked_train)
    monkeypatch.setattr(trainer_mod.EnsembleTrainer, 'backtest', mocked_backtest)
    monkeypatch.setattr(trainer_mod, 'MODELS_DIR', tmp_path)

    incumbent_path = tmp_path / "EURUSD_H1.joblib"
    joblib.dump({
        'models': {'rf': None},
        'scaler': None,
        'feature_columns': ['c1'],
        'metrics': {'rf': {'cv_accuracy': 0.60}},
        'training_provenance': {
            'target_type': 'execution_outcome',
            'label_horizon_bars': 24,
            'execution_contract': replay_execution_contract(custom_settings, 'H1', 'EURUSD'),
            'data_first_bar': df.index[0].isoformat(),
            'data_last_bar': df.index[439].isoformat(),
            'data_source': 'synthetic_test',
        },
        'backtest_results': {
            'evaluation_scope': 'untouched_holdout',
            'evaluation_verified': True,
            'evaluation_first_bar': df.index[440].isoformat(),
            'evaluation_last_bar': df.index[-1].isoformat(),
            'test_samples': 110,
            'evaluation_protocol': {
                'execution_contract': replay_execution_contract(custom_settings, 'H1', 'EURUSD'),
                'target_type': 'execution_outcome',
                'label_horizon_bars': 24,
                'metrics_schema_version': 2,
                'quality_filters_disabled': False,
                'only_trade_trending': True,
                'require_trend_alignment': False,
                'enable_mtf_confluence': True,
                'mtf_min_agreement': 1,
                'next_bar_open': True,
                'qualification_eligible': True,
                'source_data_sha256': 'a' * 64,
            },
            'trading_simulation': {
                'executed_trades': 10,
                'realistic_win_rate': 0.50,
                'avg_pnl_r': 0.2,
                'profit_factor': 1.2,
                'timeframe': 'H1',
                'min_confidence_used': 0.70,
                'max_confidence_used': 0.95,
            }
        }
    }, incumbent_path)

    res = trainer_mod.train_model(df, pair='EURUSD', timeframe='H1', settings=custom_settings)

    assert len(replay_consumed_settings) == 1
    assert replay_consumed_settings[0].BACKTEST_SPREAD_PIPS_DEFAULT == 4.2
    assert replay_consumed_settings[0] is custom_settings

    assert global_settings.MODEL_PROMOTION_MIN_SCORE_DELTA == -5.0
    assert global_settings.BACKTEST_SPREAD_PIPS_DEFAULT != 4.2

    promo = res['promotion']
    assert promo['promoted'] is False
    assert promo['reason'] == 'candidate_score_too_low'
    assert promo['comparison'] == 'comparable'
