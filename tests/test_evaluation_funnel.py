"""Recorded replay funnel evidence, not counterfactual live gate counts."""
import numpy as np
import pytest

from tests.test_model_pipeline_regressions import tiny_backtest


def test_rejected_promotion_log_retains_actual_evaluation_funnel(tiny_backtest, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import download_cloud_models as promotion
    trainer, frame = tiny_backtest
    trainer.models['rf'].predict = lambda x: np.ones(len(x), dtype=int)
    result = trainer.backtest(frame, min_confidence=.7, disable_filters=True)
    candidate = promotion._score_artifact_metadata({'backtest_results': result})
    promote, record = promotion._promotion_decision(
        candidate, None, SimpleNamespace(ENABLE_MODEL_PROMOTION=True))
    assert promote is False
    monkeypatch.setattr(promotion, 'PROMOTION_LOG', tmp_path / 'promotions.json')
    promotion._append_promotion_log(record)
    retained = json.loads(promotion.PROMOTION_LOG.read_text())[0]['candidate']
    assert retained.get('evaluation_funnel') == result['evaluation_funnel']
    assert promotion._score_artifact_metadata({}).get('evaluation_funnel') is None


def test_confidence_funnel_reconciles_prediction_and_trade_denominators(tiny_backtest):
    from app import config
    trainer, frame = tiny_backtest
    config.get_settings().MAX_CONFIDENCE = .95
    trainer.models['rf'].predict = lambda x: np.where(np.asarray(x)[:, 0] < 80, 2, 1)
    def probabilities(x):
        return np.array([[.1, .3, .6] if row == 77 else [.01, .01, .98] if row == 78
                         else [.05, .05, .9] for row in np.asarray(x)[:, 0]])
    trainer.models['rf'].predict_proba = probabilities
    result = trainer.backtest(frame, min_confidence=.7, disable_filters=True)
    funnel = result['evaluation_funnel']
    assert funnel['prediction_rows'] == result['test_samples'] == 33
    assert funnel['directional_rows'] == 3
    assert funnel['confidence_eligible_rows'] == 1
    assert funnel['first_blocker_counts'] == {'non_directional': 30, 'confidence_min': 1,
        'confidence_max': 1, 'adx': 0, 'trend': 0, 'volatility': 0, 'mtf': 0, 'rsi': 0, 'bb': 0,
        'simulation_error': 0, 'market_admission': 0, 'incomplete_horizon': 0}
    assert funnel['completed_trades'] == result['trading_simulation']['executed_trades'] == 1
    assert sum(funnel['first_blocker_counts'].values()) + funnel['completed_trades'] == 33
    assert funnel['stages']['mtf']['evaluated'] == 0
    assert funnel['stages']['mtf']['not_evaluated'] == 1
    assert funnel['cost']['applied_trades'] == 1
    assert funnel['cost']['is_gate'] is False
    assert result['evaluation_protocol']['metrics_schema_version'] == 2


@pytest.mark.parametrize('blocker', ['adx', 'trend', 'mtf', 'rsi', 'bb', 'simulation_error', None])
def test_only_reached_gates_have_observations(tiny_backtest, monkeypatch, blocker):
    from app import config
    from app.signals.generator import signal_generator
    trainer, frame = tiny_backtest
    settings = config.get_settings()
    settings.ONLY_TRADE_TRENDING = True
    settings.REQUIRE_TREND_ALIGNMENT = True
    settings.ENABLE_MTF_CONFLUENCE = True
    frame['adx'] = 5 if blocker == 'adx' else 25
    frame['ema21'] = 102 if blocker == 'trend' else 99
    frame['ema50'] = 103 if blocker == 'trend' else 98
    frame['rsi14'] = 90 if blocker == 'rsi' else 50
    frame['bb_lower'] = 90
    frame['bb_upper'] = 100 if blocker == 'bb' else 110
    monkeypatch.setattr(trainer, '_check_mtf_confluence_at_time', lambda *a, **kw: (blocker != 'mtf', 'fixture'))
    if blocker == 'simulation_error':
        monkeypatch.setattr(signal_generator, '_calculate_sl_tp', lambda *a: {})
    result = trainer.backtest(frame, min_confidence=.7)
    funnel = result['evaluation_funnel']
    names = ['adx', 'trend', 'mtf', 'rsi', 'bb']
    for i, name in enumerate(names):
        reached = int(blocker not in names or i <= names.index(blocker))
        stage = funnel['stages'][name]
        assert stage == {'reached': reached, 'evaluated': reached,
                         'passed': reached - int(name == blocker),
                         'rejected': int(name == blocker), 'not_evaluated': 0}
    assert funnel['completed_trades'] == int(blocker is None)
    assert funnel['cost']['applied_trades'] == int(blocker is None)
    assert sum(funnel['first_blocker_counts'].values()) + funnel['completed_trades'] == result['test_samples']


def test_missing_indicators_are_not_recorded_as_evaluated(tiny_backtest):
    from app import config
    trainer, frame = tiny_backtest
    settings = config.get_settings()
    settings.ONLY_TRADE_TRENDING = True
    settings.REQUIRE_TREND_ALIGNMENT = True
    settings.ENABLE_MTF_CONFLUENCE = False
    frame['adx'] = np.nan
    result = trainer.backtest(frame, min_confidence=.7)
    for name in ('adx', 'trend', 'rsi', 'bb'):
        assert result['evaluation_funnel']['stages'][name] == {
            'reached': 1, 'evaluated': 0, 'passed': 0, 'rejected': 0, 'not_evaluated': 1}


def test_no_directional_candidates_does_not_invent_downstream_evidence(tiny_backtest):
    trainer, frame = tiny_backtest
    trainer.models['rf'].predict = lambda x: np.ones(len(x), dtype=int)
    result = trainer.backtest(frame, min_confidence=.7, disable_filters=True)
    funnel = result['evaluation_funnel']
    assert funnel['first_blocker_counts']['non_directional'] == result['test_samples']
    assert funnel['completed_trades'] == funnel['confidence_eligible_rows'] == 0
    assert all(stage == {'reached': 0, 'evaluated': 0, 'passed': 0,
                         'rejected': 0, 'not_evaluated': 0} for stage in funnel['stages'].values())
    assert funnel['cost'] == {'is_gate': False, 'applied_trades': 0, 'total_r': None}


def test_legacy_adx_fallback_is_disclosed_not_historical_indicator_evidence(tiny_backtest):
    from app import config
    trainer, frame = tiny_backtest
    settings = config.get_settings()
    settings.ONLY_TRADE_TRENDING = True
    settings.REQUIRE_TREND_ALIGNMENT = False
    settings.ENABLE_MTF_CONFLUENCE = False
    funnel = trainer.backtest(frame, min_confidence=.7)['evaluation_funnel']
    assert funnel['adx_fallback_evaluations'] == 1
    assert funnel['stages']['adx']['evaluated'] == 1
