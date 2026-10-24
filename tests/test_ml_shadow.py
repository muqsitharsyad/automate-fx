from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from app.research import ml_shadow

SCOPE = {'account_login': '123', 'account_server': 'Fixture-Demo'}
NOW = pd.Timestamp('2026-01-06 05:30Z')


def frame():
    data = pd.DataFrame({'open': [1.] * 125, 'high': [1.01] * 125,
                         'low': [.99] * 125, 'close': [1.] * 125, 'volume': [10.] * 125},
                        index=pd.date_range('2026-01-01', periods=125, freq='h', tz='UTC'))
    data.attrs.update(data_source='mt5', account_scope=dict(SCOPE))
    return data


class Predictor:
    def predict(self, pair, timeframe, data):
        return {'model_id': 'sha256:fixture', 'source_id': 'active_artifact',
                'reliability': {'status': 'blocked', 'reason': 'fixture'},
                'stale': True, 'prediction': 1, 'confidence': .8,
                'probabilities': {'short': .1, 'neutral': .1, 'long': .8}}


def test_records_honest_forward_times_and_rejected_model(tmp_path):
    ticks = iter([NOW, NOW + pd.Timedelta(seconds=2)])
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(),
                                          clock=lambda: next(ticks))
    result = recorder.observe(frame(), 'EURUSD', 'H1', rules={'status': 'no_setup'}, cost_price=.00025)
    assert result['status'] == 'predicted'
    assert result['observed_at'] == NOW.isoformat()
    assert result['source_bar_closed_at'] == pd.Timestamp('2026-01-06 05:00Z').isoformat()
    assert result['available_at'] == (NOW + pd.Timedelta(seconds=2)).isoformat()
    assert result['decision_at'] == result['available_at']
    assert result['research_only'] is True
    assert result['reliability']['status'] == 'blocked'
    assert result['stale'] is True
    assert result['comparison']['status'] == 'unavailable'
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor())
    assert restored.snapshot()['records'] == [result]


@pytest.mark.parametrize('problem', ['missing', 'error', 'stale', 'foreign', 'future'])
def test_invalid_observations_are_explicit_not_abstentions(tmp_path, problem):
    class Broken(Predictor):
        def predict(self, *args):
            raise FileNotFoundError() if problem == 'missing' else RuntimeError('secret not persisted')
    data = frame()
    clock = NOW
    if problem == 'foreign':
        data.attrs['account_scope'] = {}
    if problem == 'stale':
        clock += pd.Timedelta(days=2)
    if problem == 'future':
        clock -= pd.Timedelta(hours=1)
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Broken(), clock=lambda: clock)
    result = recorder.observe(data, 'EURUSD', 'H1', rules={}, cost_price=.00025)
    assert result['status'] == ('missing_model' if problem == 'missing' else 'prediction_error' if problem == 'error' else 'unavailable')
    assert result['direction'] is None
    assert 'secret' not in str(result)


def test_dedup_bounds_and_scope_switch(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW, max_records=1)
    for _ in range(2):
        recorder.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0)
    assert len(recorder.snapshot()['records']) == 1
    def changed():
        raise ValueError('scope changed')
    before = recorder.path.read_bytes()
    with pytest.raises(ValueError, match='scope changed'):
        recorder.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0, check_scope=changed)
    assert recorder.path.read_bytes() == before


def test_hybrid_uses_only_complete_future_bars(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    rules = dict(status='candidate', direction='long', reference_entry=1., stop_loss=.99, take_profit=1.02)
    result = recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=.00025)
    assert result['hybrid_outcome_id']
    trade = recorder.engine.snapshot()['records'][0]
    assert trade['next_bar_at'] == pd.Timestamp('2026-01-06 06:00Z').isoformat()
    assert trade['signal_at'] == NOW.isoformat()
    assert trade['cost_price'] == .00025
    assert trade['model_metadata']['model_id'] == 'sha256:fixture'
    assert trade['block_reason'] == 'research_only_no_live_authority'


def test_artifact_cache_reloads_on_promotion_and_does_not_gate_research(tmp_path):
    artifact = tmp_path / 'EURUSD_H1.joblib'
    artifact.write_bytes(b'first')
    loads = []
    class Trainer:
        trained_at = datetime(2026, 1, 5)
        def load(self, pair, timeframe):
            loads.append(artifact.read_bytes())
            return True
        def get_reliability_status(self):
            return {'status': 'blocked', 'reason': 'holdout'}
        def needs_retraining(self):
            return True
        def predict(self, data):
            return 1, .8, {'short': .1, 'neutral': .1, 'long': .8}
    predictor = ml_shadow.ArtifactPredictor(tmp_path, trainer_factory=Trainer)
    first = predictor.predict('EURUSD', 'H1', frame())
    assert first['reliability']['status'] == 'blocked'
    assert first['stale'] is True
    assert predictor.predict('EURUSD', 'H1', frame())['model_id'] == first['model_id']
    artifact.write_bytes(b'other')
    assert predictor.predict('EURUSD', 'H1', frame())['model_id'] != first['model_id']
    assert len(loads) == 2


def test_runner_observes_only_live_cycles_never_as_of_replay(tmp_path):
    from app.research.runner import ResearchRunner
    settings = SimpleNamespace(MT5_ACCOUNT=123, MT5_SERVER='Fixture-Demo')
    runner = ResearchRunner(settings, tmp_path, fetcher=SimpleNamespace(fetch_ohlcv=lambda *a, **k: frame()),
                            pairs=['EURUSD'], timeframes=['H1'])
    calls = []
    runner.ml_shadow = SimpleNamespace(observe=lambda *a, **kw: calls.append(kw) or {'status': 'predicted'},
                                       forward=runner.ml_shadow.forward)
    evaluator = lambda *a, **kw: {'status': 'no_setup'}
    report = runner.cycle(as_of=NOW, evaluator=evaluator)
    assert calls == []
    assert report['rows'][0]['latest']['ml_shadow']['reason'] == 'historical_inference_disabled'
    report = runner.cycle(evaluator=evaluator)
    assert len(calls) == 1
    assert calls[0]['check_scope'] == runner._check_scope
    assert report['rows'][0]['latest']['ml_shadow']['status'] == 'predicted'


def test_scope_change_during_prediction_leaves_no_evidence(tmp_path):
    changed = False
    class Switching(Predictor):
        def predict(self, pair, timeframe, data):
            nonlocal changed
            changed = True
            return super().predict(pair, timeframe, data)
    def check():
        if changed:
            raise ValueError('account changed')
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Switching(), clock=lambda: NOW)
    with pytest.raises(ValueError, match='account changed'):
        recorder.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0, check_scope=check)
    assert not recorder.path.exists()
    assert recorder.engine.snapshot()['records'] == []


def test_corrupt_evidence_is_not_silently_trusted(tmp_path):
    import json
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    recorder.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0)
    state = json.loads(recorder.path.read_text())
    state['records'][0]['direction'] = 'short'
    recorder.path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='checksum'):
        ml_shadow.MLShadowRecorder(tmp_path, SCOPE)


def test_real_trainer_load_and_prediction_helper(tmp_path, monkeypatch):
    import joblib
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import StandardScaler
    from app.ml import trainer as module
    from app.ml.features import create_features
    monkeypatch.setattr(module, 'MODELS_DIR', tmp_path)
    features = create_features(frame())
    columns = list(features.columns[:2])
    scaler = StandardScaler().fit(pd.DataFrame(np.zeros((3, 2)), columns=columns))
    classifier = DummyClassifier(strategy='constant', constant=2).fit(np.zeros((3, 2)), [0, 1, 2])
    joblib.dump(dict(models={'ensemble': classifier}, scaler=scaler, feature_columns=columns,
                     trained_at=datetime.now(), metrics={}, backtest_results={}), tmp_path / 'EURUSD_H1.joblib')
    result = ml_shadow.ArtifactPredictor(tmp_path).predict('EURUSD', 'H1', frame())
    assert result['prediction'] == 1
    assert result['probabilities']['long'] == 1.
    assert result['model_id'].startswith('sha256:')
    assert result['reliability']['status'] == 'blocked'


def test_empty_feed_expires_pending_hybrid_without_invented_return(tmp_path):
    clock = [NOW]
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: clock[0])
    rules = dict(status='candidate', direction='long', reference_entry=1., stop_loss=.99, take_profit=1.02)
    recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=0)
    clock[0] += pd.Timedelta(days=1)
    result = recorder.observe(pd.DataFrame(), 'EURUSD', 'H1', rules={}, cost_price=0)
    assert result['status'] == 'unavailable'
    trade = recorder.engine.snapshot()['records'][0]
    assert trade['status'] == 'expired'
    assert trade['hypothetical_r'] is None


@pytest.mark.parametrize('problem', ['nan_metadata', 'oversized_metadata', 'invalid_timestamp'])
def test_malformed_inputs_have_durable_unavailable_evidence(tmp_path, problem):
    class Malformed(Predictor):
        def predict(self, pair, timeframe, data):
            result = super().predict(pair, timeframe, data)
            result['reliability'] = {'value': float('nan') if problem == 'nan_metadata' else 'x' * 20000}
            return result
    data = frame()
    if problem == 'invalid_timestamp':
        data.index = list(data.index[:-1]) + ['not-a-time']
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Malformed(), clock=lambda: NOW)
    result = recorder.observe(data, 'EURUSD', 'H1', rules={}, cost_price=0)
    assert result['status'] == ('unavailable' if problem == 'invalid_timestamp' else 'prediction_error')
    assert result['direction'] is None
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE)
    assert restored.snapshot()['records'] == [result]


def test_missing_model_is_deduplicated_across_restart(tmp_path):
    class Missing(Predictor):
        def predict(self, pair, timeframe, data):
            raise FileNotFoundError()
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Missing(), clock=lambda: NOW)
    first = recorder.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0)
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    assert restored.observe(frame(), 'EURUSD', 'H1', rules={}, cost_price=0) == first
    assert len(restored.snapshot()['records']) == 1


def test_retention_evicts_oldest_observations_and_write_failure_is_atomic(tmp_path, monkeypatch):
    clock = [NOW]
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: clock[0], max_records=2)
    for pair in ('EURUSD', 'GBPUSD', 'AUDUSD'):
        recorder.observe(frame(), pair, 'H1', rules={}, cost_price=0)
    before = recorder.snapshot()
    assert [r['pair'] for r in before['records']] == ['GBPUSD', 'AUDUSD']
    disk = recorder.path.read_bytes()
    def failed_write(*args):
        raise OSError('fixture disk full')
    monkeypatch.setattr(ml_shadow, 'atomic_json', failed_write)
    with pytest.raises(OSError):
        recorder.observe(frame(), 'NZDUSD', 'H1', rules={}, cost_price=0)
    assert recorder.snapshot() == before
    assert recorder.path.read_bytes() == disk


def test_delayed_inference_cannot_create_stale_candidate(tmp_path):
    ticks = iter([NOW, NOW + pd.Timedelta(hours=1)])
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: next(ticks))
    rules = dict(status='candidate', direction='long', reference_entry=1., stop_loss=.99, take_profit=1.02)
    result = recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=0)
    assert result['status'] == 'unavailable'
    assert result['direction'] is None
    assert result['model_id'] == 'sha256:fixture'
    assert recorder.engine.snapshot()['records'] == []


@pytest.mark.parametrize('problem', ['nan', 'infinite', 'invalid_range', 'missing_column'])
def test_invalid_source_prices_cannot_be_recorded_as_predictions(tmp_path, problem):
    calls = []
    class Counting(Predictor):
        def predict(self, *args):
            calls.append(True)
            return super().predict(*args)
    data = frame()
    if problem == 'missing_column':
        data = data.drop(columns='high')
    else:
        data.loc[data.index[-1], 'high'] = {
            'nan': float('nan'), 'infinite': float('inf'), 'invalid_range': .5}[problem]
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Counting(), clock=lambda: NOW)
    rules = dict(status='candidate', direction='long', reference_entry=1., stop_loss=.99, take_profit=1.02)
    result = recorder.observe(data, 'EURUSD', 'H1', rules=rules, cost_price=0)
    assert result['status'] == 'unavailable'
    assert result['reason'] == 'invalid_source_prices'
    assert result['direction'] is None
    assert calls == []
    assert recorder.engine.snapshot()['records'] == []
    assert ml_shadow.MLShadowRecorder(tmp_path, SCOPE).snapshot()['records'] == [result]


def test_hybrid_outcome_survives_restart_and_ignores_straddling_bar(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    rules = dict(status='candidate', direction='long', reference_entry=1., stop_loss=.99, take_profit=1.02)
    observation = recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=.00025)
    assert recorder.engine.snapshot()['records'][0]['hypothetical_r'] is None
    resumed = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(),
                                        clock=lambda: NOW + pd.Timedelta(hours=2))
    data = frame()
    # The 05:00 bar straddles inference at 05:30; neither extreme is usable.
    data.loc[pd.Timestamp('2026-01-06 05:00Z')] = [1., 9., .1, 1., 10.]
    data.loc[pd.Timestamp('2026-01-06 06:00Z')] = [1., 1.03, .995, 1.02, 10.]
    resumed.observe(data, 'EURUSD', 'H1', rules={}, cost_price=.00025)
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE)
    outcome = restored.engine.snapshot()['records'][0]
    assert outcome['id'] == observation['hybrid_outcome_id']
    assert outcome['status'] == 'tp'
    assert outcome['filled_at'] == pd.Timestamp('2026-01-06 06:00Z').isoformat()
    assert outcome['settled_at'] == pd.Timestamp('2026-01-06 07:00Z').isoformat()
    assert outcome['hypothetical_r'] == pytest.approx(2 - .00025 / .01)
