import pandas as pd
import pytest

from app.research import ml_shadow
from tests.test_ml_shadow import SCOPE, NOW, Predictor, frame


def test_common_forward_capture_is_causal_and_persisted(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    rules = dict(status='candidate', direction='long', strategy_version='fixture-v1')
    observation = recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=.00025)
    assert 'forward_comparison' in observation
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE)
    report = restored.forward.report('EURUSD', 'H1')
    assert report['common_count'] == 1
    assert report['paired_complete_count'] == 0
    for mode in ('rules_only', 'ml_only', 'hybrid'):
        result = report['modes'][mode]
        assert result['pending_count'] == 1
        assert result['paired_mean_r'] is None
    state = restored.forward.snapshot()['records'][0]
    assert state['available_at'] == NOW.isoformat()
    for trade in state['outcomes'].values():
        assert trade['next_bar_at'] == pd.Timestamp('2026-01-06 06:00Z').isoformat()
        assert trade['cost_price'] == .00025
        assert trade['signal_at'] == NOW.isoformat()
        assert trade['hypothetical_r'] is None


def test_zero_range_is_unavailable_not_a_collection_failure(tmp_path):
    data = frame()
    data[['open', 'high', 'low', 'close']] = 1.
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    result = recorder.observe(data, 'EURUSD', 'H1', rules={'status': 'no_setup'}, cost_price=0.)
    assert result['forward_comparison']['status'] == 'unavailable'
    assert recorder.forward.report('EURUSD', 'H1')['common_count'] == 0


def test_restart_settlement_excludes_straddling_bar_and_matches_costs(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    recorder.observe(frame(), 'EURUSD', 'H1', rules={'status': 'candidate', 'direction': 'short'}, cost_price=.00025)
    restored = ml_shadow.MLShadowRecorder(tmp_path, SCOPE)
    future = pd.DataFrame({'open': [1., 1.], 'high': [2., 1.05], 'low': [.5, .999], 'close': [1., 1.04]},
                          index=pd.date_range('2026-01-06 05:00Z', periods=2, freq='h'))
    future.attrs.update(data_source='mt5', account_scope=dict(SCOPE))
    restored.forward.settle('EURUSD', 'H1', future, as_of='2026-01-06T06:30:00+00:00')
    assert restored.forward.report('EURUSD', 'H1')['paired_complete_count'] == 0
    restored.forward.settle('EURUSD', 'H1', future, as_of='2026-01-06T07:00:00+00:00')
    report = ml_shadow.MLShadowRecorder(tmp_path, SCOPE).forward.report('EURUSD', 'H1')
    assert report['paired_complete_count'] == report['common_count'] == 1
    assert report['modes']['ml_only']['paired_mean_r'] == pytest.approx(2 - .00025 / .02)
    assert report['modes']['rules_only']['paired_mean_r'] == pytest.approx(-1 - .00025 / .02)
    assert report['modes']['hybrid']['paired_mean_r'] == 0.


@pytest.mark.parametrize('rules', [{}, {'status': 'unavailable'}, {'status': 'candidate', 'direction': None}])
def test_unknown_rules_do_not_become_abstentions(tmp_path, rules):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    result = recorder.observe(frame(), 'EURUSD', 'H1', rules=rules, cost_price=0.)
    assert result['forward_comparison']['status'] == 'unavailable'
    assert recorder.forward.report('EURUSD', 'H1')['common_count'] == 0


def test_scope_mismatch_cannot_settle_or_expose_other_account(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW)
    recorder.observe(frame(), 'EURUSD', 'H1', rules={'status': 'no_setup'}, cost_price=0.)
    other = dict(SCOPE, account_login='456')
    assert ml_shadow.MLShadowRecorder(tmp_path, other).forward.report('EURUSD', 'H1')['common_count'] == 0
    data = frame()
    data.attrs['account_scope'] = other
    before = recorder.forward.snapshot()
    recorder.forward.settle('EURUSD', 'H1', data, as_of='2026-01-08T00:00:00+00:00')
    assert recorder.forward.snapshot() == before


def test_capacity_never_evicts_pending_common_decision(tmp_path):
    recorder = ml_shadow.MLShadowRecorder(tmp_path, SCOPE, predictor=Predictor(), clock=lambda: NOW, max_records=1)
    first = recorder.observe(frame(), 'EURUSD', 'H1', rules={'status': 'no_setup'}, cost_price=0.)
    neutral = dict(first, pair='USDJPY', direction='none')
    before = recorder.forward.snapshot()
    with pytest.raises(BufferError):
        recorder.forward.observe(neutral, frame())
    assert recorder.forward.snapshot() == before
