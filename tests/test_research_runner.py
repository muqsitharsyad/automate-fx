from datetime import datetime, timezone
from types import SimpleNamespace
import json

import pandas as pd
import pytest

from app.research.runner import ResearchRunner, _closed, configured_cost


SCOPE = {'account_login': '123', 'account_server': 'Fixture-Demo'}
NOW = datetime(2026, 1, 6, 12, tzinfo=timezone.utc)


def bars():
    frame = pd.DataFrame({'open': [1.] * 125, 'high': [1.01] * 125,
                          'low': [.99] * 125, 'close': [1.] * 125, 'volume': [10.] * 125},
                         index=pd.date_range('2026-01-01', periods=125, freq='h', tz='UTC'))
    frame.attrs.update(data_source='mt5', account_scope=dict(SCOPE))
    return frame


@pytest.fixture
def runner(tmp_path):
    settings = SimpleNamespace(MT5_ACCOUNT=123, MT5_SERVER='Fixture-Demo',
                               BACKTEST_SPREAD_PIPS_DEFAULT=1.5, BACKTEST_SLIPPAGE_PIPS=.5)
    fetcher = SimpleNamespace(fetch_ohlcv=lambda *a, **kw: bars())
    return ResearchRunner(settings, tmp_path, fetcher=fetcher, pairs=['EURUSD', 'USDJPY'],
                          timeframes=['H1'], public_report=tmp_path / 'public.json')


def validator(frame, pair, timeframe, **kwargs):
    assert frame.attrs['account_scope'] == SCOPE
    assert kwargs['scope'] == SCOPE
    assert kwargs['cost_price'] > 0
    return {'pair': pair, 'timeframe': timeframe, 'status': 'ready', 'records': [],
            'summary': {'evaluated_trades': 0, 'mean_net_r': None}}


def test_capture_and_replay_reconcile_every_identity_without_model_or_order(runner):
    snapshot = runner.capture(as_of=NOW)
    report = runner.replay(snapshot, validator=validator)
    assert report['scheduled'] == report['observed'] == 2
    assert report['orders_enabled'] is False
    assert report['auto_apply'] is False
    assert report['mode'] == 'shadow_research_only'
    assert 'account_login' not in json.dumps(report)
    assert len(report['rows']) == 2
    assert json.loads(runner.public_report.read_text()) == report


def test_capture_never_invents_provenance_for_yahoo(runner):
    frame = bars()
    frame.attrs['data_source'] = 'yfinance'
    runner.fetcher.fetch_ohlcv = lambda *a, **kw: frame
    snapshot = runner.capture(as_of=NOW)
    called = []
    report = runner.replay(snapshot, validator=lambda *a, **kw: called.append(1))
    assert not called
    assert all(r['status'] == 'unavailable' for r in report['rows'])


def test_scope_switch_during_fetch_cannot_publish_snapshot(runner):
    def switched(*a, **kw):
        runner.settings.MT5_SERVER = 'Foreign-Demo'
        return bars()
    runner.fetcher.fetch_ohlcv = switched
    with pytest.raises(ValueError, match='account changed'):
        runner.capture(as_of=NOW)
    assert not runner.report_file.exists()


def test_replay_detects_modified_snapshot_and_preserves_previous_report(runner):
    snapshot = runner.capture(as_of=NOW)
    runner.replay(snapshot, validator=validator)
    before = runner.report_file.read_bytes()
    (snapshot / 'EURUSD_H1.csv').write_text('modified fixture')
    with pytest.raises(ValueError, match='checksum'):
        runner.replay(snapshot, validator=validator)
    assert runner.report_file.read_bytes() == before


def test_capture_excludes_forming_candle():
    result = _closed(bars(), 'H1', pd.Timestamp('2026-01-06 03:30+00:00'))
    assert result.index[-1] == pd.Timestamp('2026-01-06 02:00+00:00')


def test_configured_cost_uses_round_trip_price_distance(runner):
    assert configured_cost(runner.settings, 'EURUSD') == pytest.approx(.00025)
    assert configured_cost(runner.settings, 'XAGUSD') == pytest.approx(.025)
    runner.settings.BACKTEST_SLIPPAGE_PIPS = float('nan')
    with pytest.raises(ValueError):
        configured_cost(runner.settings, 'EURUSD')


def test_forward_cycle_is_independent_of_ml_and_deduplicates_same_bar(runner):
    runner.rows = {('EURUSD', 'H1'): runner.rows[('EURUSD', 'H1')]}
    runner.identities = [('EURUSD', 'H1')]
    def evaluate(frame, pair, timeframe, **kwargs):
        return {'status': 'candidate', 'setup_type': 'breakout', 'direction': 'long',
                'regime': 'trend_up', 'regime_memory': {}, 'strategy_version': 'ForexSetupResearch_v1',
                'signal_at': (frame.index[-1] + pd.Timedelta(hours=1)).isoformat(), 'reference_entry': 1.,
                'stop_loss': .99, 'take_profit': 1.018}
    # Last raw bar opens Jan 6 04:00; observe its close at 05:30 UTC.
    instant = pd.Timestamp('2026-01-06 05:30+00:00')
    for _ in range(2):
        runner.cycle(as_of=instant, evaluator=evaluate, summarizer=lambda rows: {'records': len(rows)})
    records = runner.engine.snapshot()['records']
    assert len(records) == 1
    assert records[0]['status'] == 'pending'
    assert records[0]['block_reason'] == 'research_only_no_live_authority'


def test_completed_report_matches_ai_contract_and_history_survives_restart(runner):
    from app.research.evidence import _validate
    runner.replay(runner.capture(as_of=NOW), validator=validator)
    report = runner.cycle(as_of=NOW, evaluator=lambda *a, **kw: {'status': 'no_setup'},
                          summarizer=lambda records: {'completed_count': 0})
    _validate(report, runner.scope, datetime.now(timezone.utc), expected=set(runner.identities))
    restored = ResearchRunner(runner.settings, runner.root.parent.parent, fetcher=runner.fetcher,
                              pairs=['EURUSD', 'USDJPY'], timeframes=['H1'])
    assert restored.rows[('EURUSD', 'H1')]['historical'] == report['rows'][0]['historical']


def test_delayed_native_fetch_cannot_backdate_forward_entry(runner, monkeypatch):
    import app.research.runner as module
    runner.identities = [('EURUSD', 'H1')]
    runner.rows = {runner.identities[0]: runner.rows[runner.identities[0]]}
    times = iter([pd.Timestamp('2026-01-06 05:30+00:00')] * 2 +
                 [pd.Timestamp('2026-01-06 06:01+00:00')] * 3)
    monkeypatch.setattr(module, 'datetime', SimpleNamespace(now=lambda *args: next(times)))
    def evaluate(frame, pair, timeframe, **kwargs):
        return {'status': 'candidate', 'setup_type': 'breakout', 'direction': 'long',
                'regime': 'trend_up', 'strategy_version': 'ForexSetupResearch_v1',
                'signal_at': (frame.index[-1] + pd.Timedelta(hours=1)).isoformat(),
                'reference_entry': 1., 'stop_loss': .99, 'take_profit': 1.018}
    runner.cycle(evaluator=evaluate, summarizer=lambda records: {})
    assert runner.engine.snapshot()['records'] == []


def test_forward_comparison_projection_is_account_safe(runner):
    from tests.test_ml_shadow import Predictor
    runner.ml_shadow.predictor = Predictor()
    runner.ml_shadow.clock = lambda: pd.Timestamp('2026-01-06 05:30Z')
    row = {'latest': {}}
    runner._observe_ml(row, bars(), 'EURUSD', 'H1', {'status': 'no_setup'})
    result = row['latest']['ml_shadow']['forward_comparison']
    assert result['common_count'] == 1
    assert result['paired_complete_count'] == 0
    assert 'account_login' not in json.dumps(result)
