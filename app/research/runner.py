"""Read-only, account-isolated research orchestration. Never imports an order executor."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import DATA_DIR, SIGNAL_TIMEFRAMES, TIMEFRAMES, TRADING_PAIRS, get_lookback_bars
from app.data.fetcher import DataFetcher, broker_frame_matches
from app.trade_evidence import account_scope, atomic_json


def _utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError('Observation time must be timezone-aware')
    return stamp.tz_convert('UTC')


def _closed(frame, timeframe, now):
    if frame.empty:
        return frame.copy()
    index = pd.DatetimeIndex(frame.index)
    index = index.tz_localize('UTC') if index.tz is None else index.tz_convert('UTC')
    result = frame.loc[index + pd.Timedelta(TIMEFRAMES[timeframe]) <= now].copy()
    result.index = index[index + pd.Timedelta(TIMEFRAMES[timeframe]) <= now]
    result.index.name = 'time'
    return result


def configured_cost(settings, pair):
    from app.auto_tuner import _pair_pip_size
    key, default = ('BACKTEST_SPREAD_PIPS_GOLD', 3.5) if 'XAU' in pair else (
        ('BACKTEST_SPREAD_PIPS_JPY', 1.8) if 'JPY' in pair else ('BACKTEST_SPREAD_PIPS_DEFAULT', 1.5))
    spread = float(getattr(settings, key, default))
    slippage = float(getattr(settings, 'BACKTEST_SLIPPAGE_PIPS', .5))
    if not all(math.isfinite(x) and x >= 0 for x in (spread, slippage)):
        raise ValueError('Invalid configured research cost')
    return (spread + 2 * slippage) * _pair_pip_size(pair)


class ResearchRunner:
    def __init__(self, settings, base_dir=DATA_DIR, *, fetcher=None, pairs=None,
                 timeframes=None, history_bars=2500, public_report=None):
        from .evidence import scope_id, report_path
        from app.monitor.shadow import ShadowOutcomeEngine
        self.settings = settings
        self.scope = account_scope(settings)
        if self.scope is None:
            raise ValueError('Research requires a valid broker account scope')
        self.identities = [(p, tf) for p in (TRADING_PAIRS if pairs is None else pairs)
                           for tf in (SIGNAL_TIMEFRAMES if timeframes is None else timeframes)]
        if (not self.identities or len(self.identities) > 100 or len(set(self.identities)) != len(self.identities)
                or any(not p.isalnum() or not p.isupper() or tf not in TIMEFRAMES for p, tf in self.identities)):
            raise ValueError('Invalid or duplicate research universe')
        if type(history_bars) is not int or not 100 <= history_bars <= 5000:
            raise ValueError('Research history bound must be 100..5000')
        self.history_bars = history_bars
        self.report_file = report_path(Path(base_dir), self.scope)
        self.root = self.report_file.parent
        self.root.mkdir(parents=True, exist_ok=True)
        self.public_report = Path(public_report) if public_report else None
        self.fetcher = fetcher or DataFetcher()
        if fetcher is None:
            self.fetcher.settings = copy.copy(settings)
            self.fetcher.settings.ENABLE_YFINANCE_FALLBACK = False
        self.engine = ShadowOutcomeEngine(self.root / 'forward.json', self.scope,
                                         max_records=5000, timeout_mark_to_market=True)
        from .ml_shadow import MLShadowRecorder
        self.ml_shadow = MLShadowRecorder(self.root, self.scope)
        memory_file = self.root / 'regime.json'
        self.memory = {}
        if memory_file.exists():
            state = json.loads(memory_file.read_text(encoding='utf-8'))
            if state.get('scope') != self.scope or not isinstance(state.get('memory'), dict):
                raise ValueError('Invalid research regime state; refusing reset')
            self.memory = state['memory']
        self.rows = {(p, tf): {'pair': p, 'timeframe': tf, 'status': 'pending',
                              'historical': {'status': 'unavailable', 'reason': 'historical_replay_not_run'},
                              'forward': {}, 'latest': {}}
                     for p, tf in self.identities}
        self.scope_id = scope_id(self.scope)
        self.snapshot = None
        if self.report_file.exists():
            from .evidence import _validate
            if self.report_file.stat().st_size > 2_000_000:
                raise ValueError('Stored research report exceeds size bound')
            previous = json.loads(self.report_file.read_text(encoding='utf-8'))
            _validate(previous, self.scope, _utc(previous['generated_at']).to_pydatetime(),
                      expected=set(self.identities))
            self.rows = {(r['pair'], r['timeframe']): r for r in previous['rows']}

    def _check_scope(self):
        if account_scope(self.settings) != self.scope:
            raise ValueError('Research account changed during cycle')

    def _fetch(self, pair, timeframe, now, limit):
        self._check_scope()
        frame = self.fetcher.fetch_ohlcv(pair, timeframe, limit=limit)
        self._check_scope()
        if not broker_frame_matches(frame, self.settings):
            return pd.DataFrame()
        return _closed(frame, timeframe, now)

    def capture(self, *, as_of=None):
        now = _utc(as_of or datetime.now(timezone.utc))
        folder = self.root / 'snapshots' / now.strftime('%Y%m%dT%H%M%S%fZ')
        folder.mkdir(parents=True, exist_ok=False)
        manifest = {'schema_version': 1, 'scope': self.scope, 'captured_at': now.isoformat(),
                    'data_source': 'mt5', 'closed_bars_only': True, 'files': {}}
        for pair, timeframe in self.identities:
            name = f'{pair}_{timeframe}.csv'
            frame = self._fetch(pair, timeframe, now, min(self.history_bars, get_lookback_bars(timeframe)))
            if frame.empty:
                manifest['files'][name] = {'status': 'unavailable', 'reason': 'broker_data_unavailable'}
                continue
            path = folder / name
            frame.to_csv(path, index_label='time')
            manifest['files'][name] = {'status': 'ready', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                       'bars': len(frame), 'first_bar': frame.index[0].isoformat(),
                                       'last_bar': frame.index[-1].isoformat()}
        self._check_scope()
        atomic_json(folder / 'manifest.json', manifest)
        self.snapshot = folder
        return folder

    def replay(self, snapshot, *, validator=None):
        if validator is None:
            from .validation import validate_history
            validator = validate_history
        folder = Path(snapshot)
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if (manifest.get('scope') != self.scope or manifest.get('data_source') != 'mt5'
                or manifest.get('closed_bars_only') is not True):
            raise ValueError('Snapshot broker provenance mismatch')
        self.snapshot = folder
        for pair, timeframe in self.identities:
            self._check_scope()
            entry = manifest['files'].get(f'{pair}_{timeframe}.csv', {})
            row = self.rows[(pair, timeframe)]
            if entry.get('status') != 'ready':
                row.update(status='unavailable', historical={'status': 'unavailable',
                           'reason': entry.get('reason', 'snapshot_missing')})
                continue
            path = folder / f'{pair}_{timeframe}.csv'
            if path.stat().st_size > 5_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get('sha256'):
                raise ValueError('Research snapshot checksum or size mismatch')
            frame = pd.read_csv(path, parse_dates=['time']).set_index('time')
            frame.attrs.update(data_source='mt5_csv_export', account_scope=self.scope)
            result = validator(frame, pair, timeframe, scope=self.scope,
                               cost_price=configured_cost(self.settings, pair), max_hold_bars=10)
            atomic_json(self.root / 'historical' / f'{pair}_{timeframe}.json', result)
            summary = dict(result.get('summary') or {})
            summary['coverage'] = {'bars': entry['bars'], 'first_bar': entry['first_bar'],
                                   'last_bar': entry['last_bar']}
            row.update(status=result.get('status', 'unavailable'), historical=summary)
        return self.publish()

    def cycle(self, *, as_of=None, evaluator=None, summarizer=None):
        if evaluator is None:
            from .setups import evaluate_setup
            evaluator = evaluate_setup
        if summarizer is None:
            from .validation import summarize_records
            summarizer = summarize_records
        now = _utc(as_of or datetime.now(timezone.utc))
        for pair, timeframe in self.identities:
            if as_of is None:
                now = _utc(datetime.now(timezone.utc))
            frame = self._fetch(pair, timeframe, now, 2000)
            if as_of is None:
                now = _utc(datetime.now(timezone.utc))
            self.engine.settle(pair, timeframe, frame, as_of=now.to_pydatetime())
            row = self.rows[(pair, timeframe)]
            if row['status'] == 'pending':
                row['status'] = 'forward_only'
            if frame.empty:
                row['latest'] = {'status': 'unavailable', 'reasons': ['broker_data_unavailable']}
                if as_of is None:
                    self._observe_ml(row, frame, pair, timeframe, {})
                else:
                    row['latest']['ml_shadow'] = {'status': 'unavailable', 'reason': 'historical_inference_disabled'}
                continue
            key = f'{pair}_{timeframe}'
            memory = self.memory.get(key)
            if memory is None and len(frame) > 100:
                previous_close = frame.index[-2] + pd.Timedelta(TIMEFRAMES[timeframe])
                memory = evaluator(frame.iloc[:-1], pair, timeframe, as_of=previous_close,
                                   regime_memory=None).get('regime_memory')
            latest = evaluator(frame, pair, timeframe, as_of=now, regime_memory=memory)
            if latest.get('regime_memory') is not None:
                self.memory[key] = latest['regime_memory']
            row['latest'] = latest
            if as_of is None:
                self._observe_ml(row, frame, pair, timeframe, latest)
            else:
                row['latest']['ml_shadow'] = {'status': 'unavailable', 'reason': 'historical_inference_disabled'}
            pending = any(r['pair'] == pair and r['timeframe'] == timeframe and r['status'] == 'pending'
                          for r in self.engine.snapshot()['records'])
            if latest.get('status') != 'candidate' or pending:
                continue
            if as_of is None:
                now = _utc(datetime.now(timezone.utc))
            closed = _utc(latest['signal_at'])
            duration = pd.Timedelta(TIMEFRAMES[timeframe])
            first_entry = closed + math.ceil((now - closed) / duration) * duration
            if now < closed or now - closed > duration:
                continue
            identity = f'{pair}:{timeframe}:{latest["strategy_version"]}:{closed.isoformat()}'
            signal = {'id': identity, 'pair': pair, 'timeframe': timeframe, 'side': latest['direction'],
                      'created_at': now.isoformat(), 'entry_price': latest['reference_entry'],
                      'stop_loss': latest['stop_loss'], 'take_profit': latest['take_profit']}
            hour = closed.hour
            session = 'asia' if hour < 8 else 'london' if hour < 13 else 'overlap' if hour < 17 else 'new_york' if hour < 22 else 'off_hours'
            self.engine.record(signal, scan_id='research-' + closed.isoformat(), pair=pair, timeframe=timeframe,
                               closed_bar_at=closed.isoformat(), expires_at=(first_entry + 10 * duration).isoformat(),
                               block_reason='research_only_no_live_authority',
                               model_metadata={'setup_type': latest['setup_type'], 'regime': latest['regime'],
                                               'session': session, 'strategy_version': latest['strategy_version']},
                               spread_price=configured_cost(self.settings, pair))
        self._check_scope()
        records = self.engine.snapshot()['records']
        for pair, timeframe in self.identities:
            self.rows[(pair, timeframe)]['forward'] = summarizer(
                [r for r in records if r['pair'] == pair and r['timeframe'] == timeframe])
        atomic_json(self.root / 'regime.json', {'scope': self.scope, 'memory': self.memory})
        return self.publish()

    def _observe_ml(self, row, frame, pair, timeframe, rules):
        self._check_scope()
        observation = self.ml_shadow.observe(
            frame, pair, timeframe, rules=rules,
            cost_price=configured_cost(self.settings, pair), check_scope=self._check_scope)
        self._check_scope()
        # Account identifiers and detailed artifact diagnostics stay in scoped storage.
        row['latest']['ml_shadow'] = {k: observation.get(k) for k in (
            'status', 'reason', 'model_id', 'observed_at', 'source_bar_closed_at',
            'available_at', 'decision_at', 'direction', 'stale', 'comparison')}
        row['latest']['ml_shadow']['forward_comparison'] = self.ml_shadow.forward.report(pair, timeframe)

    def publish(self):
        self._check_scope()
        report = {'schema_version': 1, 'mode': 'shadow_research_only', 'strategy_version': 'ForexSetupResearch_v1',
                  'generated_at': datetime.now(timezone.utc).isoformat(), 'scope_id': self.scope_id,
                  'orders_enabled': False, 'auto_apply': False, 'scheduled': len(self.identities),
                  'observed': sum(r['status'] != 'pending' for r in self.rows.values()),
                  'rows': list(self.rows.values()),
                  'warnings': ['Hypothetical outcomes are not broker P&L or live trading permission.',
                               'Configured spread/slippage estimates; commission and swap are not measured.',
                               'Historical setup replay is not refit walk-forward ML validation.',
                               'Coverage is bounded by available broker bars; missing observations stay unknown.']}
        if len(json.dumps(report, allow_nan=False).encode()) > 2_000_000:
            raise ValueError('Research report exceeds evidence bound')
        atomic_json(self.report_file, report)
        if self.public_report:
            atomic_json(self.public_report, report)
        return report
