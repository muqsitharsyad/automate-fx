"""Matched forward hypotheses, not portfolio returns or broker executions.

One writer per scope. Engine writes precede the decision journal: interrupted
captures may leave orphan outcomes, which reports exclude. Repeating a retained
observation is idempotent; no historical predictions are reconstructed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from app.monitor.shadow import ShadowOutcomeEngine, _DURATIONS, _number, _time
from app.trade_evidence import atomic_json

MODES = ('rules_only', 'ml_only', 'hybrid')
PROTOCOL = 'forward_common_range_v1'


class ForwardComparison:
    def __init__(self, root, scope, *, max_records=5000):
        self.engines = {mode: ShadowOutcomeEngine(
            Path(root) / f'comparison_{mode}.json', scope,
            max_records=max_records, timeout_mark_to_market=True) for mode in MODES}
        self.scope = self.engines['rules_only'].scope
        self.path = self.engines['rules_only'].path.with_name(
            'decisions.' + self.engines['rules_only'].path.name)
        self.max_records = max_records
        self.records = []
        if self.path.exists():
            if self.path.stat().st_size > max_records * 4096 + 4096:
                raise ValueError('Comparison journal exceeds size bound')
            state = json.loads(self.path.read_text(encoding='utf-8'))
            records = state['records']
            if (state['scope'] != self.scope or state['version'] != 1
                    or len(records) > max_records or state['checksum'] != self._checksum(records)):
                raise ValueError('Invalid comparison journal')
            self.records = records

    @staticmethod
    def _checksum(records):
        return hashlib.sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def settle(self, pair, timeframe, frame, *, as_of):
        if frame.attrs.get('account_scope') != self.scope or frame.attrs.get('data_source') != 'mt5':
            return
        for engine in self.engines.values():
            engine.settle(pair, timeframe, frame, as_of=as_of)

    def observe(self, observation, frame):
        pair, timeframe = observation['pair'], observation['timeframe']
        identity = f"{pair}:{timeframe}:{observation['source_bar_closed_at']}"
        for row in self.records:
            if row['id'] == identity:
                return {'status': 'recorded', 'id': identity, 'protocol': PROTOCOL}
        rules = observation['rules']
        if (observation['status'] != 'predicted' or observation['scope'] != self.scope
                or rules.get('status') not in {'candidate', 'no_setup'}):
            return {'status': 'unavailable', 'reason': 'missing_common_observation'}
        rules_side = rules.get('direction') if rules['status'] == 'candidate' else 'none'
        ml_side = observation['direction']
        if rules_side not in {'long', 'short', 'none'} or ml_side not in {'long', 'short', 'none'}:
            return {'status': 'unavailable', 'reason': 'invalid_direction'}
        # Same ex-ante absolute risk/target distances for every direction/mode.
        # No post-availability bar is consulted when defining the hypotheses.
        try:
            entry = _number(frame['close'].iloc[-1])
            risk = _number((frame['high'] - frame['low']).tail(20).mean())
        except (KeyError, ValueError, TypeError, IndexError):
            return {'status': 'unavailable', 'reason': 'invalid_common_levels'}
        if entry - 2 * risk <= 0:
            return {'status': 'unavailable', 'reason': 'invalid_common_levels'}
        available = pd.Timestamp(_time(observation['available_at']))
        closed = pd.Timestamp(_time(observation['source_bar_closed_at']))
        duration = pd.Timedelta(seconds=_DURATIONS[timeframe])
        if not closed <= available <= closed + duration:
            return {'status': 'unavailable', 'reason': 'invalid_availability'}
        first_entry = closed + math.ceil((available - closed) / duration) * duration
        sides = dict(rules_only=rules_side, ml_only=ml_side,
                     hybrid=ml_side if ml_side == rules_side else 'none')
        retained = list(self.records)
        if len(retained) >= self.max_records:
            removable = next((i for i, r in enumerate(self.snapshot()['records'])
                              if all(o['status'] != 'pending' for o in r['outcomes'].values())), None)
            if removable is None:
                raise BufferError('Comparison capacity contains pending records')
            retained.pop(removable)
        row = dict(id=identity, pair=pair, timeframe=timeframe,
                   available_at=available.isoformat(), source_bar_closed_at=closed.isoformat(),
                   model_id=observation['model_id'], protocol=PROTOCOL, outcomes={})
        for mode, side in sides.items():
            if side == 'none':
                row['outcomes'][mode] = {'status': 'abstained', 'hypothetical_r': 0.0}
                continue
            sign = 1 if side == 'long' else -1
            signal = dict(id=identity, pair=pair, timeframe=timeframe, side=side,
                          created_at=available.isoformat(), entry_price=entry,
                          stop_loss=entry - sign * risk, take_profit=entry + sign * 2 * risk)
            trade = self.engines[mode].record(
                signal, scan_id=identity, pair=pair, timeframe=timeframe,
                closed_bar_at=closed.isoformat(), expires_at=(first_entry + 10 * duration).isoformat(),
                block_reason='research_only_no_live_authority', spread_price=observation['cost_price'],
                model_metadata={'protocol': PROTOCOL, 'model_id': observation['model_id']})
            row['outcomes'][mode] = {'id': trade['id']}
        records = retained + [row]
        atomic_json(self.path, dict(version=1, scope=self.scope,
                                   checksum=self._checksum(records), records=records))
        self.records = records
        return {'status': 'recorded', 'id': identity, 'protocol': PROTOCOL}

    def snapshot(self):
        rows = copy.deepcopy(self.records)
        lookups = {mode: {r['id']: r for r in engine.snapshot()['records']}
                   for mode, engine in self.engines.items()}
        for row in rows:
            for mode, outcome in row['outcomes'].items():
                if 'id' in outcome:
                    row['outcomes'][mode] = lookups[mode].get(outcome['id'], {
                        'status': 'unavailable', 'hypothetical_r': None})
        return {'scope': copy.deepcopy(self.scope), 'records': rows}

    def report(self, pair, timeframe):
        rows = [r for r in self.snapshot()['records'] if (r['pair'], r['timeframe']) == (pair, timeframe)]
        paired = [r for r in rows if all(r['outcomes'][m]['hypothetical_r'] is not None for m in MODES)]
        modes = {}
        for mode in MODES:
            modes[mode] = dict(
                pending_count=sum(r['outcomes'][mode]['status'] == 'pending' for r in rows),
                abstained_count=sum(r['outcomes'][mode]['status'] == 'abstained' for r in rows),
                unavailable_count=sum(r['outcomes'][mode]['status'] != 'pending'
                    and r['outcomes'][mode]['hypothetical_r'] is None for r in rows),
                paired_mean_r=sum(r['outcomes'][mode]['hypothetical_r'] for r in paired) / len(paired) if paired else None)
        return dict(protocol=PROTOCOL, status='observed' if paired else 'pending',
                    common_count=len(rows), paired_complete_count=len(paired), modes=modes,
                    assumptions=['Overlapping hypothetical cohorts, not portfolio returns or broker P&L.',
                                 'Shared next complete future bar open, 20-bar mean range stop, 2R target, 10-bar horizon.',
                                 'Known abstention is zero exposure; unavailable/pending is null.',
                                 'Configured spread/slippage only; commission and swap unmeasured.'])
