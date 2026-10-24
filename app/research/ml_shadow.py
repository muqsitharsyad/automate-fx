"""Forward observations only. No training, promotion, or order authority.

Actual observation/availability times deliberately do not satisfy the historical
comparison module's instantaneous-bar-close contract. Never backdate to fit it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.monitor.shadow import ShadowOutcomeEngine, _DURATIONS, _number, _time
from app.trade_evidence import atomic_json
from app.research.forward_comparison import ForwardComparison


COMPARISON = {'status': 'unavailable', 'reason': 'forward_timing_incompatible_with_historical_comparison'}


class ArtifactPredictor:
    """Private trainer cache, never the production trainer singleton.

    Only the trusted configured active artifact is deserialized. Rejected active
    artifacts may be observed, but reliability is recorded, never overridden.
    Hash every read (bounded) so even same-size atomic promotions invalidate cache.
    """
    def __init__(self, models_dir=None, *, trainer_factory=None):
        if models_dir is None:
            from app.config import MODELS_DIR
            models_dir = MODELS_DIR
        self.models_dir = Path(models_dir)
        self.trainer_factory = trainer_factory
        self.cache = {}

    @staticmethod
    def _digest(path):
        if path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError('Model exceeds research size bound')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return 'sha256:' + digest.hexdigest()

    def predict(self, pair, timeframe, frame):
        if not pair.isalnum() or not pair.isupper() or timeframe not in _DURATIONS:
            raise ValueError('Invalid model identity')
        path = self.models_dir / f'{pair}_{timeframe}.joblib'
        identity = self._digest(path)
        cached = self.cache.get((pair, timeframe))
        if cached is None or cached[0] != identity:
            factory = self.trainer_factory
            if factory is None:
                from app.ml.trainer import EnsembleTrainer, MODELS_DIR
                if Path(MODELS_DIR).resolve() != self.models_dir.resolve():
                    raise ValueError('Trainer artifact directory mismatch')
                factory = EnsembleTrainer
            trainer = factory()
            if not trainer.load(pair, timeframe):
                raise ValueError('Model load failed')
            if self._digest(path) != identity:
                raise ValueError('Model changed while loading')
            if len(self.cache) >= 100:
                self.cache.pop(next(iter(self.cache)))
            self.cache[(pair, timeframe)] = (identity, trainer)
        else:
            trainer = cached[1]
        reliability = trainer.get_reliability_status()
        stale = trainer.needs_retraining()
        prediction, confidence, probabilities = trainer.predict(frame)
        if self._digest(path) != identity:
            self.cache.pop((pair, timeframe), None)
            raise ValueError('Model changed during inference')
        return dict(model_id=identity, source_id='active_artifact', reliability=reliability,
                    stale=stale, prediction=prediction, confidence=confidence, probabilities=probabilities)


class MLShadowRecorder:
    def __init__(self, root, scope, *, predictor=None, clock=None, max_records=5000):
        self.engine = ShadowOutcomeEngine(Path(root) / 'ml_hybrid_forward.json', scope,
                                         max_records=max_records, timeout_mark_to_market=True)
        self.scope = self.engine.scope
        self.forward = ForwardComparison(root, scope, max_records=max_records)
        self.path = self.engine.path.with_name('ml_evidence.' + self.engine.path.name)
        self.predictor = predictor or ArtifactPredictor()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.max_records = max_records
        self.records = []
        if self.path.exists():
            if self.path.stat().st_size > max_records * 16384 + 4096:
                raise ValueError('ML evidence exceeds size bound')
            state = json.loads(self.path.read_text(encoding='utf-8'))
            if state['scope'] != self.scope or state['version'] != 1 or len(state['records']) > max_records:
                raise ValueError('Invalid ML evidence state')
            checksum = hashlib.sha256(json.dumps(state['records'], sort_keys=True, allow_nan=False).encode()).hexdigest()
            if state.get('checksum') != checksum:
                raise ValueError('ML evidence checksum mismatch')
            self.records = state['records']

    def snapshot(self):
        return copy.deepcopy({'version': 1, 'scope': self.scope, 'records': self.records})

    def observe(self, frame, pair, timeframe, *, rules, cost_price, check_scope=lambda: None):
        check_scope()
        observed = pd.Timestamp(_time(self.clock()))
        duration = pd.Timedelta(seconds=_DURATIONS[timeframe])
        index = pd.to_datetime(frame.index, utc=True, errors='coerce')
        ordered = index.is_monotonic_increasing and index.is_unique and not index.hasnans
        closed = index[-1] + duration if len(index) and ordered else None
        row: dict[str, Any] = dict(pair=pair, timeframe=timeframe, scope=self.scope, research_only=True,
                   observed_at=observed.isoformat(), source_bar_closed_at=closed.isoformat() if closed is not None else None,
                   cost_price=_number(cost_price, positive=False), status='unavailable',
                   direction=None, model_id=None, source_id='active_artifact',
                   reliability={'status': 'unknown'}, stale=None, hybrid_outcome_id=None,
                   comparison=dict(COMPARISON),
                   cost_assumption='configured_spread_plus_two_slippages_no_commission_or_swap',
                   rules={k: rules.get(k) for k in ('status', 'direction', 'reference_entry', 'stop_loss', 'take_profit', 'strategy_version')})
        valid = (closed is not None and frame.attrs.get('data_source') == 'mt5'
                 and frame.attrs.get('account_scope') == self.scope
                 and pd.Timedelta(0) <= observed - closed <= duration)
        prices_valid = True
        if valid:
            try:
                for values in frame[['open', 'high', 'low', 'close']].itertuples(index=False, name=None):
                    o, h, l, c = (_number(value) for value in values)
                    if not l <= min(o, c) <= max(o, c) <= h:
                        raise ValueError('Invalid OHLC')
            except (KeyError, TypeError, ValueError, OverflowError):
                prices_valid = False
                valid = False
        if valid:
            for old in reversed(self.records):
                if (old['pair'], old['timeframe'], old['source_bar_closed_at']) == (pair, timeframe, closed.isoformat()):
                    return copy.deepcopy(old)
            try:
                prediction = self.predictor.predict(pair, timeframe, frame)
                direction = {-1: 'short', 0: 'none', 1: 'long'}[prediction['prediction']]
                confidence = _number(prediction['confidence'], positive=False)
                probabilities = {k: _number(prediction['probabilities'][k], positive=False)
                                 for k in ('short', 'neutral', 'long')}
                if confidence > 1 or any(v > 1 for v in probabilities.values()) or abs(sum(probabilities.values()) - 1) > .001:
                    raise ValueError('Invalid probabilities')
                candidate = {k: prediction[k] for k in ('model_id', 'source_id', 'reliability', 'stale')}
                candidate.update(status='predicted', direction=direction, confidence=confidence, probabilities=probabilities)
                # Validate before mutating the durable row; malformed metadata must
                # become an explicit error, not prevent the entire cycle publishing.
                if len(json.dumps(candidate, allow_nan=False)) > 8192:
                    raise ValueError('Prediction metadata exceeds size bound')
                row.update(candidate)
            except FileNotFoundError:
                row.update(status='missing_model', reason='active_artifact_missing')
            except Exception as exc:
                row.update(status='prediction_error', reason=type(exc).__name__)
        else:
            row['reason'] = ('missing_stale_noncausal_or_untrusted_bars' if prices_valid
                             else 'invalid_source_prices')
        check_scope()
        available = pd.Timestamp(_time(self.clock()))
        row.update(available_at=available.isoformat(), decision_at=available.isoformat())
        if available < observed or (closed is not None and available - closed > duration):
            row.update(status='unavailable', direction=None, reason='prediction_clock_or_freshness_failed')
        trusted = (ordered and frame.attrs.get('data_source') == 'mt5'
                   and frame.attrs.get('account_scope') == self.scope)
        self.engine.settle(pair, timeframe, frame if trusted else pd.DataFrame(),
                           as_of=available.to_pydatetime())
        pending = any(r['pair'] == pair and r['timeframe'] == timeframe and r['status'] == 'pending'
                      for r in self.engine.snapshot()['records'])
        if (row['status'] == 'predicted' and row['direction'] in {'long', 'short'}
                and rules.get('status') == 'candidate' and row['direction'] == rules.get('direction') and not pending):
            signal = dict(id=f'{pair}:{timeframe}:{closed.isoformat()}', pair=pair, timeframe=timeframe,
                          created_at=available.isoformat(), side=row['direction'],
                          entry_price=rules.get('reference_entry'), stop_loss=rules.get('stop_loss'), take_profit=rules.get('take_profit'))
            first_entry = closed + math.ceil((available - closed) / duration) * duration
            trade = self.engine.record(signal, scan_id='ml-shadow-' + closed.isoformat(), pair=pair, timeframe=timeframe,
                                       closed_bar_at=closed.isoformat(), expires_at=(first_entry + 10 * duration).isoformat(),
                                       block_reason='research_only_no_live_authority', spread_price=cost_price,
                                       model_metadata={'model_id': row['model_id'], 'research_only': True, 'mode': 'hybrid_rules_levels'})
            row['hybrid_outcome_id'] = trade['id']
        check_scope()
        if trusted:
            self.forward.settle(pair, timeframe, frame, as_of=available.to_pydatetime())
        row['forward_comparison'] = self.forward.observe(row, frame)
        if len(json.dumps(row, allow_nan=False)) > 16384:
            raise ValueError('ML observation exceeds size bound')
        records = (self.records + [row])[-self.max_records:]
        checksum = hashlib.sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()
        atomic_json(self.path, {'version': 1, 'scope': self.scope, 'checksum': checksum, 'records': records})
        self.records = records
        return copy.deepcopy(row)
