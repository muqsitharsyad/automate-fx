"""Read-only hypothetical research context; never broker execution evidence."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import DATA_DIR, TRADING_PAIRS, SIGNAL_TIMEFRAMES
from ..trade_evidence import account_scope


def scope_id(scope) -> str:
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:24]


def report_path(base, scope) -> Path:
    return Path(base) / 'research' / scope_id(scope) / 'report.json'


def _unavailable(reason):
    return {'available': False, 'reason': reason,
            'source': 'local shadow research report',
            'evidence': [f'1. Hypothetical research unavailable: {reason}. Not broker trade evidence.']}


MAX_REPORT_BYTES = 2 * 1024 * 1024
MAX_AGE = timedelta(minutes=30)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate_key')
        result[key] = value
    return result


def _bounded_json(value, depth=0):
    """Validate opaque summaries without interpreting their metrics as executions."""
    if depth > 12:
        raise ValueError('summary_depth')
    if value is None or type(value) is bool:
        return
    if type(value) in (int, float):
        if not -1e12 <= value <= 1e12 or not math.isfinite(value):
            raise ValueError('invalid_metric')
    elif isinstance(value, str):
        if len(value) > 2048:
            raise ValueError('summary_string')
    elif isinstance(value, (dict, list)):
        if len(value) > 512:
            raise ValueError('summary_size')
        if isinstance(value, dict):
            if any(len(k) > 128 for k in value):
                raise ValueError('summary_key')
            value = value.values()
        for item in value:
            _bounded_json(item, depth + 1)
    else:
        raise ValueError('summary_type')


def _aware(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('naive_timestamp')
    return dt.astimezone(timezone.utc)


def _validate(data, scope, now, *, expected=None):
    keys = {'schema_version', 'mode', 'strategy_version', 'generated_at', 'scope_id',
            'orders_enabled', 'auto_apply', 'scheduled', 'observed', 'rows', 'warnings'}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError('invalid_schema')
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('invalid_schema')
    if data['mode'] != 'shadow_research_only' or data['strategy_version'] != 'ForexSetupResearch_v1':
        raise ValueError('invalid_mode_or_strategy')
    if data['orders_enabled'] is not False or data['auto_apply'] is not False:
        raise ValueError('unsafe_flags')
    if data['scope_id'] != scope_id(scope):
        raise ValueError('scope_mismatch')
    observed_at = _aware(data['generated_at'])
    if observed_at > now:
        raise ValueError('future')
    if now - observed_at > MAX_AGE:
        raise ValueError('stale')
    expected = ({(p, tf) for p in TRADING_PAIRS for tf in SIGNAL_TIMEFRAMES}
                if expected is None else expected)
    if any(type(data[k]) is not int or data[k] != len(expected) for k in ('scheduled', 'observed')):
        raise ValueError('coverage_mismatch')
    rows = data['rows']
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError('row_count_mismatch')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'pair', 'timeframe', 'status', 'historical', 'forward', 'latest'}:
            raise ValueError('invalid_row')
        if not isinstance(row['pair'], str) or not isinstance(row['timeframe'], str):
            raise ValueError('invalid_identity')
        identity = row['pair'], row['timeframe']
        if identity not in expected or identity in seen:
            raise ValueError('duplicate_or_unknown_identity')
        seen.add(identity)
        if not isinstance(row['status'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['status']):
            raise ValueError('invalid_status')
        for key in ('historical', 'forward', 'latest'):
            if not isinstance(row[key], dict):
                raise ValueError('invalid_summary')
            _bounded_json(row[key])
    if not isinstance(data['warnings'], list) or len(data['warnings']) > 512 or any(
            not isinstance(w, str) or len(w) > 2048 for w in data['warnings']):
        raise ValueError('invalid_warnings')
    return observed_at


def _context(data, observed_at):
    source = f"research/{data['scope_id']}/report.json"
    lines = [
        f"1. Hypothetical research only. Source: {source}; observed: {observed_at.isoformat()}.",
        f"2. Coverage: {data['observed']}/{data['scheduled']} unique pair/timeframe rows observed; not trades.",
        '3. Method limits: historical and forward summaries are hypothetical, not broker executions, '
        'not causal proof or measured live returns. Never count toward the 20 scoped closed-trade gate '
        'or enable orders, auto-apply, configuration changes or LLM autotuning.',
    ]
    statuses = {}
    for row in data['rows']:
        statuses[row['status']] = statuses.get(row['status'], 0) + 1
    lines.append(f'4. Row status coverage ({len(statuses)} distinct; first 10): ' +
                 json.dumps(dict(sorted(statuses.items())[:10]), sort_keys=True))
    result = {'available': True, 'source': source, 'observed_at': observed_at.isoformat(),
              'scheduled': data['scheduled'], 'observed': data['observed'], 'evidence': lines}

    def append(text):
        lines.append(f'{len(lines) + 1}. {text}')
        if len(json.dumps(result)) > 8000:
            lines.pop()
            return False
        return True

    # Warning count and deterministic samples take priority over opaque metrics.
    append(f"Method warnings ({len(data['warnings'])} total; bounded sample): " +
           json.dumps(sorted(data['warnings'])[:3])[:1800])
    for row in sorted(data['rows'], key=lambda r: (r['pair'], r['timeframe']))[:5]:
        text = f"Hypothetical row {row['pair']}/{row['timeframe']} [{row['status']}]: "
        for key in ('historical', 'forward'):
            raw = json.dumps(row[key], sort_keys=True)
            text += f'{key}={raw[:450]}' + (' [truncated]; ' if len(raw) > 450 else '; ')
        if not append(text):
            break
    return result


def load_research_evidence(settings, base=None, now=None) -> dict:
    """Read at most 2 MiB locally, fail closed, return at most 8 KiB of prompt JSON."""
    scope = account_scope(settings)
    if scope is None:
        return _unavailable('invalid_scope')
    try:
        now = _aware((now or datetime.now(timezone.utc)).isoformat())
        path = report_path(DATA_DIR if base is None else base, scope)
        with path.open('rb') as stream:
            payload = stream.read(MAX_REPORT_BYTES + 1)
        if len(payload) > MAX_REPORT_BYTES:
            return _unavailable('oversize')
        data = json.loads(payload, object_pairs_hook=_unique_object)
        observed_at = _validate(data, scope, now)
        return _context(data, observed_at)
    except FileNotFoundError:
        return _unavailable('missing')
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        # Do not echo untrusted content, local paths or account identifiers.
        return _unavailable('invalid_or_stale_report')
