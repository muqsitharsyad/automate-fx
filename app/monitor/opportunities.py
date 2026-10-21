"""Read-only latest-scan coverage; skipped candidates are not hypothetical fills."""
from collections import Counter
from datetime import datetime, timezone
import math

from ..trade_evidence import parse_time


def summarize_scan(scan, pairs, timeframes, max_age_seconds=300):
    pairs, timeframes = list(pairs), list(timeframes)
    expected = {(pair, tf) for pair in pairs for tf in timeframes}
    source = scan if isinstance(scan, dict) else {}
    rows = source.get('decisions', [])
    rows = rows if isinstance(rows, list) else []
    indexed = {}
    invalid = False
    allowed = {'rejected', 'executed', 'suppressed', 'execution_failed', 'paused', 'error'}
    for row in rows:
        if not isinstance(row, dict):
            invalid = True
            continue
        key = (row.get('pair'), row.get('timeframe'))
        if key not in expected or key in indexed or row.get('status') not in allowed:
            invalid = True
            continue
        item = {field: row.get(field) for field in ('pair', 'timeframe', 'status', 'reason')}
        confidence = row.get('confidence')
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and math.isfinite(confidence) and 0 <= confidence <= 1:
            item['confidence'] = confidence
        indexed[key] = item
    counts = dict(Counter(row['status'] for row in indexed.values()))
    reconciled = (not invalid and source.get('complete') is True and len(indexed) == len(expected)
                  and source.get('scheduled') == len(expected) and counts == source.get('counts'))
    status, age = ('invalid' if source else 'unavailable'), None
    if reconciled:
        try:
            age = (datetime.now(timezone.utc) - parse_time(source['completed_at'])).total_seconds()
            status = 'invalid' if age < -60 else 'stale' if age > max_age_seconds else 'ready'
        except (ValueError, TypeError, KeyError, AttributeError):
            status = 'invalid'
    per_pair = []
    for pair in pairs:
        items = [indexed.get((pair, tf), {'pair': pair, 'timeframe': tf, 'status': 'unknown', 'reason': 'not_observed'}) for tf in timeframes]
        per_pair.append({'pair': pair, 'scheduled': len(timeframes),
                         'counts': dict(Counter(item['status'] for item in items)),
                         'reasons': dict(Counter(item['reason'] for item in items)), 'timeframes': items})
    return {'status': status, 'scan_id': source.get('scan_id'), 'completed_at': source.get('completed_at'),
            'age_seconds': age, 'evidence_window': 'latest_scan_only', 'scheduled': len(expected),
            'observed': len(indexed), 'reconciled': reconciled, 'counts': counts, 'pairs': per_pair,
            'interpretation': 'First failed gate only; downstream gates and unobserved outcomes are unknown. Rejections are not broker fills or proof of missed profit.'}
