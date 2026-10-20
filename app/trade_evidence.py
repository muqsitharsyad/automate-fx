"""Fail-closed, account-scoped evidence and atomic local JSON persistence."""
from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def account_scope(settings):
    login = getattr(settings, 'MT5_ACCOUNT', None)
    server = getattr(settings, 'MT5_SERVER', None)
    if isinstance(login, bool) or not str(login or '').isdigit() or int(login) <= 0:
        return None
    if not isinstance(server, str) or not server.strip():
        return None
    return {'account_login': str(login), 'account_server': server}


def evidence_id(row):
    return json.dumps([str(row.get('account_login')), row.get('account_server'),
                       str(row.get('ticket'))], separators=(',', ':'))


def parse_time(value):
    dt = datetime.fromisoformat(value)
    # Existing ledgers use datetime.now() in the deployment's local timezone.
    return dt.astimezone(timezone.utc)


def scope_closed_trades(trades, settings):
    """Return unique valid closed rows matching MT5_ACCOUNT + MT5_SERVER.

    Untagged legacy rows, nonfinite P&L, invalid dates/tickets and conflicts are
    excluded. Input rows are not modified. Naive legacy times use host-local time.
    """
    scope = account_scope(settings)
    if scope is None or not isinstance(trades, list):
        return []
    out, seen = [], set()
    for row in trades:
        if not isinstance(row, dict):
            continue
        if str(row.get('account_login')) != scope['account_login'] or row.get('account_server') != scope['account_server']:
            continue
        ticket = row.get('ticket')
        if isinstance(ticket, bool) or not str(ticket or '').isdigit() or int(ticket) <= 0:
            continue
        try:
            if parse_time(row.get('closed_at')) > datetime.now(timezone.utc):
                continue
            profit = row.get('total_profit', row.get('profit'))
            if type(profit) not in (int, float) or not math.isfinite(profit):
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        key = evidence_id(row)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


ALLOWED_OVERRIDES = {
    "MIN_CONFIDENCE",
    "MAX_CONFIDENCE",
    "MTF_MIN_AGREEMENT",
    "MAX_OPEN_POSITIONS",
    "MAX_DAILY_LOSS_PERCENT",
    "MAX_SIGNALS_PER_DAY",
    "RISK_PER_TRADE",
    "DISABLED_TRADE_TIMEFRAMES",
    "TP_STRATEGY",
    "MT5_EARLY_BREAKEVEN_R",
    "MT5_TP1_LOCK_R_H1",
    "MT5_TP1_LOCK_R_H4",
    "MT5_TP1_LOCK_R_D1",
    "MT5_TRAILING_STOP_PIPS",
    "PROBATIONARY_LOT_MULTIPLIER",
    "LIVE_PERF_BLOCK_RATIO",
    "POST_TARGET_MIN_CONFIDENCE",
    "POST_TARGET_RISK_MULTIPLIER",
}


def _valid_override(key, value):
    if key not in ALLOWED_OVERRIDES:
        return False
    if key in {"DISABLED_TRADE_TIMEFRAMES", "TP_STRATEGY"}:
        return isinstance(value, str) and len(value) <= 100
    if type(value) not in (int, float) or not 0 < value <= 100 or not math.isfinite(value):
        return False
    if key in {"MAX_OPEN_POSITIONS", "MAX_SIGNALS_PER_DAY", "MTF_MIN_AGREEMENT"}:
        return type(value) is int and 1 <= value <= 100
    if key in {"MIN_CONFIDENCE", "MAX_CONFIDENCE", "RISK_PER_TRADE", "PROBATIONARY_LOT_MULTIPLIER",
               "LIVE_PERF_BLOCK_RATIO", "POST_TARGET_MIN_CONFIDENCE", "POST_TARGET_RISK_MULTIPLIER"}:
        return 0 < value <= 1
    return 0 < value <= 100


def safe_nonexpanding_overrides(overrides, settings):
    """Only provably monotone risk reductions; ambiguous exit changes are advisory."""
    lower = {"RISK_PER_TRADE", "MAX_OPEN_POSITIONS", "MAX_DAILY_LOSS_PERCENT",
             "MAX_SIGNALS_PER_DAY", "PROBATIONARY_LOT_MULTIPLIER", "POST_TARGET_RISK_MULTIPLIER",
             "MAX_CONFIDENCE"}
    higher = {"MIN_CONFIDENCE", "MTF_MIN_AGREEMENT", "POST_TARGET_MIN_CONFIDENCE"}
    safe = {}
    for key, value in overrides.items():
        if not _valid_override(key, value):
            continue
        old = getattr(settings, key, None)
        if key in lower | higher and type(old) in (int, float) and math.isfinite(old):
            if (key in lower and 0 < value <= old) or (key in higher and value >= old):
                safe[key] = value
        elif key == 'DISABLED_TRADE_TIMEFRAMES' and isinstance(old, str):
            before = {v.strip() for v in old.split(',') if v.strip()}
            after = {v.strip() for v in value.split(',') if v.strip()}
            if before <= after and after <= {'H1', 'H4', 'D1'}:
                safe[key] = value
    minimum = safe.get('MIN_CONFIDENCE', getattr(settings, 'MIN_CONFIDENCE', 0))
    maximum = safe.get('MAX_CONFIDENCE', getattr(settings, 'MAX_CONFIDENCE', 1))
    if minimum > maximum:
        safe.pop('MIN_CONFIDENCE', None)
        safe.pop('MAX_CONFIDENCE', None)
    return safe


def atomic_json(path, data):
    """Replace one JSON document atomically; never truncate a committed file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
