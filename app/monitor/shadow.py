"""Bounded, single-writer hypothetical outcomes; never broker P&L.

Signals and explicit times MUST be timezone-aware (normalize legacy local signal
created_at at the caller). OHLC index is bar OPEN time; naive index means UTC,
matching MT5 epoch conversion in DataFetcher. Only fully closed future bars count.

Execution assumption: market fill at the first complete future bar's open, fixed
signal SL/TP, no partials/trailing. Entry outside SL/TP is unevaluable. Bid/reference
OHLC is used for touches; spread + 2*slippage + commission (all PRICE distances)
is deducted once at exit, matching backtest's additive cost convention, not a
bid/ask tick simulation. Stop gaps fill worse at open; TP gaps never improve TP.
Missing bars fail closed (including weekend gaps); expiry has no invented P&L.
Idempotency holds for retained records only. Capacity never evicts pending work.
One engine writer per account/file is required; atomic replacement is not an
interprocess transaction. Corrupt state raises ValueError, never silently resets.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Any

import pandas as pd

from app.trade_evidence import atomic_json

_DURATIONS = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800,
              "H1": 3600, "H4": 14400, "D1": 86400}


def _time(value: Any) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Explicit times must be timezone-aware")
    return dt.astimezone(timezone.utc)


def _number(value: Any, *, positive: bool = True) -> float:
    if isinstance(value, (bool, str)):
        raise ValueError("Expected finite numeric price")
    result = float(value)
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError("Expected positive price or nonnegative cost")
    return result


class ShadowOutcomeEngine:
    """Persist bounded account-isolated snapshots beneath a supplied base path."""

    def __init__(self, path: str | Path, scope: Mapping[str, str], *,
                 max_records: int = 1000, max_pending_per_call: int = 100,
                 max_candles: int = 2000, persist: bool = True,
                 timeout_mark_to_market: bool = False) -> None:
        if type(persist) is not bool or type(timeout_mark_to_market) is not bool:
            raise ValueError("Research options must be booleans")
        self.persist = persist
        self.timeout_mark_to_market = timeout_mark_to_market
        if not isinstance(scope, Mapping):
            raise ValueError("Valid account scope is required")
        login, server = scope.get("account_login"), scope.get("account_server")
        if not str(login or "").isdigit() or int(str(login)) <= 0 or not isinstance(server, str) or not server.strip():
            raise ValueError("Valid account scope is required")
        for limit in (max_records, max_pending_per_call, max_candles):
            if type(limit) is not int or not 1 <= limit <= 10000:
                raise ValueError("Limits must be integers in 1..10000")
        self.scope = {"account_login": str(login), "account_server": server}
        digest = hashlib.sha256(json.dumps(self.scope, sort_keys=True).encode()).hexdigest()[:24]
        base = Path(path)
        self.path = base.with_name(f"{base.stem}.{digest}{base.suffix or '.json'}")
        self.max_records = max_records
        self.max_pending_per_call = max_pending_per_call
        self.max_candles = max_candles
        self._lock = RLock()
        self._rows: list[dict[str, Any]] = []
        if self.persist and self.path.exists():
            try:
                if self.path.stat().st_size > max_records * 16384 + 4096:
                    raise ValueError("State exceeds storage bound")
                state = json.loads(self.path.read_text(encoding="utf-8"))
                rows = state["records"]
                checksum = hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
                if state["checksum"] != checksum:
                    raise ValueError("Shadow state checksum mismatch")
                if state["version"] != 1 or state["scope"] != self.scope or not isinstance(rows, list) or len(rows) > max_records:
                    raise ValueError("Invalid shadow state")
                ids = set()
                for row in rows:
                    if not isinstance(row, dict) or row.get("status") not in {"pending", "tp", "sl", "expired", "unevaluable"}:
                        raise ValueError("Invalid shadow record")
                    if row["id"] in ids or not isinstance(row["id"], str):
                        raise ValueError("Duplicate shadow record")
                    ids.add(row["id"])
                    if row.get("timeout_policy", "unknown") not in {"unknown", "mark_to_market"}:
                        raise ValueError("Invalid timeout policy")
                    # Validate complete shape, including nested state, before trusting it.
                    for key in ("pair", "timeframe", "scan_id", "signal_id", "block_reason", "model_metadata", "hypothetical_r", "evaluation_reason"):
                        row[key]
                    if row["status"] == "pending":
                        for key in ("signal_at", "closed_bar_at", "expires_at", "next_bar_at"):
                            _time(row[key])
                        for key in ("entry_price", "stop_loss", "take_profit"):
                            _number(row[key])
                        _number(row["cost_price"], positive=False)
                        if row["timeframe"] not in _DURATIONS or row["side"] not in {"long", "short"}:
                            raise ValueError("Invalid pending record")
                json.dumps(state, allow_nan=False)
                self._rows = rows
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Corrupt shadow state: {self.path.name}") from exc

    def _save(self) -> None:
        if not self.persist:
            return
        checksum = hashlib.sha256(json.dumps(self._rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
        atomic_json(self.path, {"version": 1, "scope": self.scope,
                               "checksum": checksum, "records": self._rows})

    def snapshot(self) -> dict[str, Any]:
        """Return a detached read-only-consumer snapshot, not broker performance."""
        with self._lock:
            return copy.deepcopy({"version": 1, "scope": self.scope, "records": self._rows})

    def record(self, signal: Any, *, scan_id: str, pair: str, timeframe: str,
               closed_bar_at: datetime | str | None, expires_at: datetime | str,
               block_reason: str, model_metadata: Mapping[str, Any] | None = None,
               spread_price: float = 0.0, slippage_price: float = 0.0,
               commission_price: float = 0.0) -> dict[str, Any]:
        """Record Signal/model_dump mapping or None; invalid candidates are unevaluable.

        expires_at is the hypothetical holding horizon, NOT Signal.valid_until.
        closed_bar_at is the source bar CLOSE instant, not its OHLC index/open.
        Metadata must be JSON-safe <=4096 bytes; identifiers/reason <=256 chars.
        Costs default to ZERO (explicit frictionless assumption); production callers
        should supply configured pip costs converted to price distances.
        A full pending buffer raises BufferError; duplicate calls return old state.
        """
        if any(not isinstance(v, str) or not v or len(v) > 256 for v in (scan_id, pair, timeframe, block_reason)):
            raise ValueError("Bounded nonempty identifiers and reason required")
        raw = signal.model_dump() if hasattr(signal, "model_dump") else signal
        data = dict(raw) if isinstance(raw, Mapping) else {}
        signal_id = str(data.get("id") or "")
        if len(signal_id) > 256:
            raise ValueError("Signal ID too long")
        metadata = json.loads(json.dumps(dict(model_metadata or {}), allow_nan=False))
        if len(json.dumps(metadata)) > 4096:
            raise ValueError("Model metadata too large")
        identity = json.dumps([scan_id, pair, timeframe, signal_id], separators=(",", ":"))
        key = hashlib.sha256(identity.encode()).hexdigest()
        with self._lock:
            for old in self._rows:
                if old["id"] == key:
                    return copy.deepcopy(old)
            row: dict[str, Any] = dict(id=key, scan_id=scan_id, pair=pair,
                timeframe=timeframe, signal_id=signal_id, block_reason=block_reason,
                model_metadata=metadata, status="unevaluable", evaluation_reason="no_signal",
                hypothetical_r=None, gross_r=None, fill_price=None, settled_at=None)
            if self.timeout_mark_to_market:
                row["timeout_policy"] = "mark_to_market"
            try:
                if not data:
                    raise ValueError("no_signal")
                created = _time(data.get("created_at"))
                closed = _time(closed_bar_at)
                expiry = _time(expires_at)
                duration = _DURATIONS[timeframe]
                side = getattr(data.get("side"), "value", data.get("side"))
                entry, sl, tp = (_number(data.get(k)) for k in ("entry_price", "stop_loss", "take_profit"))
                if data.get("pair") != pair or data.get("timeframe") != timeframe:
                    raise ValueError("signal_identity_mismatch")
                if not (side == "long" and sl < entry < tp or side == "short" and tp < entry < sl):
                    raise ValueError("invalid_direction_or_levels")
                if closed > created or created - closed > timedelta(seconds=duration):
                    raise ValueError("stale_or_noncausal_source_bar")
                if expiry <= created or expiry - created > timedelta(days=30):
                    raise ValueError("invalid_expiry")
                costs = {k: _number(v, positive=False) for k, v in dict(
                    spread_price=spread_price, slippage_price=slippage_price,
                    commission_price=commission_price).items()}
                total = _number(costs["spread_price"] + 2 * costs["slippage_price"] + costs["commission_price"], positive=False)
                # Ceil to first non-straddling bar; no pre-signal high/low leakage.
                # Preserve the supplied broker-bar grid (H4/D1 need not align
                # with UTC midnight). closed is also the next source bar's open.
                elapsed = (created - closed).total_seconds()
                next_bar = closed + timedelta(seconds=math.ceil(elapsed / duration) * duration)
                row.update(status="pending", evaluation_reason=None, signal_at=created.isoformat(),
                    closed_bar_at=closed.isoformat(), expires_at=expiry.isoformat(),
                    next_bar_at=next_bar.isoformat(), side=side, entry_price=entry,
                    stop_loss=sl, take_profit=tp, cost_price=total, costs=costs,
                    confidence=_number(data.get("confidence"), positive=False) if data.get("confidence") is not None else None,
                    execution_assumption="next_future_bar_open_fixed_sl_tp_additive_costs")
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                row.update(status="unevaluable", evaluation_reason=str(exc)[:256])
            before = copy.deepcopy(self._rows)
            if len(self._rows) >= self.max_records:
                removable = next((i for i, item in enumerate(self._rows) if item["status"] != "pending"), None)
                if removable is None:
                    raise BufferError("Shadow capacity contains only pending records")
                self._rows.pop(removable)
            self._rows.append(row)
            try:
                self._save()
            except OSError:
                self._rows = before
                raise
            return copy.deepcopy(row)

    def settle(self, pair: str, timeframe: str, candles: pd.DataFrame, *,
               as_of: datetime | str) -> list[dict[str, Any]]:
        """Process <=max_pending_per_call records and <=max_candles supplied bars.

        Return changed records (including progress). Oversized frames raise
        ValueError: caller must supply chronological chunks, never tail away gaps.
        Invalid/duplicate OHLC or missing intervening bars makes a candidate
        unevaluable, never a later optimistic TP. No data by expiry => expired,
        hypothetical_r=None. Only terminal TP/SL has a numeric hypothetical R.
        """
        now = _time(as_of)
        if timeframe not in _DURATIONS or len(candles) > self.max_candles:
            raise ValueError("Unsupported timeframe or candle processing cap exceeded")
        duration = timedelta(seconds=_DURATIONS[timeframe])
        bars: list[tuple[datetime, Any]] = []
        for index, values in candles.iterrows():
            ts = pd.Timestamp(index)
            if pd.isna(ts):
                raise ValueError("Invalid candle timestamp")
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            bars.append((ts.to_pydatetime(), values))
        bars.sort(key=lambda item: item[0])
        timestamp_counts = Counter(opened for opened, _ in bars)
        with self._lock:
            before = copy.deepcopy(self._rows)
            changed = []
            pending = [r for r in self._rows if r["status"] == "pending" and r["pair"] == pair and r["timeframe"] == timeframe][:self.max_pending_per_call]
            for row in pending:
                original = copy.deepcopy(row)
                expiry = _time(row["expires_at"])
                for opened, values in bars:
                    expected = _time(row["next_bar_at"])
                    if opened < expected or opened + duration > min(now, expiry):
                        continue
                    if opened != expected:
                        row.update(status="unevaluable", evaluation_reason="missing_future_bars")
                        break
                    try:
                        o, h, l, c = (_number(values[k]) for k in ("open", "high", "low", "close"))
                        if not l <= min(o, c) <= max(o, c) <= h:
                            raise ValueError("Invalid OHLC")
                        if timestamp_counts[opened] != 1:
                            raise ValueError("Duplicate bar")
                    except (ValueError, TypeError, KeyError, OverflowError):
                        row.update(status="unevaluable", evaluation_reason="invalid_future_bar")
                        break
                    sl, tp = row["stop_loss"], row["take_profit"]
                    buy = row["side"] == "long"
                    if row["fill_price"] is None:
                        if not (sl < o < tp if buy else tp < o < sl):
                            row.update(status="unevaluable", evaluation_reason="unexecutable_entry")
                            break
                        row["fill_price"] = o
                        row["filled_at"] = opened.isoformat()
                    stop = l <= sl if buy else h >= sl
                    target = h >= tp if buy else l <= tp
                    row["next_bar_at"] = (opened + duration).isoformat()
                    if row.get("timeout_policy") == "mark_to_market":
                        row["last_closed_price"] = c
                    if stop or target:
                        exit_price = (min(sl, o) if buy else max(sl, o)) if stop else tp
                        risk = abs(row["fill_price"] - sl)
                        gross = (exit_price - row["fill_price"]) * (1 if buy else -1) / risk
                        net = gross - row["cost_price"] / risk
                        if not math.isfinite(net) or not math.isfinite(gross):
                            row.update(status="unevaluable", evaluation_reason="nonfinite_outcome")
                            break
                        row.update(status="sl" if stop else "tp", gross_r=gross,
                            hypothetical_r=net, exit_price=exit_price,
                            settled_at=(opened + duration).isoformat(),
                            evaluation_reason="same_bar_sl_first" if stop and target else "first_touch")
                        break
                if row["status"] == "pending" and now >= expiry:
                    # A processing cap never expires unprocessed records: cap selects
                    # records only, each selected record sees the complete supplied chunk.
                    row.update(status="expired", evaluation_reason="horizon_elapsed_no_priced_exit", settled_at=expiry.isoformat())
                    if (row.get("timeout_policy") == "mark_to_market"
                            and _time(row["next_bar_at"]) == expiry
                            and row["fill_price"] is not None
                            and row.get("last_closed_price") is not None):
                        risk = abs(row["fill_price"] - row["stop_loss"])
                        gross = (row["last_closed_price"] - row["fill_price"]) * (1 if row["side"] == "long" else -1) / risk
                        net = gross - row["cost_price"] / risk
                        if math.isfinite(gross) and math.isfinite(net):
                            row.update(gross_r=gross, hypothetical_r=net,
                                exit_price=row["last_closed_price"], evaluation_reason="horizon_mark_to_market")
                if row != original:
                    changed.append(copy.deepcopy(row))
            if changed:
                try:
                    self._save()
                except OSError:
                    self._rows = before
                    raise
            return changed
