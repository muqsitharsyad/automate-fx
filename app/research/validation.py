"""Bounded causal rule replay, NOT ML-refit walk-forward or live eligibility."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np
import pandas as pd

from app.monitor.shadow import ShadowOutcomeEngine, _DURATIONS, _number
from app.research.setups import evaluate_setup


def validate_history(frame, pair, timeframe, *, scope, cost_price, max_hold_bars=10) -> dict:
    """Replay explicitly closed historical OHLC, timestamped at bar OPEN in UTC.

    Each row is revealed only at its close. Caller must exclude a currently
    forming final bar. A single active hypothetical position is allowed; regime
    memory still advances on every closed prefix while that position is open.
    """
    cost = _number(cost_price, positive=False)
    if type(max_hold_bars) is not int or not 1 <= max_hold_bars <= 5000:
        raise ValueError("max_hold_bars must be in 1..5000")
    if not isinstance(frame, pd.DataFrame) or len(frame) > 5000:
        raise ValueError("History must be a DataFrame of at most 5000 bars")
    if timeframe not in _DURATIONS:
        raise ValueError("Unsupported timeframe")
    duration = pd.Timedelta(seconds=_DURATIONS[timeframe])
    if max_hold_bars * duration > pd.Timedelta(days=30):
        raise ValueError("Holding horizon exceeds engine's 30 day bound")
    engine = ShadowOutcomeEngine("research-unused.json", scope, persist=False,
                                 timeout_mark_to_market=True, max_records=5000)
    assumptions = ["Causal rules replay, not ML-refit walk-forward; no promotion or live eligibility.",
                   "Input rows are fully closed OHLC, bar-open timestamps; naive means UTC.",
                   "One position, next future bar open, fixed SL/TP, same-bar SL first.",
                   f"Additive round-trip price cost {cost}; deducted once, not tick bid/ask execution.",
                   "Timeout priced only at exact contiguous observed horizon; pending/unknown excluded.",
                   "UTC sessions: asia 00-08, london 08-13, overlap 13-17, new_york 17-22, off_hours 22-24."]
    rows, memory, active = {}, None, None
    warnings = []
    status = "ok"
    if frame.attrs.get("data_source") not in {"mt5", "mt5_csv_export"}:
        warnings.append("trusted_mt5_provenance_required")
        status = "unavailable"
    else:
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        if frame.index.hasnans or not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError("History requires unique chronological timestamps")
        for i in range(len(frame)):
            closed = frame.index[i] + duration
            for changed in engine.settle(pair, timeframe, frame.iloc[i:i+1], as_of=closed):
                rows[changed["id"]] = changed
                if changed["status"] != "pending":
                    active = None
            setup = evaluate_setup(frame.iloc[:i+1].copy(), pair, timeframe,
                                   as_of=closed, regime_memory=memory)
            memory = setup.get("regime_memory", memory)
            if setup["status"] == "unavailable":
                warnings.append("setup_unavailable")
            if active is not None or setup["status"] != "candidate":
                continue
            hour = closed.hour
            session = ("asia" if hour < 8 else "london" if hour < 13 else
                       "overlap" if hour < 17 else "new_york" if hour < 22 else "off_hours")
            signal = dict(id=closed.isoformat(), pair=pair, timeframe=timeframe,
                          side=setup["direction"], created_at=closed,
                          entry_price=setup["reference_entry"], stop_loss=setup["stop_loss"],
                          take_profit=setup["take_profit"])
            metadata = {key: setup.get(key) for key in
                        ("setup_type", "regime", "strategy_version", "data_source")}
            metadata["session"] = session
            row = engine.record(signal, scan_id=closed.isoformat(), pair=pair, timeframe=timeframe,
                                closed_bar_at=closed, expires_at=closed + max_hold_bars * duration,
                                block_reason="research_only", model_metadata=metadata, spread_price=cost)
            rows[row["id"]] = row
            active = row["id"] if row["status"] == "pending" else None
    records = list(rows.values())
    summary = summarize_records(records)
    warnings.extend(summary["warnings"])
    if summary["pending_count"]:
        warnings.append("incomplete_future_pending_excluded")
    if summary["unknown_count"]:
        warnings.append("unknown_outcomes_excluded")
    return dict(pair=pair, timeframe=timeframe, status=status, records=records, summary=summary,
                assumptions=assumptions, warnings=sorted(set(warnings)))


def _statistics(records, seed, samples):
    counts = Counter(r.get("status", "unknown") for r in records)
    values = np.asarray([float(r["hypothetical_r"]) for r in records
                         if r.get("status") in {"tp", "sl", "expired"}
                         and isinstance(r.get("hypothetical_r"), (int, float))
                         and not isinstance(r["hypothetical_r"], bool)
                         and math.isfinite(r["hypothetical_r"])], dtype=float)
    n = len(values)
    result = dict(total_count=len(records), terminal_count=len(records) - counts["pending"],
                  pending_count=counts["pending"], unknown_count=len(records) - counts["pending"] - n,
                  sample_size=n, status_counts=dict(counts), bootstrap_method="moving_block",
                  bootstrap_block_length=None, warnings=["minimum_sample_30"] if n < 30 else [])
    result.update(dict.fromkeys(("mean_net_r", "median_net_r", "profit_factor", "max_drawdown_r",
                                 "win_rate", "wilson_95", "mean_net_r_ci_95")))
    if not n:
        return result
    wins = float(np.mean(values > 0))
    z = 1.959963984540054
    centre = (wins + z*z/(2*n))/(1+z*z/n)
    half = z * math.sqrt(wins*(1-wins)/n + z*z/(4*n*n))/(1+z*z/n)
    equity = np.r_[0., np.cumsum(values)]
    losses = -float(values[values < 0].sum())
    result.update(mean_net_r=float(values.mean()), median_net_r=float(np.median(values)),
                  profit_factor=float(values[values > 0].sum())/losses if losses else None,
                  max_drawdown_r=float(np.max(np.maximum.accumulate(equity)-equity)),
                  win_rate=wins, wilson_95=[centre-half, centre+half])
    if n >= 30:
        block = min(n, max(2, math.ceil(n ** (1/3))))
        rng = np.random.default_rng(seed)
        means = []
        for _ in range(samples):
            starts = rng.integers(0, n-block+1, size=math.ceil(n/block))
            sample = np.concatenate([values[start:start+block] for start in starts])[:n]
            means.append(float(sample.mean()))
        result.update(bootstrap_block_length=block,
                      mean_net_r_ci_95=np.quantile(means, [.025, .975]).tolist())
    return result


def summarize_records(records, *, seed=1729, bootstrap_samples=500) -> dict:
    """Chronological net-R statistics; unknown/pending never become zero samples.

    Win means net R > 0; PF is null without a negative return. Drawdown is the
    positive peak-to-trough additive-R loss including initial zero equity.
    Moving contiguous blocks preserve local dependence, not an IID bootstrap.
    """
    if type(bootstrap_samples) is not int or not 1 <= bootstrap_samples <= 5000:
        raise ValueError("bootstrap_samples must be in 1..5000")
    records = list(records)
    if len(records) > 5000:
        raise ValueError("Maximum 5000 records")
    result = _statistics(records, seed, bootstrap_samples)
    groups = {}
    for field in ("setup_type", "regime", "session"):
        grouped = defaultdict(list)
        for row in records:
            grouped[str(row.get("model_metadata", {}).get(field, "unknown"))].append(row)
        groups[field] = {key: _statistics(rows, seed, bootstrap_samples)
                         for key, rows in sorted(grouped.items())}
    result["groups"] = groups
    return result
