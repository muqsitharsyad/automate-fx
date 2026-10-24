"""Pure closed-bar setup research. Scores are not profit probabilities."""
from datetime import timedelta

import numpy as np
import pandas as pd

# Mirrors app.config.TIMEFRAMES without booting settings or reading environment files.
_DURATIONS = {"M5": timedelta(minutes=5), "M15": timedelta(minutes=15),
              "M30": timedelta(minutes=30), "H1": timedelta(hours=1),
              "H4": timedelta(hours=4), "D1": timedelta(days=1)}


def evaluate_setup(frame, pair, timeframe, *, as_of, regime_memory=None) -> dict:
    """Evaluate BAR OPEN indexed OHLCV at an explicit cutoff (naive means UTC).

    Only fully closed rows are used, including for validation of prices. Future
    rows cannot affect historical evaluations. Provenance must be set by the
    caller in frame.attrs['data_source']; account verification belongs upstream.
    """
    source = frame.attrs.get("data_source") if isinstance(frame, pd.DataFrame) else None
    result = {
        "status": "unavailable", "pair": pair, "timeframe": timeframe,
        "strategy_version": "ForexSetupResearch_v1", "setup_type": "no_clear_setup",
        "direction": "none", "regime": "unknown", "raw_regime": "unknown",
        "regime_memory": {}, "setup_quality": 0, "signal_at": None,
        "bar_open": None, "reference_entry": None, "stop_loss": None,
        "take_profit": None, "reasons": [], "data_source": source,
    }
    try:
        if timeframe not in _DURATIONS:
            raise ValueError("Unsupported timeframe")
        if source not in {"mt5", "mt5_csv_export"}:
            raise ValueError("Missing or unapproved broker data_source")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
            raise ValueError("Require a valid DatetimeIndex of bar opens")
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Invalid as_of")
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        duration = pd.Timedelta(_DURATIONS[timeframe])
        index = pd.to_datetime(frame.index, utc=True)
        closed = frame.loc[index + duration <= cutoff].copy()
        closed.index = index[index + duration <= cutoff]
        if not closed.index.is_monotonic_increasing or not closed.index.is_unique:
            raise ValueError("Closed bar opens must be chronological and unique")
        if len(closed) < 100:
            raise ValueError("Require at least 100 fully closed OHLC bars")
        if cutoff - (closed.index[-1] + duration) > 2 * duration:
            raise ValueError("Stale closed bars: older than two durations")
        if not closed.columns.is_unique:
            raise ValueError("Duplicate columns")
        prices = closed[["open", "high", "low", "close"]].astype(float)
        if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
            raise ValueError("OHLC prices must be finite and positive")
        if ((prices.high < prices[["open", "low", "close"]].max(axis=1)).any()
                or (prices.low > prices[["open", "high", "close"]].min(axis=1)).any()):
            raise ValueError("Invalid OHLC high/low relationships")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        result["reasons"] = [str(exc)]
        return result

    previous_close = prices.close.shift(1)
    true_range = pd.concat([prices.high - prices.low,
                            (prices.high - previous_close).abs(),
                            (prices.low - previous_close).abs()], axis=1).max(axis=1)
    atr = true_range.rolling(14, min_periods=14).mean()
    fast = prices.close.ewm(span=20, adjust=False).mean()
    slow = prices.close.ewm(span=50, adjust=False).mean()
    current_atr = float(atr.iloc[-1])
    if (not np.isfinite([current_atr, current_atr * 3.0, atr.iloc[-11], fast.iloc[-1], slow.iloc[-1]]).all()
            or current_atr <= 0):
        result["reasons"] = ["Non-finite or zero ATR/EMA: no usable research risk distance"]
        return result
    raw = "range"
    if current_atr > 1.45 * float(atr.iloc[-11]):
        raw = "high_volatility"
    elif (prices.close.iloc[-1] > fast.iloc[-1] > slow.iloc[-1]
          and fast.iloc[-1] - fast.iloc[-6] > .1 * current_atr
          and fast.iloc[-1] - slow.iloc[-1] > .2 * current_atr):
        raw = "trend_up"
    elif (prices.close.iloc[-1] < fast.iloc[-1] < slow.iloc[-1]
          and fast.iloc[-6] - fast.iloc[-1] > .1 * current_atr
          and slow.iloc[-1] - fast.iloc[-1] > .2 * current_atr):
        raw = "trend_down"
    signal_at = (closed.index[-1] + duration).isoformat()
    try:
        memory = _advance_regime(regime_memory, raw, signal_at, pair, timeframe)
    except (ValueError, TypeError, KeyError) as exc:
        result["reasons"] = [str(exc)]
        return result
    result.update(status="no_setup", raw_regime=raw, regime=memory["regime"],
                  regime_memory=memory, signal_at=signal_at,
                  bar_open=closed.index[-1].isoformat(),
                  reference_entry=float(prices.close.iloc[-1]),
                  reasons=["No clear closed-bar setup"])
    prior = prices.iloc[:-1]
    current = prices.iloc[-1]
    prior_high = float(prior.high.tail(20).max())
    prior_low = float(prior.low.tail(20).min())
    setup, direction = "no_clear_setup", "none"
    if current_atr > 0 and raw != "high_volatility" and memory["regime"] != "high_volatility":
        # No stock-style volume gate: broker tick volume is not central volume.
        if current.close > prior_high and prior.close.iloc[-1] <= prior_high:
            setup, direction = "breakout", "long"
        elif current.close < prior_low and prior.close.iloc[-1] >= prior_low:
            setup, direction = "breakout", "short"
        elif raw == memory["regime"] == "trend_up" and current.close > current.open:
            if current.low <= fast.iloc[-2] + .25 * current_atr and current.close > fast.iloc[-2]:
                setup, direction = "pullback_continuation", "long"
            else:
                lows = _confirmed_swings(prior.low, high=False)
                if (len(lows) >= 2 and lows[-1] > lows[-2]
                        and current.low > lows[-1] and current.close > prior.close.iloc[-1]):
                    setup, direction = "higher_low_continuation", "long"
        elif raw == memory["regime"] == "trend_down" and current.close < current.open:
            if current.high >= fast.iloc[-2] - .25 * current_atr and current.close < fast.iloc[-2]:
                setup, direction = "pullback_continuation", "short"
            else:
                highs = _confirmed_swings(prior.high, high=True)
                if (len(highs) >= 2 and highs[-1] < highs[-2]
                        and current.high < highs[-1] and current.close < prior.close.iloc[-1]):
                    setup, direction = "lower_high_rejection", "short"
    if direction != "none":
        sign = 1 if direction == "long" else -1
        entry = float(current.close)
        stop = entry - sign * 1.5 * current_atr
        target = entry + sign * 3.0 * current_atr
        if min(stop, target) > 0 and np.isfinite([stop, target]).all():
            # Fixed heuristic ordinal score (0..100), never fitted or calibrated.
            quality = 70 if setup == "breakout" else 65
            if raw == memory["regime"] and raw in {"trend_up", "trend_down"}:
                quality += 10
            result.update(status="candidate", setup_type=setup, direction=direction,
                          setup_quality=quality, stop_loss=float(stop), take_profit=float(target),
                          reasons=[f"Closed-bar {setup}; prior-bar structure only",
                                   "Research-only 1.5 ATR stop / 3 ATR target; quality is not a profit probability"])
    return result


def _confirmed_swings(series, *, high):
    """Strict two-sided pivots, confirmed entirely before the signal bar."""
    values = series.tail(60).to_numpy()
    pivots = []
    for i in range(2, len(values) - 2):
        neighbors = np.concatenate((values[i - 2:i], values[i + 1:i + 3]))
        if (values[i] > neighbors).all() if high else (values[i] < neighbors).all():
            pivots.append(float(values[i]))
    return pivots


def _advance_regime(memory, raw, signal_at, pair, timeframe):
    """Two consecutive DISTINCT observed closes; no hidden mutable state.

    Pass the returned JSON-safe dictionary back on the next chronological prefix.
    State is scoped to pair/timeframe/version; future/out-of-order state is rejected.
    """
    regimes = {"unknown", "trend_up", "trend_down", "range", "high_volatility"}
    state = {"pair": pair, "timeframe": timeframe, "strategy_version": "ForexSetupResearch_v1",
             "regime": "unknown", "pending_regime": None, "pending_count": 0,
             "last_bar_close": None}
    if memory:
        if not isinstance(memory, dict) or set(memory) != set(state):
            raise ValueError("Malformed regime_memory")
        if any(memory[k] != state[k] for k in ("pair", "timeframe", "strategy_version")):
            raise ValueError("regime_memory scope mismatch")
        if (memory["regime"] not in regimes
                or memory["pending_regime"] not in regimes | {None}
                or type(memory["pending_count"]) is not int
                or memory["pending_count"] not in (0, 1)
                or (memory["pending_count"] == 0) != (memory["pending_regime"] is None)
                or memory["pending_regime"] == memory["regime"]):
            raise ValueError("Malformed regime_memory state")
        last = pd.Timestamp(memory["last_bar_close"])
        if pd.isna(last) or last.tzinfo is None or last > pd.Timestamp(signal_at):
            raise ValueError("Future or invalid regime_memory close")
        state = dict(memory)
        if last == pd.Timestamp(signal_at):
            return state
    if raw == state["regime"]:
        state.update(pending_regime=None, pending_count=0)
    elif raw == state["pending_regime"] and state["pending_count"] == 1:
        state.update(regime=raw, pending_regime=None, pending_count=0)
    else:
        state.update(pending_regime=raw, pending_count=1)
    state["last_bar_close"] = signal_at
    return state
