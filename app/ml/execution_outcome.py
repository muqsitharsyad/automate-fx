# -*- coding: utf-8 -*-
"""
Execution outcome simulation and training target generation.
Implements the exact replay execution contract used by EnsembleTrainer.backtest:
- Next bar open entry (or current close if use_next_bar=False)
- Dynamic generator SL/TP using exact sliced history (history_start = max(0, pos - 260))
- Conservative intrabar sequence (SL hit checked before TP)
- 3 TP levels with partial banking (40% / 35% / 25%)
- Breakeven lock at TP1 (tp1_lock_r)
- Trailing stop active after breakeven (trail_phase1/2/3_r)
- Mark-to-market settlement on timeout at max_hold_bars
- Additive broker cost deduction in R-multiples (spread + 2x slippage)

Label Target Semantics (Preregistered):
- Evaluates hypothetical BUY and hypothetical SELL on the SAME causal feature row.
- If BUY net profitable and SELL not -> +1 (BUY)
- If SELL net profitable and BUY not -> -1 (SELL)
- If both profitable -> 0 (TIE: conservative neutral)
- If neither profitable -> 0 (NEUTRAL)
- Incomplete horizon tail (pos + max_hold_bars >= len(df)) -> np.nan (unobservable tail must NEVER be fit/eval usable)
"""
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from app.ml.evaluation import replay_execution_contract


def get_pip_val(pair: Optional[str]) -> float:
    """Return pip value for pair."""
    if not pair:
        return 0.0001
    p = pair.upper()
    if 'JPY' in p or p == 'XAGUSD':
        return 0.01
    elif 'XAU' in p:
        return 0.1
    return 0.0001


def parse_side(side: Any, SignalSide_cls: Optional[Any] = None) -> str:
    """
    Explicitly parse trade side.
    API ONLY accepts explicit enum or 'BUY'/'SELL' (case-insensitive string).
    Rejects boolean and numeric 0/1/2/-1 to avoid silent neutral trades
    and ambiguous mappings (raw neutral 0 vs mapped short 0).
    Raises ValueError or TypeError on invalid/ambiguous input.
    """
    if side is None:
        raise TypeError("Side cannot be None; use explicit 'BUY'/'SELL' or SignalSide enum")
    if isinstance(side, bool):
        raise TypeError(f"Boolean side {side} is rejected; use explicit 'BUY'/'SELL' or SignalSide enum")
    if isinstance(side, (int, float, np.integer, np.floating)):
        raise TypeError(f"Numeric side {side} is rejected to prevent raw neutral (0) vs mapped short (0) ambiguity; use explicit 'BUY'/'SELL' or SignalSide enum")

    if SignalSide_cls is not None:
        if side == getattr(SignalSide_cls, 'LONG', None) or side == getattr(SignalSide_cls, 'BUY', None):
            return 'BUY'
        if side == getattr(SignalSide_cls, 'SHORT', None) or side == getattr(SignalSide_cls, 'SELL', None):
            return 'SELL'
        if side in (getattr(SignalSide_cls, 'NONE', None), getattr(SignalSide_cls, 'WAIT', None)):
            raise ValueError(f"Neutral/inactive signal {side} cannot be executed")

    if hasattr(side, 'name'):
        name = str(side.name).upper()
        if name in ('LONG', 'BUY'):
            return 'BUY'
        if name in ('SHORT', 'SELL'):
            return 'SELL'
        if name in ('NONE', 'NEUTRAL', 'WAIT', 'HOLD'):
            raise ValueError(f"Neutral signal {side} cannot be executed")

    if isinstance(side, str):
        s = side.strip().upper()
        if s in ('BUY', 'LONG'):
            return 'BUY'
        if s in ('SELL', 'SHORT'):
            return 'SELL'
        raise ValueError(f"Invalid side string '{side}'; must be 'BUY' or 'SELL'")

    raise TypeError(f"Unsupported side type {type(side).__name__}; must be 'BUY'/'SELL' or SignalSide enum")


def simulate_replay_outcome(
    df: pd.DataFrame,
    pos: int,
    side: Union[int, str, Any],
    timeframe: str,
    pair: Optional[str],
    *,
    settings: Optional[Any] = None,
    execution_contract: Optional[Dict[str, Any]] = None,
    live_sl_tp_calculator: Optional[Any] = None,
    SignalSide: Optional[Any] = None,
    use_next_bar: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Simulate a single trade starting at candle `pos` using the exact replay execution contract.

    Args:
        df: DataFrame with OHLCV data
        pos: Index of decision bar
        side: Explicit trade side (BUY/SELL). Neutral or invalid side returns non-executable.
        timeframe: Bar timeframe (e.g. 'H1')
        pair: Currency pair or commodity symbol
        settings: Application settings object (resolved if None)
        execution_contract: Result of replay_execution_contract (resolved if None)
        live_sl_tp_calculator: Callable from replay_generator._calculate_sl_tp
        SignalSide: Enum class with LONG and SHORT attributes
        use_next_bar: Whether to fill at pos+1 open (defaults to settings.BACKTEST_USE_NEXT_BAR_OPEN)

    Returns:
        Dict containing simulation results:
        status, is_executable, entry, sl, risk, hit_result, gross_pnl_r, cost_r, net_pnl_r, is_win
    """
    if pos < 0 or pos >= len(df):
        return {
            'status': 'invalid_pos',
            'is_executable': False,
            'entry': None,
            'sl': None,
            'risk': None,
            'hit_result': 'INVALID_POS',
            'gross_pnl_r': 0.0,
            'cost_r': 0.0,
            'net_pnl_r': 0.0,
            'is_win': False,
        }

    # Resolve live calculator and SignalSide if not passed
    if live_sl_tp_calculator is None or SignalSide is None:
        try:
            from copy import copy
            from app.signals.generator import SignalSide as _SignalSide, signal_generator
            SignalSide = _SignalSide
            replay_generator = copy(signal_generator)
            if settings is not None:
                replay_generator.settings = settings
            live_sl_tp_calculator = replay_generator._calculate_sl_tp
        except Exception:
            live_sl_tp_calculator = None
            SignalSide = None

    try:
        side_str = parse_side(side, SignalSide)
    except (TypeError, ValueError) as exc:
        return {
            'status': 'rejected_ambiguous_or_invalid_side',
            'is_executable': False,
            'entry': None,
            'sl': None,
            'risk': None,
            'hit_result': 'REJECTED_SIDE',
            'gross_pnl_r': 0.0,
            'cost_r': 0.0,
            'net_pnl_r': 0.0,
            'is_win': False,
            'error': str(exc),
        }

    is_buy = (side_str == 'BUY')

    if settings is None:
        from app.config import get_settings
        settings = get_settings()

    if execution_contract is None:
        execution_contract = replay_execution_contract(settings, timeframe, pair)

    max_hold_bars = int(execution_contract['max_hold_bars'])

    # Validate horizon requirement: complete observation required
    if pos + max_hold_bars >= len(df):
        return {
            'status': 'incomplete_horizon',
            'is_executable': False,
            'entry': None,
            'sl': None,
            'risk': None,
            'hit_result': 'INCOMPLETE_HORIZON',
            'gross_pnl_r': 0.0,
            'cost_r': 0.0,
            'net_pnl_r': 0.0,
            'is_win': False,
        }

    if use_next_bar is None:
        use_next_bar = bool(getattr(settings, 'BACKTEST_USE_NEXT_BAR_OPEN', True))

    # Entry price - use NEXT BAR OPEN to mimic real execution
    if use_next_bar and (pos + 1) < len(df):
        entry = float(df['open'].iloc[pos + 1])
        sim_start_offset = 1
    else:
        entry = float(df['close'].iloc[pos])
        sim_start_offset = 1

    strategy_mode = execution_contract['strategy_mode']

    # Determine SL/TP using exact sliced history
    if live_sl_tp_calculator and SignalSide:
        side_enum = SignalSide.LONG if is_buy else SignalSide.SHORT
        history_start = max(0, pos - 260)
        signal_df = df.iloc[history_start:pos + 1].copy()
        sl_tp = live_sl_tp_calculator(signal_df, side_enum, timeframe, pair)
        signal_close = float(df['close'].iloc[pos])
        entry_shift = float(entry) - signal_close

        sl = float(sl_tp['stop_loss']) + entry_shift
        tp_levels_live = sl_tp.get('tp_levels') or []
        if len(tp_levels_live) < 3:
            raise ValueError("live SL/TP calculator returned fewer than 3 TP levels")
        tp1 = float(tp_levels_live[0]['price']) + entry_shift
        tp2 = float(tp_levels_live[1]['price']) + entry_shift
        tp3 = float(tp_levels_live[2]['price']) + entry_shift
        tp_r_multiples = [float(level.get('r', 0)) for level in tp_levels_live[:3]]
        tp_sizes = [float(level.get('size', 0)) for level in tp_levels_live[:3]]
        risk = abs(float(entry) - sl)
    else:
        # Fallback matching trainer.py exactly
        is_gold = pair and pair.upper() == 'XAUUSD'
        is_silver = pair and pair.upper() == 'XAGUSD'
        is_jpy_pair = pair and 'JPY' in pair.upper()

        if is_gold:
            atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.3, 'H4': 1.4, 'D1': 1.7}.get(timeframe, 1.3)
        elif is_silver:
            atr_mult = {'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
        elif is_jpy_pair:
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'M15': 0.6, 'M30': 0.8, 'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
            elif strategy_mode == 'HYBRID':
                atr_mult = {'M15': 0.7, 'M30': 0.9, 'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(timeframe, 1.1)
            else:
                atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(timeframe, 1.2)
        elif strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.4, 'H4': 1.8, 'D1': 2.2}.get(timeframe, 1.4)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 1.1, 'M30': 1.3, 'H1': 1.6, 'H4': 2.0, 'D1': 2.6}.get(timeframe, 1.6)
        else:
            atr_mult = {'M15': 1.2, 'M30': 1.5, 'H1': 1.8, 'H4': 2.2, 'D1': 3.0}.get(timeframe, 1.5)

        if strategy_mode == 'AGGRESSIVE':
            tp_r_multiples = [1.0, 1.5, 2.2]
            tp_sizes = [0.40, 0.35, 0.25]
        elif strategy_mode == 'HYBRID':
            tp_r_multiples = [0.9, 1.4, 2.0]
            tp_sizes = [0.40, 0.35, 0.25]
        else:
            tp_r_multiples = [0.8, 1.3, 2.0]
            tp_sizes = [0.40, 0.35, 0.25]

        atr = df['atr'].iloc[pos] if 'atr' in df.columns and not pd.isna(df['atr'].iloc[pos]) else entry * 0.001
        risk = float(atr * atr_mult)
        if is_buy:
            sl = entry - risk
            tp1 = entry + (risk * tp_r_multiples[0])
            tp2 = entry + (risk * tp_r_multiples[1])
            tp3 = entry + (risk * tp_r_multiples[2])
        else:
            sl = entry + risk
            tp1 = entry - (risk * tp_r_multiples[0])
            tp2 = entry - (risk * tp_r_multiples[1])
            tp3 = entry - (risk * tp_r_multiples[2])

    if risk <= 0:
        return {
            'status': 'unviable',
            'is_executable': False,
            'entry': entry,
            'sl': sl,
            'risk': 0.0,
            'hit_result': 'UNVIABLE',
            'gross_pnl_r': 0.0,
            'cost_r': 0.0,
            'net_pnl_r': 0.0,
            'is_win': False,
        }

    pip_val = get_pip_val(pair)
    cost_pips_total = float(execution_contract['spread_pips']) + 2.0 * float(execution_contract['slippage_pips'])
    cost_price = cost_pips_total * pip_val
    cost_r = (cost_price / risk) if risk > 0 else 0.0

    tp1_lock_r = float(execution_contract['tp1_lock_r'])
    trail_phase1_r = float(execution_contract['trail_phase1_r'])
    trail_phase2_r = float(execution_contract['trail_phase2_r'])
    trail_phase3_r = float(execution_contract['trail_phase3_r'])
    trailing_enabled = bool(execution_contract.get('trailing_enabled', True))

    current_sl = sl
    tp1_hit = False
    tp2_hit = False
    breakeven_set = False
    trade_pnl_r = 0.0
    hit_result = None
    max_favorable_price = entry

    # Forward simulation over future bars
    for future_bar in range(sim_start_offset, min(max_hold_bars + sim_start_offset, len(df) - pos)):
        future_pos = pos + future_bar
        bar_high = float(df['high'].iloc[future_pos])
        bar_low = float(df['low'].iloc[future_pos])

        if is_buy:
            max_favorable_price = max(max_favorable_price, bar_high)
            sl_hit = bar_low <= current_sl
        else:
            max_favorable_price = min(max_favorable_price, bar_low)
            sl_hit = bar_high >= current_sl

        # Conservative intrabar check: Stop loss checked first (worst-case assumption)
        if sl_hit:
            if breakeven_set:
                hit_result = 'SL_BE'
            else:
                hit_result = 'SL'
                trade_pnl_r -= 1.0
            break

        # Check TP1
        if not tp1_hit:
            if (is_buy and bar_high >= tp1) or (not is_buy and bar_low <= tp1):
                tp1_hit = True
                trade_pnl_r += tp_r_multiples[0] * tp_sizes[0]
                breakeven_set = True
                if is_buy:
                    current_sl = max(current_sl, entry + (tp1_lock_r * risk))
                else:
                    current_sl = min(current_sl, entry - (tp1_lock_r * risk))

        # Check TP2
        if tp1_hit and not tp2_hit:
            if (is_buy and bar_high >= tp2) or (not is_buy and bar_low <= tp2):
                tp2_hit = True
                trade_pnl_r += tp_r_multiples[1] * tp_sizes[1]

        # Check TP3
        if tp2_hit:
            if (is_buy and bar_high >= tp3) or (not is_buy and bar_low <= tp3):
                trade_pnl_r += tp_r_multiples[2] * tp_sizes[2]
                hit_result = 'TP3'
                break

        # Trailing stop update after breakeven
        if breakeven_set and trailing_enabled:
            trail_r = trail_phase3_r if tp2_hit else trail_phase2_r if tp1_hit else trail_phase1_r
            trailing_distance = trail_r * risk
            if is_buy:
                proposed_sl = max_favorable_price - trailing_distance
                if proposed_sl > current_sl:
                    current_sl = proposed_sl
            else:
                proposed_sl = max_favorable_price + trailing_distance
                if proposed_sl < current_sl:
                    current_sl = proposed_sl

    # Exit settlement
    if hit_result == 'TP3':
        pass
    elif hit_result in ('SL', 'SL_BE'):
        if hit_result == 'SL_BE':
            remaining_size = 1.0 - tp_sizes[0] - (tp_sizes[1] if tp2_hit else 0)
            exit_r = (current_sl - entry) / risk if is_buy else (entry - current_sl) / risk
            trade_pnl_r += exit_r * remaining_size
    else:
        hit_result = 'EXPIRED'
        final_pos = min(pos + max_hold_bars, len(df) - 1)
        final_price = float(df['close'].iloc[final_pos])
        remaining_size = 1.0 - (tp_sizes[0] if tp1_hit else 0) - (tp_sizes[1] if tp2_hit else 0)
        exit_r = (final_price - entry) / risk if is_buy else (entry - final_price) / risk
        trade_pnl_r += exit_r * remaining_size

    net_pnl_r = trade_pnl_r - cost_r
    is_win = bool(net_pnl_r > 0)

    return {
        'status': 'completed',
        'is_executable': True,
        'entry': entry,
        'sl': sl,
        'risk': risk,
        'hit_result': hit_result,
        'gross_pnl_r': trade_pnl_r,
        'cost_r': cost_r,
        'net_pnl_r': net_pnl_r,
        'is_win': is_win,
    }


def create_execution_outcome_labels(
    df: pd.DataFrame,
    pair: Optional[str] = None,
    timeframe: Optional[str] = None,
    *,
    settings: Optional[Any] = None,
    execution_contract: Optional[Dict[str, Any]] = None,
    live_sl_tp_calculator: Optional[Any] = None,
    SignalSide: Optional[Any] = None,
) -> pd.Series:
    """
    Generate direction-specific net execution outcome labels using the actual
    replay execution contract.

    Preregistered Semantics:
    - Compares BOTH hypothetical directions on the SAME causal feature row.
    - Evaluates net P&L after modeled broker costs (spread + 2x slippage).
    - If BUY net profitable and SELL not -> +1 (BUY)
    - If SELL net profitable and BUY not -> -1 (SELL)
    - If both profitable -> 0 (TIE: conservative neutral)
    - If neither profitable -> 0 (NEUTRAL)
    - Incomplete horizon tail -> np.nan (unobservable tail must NEVER be fit/eval usable)
    """
    if settings is None:
        from app.config import get_settings
        settings = get_settings()

    tf = timeframe or 'H1'
    if execution_contract is None:
        execution_contract = replay_execution_contract(settings, tf, pair)

    max_hold_bars = int(execution_contract['max_hold_bars'])
    
    # Initialize series as float so incomplete horizon tail is np.nan
    labels = pd.Series(np.nan, index=df.index, dtype=float)

    # Resolve live calculator once
    if live_sl_tp_calculator is None or SignalSide is None:
        try:
            from copy import copy
            from app.signals.generator import SignalSide as _SignalSide, signal_generator
            SignalSide = _SignalSide
            replay_generator = copy(signal_generator)
            replay_generator.settings = settings
            live_sl_tp_calculator = replay_generator._calculate_sl_tp
        except Exception:
            live_sl_tp_calculator = None
            SignalSide = None

    n_rows = len(df)
    valid_limit = n_rows - max_hold_bars

    from loguru import logger
    logger.disable('app.signals.generator')
    try:
        for i in range(max(0, valid_limit)):
            buy_res = simulate_replay_outcome(
                df, i, side='BUY', timeframe=tf, pair=pair,
                settings=settings, execution_contract=execution_contract,
                live_sl_tp_calculator=live_sl_tp_calculator, SignalSide=SignalSide
            )
            sell_res = simulate_replay_outcome(
                df, i, side='SELL', timeframe=tf, pair=pair,
                settings=settings, execution_contract=execution_contract,
                live_sl_tp_calculator=live_sl_tp_calculator, SignalSide=SignalSide
            )

            buy_win = buy_res['is_win']
            sell_win = sell_res['is_win']

            if buy_win and not sell_win:
                labels.iloc[i] = 1.0
            elif sell_win and not buy_win:
                labels.iloc[i] = -1.0
            else:
                # Both won (tie) or neither won -> 0.0 (neutral)
                labels.iloc[i] = 0.0
    finally:
        logger.enable('app.signals.generator')

    # Return series. Incomplete tail rows [valid_limit:] remain np.nan.
    return labels
