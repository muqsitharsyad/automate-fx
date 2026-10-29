"""Versioned frozen-model research qualification, not broker execution parity."""
import math


def replay_execution_contract(settings, timeframe: str, pair: str | None) -> dict:
    """Resolve the cost/exit policy once for both replay and receiving promotion."""
    if timeframe not in {'M5', 'M15', 'M30', 'H1', 'H4', 'D1'}:
        raise ValueError('Unsupported evaluation timeframe')
    strategy = str(getattr(settings, 'TP_STRATEGY', 'CONSERVATIVE')).upper()
    if strategy == 'AUTO':
        balance = float(getattr(settings, 'ACCOUNT_SIZE', 100))
        strategy = ('AGGRESSIVE' if balance < float(getattr(settings, 'AGGRESSIVE_THRESHOLD', 500))
                    else 'PRO_TRADER' if balance >= float(getattr(settings, 'PRO_TRADER_THRESHOLD', 1000))
                    else 'HYBRID')
    elif strategy not in ('AGGRESSIVE', 'HYBRID'):
        strategy = 'PRO_TRADER'
    symbol = pair.upper() if pair else None
    spread_key, spread_default = ('BACKTEST_SPREAD_PIPS_JPY', 1.8) if symbol and 'JPY' in symbol else (
        ('BACKTEST_SPREAD_PIPS_GOLD', 3.5) if symbol == 'XAUUSD' else ('BACKTEST_SPREAD_PIPS_DEFAULT', 1.5))
    lock_tf = timeframe if timeframe in ('H4', 'D1') else 'H1'
    values = {
        'spread_pips': float(getattr(settings, spread_key, spread_default)),
        'slippage_pips': float(getattr(settings, 'BACKTEST_SLIPPAGE_PIPS', .5)),
        'tp1_lock_r': float(getattr(settings, f'MT5_TP1_LOCK_R_{lock_tf}', {'H1': .3, 'H4': .4, 'D1': .5}[lock_tf])),
        'trail_phase1_r': float(getattr(settings, 'MT5_TRAIL_PHASE1_R', .2)),
        'trail_phase2_r': float(getattr(settings, 'MT5_TRAIL_PHASE2_R', .5)),
        'trail_phase3_r': float(getattr(settings, 'MT5_TRAIL_PHASE3_R', .3)),
        'atr_jpy_bonus': float(getattr(settings, 'ATR_MULT_JPY_BONUS', 1.20)),
        'atr_gold_bonus': float(getattr(settings, 'ATR_MULT_GOLD_BONUS', 1.0)),
        'jpy_rr_adjustment': float(getattr(settings, 'JPY_RR_ADJUSTMENT', .85)),
        'min_sl_gold_h1': float(getattr(settings, 'MIN_SL_DISTANCE_GOLD_H1', 6.0)),
    }
    if any(not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError('Invalid evaluation cost/exit policy')
    return {
        'version': 1, 'scope': 'static_admission_fractional_ohlc',
        'pair': symbol, 'timeframe': timeframe, 'strategy_mode': strategy,
        'max_hold_bars': {'M15': 16, 'M30': 8, 'H1': 24, 'H4': 18, 'D1': 5}.get(timeframe, 10),
        'trailing_enabled': bool(getattr(settings, 'MT5_TRAILING_STOP', True)),
        'commission_swap': 'unmodeled', 'intrabar_order': 'stop_before_targets',
        'market_admission': 'generator_adx_buffer_health_v1',
        'horizon_policy': 'complete_before_outcome_v1',
        'sl_tp_source': 'SignalGenerator._calculate_sl_tp',
        **values,
    }
