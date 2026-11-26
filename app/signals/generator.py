"""
Signal Generator Module - Generate trading signals with confidence scoring
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta, timezone
import uuid
import math
from loguru import logger

from ..config import (
    get_settings,
    get_balance_scaled_safety_limits,
    get_dynamic_daily_profit_target,
    TRADING_PAIRS,
    PAIR_NAMES,
    TIMEFRAMES,
    TIMEFRAME_WEIGHTS,
    PRIMARY_TIMEFRAME,
)
from ..schemas import (
    Signal, SignalSide, ConfidenceLevel, MarketHealth, MultiTimeframeSignal,
    IndicatorValues, TechnicalAnalysis, CandlestickPattern
)
from ..data.fetcher import data_fetcher, broker_frame_matches
from ..trade_evidence import account_scope
from ..indicators.technical import compute_all_indicators, TechnicalIndicators
from ..ml.trainer import get_trainer
from ..mode_policy import resolve_strategy_mode, get_tp_r_multiples
# Note: live_performance is imported lazily inside generate_signal() to avoid
# the circular import path: signals.generator → monitor.__init__ → monitor.monitor → signals.generator

def _bar_open_utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


def closed_signal_bars(frame, timeframe, as_of):
    """MT5 OHLC indices are UTC bar opens; features must not see forming bars."""
    index = pd.DatetimeIndex(frame.index)
    index = index.tz_localize('UTC') if index.tz is None else index.tz_convert('UTC')
    current = pd.Timestamp(as_of.astimezone(timezone.utc))
    return frame.loc[index + pd.Timedelta(TIMEFRAMES[timeframe]) <= current].copy()


# Lazy import to avoid circular dependency
def _get_mt5_trader():
    """Get MT5 trader instance (lazy import to avoid circular imports)"""
    try:
        from ..trading.mt5_trader import mt5_trader
        return mt5_trader
    except ImportError:
        return None


# Candlestick pattern descriptions
PATTERN_INFO = {
    'cdl_hammer': {'name': 'Hammer', 'type': 'bullish', 'strength': 'moderate', 'desc': 'Bullish reversal pattern at bottom'},
    'cdl_engulfing': {'name': 'Engulfing', 'type': 'both', 'strength': 'strong', 'desc': 'Strong reversal signal'},
    'cdl_morning_star': {'name': 'Morning Star', 'type': 'bullish', 'strength': 'strong', 'desc': 'Strong bullish reversal'},
    'cdl_three_white': {'name': 'Three White Soldiers', 'type': 'bullish', 'strength': 'strong', 'desc': 'Strong bullish continuation'},
    'cdl_shooting_star': {'name': 'Shooting Star', 'type': 'bearish', 'strength': 'moderate', 'desc': 'Bearish reversal at top'},
    'cdl_evening_star': {'name': 'Evening Star', 'type': 'bearish', 'strength': 'strong', 'desc': 'Strong bearish reversal'},
    'cdl_three_black': {'name': 'Three Black Crows', 'type': 'bearish', 'strength': 'strong', 'desc': 'Strong bearish continuation'},
    'cdl_hanging_man': {'name': 'Hanging Man', 'type': 'bearish', 'strength': 'moderate', 'desc': 'Bearish reversal at top'},
    'cdl_doji': {'name': 'Doji', 'type': 'neutral', 'strength': 'weak', 'desc': 'Indecision, potential reversal'},
    'cdl_marubozu': {'name': 'Marubozu', 'type': 'both', 'strength': 'strong', 'desc': 'Strong momentum candle'},
}


def _step_digits(step: float) -> int:
    """Return number of decimal places for a lot step."""
    s = f"{step:.8f}".rstrip("0")
    if "." in s:
        return len(s.split(".")[1])
    return 0


def _quantize_lot(
    ideal_lot: float,
    min_lot: float,
    step_lot: float,
    max_lot: float,
    loss_per_1_lot: float,
    risk_budget: float,
    configured_min: float = 0.0,
) -> float:
    """
    Quantize lot size down to broker grid ensuring all caps and risk budget are respected.
    Broker grid: min_lot + k * step_lot, bounded by [min_lot, max_lot].
    Final actual monetary loss (lot * loss_per_1_lot) must be <= risk_budget.
    """
    if not (math.isfinite(ideal_lot) and math.isfinite(min_lot) and math.isfinite(step_lot)
            and math.isfinite(max_lot) and math.isfinite(loss_per_1_lot) and math.isfinite(risk_budget)):
        return 0.0
    if min_lot <= 0 or step_lot <= 0 or max_lot < min_lot or loss_per_1_lot <= 0 or risk_budget <= 0:
        return 0.0

    target_lot = min(ideal_lot, max_lot)
    if target_lot < min_lot or (configured_min > 0 and target_lot < configured_min):
        return 0.0

    step_digits = _step_digits(step_lot)
    steps = math.floor((target_lot - min_lot) / step_lot)
    if steps < 0:
        return 0.0

    candidate = round(min_lot + steps * step_lot, step_digits)

    # Step down if candidate exceeds target_lot, max_lot, or risk budget
    while steps >= 0 and (candidate > target_lot or candidate > max_lot or (candidate * loss_per_1_lot) > risk_budget):
        steps -= 1
        if steps < 0:
            return 0.0
        candidate = round(min_lot + steps * step_lot, step_digits)

    if candidate < min_lot or (configured_min > 0 and candidate < configured_min):
        return 0.0

    return candidate


class SignalGenerator:
    """Generate trading signals using ML models and technical analysis"""
    
    def __init__(self):
        self.settings = get_settings()
        self._mtf_cache: Dict[str, Dict[str, int]] = {}  # Cache for MTF bias
        self._mtf_cache_time: Dict[str, datetime] = {}
        self.generation_diagnostics: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def get_generation_diagnostic(self, pair: str, timeframe: str) -> Dict[str, Any]:
        return dict(self.generation_diagnostics.get((pair, timeframe), {
            'stage': 'generation', 'reason': 'generation_no_signal'
        }))
    
    def _get_candle_maturity(self, timeframe: str, now: datetime, bar_open=None) -> float:
        """Elapsed phase on the actual broker grid, independent of host timezone."""
        try:
            if bar_open is None:
                return 0.0
            duration = pd.Timedelta(TIMEFRAMES[timeframe]).total_seconds()
            elapsed = (pd.Timestamp(now.astimezone(timezone.utc)) - _bar_open_utc(bar_open)).total_seconds()
            return max(0.0, min(1.0, elapsed / duration))
        except (KeyError, TypeError, ValueError, AttributeError):
            return 0.0
    
    def _get_higher_timeframe_bias(self, pair: str, timeframe: str) -> Dict[str, int]:
        """Get directional bias from higher timeframes
        
        Returns dict with direction bias for each timeframe:
        - 1 = bullish
        - -1 = bearish  
        - 0 = neutral/ranging
        
        Uses EMA alignment + ADX for trend detection
        """
        scope = account_scope(self.settings) or {}
        automatic = bool(getattr(self.settings, 'MT5_AUTO_TRADE', False))
        cache_key = (pair, automatic, scope.get('account_login'), scope.get('account_server'),
                     getattr(self.settings, 'MT5_TERMINAL_PATH', None))
        cache_duration = timedelta(minutes=1)
        
        # Check cache
        if cache_key in self._mtf_cache and cache_key in self._mtf_cache_time:
            if datetime.now() - self._mtf_cache_time[cache_key] < cache_duration:
                return self._mtf_cache[cache_key]
        
        bias = {}
        
        for tf in ['H1', 'H4', 'D1']:
            try:
                # Fetch data
                df = data_fetcher.fetch_ohlcv(pair, tf, limit=200)
                if automatic and not broker_frame_matches(df, self.settings):
                    bias[tf] = 0
                    continue
                df = closed_signal_bars(df, tf, datetime.now(timezone.utc))
                if df.empty or len(df) < 100:
                    bias[tf] = 0
                    continue
                
                indicators = compute_all_indicators(df)
                close = float(df['close'].iloc[-1])
                
                # Check EMA alignment
                ema_bias = 0
                if 'ema21' in indicators and 'ema50' in indicators:
                    ema21 = float(indicators['ema21'].iloc[-1])
                    ema50 = float(indicators['ema50'].iloc[-1])
                    ema200 = float(indicators['ema200'].iloc[-1]) if 'ema200' in indicators else ema50
                    
                    # Bullish: price > ema21 > ema50
                    if close > ema21 > ema50:
                        ema_bias = 1
                    # Bearish: price < ema21 < ema50
                    elif close < ema21 < ema50:
                        ema_bias = -1
                
                # Check ADX for trend strength
                adx = float(indicators['adx'].iloc[-1]) if 'adx' in indicators else 20
                is_trending = adx > 20
                
                # Only confirm bias if trending
                if is_trending:
                    bias[tf] = ema_bias
                else:
                    bias[tf] = 0  # Ranging market = no bias
                    
            except Exception as e:
                logger.debug(f"Error getting {tf} bias for {pair}: {e}")
                bias[tf] = 0
        
        if (account_scope(self.settings) != (scope or None)
                or bool(getattr(self.settings, 'MT5_AUTO_TRADE', False)) != automatic):
            return {tf: 0 for tf in ['H1', 'H4', 'D1']}

        # Cache result
        self._mtf_cache[cache_key] = bias
        self._mtf_cache_time[cache_key] = datetime.now()
        
        return bias
    
    def _check_mtf_confluence(self, pair: str, current_tf: str, direction: int) -> Tuple[bool, str]:
        """Check if current signal agrees with higher timeframes
        
        Args:
            pair: Trading pair
            current_tf: Current timeframe of signal  
            direction: Signal direction (1=LONG, -1=SHORT)
        
        Returns:
            Tuple of (is_confirmed, reason_string)
        """
        if not getattr(self.settings, 'ENABLE_MTF_CONFLUENCE', True):
            return True, "MTF confluence disabled"
        
        min_agreement = getattr(self.settings, 'MTF_MIN_AGREEMENT', 1)
        bias = self._get_higher_timeframe_bias(pair, current_tf)
        
        # Count agreements - ignore neutral/none (they have no opinion)
        agreements = 0
        total_with_opinion = 0
        tf_details = []
        
        for tf, tf_bias in bias.items():
            if tf == current_tf:
                continue  # A signal cannot corroborate itself.
            if tf_bias == direction:
                agreements += 1
                total_with_opinion += 1
                tf_details.append(f"{tf}:✓")
            elif tf_bias == 0:
                tf_details.append(f"{tf}:—")  # Neutral - excluded from count
            else:
                total_with_opinion += 1
                tf_details.append(f"{tf}:✗")
        
        detail_str = " ".join(tf_details)
        
        # Require configured independent confirmations and a strict majority.
        needed = max(1, int(min_agreement), total_with_opinion // 2 + 1)
        
        if agreements >= needed:
            return True, f"MTF OK ({agreements}/{total_with_opinion} agree): {detail_str}"
        else:
            return False, f"MTF FAIL ({agreements}/{total_with_opinion} need {needed}): {detail_str}"
    
    def _get_timeframe_params(self, timeframe: str) -> Dict[str, Any]:
        """Get timeframe-specific parameters for signal generation
        
        Optimized for balance between signal frequency and accuracy:
        - ADX threshold lowered to catch more trends (main cause of low signals)
        - Market health as soft filter
        - Confidence uses .env MIN_CONFIDENCE as base (high = fewer but better signals)
        """
        # Use MIN_CONFIDENCE from .env as the base (user controlled)
        base_confidence = self.settings.MIN_CONFIDENCE  # From .env (default 0.70)
        max_confidence = getattr(self.settings, 'MAX_CONFIDENCE', 1.0)  # Sweet-spot upper cap

        params = {
            'M5': {
                'min_confidence': max(base_confidence + 0.05, 0.65),
                'max_confidence': max_confidence,
                'min_adx': 12,
                'min_market_health': 40,
                'max_hold_candles': 24,
                'min_realistic_wr': 48,
            },
            'M15': {
                'min_confidence': base_confidence,
                'max_confidence': max_confidence,
                'min_adx': 11,
                'min_market_health': 38,
                'max_hold_candles': 24,
                'min_realistic_wr': 46,
            },
            'M30': {
                'min_confidence': base_confidence,
                'max_confidence': max_confidence,
                'min_adx': 11,
                'min_market_health': 37,
                'max_hold_candles': 20,
                'min_realistic_wr': 46,
            },
            'H1': {
                'min_confidence': base_confidence,  # From .env
                'max_confidence': max_confidence,
                'min_adx': 10,           # Relaxed from 12 - catch more trends
                'min_market_health': 35, # Lowered - use as soft filter
                'max_hold_candles': 24,  # 24 hours
                'min_realistic_wr': 45,  # Trust model if > 45% WR
            },
            'H4': {
                'min_confidence': base_confidence,  # From .env
                'max_confidence': max_confidence,
                'min_adx': 12,           # Lowered from 15 - catch semi-ranging
                'min_market_health': 35, # Lowered from 45
                'max_hold_candles': 18,  # 72 hours (18 x 4h)
                'min_realistic_wr': 45,
            },
            'D1': {
                'min_confidence': max(base_confidence - 0.05, 0.60),  # Slightly lower for D1
                'max_confidence': max_confidence,
                'min_adx': 8,            # Relaxed from 10 - daily often ranges
                'min_market_health': 30, # Lowered - D1 more reliable
                'max_hold_candles': 5,   # 5 days
                'min_realistic_wr': 45,
            }
        }
        return params.get(timeframe, params['H1'])
    
    @staticmethod
    def _market_admission_wait(adx, health_score, timeframe, params):
        """Final directional WAIT policy, including the live ADX buffer branch."""
        if adx < params['min_adx'] and timeframe != 'D1':
            return 'adx' if adx < params['min_adx'] - 5 else None
        if health_score < params['min_market_health'] - 10:
            return 'market_health'
        return None

    def _compute_market_health(self, df: pd.DataFrame, indicators=None) -> MarketHealth:
        """Compute market health score"""
        if df.empty or len(df) < 50:
            return MarketHealth(
                score=0,
                trend_strength=0,
                volatility="unknown",
                momentum="neutral",
                recommendation="Insufficient data"
            )
        
        if indicators is None:
            indicators = compute_all_indicators(df)
        
        score = 50  # Base score
        
        # Trend strength from ADX
        adx = float(indicators['adx'].iloc[-1]) if 'adx' in indicators else 25
        trend_strength = min(adx / 50, 1.0)
        
        if adx > 25:
            score += 10
        elif adx < 20:
            score -= 5
        
        # RSI - not overbought/oversold
        rsi = float(indicators['rsi14'].iloc[-1]) if 'rsi14' in indicators else 50
        if 30 <= rsi <= 70:
            score += 10
        elif rsi < 20 or rsi > 80:
            score -= 10
        
        # Volatility - check if normal
        atr = indicators['atr14'].iloc[-1] if 'atr14' in indicators else 0
        atr_mean = indicators['atr14'].rolling(50).mean().iloc[-1] if 'atr14' in indicators else atr
        
        if atr > atr_mean * 1.5:
            volatility = "high"
            score -= 5
        elif atr < atr_mean * 0.5:
            volatility = "low"
            score += 5
        else:
            volatility = "normal"
            score += 10
        
        # MACD momentum
        macd_hist = float(indicators['macd_hist'].iloc[-1]) if 'macd_hist' in indicators else 0
        macd_prev = float(indicators['macd_hist'].iloc[-2]) if 'macd_hist' in indicators else 0
        
        if macd_hist > 0 and macd_hist > macd_prev:
            momentum = "bullish"
            score += 5
        elif macd_hist < 0 and macd_hist < macd_prev:
            momentum = "bearish"
            score += 5
        else:
            momentum = "neutral"
        
        # EMA alignment
        if 'ema21' in indicators and 'ema50' in indicators:
            ema21 = float(indicators['ema21'].iloc[-1])
            ema50 = float(indicators['ema50'].iloc[-1])
            close = float(df['close'].iloc[-1])
            
            if close > ema21 > ema50:  # Bullish alignment
                score += 10
            elif close < ema21 < ema50:  # Bearish alignment
                score += 10
        
        score = max(0, min(100, score))
        
        if score >= 70:
            recommendation = "Good conditions for trading"
        elif score >= 50:
            recommendation = "Moderate conditions, proceed with caution"
        else:
            recommendation = "Poor conditions, avoid trading"
        
        return MarketHealth(
            score=score,
            trend_strength=trend_strength,
            volatility=volatility,
            momentum=momentum,
            recommendation=recommendation
        )
    
    def _calculate_sl_tp(self, df: pd.DataFrame, side: SignalSide, timeframe: str, pair: str = None) -> Dict[str, Any]:
        """Calculate stop loss and take profit levels based on TP_STRATEGY setting"""
        if side == SignalSide.NONE or side == SignalSide.WAIT:
            return {'stop_loss': None, 'take_profit': None, 'tp_levels': []}
        
        close = float(df['close'].iloc[-1])
        indicators = compute_all_indicators(df)
        atr = float(indicators['atr14'].iloc[-1]) if 'atr14' in indicators else close * 0.001
        
        # ====== PAIR TYPE DETECTION ======
        is_jpy_pair = pair and 'JPY' in pair.upper()
        is_gold = pair and 'XAU' in pair.upper()
        is_silver = pair and 'XAG' in pair.upper()
        
        # Get TP strategy - AUTO mode adapts based on balance
        strategy_mode = resolve_strategy_mode(self.settings)
        if getattr(self.settings, 'TP_STRATEGY', 'CONSERVATIVE').upper() == 'AUTO':
            account_size = getattr(self.settings, 'ACCOUNT_SIZE', 0)
            aggressive_threshold = getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500)
            pro_trader_threshold = getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000)
            if account_size < aggressive_threshold:
                logger.debug(f"AUTO mode: AGGRESSIVE (balance ${account_size:.0f} < ${aggressive_threshold})")
            elif account_size >= pro_trader_threshold:
                logger.debug(f"AUTO mode: PRO TRADER (balance ${account_size:.0f} >= ${pro_trader_threshold})")
            else:
                logger.debug(f"AUTO mode: HYBRID (balance ${account_size:.0f}, between thresholds)")

        # ====== MAXIMUM SL LIMITS (adaptive based on strategy mode) ======
        # AGGRESSIVE: tighter SL for quick trades
        # HYBRID: moderate SL
        # PRO_TRADER: wider SL for swing trading
        
        if is_jpy_pair:
            # JPY pairs: 0.01 = 1 pip - tightened SL caps for better RR
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 0.15, 'M30': 0.25, 'H1': 0.40, 'H4': 0.60, 'D1': 0.90}.get(timeframe, 0.40)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 0.20, 'M30': 0.30, 'H1': 0.50, 'H4': 0.80, 'D1': 1.10}.get(timeframe, 0.50)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 0.25, 'M30': 0.40, 'H1': 0.60, 'H4': 1.00, 'D1': 1.80}.get(timeframe, 0.60)
                
        elif is_gold:
            # Gold: $1 = 1 point — H1 caps widened to match increased atr_mult
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 4.0, 'M30': 6.0, 'H1': 12.0, 'H4': 15.0, 'D1': 22.0}.get(timeframe, 12.0)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 5.0, 'M30': 7.0, 'H1': 14.0, 'H4': 18.0, 'D1': 30.0}.get(timeframe, 14.0)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 6.0, 'M30': 9.0, 'H1': 16.0, 'H4': 22.0, 'D1': 38.0}.get(timeframe, 16.0)
                
        elif is_silver:
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'H1': 0.15, 'H4': 0.25, 'D1': 0.40}.get(timeframe, 0.15)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'H1': 0.20, 'H4': 0.30, 'D1': 0.50}.get(timeframe, 0.20)
            else:  # PRO_TRADER
                max_sl_distance = {'H1': 0.25, 'H4': 0.40, 'D1': 0.60}.get(timeframe, 0.25)
                
        else:
            # Regular pairs (EURUSD, GBPUSD, etc): 0.0001 = 1 pip - tightened SL caps
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 0.0012, 'M30': 0.0018, 'H1': 0.0025, 'H4': 0.0040, 'D1': 0.0065}.get(timeframe, 0.0025)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 0.0015, 'M30': 0.0022, 'H1': 0.0032, 'H4': 0.0050, 'D1': 0.0080}.get(timeframe, 0.0032)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 0.0018, 'M30': 0.0025, 'H1': 0.0040, 'H4': 0.0065, 'D1': 0.0095}.get(timeframe, 0.0040)
        
        # ====== MINIMUM SL FLOOR (prevent too-tight SL that gets swept by noise) ======
        # Applied to ALL pairs uniformly (same structure as max_sl_distance).
        # Higher TF needs wider min SL because each candle = larger range.
        if is_jpy_pair:
            # JPY: 0.01 = 1 pip
            min_sl_distance = {'M15': 0.08, 'M30': 0.12, 'H1': 0.20, 'H4': 0.50, 'D1': 1.50}.get(timeframe, 0.20)
        elif is_gold:
            # Gold: $1 = 1 point
            min_sl_distance = {'M15': 1.5, 'M30': 2.5, 'H1': 5.0, 'H4': 8.0, 'D1': 15.0}.get(timeframe, 5.0)
        elif is_silver:
            min_sl_distance = {'H1': 0.05, 'H4': 0.10, 'D1': 0.20}.get(timeframe, 0.05)
        else:
            # Regular pairs: 0.0001 = 1 pip
            min_sl_distance = {'M15': 0.0008, 'M30': 0.0012, 'H1': 0.0018, 'H4': 0.0035, 'D1': 0.0060}.get(timeframe, 0.0018)
        
        # ====== PAIR-SPECIFIC ATR MULTIPLIERS & RR RATIOS ======
        # Adaptive bonuses from config (tuned from live trading data analysis)
        _atr_jpy_bonus = getattr(self.settings, 'ATR_MULT_JPY_BONUS', 1.20)
        _atr_gold_bonus = getattr(self.settings, 'ATR_MULT_GOLD_BONUS', 1.0)
        _jpy_rr_adj = getattr(self.settings, 'JPY_RR_ADJUSTMENT', 0.85)
        _min_sl_gold_h1 = getattr(self.settings, 'MIN_SL_DISTANCE_GOLD_H1', 6.0)

        # Override min_sl_distance for Gold H1 from config
        if is_gold and timeframe == 'H1':
            min_sl_distance = _min_sl_gold_h1

        if is_gold:
            # Gold: ATR multipliers based on strategy mode
            # H1 widened (was 1.0/1.1/1.2) to prevent premature SL sweep from intraday spikes
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.3, 'H4': 1.4, 'D1': 1.7}.get(timeframe, 1.3)
                rr_ratio = 1.3
            elif strategy_mode == 'HYBRID':
                atr_mult = {'M15': 0.9, 'M30': 1.1, 'H1': 1.4, 'H4': 1.6, 'D1': 2.0}.get(timeframe, 1.4)
                rr_ratio = 1.5
            else:  # PRO_TRADER
                atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.5, 'H4': 1.8, 'D1': 2.2}.get(timeframe, 1.5)
                rr_ratio = 1.8
            lookback = {'M15': 10, 'M30': 12, 'H1': 18, 'H4': 22, 'D1': 28}.get(timeframe, 18)

            # Apply gold ATR bonus (configurable, default 1.0 = no change)
            if _atr_gold_bonus != 1.0:
                atr_mult *= _atr_gold_bonus
                logger.debug(f"📐 {pair} {timeframe}: applying {_atr_gold_bonus}x ATR bonus for Gold")

        elif is_silver:
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
                rr_ratio = 1.3
            elif strategy_mode == 'HYBRID':
                atr_mult = {'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(timeframe, 1.1)
                rr_ratio = 1.5
            else:  # PRO_TRADER
                atr_mult = {'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(timeframe, 1.2)
                rr_ratio = 1.8
            lookback = 15

        elif is_jpy_pair:
            # ====== JPY PAIRS: Adaptive multipliers ======
            # Live data shows JPY pairs losing money due to noise stops.
            # Base multipliers are increased by ATR_MULT_JPY_BONUS (default +20%)
            # to give wider SL breathing room. RR is reduced by JPY_RR_ADJUSTMENT
            # (default 85%) to keep TP hit rate high with the wider SL.
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {
                    'M15': 0.6,
                    'M30': 0.8,
                    'H1': 1.0,
                    'H4': 1.2,
                    'D1': 1.5
                }.get(timeframe, 1.0)
                rr_ratio = {'M15': 1.0, 'M30': 1.0, 'H1': 1.3, 'H4': 1.3, 'D1': 1.3}.get(timeframe, 1.3)
                # AGGRESSIVE: +15% ATR bonus (slightly less than full bonus for tighter trades)
                _jpy_mode_bonus = 1.0 + (_atr_jpy_bonus - 1.0) * 0.75  # 75% of bonus → ~1.15
            elif strategy_mode == 'HYBRID':
                atr_mult = {
                    'M15': 0.7,
                    'M30': 0.9,
                    'H1': 1.1,
                    'H4': 1.4,
                    'D1': 1.8
                }.get(timeframe, 1.1)
                rr_ratio = {'M15': 1.2, 'M30': 1.3, 'H1': 1.6, 'H4': 1.6, 'D1': 1.6}.get(timeframe, 1.6)
                # HYBRID: full ATR bonus (1.20x)
                _jpy_mode_bonus = _atr_jpy_bonus
            else:  # PRO_TRADER
                atr_mult = {
                    'M15': 0.8,
                    'M30': 1.0,
                    'H1': 1.2,
                    'H4': 1.5,
                    'D1': 2.0
                }.get(timeframe, 1.2)
                rr_ratio = {'M15': 1.5, 'M30': 1.5, 'H1': 2.0, 'H4': 2.0, 'D1': 2.0}.get(timeframe, 2.0)
                # PRO_TRADER: +25% ATR bonus (widest SL for swing trades)
                _jpy_mode_bonus = 1.0 + (_atr_jpy_bonus - 1.0) * 1.25  # 125% of bonus → ~1.25

            # Apply JPY ATR bonus
            atr_mult *= _jpy_mode_bonus

            # Apply JPY RR adjustment (reduce RR to keep TP closer with wider SL)
            if isinstance(rr_ratio, dict):
                rr_ratio = {k: v * _jpy_rr_adj for k, v in rr_ratio.items()}
            else:
                rr_ratio *= _jpy_rr_adj

            # Also increase max_sl_distance for JPY by 15% to accommodate wider ATR
            max_sl_distance *= 1.15

            logger.info(f"📐 {pair} {timeframe} [{strategy_mode}]: applying {_jpy_mode_bonus:.2f}x ATR bonus for JPY pair (RR adj: {_jpy_rr_adj})")

            lookback = {'M15': 10, 'M30': 12, 'H1': 15, 'H4': 18, 'D1': 20}.get(timeframe, 15)

        elif strategy_mode == 'AGGRESSIVE':
            # ====== AGGRESSIVE MODE: Higher RR for small accounts ======
            # Best for: < $500 accounts, quick compound, high win rate
            # RR raised from 1.3 → 1.5 (H1), 1.6 (H4/D1) so each win
            # genuinely outweighs each loss when SL is hit.
            atr_mult = {
                'M15': 1.0,
                'M30': 1.2,
                'H1': 1.4,
                'H4': 1.8,
                'D1': 2.2
            }.get(timeframe, 1.4)

            rr_ratio = {
                'M15': 1.2,
                'M30': 1.3,
                'H1': 1.5,
                'H4': 1.6,
                'D1': 1.6
            }.get(timeframe, 1.5)

            lookback = {
                'M15': 10,
                'M30': 12,
                'H1': 15,
                'H4': 20,
                'D1': 25
            }.get(timeframe, 15)

        elif strategy_mode == 'HYBRID':
            # ====== HYBRID MODE: Balanced approach ======
            # Best for: $500-$1000, balance between growth and protection
            # Tighter RR for higher TP hit rate
            atr_mult = {
                'M15': 1.1,
                'M30': 1.3,
                'H1': 1.6,   # Between 1.4 (aggressive) and 1.8 (pro)
                'H4': 2.0,   # Between 1.8 (aggressive) and 2.2 (pro)
                'D1': 2.6    # Between 2.2 (aggressive) and 3.0 (pro)
            }.get(timeframe, 1.6)

            rr_ratio = {
                'M15': 1.2,
                'M30': 1.3,
                'H1': 1.6,
                'H4': 1.6,
                'D1': 1.6
            }.get(timeframe, 1.6)

            lookback = {
                'M15': 12,
                'M30': 14,
                'H1': 18,    # Between 15 (aggressive) and 20 (pro)
                'H4': 22,
                'D1': 28
            }.get(timeframe, 18)

        else:
            # ====== PRO TRADER MODE: Balanced TP ======
            # Best for: > $1000 accounts, patient swing trading
            # Tighter RR for higher TP hit rate while still capturing swings
            atr_mult = {
                'M15': 1.2,
                'M30': 1.5,
                'H1': 1.8,
                'H4': 2.2,
                'D1': 3.0
            }.get(timeframe, 1.5)

            rr_ratio = {
                'M15': 1.5,
                'M30': 1.5,
                'H1': 2.0,
                'H4': 2.0,
                'D1': 2.0
            }.get(timeframe, 2.0)

            lookback = {
                'M15': 15,
                'M30': 15,
                'H1': 20,
                'H4': 25,
                'D1': 30
            }.get(timeframe, 20)
        
        # ====== VALIDATE MIN/MAX SL CONSISTENCY ======
        # Prevent anomaly where min_sl > max_sl (e.g. JPY D1 PRO_TRADER before fix)
        if min_sl_distance > max_sl_distance:
            logger.warning(f"⚠️ {pair} {timeframe}: min_sl ({min_sl_distance}) > max_sl ({max_sl_distance}), using min as max")
            max_sl_distance = min_sl_distance * 1.2

        recent_low = float(df['low'].iloc[-lookback:].min())
        recent_high = float(df['high'].iloc[-lookback:].max())

        # rr_ratio already set per-pair above - don't override here
        
        if side == SignalSide.LONG:
            # SL below recent swing low or ATR-based
            sl_atr = close - (atr * atr_mult)
            sl_swing = recent_low - (atr * 0.5)
            stop_loss = max(sl_atr, sl_swing)
            
            # ====== CAP SL DISTANCE ======
            # Prevent excessively wide SL
            sl_distance = close - stop_loss
            if sl_distance > max_sl_distance:
                logger.info(f"⚠️ SL too wide for {pair}: {sl_distance:.5f} -> capped to {max_sl_distance:.5f}")
                stop_loss = close - max_sl_distance
                sl_distance = max_sl_distance
            
            # ====== ENFORCE MIN SL DISTANCE ======
            # Prevent too-tight SL that gets swept by normal market noise
            if sl_distance < min_sl_distance:
                logger.info(f"⚠️ SL too tight for {pair} {timeframe}: {sl_distance:.5f} -> widened to {min_sl_distance:.5f}")
                stop_loss = close - min_sl_distance
                sl_distance = min_sl_distance
            
            risk = close - stop_loss
            take_profit = close + (risk * rr_ratio)

            # ===== Adaptive TP R-multiples based on strategy mode ======
            # Key fix for small accounts: TP1 at 1.0R (not 0.8R) ensures
            # minimum win = 1R even if stopped at BE after TP1.
            # This reverses the negative R:R ratio problem.
            tp_r = get_tp_r_multiples(strategy_mode)

            tp_levels = [
                {'r': tp_r[0], 'price': close + (risk * tp_r[0]), 'size': 0.40},
                {'r': tp_r[1], 'price': close + (risk * tp_r[1]), 'size': 0.35},
                {'r': tp_r[2], 'price': close + (risk * tp_r[2]), 'size': 0.25}
            ]
        else:  # SHORT
            sl_atr = close + (atr * atr_mult)
            sl_swing = recent_high + (atr * 0.5)
            stop_loss = min(sl_atr, sl_swing)
            
            # ====== CAP SL DISTANCE ======
            # Prevent excessively wide SL
            sl_distance = stop_loss - close
            if sl_distance > max_sl_distance:
                logger.info(f"⚠️ SL too wide for {pair}: {sl_distance:.5f} -> capped to {max_sl_distance:.5f}")
                stop_loss = close + max_sl_distance
                sl_distance = max_sl_distance
            
            # ====== ENFORCE MIN SL DISTANCE ======
            # Prevent too-tight SL that gets swept by normal market noise
            if sl_distance < min_sl_distance:
                logger.info(f"⚠️ SL too tight for {pair} {timeframe}: {sl_distance:.5f} -> widened to {min_sl_distance:.5f}")
                stop_loss = close + min_sl_distance
                sl_distance = min_sl_distance
            
            risk = stop_loss - close
            take_profit = close - (risk * rr_ratio)

            # ===== Adaptive TP R-multiples based on strategy mode ======
            # Key fix for small accounts: TP1 at 1.0R (not 0.8R) ensures
            # minimum win = 1R even if stopped at BE after TP1.
            # This reverses the negative R:R ratio problem.
            tp_r = get_tp_r_multiples(strategy_mode)

            tp_levels = [
                {'r': tp_r[0], 'price': close - (risk * tp_r[0]), 'size': 0.40},
                {'r': tp_r[1], 'price': close - (risk * tp_r[1]), 'size': 0.35},
                {'r': tp_r[2], 'price': close - (risk * tp_r[2]), 'size': 0.25}
            ]
        
        # Log SL/TP calculation for debugging
        if is_jpy_pair:
            sl_pips = abs(close - stop_loss) * 100  # JPY: 0.01 = 1 pip
            tp_pips = abs(close - take_profit) * 100
        elif is_gold:
            sl_pips = abs(close - stop_loss) * 10  # Gold: 0.1 = 1 pip
            tp_pips = abs(close - take_profit) * 10
        else:
            sl_pips = abs(close - stop_loss) * 10000  # Regular: 0.0001 = 1 pip
            tp_pips = abs(close - take_profit) * 10000
        
        logger.debug(f"📐 {pair} {timeframe} [{strategy_mode}]: SL={sl_pips:.1f}pips, TP={tp_pips:.1f}pips, RR=1:{rr_ratio}")
        
        return {
            'stop_loss': round(stop_loss, 5),
            'take_profit': round(take_profit, 5),
            'tp_levels': tp_levels,
            'risk_pips': abs(close - stop_loss),
            'strategy_mode': strategy_mode
        }
    
    def _calculate_position_size(
        self,
        entry: float,
        stop_loss: float,
        pair: str,
        confidence: Optional[float] = None,
        is_probationary: bool = False,
        live_perf_multiplier: float = 1.0,
        is_buy: Optional[bool] = None,
    ) -> float:
        """Calculate position size based on risk and broker monetary loss."""
        if stop_loss is None or entry is None:
            return 0.0

        try:
            entry = float(entry)
            stop_loss = float(stop_loss)
        except (ValueError, TypeError):
            return 0.0

        if not (math.isfinite(entry) and math.isfinite(stop_loss)):
            return 0.0
        if entry <= 0 or stop_loss <= 0:
            return 0.0

        distance = abs(entry - stop_loss)
        if not math.isfinite(distance) or distance <= 0:
            return 0.0

        if is_buy is None:
            is_buy = entry > stop_loss
        order_type = 0 if is_buy else 1

        mt5_trader = _get_mt5_trader()
        if not mt5_trader or not getattr(mt5_trader, 'connected', False):
            logger.warning(f"[{pair}] Broker connection unavailable for monetary risk calculation — failing closed")
            return 0.0

        is_cent = bool(getattr(self.settings, 'MT5_CENT_ACCOUNT', False))

        try:
            mt5_balance = mt5_trader.get_account_balance()
        except Exception as exc:
            logger.warning(f"[{pair}] Failed getting account balance from broker: {exc} — failing closed")
            return 0.0

        if mt5_balance is None or not math.isfinite(mt5_balance) or mt5_balance <= 0:
            logger.warning(
                f"[{pair}] Connected broker returned invalid/non-finite balance ({mt5_balance}) — cannot authorize trading"
            )
            return 0.0

        account_size = float(mt5_balance) / 100.0 if is_cent else float(mt5_balance)

        try:
            symbol_info = mt5_trader._get_symbol_info(pair) if hasattr(mt5_trader, '_get_symbol_info') else None
        except Exception as exc:
            logger.warning(f"[{pair}] Failed getting symbol info from broker: {exc} — failing closed")
            return 0.0

        if symbol_info is None:
            logger.warning(f"[{pair}] Symbol info unavailable from broker — failing closed")
            return 0.0

        min_lot = getattr(symbol_info, 'volume_min', None)
        step_lot = getattr(symbol_info, 'volume_step', None)
        max_lot_broker = getattr(symbol_info, 'volume_max', None)

        try:
            min_lot = float(min_lot)
            step_lot = float(step_lot)
            max_lot_broker = float(max_lot_broker)
        except (ValueError, TypeError):
            logger.warning(f"[{pair}] Non-numeric broker volume grid ({min_lot=}, {step_lot=}, {max_lot_broker=}) — failing closed")
            return 0.0

        if (not math.isfinite(min_lot) or not math.isfinite(step_lot) or not math.isfinite(max_lot_broker) or
            min_lot <= 0 or step_lot <= 0 or max_lot_broker < min_lot):
            logger.warning(f"[{pair}] Broker symbol grid invalid/inconsistent ({min_lot=}, {step_lot=}, {max_lot_broker=}) — failing closed")
            return 0.0

        base_risk = getattr(self.settings, 'RISK_PER_TRADE', 0.01)
        try:
            base_risk = float(base_risk)
        except (ValueError, TypeError):
            return 0.0
        if not math.isfinite(base_risk) or base_risk <= 0:
            return 0.0

        # Strategy mode
        tp_strategy = getattr(self.settings, 'TP_STRATEGY', 'CONSERVATIVE')
        tp_strategy = str(tp_strategy).upper() if tp_strategy else 'PRO_TRADER'

        if tp_strategy == 'AUTO':
            aggressive_threshold = float(getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500) or 500)
            pro_trader_threshold = float(getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000) or 1000)
            if account_size < aggressive_threshold:
                strategy_mode = 'AGGRESSIVE'
            elif account_size >= pro_trader_threshold:
                strategy_mode = 'PRO_TRADER'
            else:
                strategy_mode = 'HYBRID'
        elif tp_strategy == 'AGGRESSIVE':
            strategy_mode = 'AGGRESSIVE'
        elif tp_strategy == 'HYBRID':
            strategy_mode = 'HYBRID'
        else:
            strategy_mode = 'PRO_TRADER'

        if strategy_mode == 'AGGRESSIVE':
            risk_per_trade = max(base_risk, 0.03)
        elif strategy_mode == 'HYBRID':
            risk_per_trade = max(base_risk, 0.015)
        else:
            risk_per_trade = min(base_risk, 0.01)

        if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
            safety_cap = float(get_balance_scaled_safety_limits(account_size)['max_risk_per_trade'])
            if risk_per_trade > safety_cap:
                logger.info(f"[{pair}] Real safety mode: risk capped {risk_per_trade:.2%} -> {safety_cap:.2%}")
            risk_per_trade = min(risk_per_trade, safety_cap)

        confidence_mult = 1.0
        if confidence is not None:
            try:
                confidence = float(confidence)
            except (ValueError, TypeError):
                return 0.0
            if not math.isfinite(confidence) or confidence < 0:
                return 0.0
            sweet_min = getattr(self.settings, 'LOT_SWEET_SPOT_MIN', 0.75)
            sweet_max = getattr(self.settings, 'LOT_SWEET_SPOT_MAX', 0.80)
            sweet_mult = getattr(self.settings, 'LOT_SWEET_SPOT_MULTIPLIER', 1.5)
            low_mult = getattr(self.settings, 'LOT_LOW_CONFIDENCE_MULTIPLIER', 0.7)
            if sweet_min <= confidence <= sweet_max:
                confidence_mult = float(sweet_mult)
            elif confidence < sweet_min:
                confidence_mult = float(low_mult)

        prob_mult = 1.0
        if is_probationary:
            prob_mult = float(getattr(self.settings, 'PROBATIONARY_LOT_MULTIPLIER', 0.5))

        live_mult = 1.0
        if live_perf_multiplier is not None:
            try:
                live_perf_multiplier = float(live_perf_multiplier)
            except (ValueError, TypeError):
                return 0.0
            if not math.isfinite(live_perf_multiplier) or live_perf_multiplier <= 0:
                logger.warning(f"[{pair}] Live performance multiplier is 0 or non-positive — skipping trade")
                return 0.0
            live_mult = live_perf_multiplier

        post_target_mult = 1.0
        target_action = str(getattr(self.settings, 'DAILY_TARGET_ACTION', 'PROTECT')).upper()
        if target_action == 'PROTECT':
            try:
                today_pnl = mt5_trader.get_today_pnl()
                target = get_dynamic_daily_profit_target(account_size)
                if target > 0 and today_pnl >= target:
                    post_target_mult = float(getattr(self.settings, 'POST_TARGET_RISK_MULTIPLIER', 0.5))
            except Exception as exc:
                logger.debug(f"[{pair}] Could not evaluate post-target risk multiplier: {exc}")

        for m in (confidence_mult, prob_mult, live_mult, post_target_mult):
            if not math.isfinite(m) or m <= 0:
                return 0.0

        risk_amount = account_size * risk_per_trade * confidence_mult * prob_mult * live_mult * post_target_mult
        if not math.isfinite(risk_amount) or risk_amount <= 0:
            return 0.0

        # The trader enforces this hard monetary cap when safety mode is active.
        # Do not offer a broker-minimum lot that it must reject.
        hard_risk_fraction = base_risk
        if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
            hard_risk_fraction = min(
                hard_risk_fraction,
                float(get_balance_scaled_safety_limits(account_size)['max_risk_per_trade']),
            )
        hard_risk_amount = account_size * hard_risk_fraction
        if not math.isfinite(hard_risk_amount) or hard_risk_amount <= 0:
            return 0.0
        base_risk_budget = min(account_size * risk_per_trade, hard_risk_amount)
        risk_amount = min(risk_amount, hard_risk_amount)

        # Loss per 1.0 lot via broker abstraction
        estimate_fn = getattr(mt5_trader, 'estimate_stop_loss_risk', None) or getattr(mt5_trader, '_estimate_stop_loss_risk', None)
        if estimate_fn is None:
            logger.warning(f"[{pair}] Trader missing stop loss risk helper — failing closed")
            return 0.0

        try:
            loss_per_1_lot = estimate_fn(pair, order_type, 1.0, entry, stop_loss)
        except Exception as exc:
            logger.warning(f"[{pair}] Exception evaluating stop loss risk: {exc} — failing closed")
            return 0.0

        if loss_per_1_lot is None or not math.isfinite(loss_per_1_lot) or loss_per_1_lot <= 0:
            logger.warning(
                f"[{pair}] Broker monetary risk unavailable or non-finite ({loss_per_1_lot}) — failing closed"
            )
            return 0.0

        step_digits = _step_digits(step_lot)

        # Honor explicit fixed-lot mode with full monetary and grid safety
        if not getattr(self.settings, 'ENABLE_DYNAMIC_LOT_SIZING', True):
            fixed_lot = getattr(self.settings, 'MT5_LOT_SIZE', 0.01)
            try:
                fixed_lot = float(fixed_lot)
            except (ValueError, TypeError):
                logger.warning(f"[{pair}] Fixed MT5_LOT_SIZE non-numeric — failing closed")
                return 0.0
            if not math.isfinite(fixed_lot) or fixed_lot <= 0:
                logger.warning(f"[{pair}] Fixed MT5_LOT_SIZE non-positive ({fixed_lot}) — failing closed")
                return 0.0

            if fixed_lot < min_lot or fixed_lot > max_lot_broker:
                logger.warning(f"[{pair}] Fixed lot {fixed_lot} outside broker limits [{min_lot}, {max_lot_broker}] — failing closed")
                return 0.0

            steps = round((fixed_lot - min_lot) / step_lot)
            grid_lot = round(min_lot + steps * step_lot, step_digits)
            if abs(fixed_lot - grid_lot) > 1e-6:
                logger.warning(f"[{pair}] Fixed lot {fixed_lot} not on broker step {step_lot} — failing closed")
                return 0.0

            fixed_loss = fixed_lot * loss_per_1_lot
            if fixed_loss > risk_amount:
                logger.warning(f"[{pair}] Fixed lot {fixed_lot} risks ${fixed_loss:.2f} > budget ${risk_amount:.2f} — rejecting")
                return 0.0

            logger.info(f"[{pair}] Fixed lot {fixed_lot:.2f} verified against risk budget ${risk_amount:.2f}")
            return round(fixed_lot, step_digits)

        ideal_lot = risk_amount / loss_per_1_lot
        if not math.isfinite(ideal_lot) or ideal_lot <= 0:
            return 0.0

        # Safety caps based on account size and cent vs standard
        if is_cent:
            if account_size < 500:
                max_lot_safety = 10.0
            elif account_size < 1000:
                max_lot_safety = 50.0
            elif account_size < 5000:
                max_lot_safety = 100.0
            else:
                max_lot_safety = 200.0
        else:
            if account_size < 500:
                max_lot_safety = 0.1
            elif account_size < 1000:
                max_lot_safety = 0.5
            elif account_size < 5000:
                max_lot_safety = 1.0
            else:
                max_lot_safety = 5.0

        effective_max = min(max_lot_broker, max_lot_safety)
        configured_lot = float(getattr(self.settings, 'MT5_LOT_SIZE', 0.01) or 0.01)

        position_size = _quantize_lot(
            ideal_lot=ideal_lot,
            min_lot=min_lot,
            step_lot=step_lot,
            max_lot=effective_max,
            loss_per_1_lot=loss_per_1_lot,
            risk_budget=risk_amount,
            configured_min=0.0,
        )

        if position_size <= 0 and risk_amount < base_risk_budget and min_lot <= effective_max:
            min_lot_loss = min_lot * loss_per_1_lot
            if math.isfinite(min_lot_loss) and min_lot_loss > 0 and min_lot_loss <= base_risk_budget + 1e-9:
                position_size = round(min_lot, step_digits)
                logger.info(
                    f"[{pair}] Soft multiplier reduced budget (${risk_amount:.2f}) below min lot cost; "
                    f"preserving {position_size:.2f} min lot (${min_lot_loss:.2f} <= budget ${base_risk_budget:.2f})"
                )

        if position_size <= 0:
            logger.warning(
                f"[{pair}] Sizing rejected (ideal {ideal_lot:.4f}, min {min_lot}, "
                f"configured {configured_lot}, budget ${risk_amount:.2f}, loss/lot ${loss_per_1_lot:.2f})"
            )
            return 0.0

        logger.info(
            f"[{pair}] Position size: {position_size:.2f} {'cent ' if is_cent else ''}lots "
            f"(risk budget ${risk_amount:.2f}, estimated loss ${position_size * loss_per_1_lot:.2f})"
        )
        return round(position_size, step_digits)
    
    def _calculate_candle_close_time(self, timeframe: str) -> datetime:
        """Calculate when the current candle will close based on timeframe"""
        now = datetime.now()
        
        if timeframe == 'M15':
            # Round up to next 15-minute mark
            minutes = now.minute
            next_close_minute = ((minutes // 15) + 1) * 15
            if next_close_minute >= 60:
                close_time = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            else:
                close_time = now.replace(minute=next_close_minute, second=0, microsecond=0)
        
        elif timeframe == 'M30':
            # Round up to next 30-minute mark
            minutes = now.minute
            if minutes < 30:
                close_time = now.replace(minute=30, second=0, microsecond=0)
            else:
                close_time = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        
        elif timeframe == 'H1':
            # Round up to next hour
            close_time = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        
        elif timeframe == 'H4':
            # H4 candles close at 0:00, 4:00, 8:00, 12:00, 16:00, 20:00 UTC
            # For local time, we calculate based on current hour
            hour = now.hour
            next_close_hour = ((hour // 4) + 1) * 4
            if next_close_hour >= 24:
                close_time = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
            else:
                close_time = now.replace(hour=next_close_hour, minute=0, second=0, microsecond=0)
        
        elif timeframe == 'D1':
            # Daily candle closes at midnight (next day 00:00)
            close_time = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        
        else:
            # Default: 1 hour from now
            close_time = now + timedelta(hours=1)
        
        return close_time
    
    def _get_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Determine confidence level from score"""
        if confidence >= 0.85:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.75:
            return ConfidenceLevel.MEDIUM
        else:
            return ConfidenceLevel.LOW
    
    def _detect_candlestick_patterns(self, df: pd.DataFrame) -> List[CandlestickPattern]:
        """Detect candlestick patterns in the data"""
        patterns_detected = []
        
        try:
            cdl_patterns = TechnicalIndicators.cdl_patterns(df)
            
            for pattern_key, values in cdl_patterns.items():
                if pattern_key not in PATTERN_INFO:
                    continue
                    
                # Check last 3 candles for pattern
                last_values = values.iloc[-3:] if len(values) >= 3 else values
                
                for val in last_values:
                    if val != 0:  # Pattern detected
                        info = PATTERN_INFO[pattern_key]
                        pattern_type = info['type']
                        
                        # For 'both' type, determine from value sign
                        if pattern_type == 'both':
                            pattern_type = 'bullish' if val > 0 else 'bearish'
                        
                        patterns_detected.append(CandlestickPattern(
                            name=info['name'],
                            type=pattern_type,
                            strength=info['strength'],
                            description=info['desc']
                        ))
                        break  # Only report each pattern once
        except Exception as e:
            logger.warning(f"Error detecting candlestick patterns: {e}")
        
        return patterns_detected
    
    def _build_technical_analysis(self, df: pd.DataFrame, indicators: Dict) -> TechnicalAnalysis:
        """Build comprehensive technical analysis summary"""
        close = float(df['close'].iloc[-1])
        
        # Trend direction
        trend_direction = "neutral"
        if 'ema21' in indicators and 'ema50' in indicators:
            ema21 = float(indicators['ema21'].iloc[-1])
            ema50 = float(indicators['ema50'].iloc[-1])
            if close > ema21 > ema50:
                trend_direction = "bullish"
            elif close < ema21 < ema50:
                trend_direction = "bearish"
        
        # Trend strength from ADX
        trend_strength = "weak"
        if 'adx' in indicators:
            adx = float(indicators['adx'].iloc[-1])
            if adx > 40:
                trend_strength = "strong"
            elif adx > 25:
                trend_strength = "moderate"
        
        # Price position relative to EMAs
        price_position = "middle"
        if 'ema21' in indicators:
            ema21 = float(indicators['ema21'].iloc[-1])
            if close > ema21 * 1.002:  # 0.2% above
                price_position = "above_ema"
            elif close < ema21 * 0.998:  # 0.2% below
                price_position = "below_ema"
            else:
                price_position = "at_ema"
        
        # Momentum from MACD
        momentum = "neutral"
        if 'macd_hist' in indicators:
            macd_hist = float(indicators['macd_hist'].iloc[-1])
            macd_prev = float(indicators['macd_hist'].iloc[-2]) if len(df) > 1 else 0
            if macd_hist > 0 and macd_hist > macd_prev:
                momentum = "bullish"
            elif macd_hist < 0 and macd_hist < macd_prev:
                momentum = "bearish"
        
        # Support/Resistance levels
        pivot_data = TechnicalIndicators.pivot_points(df)
        support_levels = [pivot_data.get('s1'), pivot_data.get('s2')]
        resistance_levels = [pivot_data.get('r1'), pivot_data.get('r2')]
        support_levels = [s for s in support_levels if s is not None]
        resistance_levels = [r for r in resistance_levels if r is not None]
        
        # Key levels description
        key_levels = []
        if pivot_data.get('pivot'):
            key_levels.append(f"Pivot: {pivot_data['pivot']:.5f}")
        if resistance_levels:
            key_levels.append(f"R1: {resistance_levels[0]:.5f}")
        if support_levels:
            key_levels.append(f"S1: {support_levels[0]:.5f}")
        
        return TechnicalAnalysis(
            trend_direction=trend_direction,
            trend_strength=trend_strength,
            price_position=price_position,
            momentum=momentum,
            support_levels=support_levels,
            resistance_levels=resistance_levels,
            key_levels=key_levels
        )
    
    def _build_indicator_values(self, indicators: Dict, df: pd.DataFrame) -> IndicatorValues:
        """Extract current indicator values"""
        pivot_data = TechnicalIndicators.pivot_points(df)
        
        return IndicatorValues(
            ema9=float(indicators['ema9'].iloc[-1]) if 'ema9' in indicators else None,
            ema21=float(indicators['ema21'].iloc[-1]) if 'ema21' in indicators else None,
            ema50=float(indicators['ema50'].iloc[-1]) if 'ema50' in indicators else None,
            ema200=float(indicators['ema200'].iloc[-1]) if 'ema200' in indicators else None,
            rsi14=float(indicators['rsi14'].iloc[-1]) if 'rsi14' in indicators else None,
            macd=float(indicators['macd'].iloc[-1]) if 'macd' in indicators else None,
            macd_signal=float(indicators['macd_signal'].iloc[-1]) if 'macd_signal' in indicators else None,
            macd_hist=float(indicators['macd_hist'].iloc[-1]) if 'macd_hist' in indicators else None,
            atr14=float(indicators['atr14'].iloc[-1]) if 'atr14' in indicators else None,
            adx=float(indicators['adx'].iloc[-1]) if 'adx' in indicators else None,
            bb_upper=float(indicators['bb_upper'].iloc[-1]) if 'bb_upper' in indicators else None,
            bb_middle=float(indicators['bb_middle'].iloc[-1]) if 'bb_middle' in indicators else None,
            bb_lower=float(indicators['bb_lower'].iloc[-1]) if 'bb_lower' in indicators else None,
            stoch_k=float(indicators['stoch_k'].iloc[-1]) if 'stoch_k' in indicators else None,
            stoch_d=float(indicators['stoch_d'].iloc[-1]) if 'stoch_d' in indicators else None,
            pivot=pivot_data.get('pivot'),
            support_1=pivot_data.get('s1'),
            resistance_1=pivot_data.get('r1')
        )
    
    def _get_indicators_used(self) -> List[str]:
        """Return list of indicators used for signal generation"""
        return [
            "EMA (9, 21, 50, 200)",
            "RSI (14)",
            "MACD (12, 26, 9)",
            "ADX (14)",
            "ATR (14)",
            "Bollinger Bands (20, 2)",
            "Stochastic (14, 3, 3)",
            "Pivot Points"
        ]
    
    def _build_rationale(self, df: pd.DataFrame, side: SignalSide, indicators: Dict) -> List[str]:
        """Build explanation for the signal"""
        rationale = []
        
        if side == SignalSide.NONE or side == SignalSide.WAIT:
            rationale.append("No clear signal detected")
            return rationale
        
        close = float(df['close'].iloc[-1])
        
        # Trend
        if 'ema21' in indicators and 'ema50' in indicators:
            ema21 = float(indicators['ema21'].iloc[-1])
            ema50 = float(indicators['ema50'].iloc[-1])
            
            if close > ema21 > ema50:
                rationale.append("📈 Price above EMA21 > EMA50 (bullish trend)")
            elif close < ema21 < ema50:
                rationale.append("📉 Price below EMA21 < EMA50 (bearish trend)")
        
        # RSI
        if 'rsi14' in indicators:
            rsi = float(indicators['rsi14'].iloc[-1])
            if rsi > 70:
                rationale.append(f"⚠️ RSI({rsi:.1f}) overbought")
            elif rsi < 30:
                rationale.append(f"⚠️ RSI({rsi:.1f}) oversold")
            else:
                rationale.append(f"✓ RSI({rsi:.1f}) neutral zone")
        
        # MACD
        if 'macd_hist' in indicators:
            macd_hist = float(indicators['macd_hist'].iloc[-1])
            macd_prev = float(indicators['macd_hist'].iloc[-2]) if len(df) > 1 else 0
            
            if macd_hist > 0 and macd_hist > macd_prev:
                rationale.append("✓ MACD histogram bullish momentum")
            elif macd_hist < 0 and macd_hist < macd_prev:
                rationale.append("✓ MACD histogram bearish momentum")
        
        # ADX
        if 'adx' in indicators:
            adx = float(indicators['adx'].iloc[-1])
            if adx > 25:
                rationale.append(f"✓ Strong trend (ADX={adx:.1f})")
            else:
                rationale.append(f"⚠️ Weak trend (ADX={adx:.1f})")
        
        # Stochastic
        if 'stoch_k' in indicators and 'stoch_d' in indicators:
            k = float(indicators['stoch_k'].iloc[-1])
            d = float(indicators['stoch_d'].iloc[-1])
            
            if k > 80 and d > 80:
                rationale.append("⚠️ Stochastic overbought")
            elif k < 20 and d < 20:
                rationale.append("⚠️ Stochastic oversold")
            elif k > d and side == SignalSide.LONG:
                rationale.append("✓ Stochastic bullish crossover")
            elif k < d and side == SignalSide.SHORT:
                rationale.append("✓ Stochastic bearish crossover")
        
        return rationale
    
    def generate_signal(self, pair: str, timeframe: str = "H1") -> Optional[Signal]:
        """
        Generate trading signal for a pair/timeframe
        
        Args:
            pair: Trading pair symbol
            timeframe: Timeframe string
            
        Returns:
            Signal object or None
        """
        logger.debug(f"Generating signal for {pair} {timeframe}")
        diagnostic = {'stage': 'generation', 'reason': 'generation_no_signal'}
        self.generation_diagnostics[(pair, timeframe)] = diagnostic

        # API/manual/MTF generation must not bypass the scheduled scan gate.
        if getattr(self.settings, 'BLOCK_SIGNALS_IF_OUTDATED', True):
            active = get_trainer(pair, timeframe)
            trained_at = getattr(active, 'trained_at', None)
            freshness_reason = 'model_outdated'
            try:
                from ..ml.freshness import model_freshness_status
                fallback_hours = float(getattr(self.settings, 'RETRAIN_INTERVAL_HOURS', 30))
                fresh, freshness_reason, _ = model_freshness_status(
                    active,
                    timeframe,
                    fallback_hours=fallback_hours,
                    settings=self.settings,
                )
            except (AttributeError, TypeError, ValueError):
                fresh = False
                freshness_reason = 'model_outdated'
            if not fresh:
                diagnostic.update(stage='model_freshness', reason=freshness_reason,
                                  model_trained_at=str(trained_at) if trained_at is not None else None)
                return None
        
        # Get timeframe-specific parameters
        tf_params = self._get_timeframe_params(timeframe)
        
        # Fetch data with timeframe-optimized lookback
        from ..config import get_lookback_bars
        lookback = get_lookback_bars(timeframe)
        df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=lookback)
        source_bar_open = df.index[-1] if not df.empty else None
        df = closed_signal_bars(df, timeframe, datetime.now(timezone.utc))
        diagnostic['data_source'] = str(df.attrs.get('data_source', 'unknown'))
        diagnostic['account_scope'] = df.attrs.get('account_scope')
        if getattr(self.settings, 'MT5_AUTO_TRADE', False) and not broker_frame_matches(df, self.settings):
            diagnostic.update(stage='data', reason='non_broker_data')
            return None
        if not df.empty:
            diagnostic['data_last_bar'] = df.index[-1].isoformat()
            diagnostic['data_bar_close'] = (_bar_open_utc(df.index[-1]) + pd.Timedelta(TIMEFRAMES[timeframe])).isoformat()
            diagnostic['data_timezone'] = 'UTC'
        
        if df.empty or len(df) < 100:
            logger.warning(f"Insufficient data for {pair} {timeframe}")
            diagnostic.update(stage='data', reason='insufficient_data')
            return None
        
        # Compute indicators
        indicators = compute_all_indicators(df)
        
        # Compute market health
        market_health = self._compute_market_health(df)
        
        # Get ML prediction
        trainer = get_trainer(pair, timeframe)
        
        if not trainer.models:
            # Train if no model exists
            logger.info(f"Training model for {pair} {timeframe}")
            trainer.train(df, pair, timeframe)
        
        # ========== MODEL RELIABILITY CHECK ==========
        # Block signals from unreliable models (low CV accuracy or no backtest)
        reliability_status = trainer.get_reliability_status()
        rel_state = reliability_status.get('status', 'blocked')
        diagnostic['model_quality'] = reliability_status
        trained_at = getattr(trainer, 'trained_at', None)
        diagnostic['model_trained_at'] = str(trained_at) if trained_at is not None else None
        if rel_state == 'blocked':
            avg_cv = reliability_status.get('cv_accuracy', 0)
            reason = reliability_status.get('reason', 'unreliable')
            diagnostic.update(stage='model_reliability', reason=reason)
            logger.warning(
                f"🚫 {pair} {timeframe} BLOCKED - {reason} "
                f"(CV {avg_cv:.1%}, n={reliability_status.get('executed_trades', 0)})"
            )
            return None

        is_probation = (rel_state == 'probationary')
        if is_probation:
            logger.warning(
                f"⚗️ {pair} {timeframe} PROBATION - {reliability_status.get('reason', '')} "
                f"(reduced lot will be applied)"
            )

        # ========== LAYER 4: LIVE PERFORMANCE FEEDBACK ==========
        # Compare REAL recent live trades vs backtest expectation. Block or
        # throttle models that are failing in production, even if backtest looks fine.
        from ..monitor.live_performance import evaluate_live_performance  # lazy import
        backtest_wr_for_live = float(reliability_status.get('realistic_wr', 0) or 0)
        live_perf = evaluate_live_performance(pair, timeframe, backtest_wr_for_live)
        live_lot_mult = float(live_perf.get('lot_multiplier', 1.0))
        if live_perf.get('should_block'):
            diagnostic.update(stage='live_performance', reason='live_performance', detail=live_perf.get('reason'))
            logger.warning(
                f"🚫 {pair} {timeframe} BLOCKED by LIVE TRACKER - {live_perf.get('reason', '')}"
            )
            return None
        if live_perf.get('applicable') and live_lot_mult < 1.0:
            logger.warning(
                f"📉 {pair} {timeframe} LIVE THROTTLE - {live_perf.get('reason', '')} "
                f"→ lot multiplier {live_lot_mult:.0%}"
            )
        elif live_perf.get('applicable'):
            logger.info(
                f"✅ {pair} {timeframe} LIVE OK - {live_perf.get('reason', '')}"
            )

        # ========== NEWS EVENT FILTER ==========
        # Block trades 30 min before/after high-impact news (NFP, FOMC, ECB, CPI, etc.)
        if getattr(self.settings, 'ENABLE_NEWS_FILTER', True):
            try:
                from ..monitor.news_filter import get_news_filter
                blocked, reason = get_news_filter().is_blocked(pair)
                if blocked:
                    diagnostic.update(stage='news', reason='news_event', detail=reason)
                    logger.warning(f"📰 {pair} {timeframe} BLOCKED by NEWS FILTER: {reason}")
                    return None
            except Exception as e:
                logger.debug(f"News filter check failed: {e}")
                diagnostic.update(stage='news', reason='news_filter_unavailable')
                return None

        # ========== TIME-OF-DAY FILTER ==========
        # Use historical hourly WR per pair to weight (or block) signal confidence
        time_multiplier = 1.0
        if getattr(self.settings, 'ENABLE_TIME_OF_DAY_FILTER', True):
            try:
                from ..monitor.time_tracker import get_time_tracker
                hour_utc = datetime.now(timezone.utc).hour
                time_multiplier, time_reason = get_time_tracker().get_hour_multiplier(pair, hour_utc)
                if time_multiplier <= 0:
                    diagnostic.update(stage='time_of_day', reason='time_of_day', detail=time_reason)
                    logger.warning(f"⏰ {pair} {timeframe} BLOCKED by TIME FILTER (hour {hour_utc}): {time_reason}")
                    return None
                elif time_multiplier < 1.0:
                    logger.info(f"⏰ {pair} {timeframe} TIME THROTTLE (hour {hour_utc}): {time_reason}")
            except Exception as e:
                logger.debug(f"Time-of-day check failed: {e}")
                diagnostic.update(stage='time_of_day', reason='time_filter_unavailable')
                return None

        # The canonical reliability decision above owns the configured WR/sample/
        # expectancy gates. Rounded display metrics are not a second trading policy.
        
        try:
            prediction, confidence, probabilities = trainer.predict(df)
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            diagnostic.update(stage='prediction', reason='prediction_error')
            return None

        if isinstance(confidence, bool) or not np.isfinite(confidence) or not 0 <= confidence <= 1:
            diagnostic.update(stage='prediction', reason='invalid_prediction_confidence')
            return None
        raw_confidence = float(confidence)
        diagnostic['raw_class_confidence'] = raw_confidence
        diagnostic['prediction'] = int(prediction)
        diagnostic['calibration'] = getattr(trainer, 'training_provenance', {}).get('calibration')

        # Apply time-of-day multiplier to confidence (from earlier check)
        if time_multiplier < 1.0:
            original_conf = confidence
            confidence = confidence * time_multiplier
            logger.debug(
                f"⏰ {pair} {timeframe} confidence adjusted: "
                f"{original_conf:.1%} × {time_multiplier:.2f} = {confidence:.1%}"
            )
        
        diagnostic['policy_confidence'] = float(confidence)

        # ========== CANDLE MATURITY FILTER ==========
        # Prevent entry on newly opened candles where price is still noisy
        # Especially important for volatile instruments like Gold on H1
        # Require at least 40% of candle to have formed before trading
        now = datetime.now()
        candle_maturity_pct = self._get_candle_maturity(timeframe, now, source_bar_open)
        
        is_volatile_pair = pair and ('XAU' in pair.upper() or 'XAG' in pair.upper())
        min_maturity = 0.40 if is_volatile_pair else 0.25  # Stricter for Gold/Silver
        
        if candle_maturity_pct < min_maturity and prediction in [1, -1]:
            diagnostic.update(stage='candle', reason='candle_immature', maturity=candle_maturity_pct, threshold=min_maturity)
            logger.info(f"⏳ {pair} {timeframe} WAIT - Candle only {candle_maturity_pct:.0%} formed (need {min_maturity:.0%})")
            return None
        
        # Get ADX for trend strength validation
        adx = float(indicators['adx'].iloc[-1]) if 'adx' in indicators else 25
        min_adx = tf_params['min_adx']
        min_confidence = tf_params['min_confidence']
        max_confidence = tf_params.get('max_confidence', 1.0)
        min_market_health = tf_params['min_market_health']

        # ========== CONFIDENCE SWEET-SPOT FILTER ==========
        # Skip overconfident signals: empirically (live data) signals with
        # confidence > MAX_CONFIDENCE produced negative expectancy due to
        # model overfitting on "obvious" patterns that already exhausted.
        if prediction in [1, -1] and raw_confidence > max_confidence:
            diagnostic.update(stage='confidence', reason='confidence_cap', confidence=raw_confidence, threshold=max_confidence)
            logger.warning(
                f"🚫 {pair} {timeframe} BLOCKED - raw class confidence {raw_confidence:.1%} "
                f"> sweet-spot cap {max_confidence:.0%} (likely overfit signal)"
            )
            return None
        
        # ========== TREND ALIGNMENT CHECK ==========
        # Determine major trend direction from EMA alignment
        require_trend_alignment = getattr(self.settings, 'REQUIRE_TREND_ALIGNMENT', True)
        major_trend = 'neutral'
        
        if 'ema21' in indicators and 'ema50' in indicators and 'ema200' in indicators:
            close = float(df['close'].iloc[-1])
            ema21 = float(indicators['ema21'].iloc[-1])
            ema50 = float(indicators['ema50'].iloc[-1])
            ema200 = float(indicators['ema200'].iloc[-1])
            
            # Strong bullish: price > ema21 > ema50 > ema200
            if close > ema21 > ema50 > ema200:
                major_trend = 'bullish'
            # Strong bearish: price < ema21 < ema50 < ema200
            elif close < ema21 < ema50 < ema200:
                major_trend = 'bearish'
            # Weak bullish: price > ema50
            elif close > ema50:
                major_trend = 'weak_bullish'
            # Weak bearish: price < ema50
            elif close < ema50:
                major_trend = 'weak_bearish'
        
        # Block counter-trend signals if trend alignment is required
        # D1 & H4: Only block against STRONG trends (allow weak trend reversals for swing trading)
        # H1: Block against both strong and weak trends (short-term needs trend alignment)
        if require_trend_alignment:
            if timeframe in ['D1', 'H4']:
                # D1/H4 RELAXED: Only block against strong trends (allow weak trend reversals)
                if prediction == 1 and major_trend == 'bearish':
                    diagnostic.update(stage='trend', reason='trend_alignment', trend=major_trend)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - LONG signal against strong bearish trend")
                    return None
                if prediction == -1 and major_trend == 'bullish':
                    diagnostic.update(stage='trend', reason='trend_alignment', trend=major_trend)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - SHORT signal against strong bullish trend")
                    return None
                # Log when trading against weak trend (potential reversal)
                if prediction == 1 and major_trend == 'weak_bearish':
                    logger.info(f"⚠️ {pair} {timeframe} LONG against weak bearish - potential reversal entry")
                if prediction == -1 and major_trend == 'weak_bullish':
                    logger.info(f"⚠️ {pair} {timeframe} SHORT against weak bullish - potential reversal entry")
            else:
                # H1 STRICT: Block against both strong and weak counter-trends
                if prediction == 1 and major_trend in ['bearish', 'weak_bearish']:
                    diagnostic.update(stage='trend', reason='trend_alignment', trend=major_trend)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - LONG signal against bearish trend")
                    return None
                if prediction == -1 and major_trend in ['bullish', 'weak_bullish']:
                    diagnostic.update(stage='trend', reason='trend_alignment', trend=major_trend)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - SHORT signal against bullish trend")
                    return None
        
        # ========== VOLATILITY SPIKE FILTER ==========
        # Block signals when current volatility is extremely high (spike)
        # Especially important for Gold/Silver where spikes cause instant SL hits
        if 'atr14' in indicators and prediction in [1, -1]:
            current_atr = float(indicators['atr14'].iloc[-1])
            atr_sma50 = float(indicators['atr14'].rolling(50).mean().iloc[-1]) if len(df) > 50 else current_atr
            
            if atr_sma50 > 0:
                volatility_ratio = current_atr / atr_sma50
                
                # Stricter threshold for volatile instruments
                is_volatile_instrument = pair and ('XAU' in pair.upper() or 'XAG' in pair.upper() or 'JPY' in pair.upper())
                max_vol_ratio = 1.8 if is_volatile_instrument else 2.0
                
                if volatility_ratio > max_vol_ratio:
                    diagnostic.update(stage='volatility', reason='volatility_spike', ratio=volatility_ratio, threshold=max_vol_ratio)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - Volatility spike! ATR ratio: {volatility_ratio:.2f}x (max {max_vol_ratio}x)")
                    return None
                elif volatility_ratio > 1.5:
                    logger.info(f"⚠️ {pair} {timeframe} High volatility: ATR ratio {volatility_ratio:.2f}x — proceed with caution")
        
        # ========== MULTI-TIMEFRAME CONFLUENCE CHECK ==========
        # Only trade when multiple timeframes agree on direction
        if prediction in [1, -1] and confidence >= min_confidence:
            mtf_confirmed, mtf_reason = self._check_mtf_confluence(pair, timeframe, prediction)
            if not mtf_confirmed:
                diagnostic.update(stage='confluence', reason='mtf_confluence', detail=mtf_reason)
                logger.warning(f"🚫 {pair} {timeframe} BLOCKED - {mtf_reason}")
                return None
            else:
                logger.info(f"✅ {pair} {timeframe} {mtf_reason}")
        
        # ========== TRENDING MARKET CHECK ==========
        # Only trade in trending markets (ADX > threshold per timeframe)
        # H1: 15, H4: 15, D1: 12 (swing trades can work in semi-ranging)
        only_trade_trending = getattr(self.settings, 'ONLY_TRADE_TRENDING', True)
        if only_trade_trending and adx < min_adx:
            diagnostic.update(stage='trend', reason='ranging_market', adx=adx, threshold=min_adx)
            logger.warning(f"🚫 {pair} {timeframe} BLOCKED - Ranging market (ADX={adx:.1f} < {min_adx})")
            return None
        
        # ========== RSI EXTREME FILTER ==========
        # Block entries at RSI extremes (buying overbought / selling oversold)
        rsi = float(indicators['rsi14'].iloc[-1]) if 'rsi14' in indicators else 50
        if prediction == 1 and rsi > 78:
            diagnostic.update(stage='momentum', reason='rsi_extreme', rsi=rsi)
            logger.warning(f"🚫 {pair} {timeframe} BLOCKED - LONG at RSI overbought ({rsi:.1f} > 78)")
            return None
        if prediction == -1 and rsi < 22:
            diagnostic.update(stage='momentum', reason='rsi_extreme', rsi=rsi)
            logger.warning(f"🚫 {pair} {timeframe} BLOCKED - SHORT at RSI oversold ({rsi:.1f} < 22)")
            return None
        
        # ========== BOLLINGER BAND EXTREME FILTER ==========
        # Block entries when price is at the extreme of Bollinger Bands
        # Disabled for D1 - daily candles often trend beyond BB extremes
        if 'bb_upper' in indicators and 'bb_lower' in indicators and timeframe != 'D1':
            close_val = float(df['close'].iloc[-1])
            bb_upper = float(indicators['bb_upper'].iloc[-1])
            bb_lower = float(indicators['bb_lower'].iloc[-1])
            bb_range = bb_upper - bb_lower
            if bb_range > 0:
                bb_pos = (close_val - bb_lower) / bb_range
                if prediction == 1 and bb_pos > 0.95:
                    diagnostic.update(stage='location', reason='bollinger_extreme', position=bb_pos)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - LONG at upper BB ({bb_pos:.2f})")
                    return None
                if prediction == -1 and bb_pos < 0.05:
                    diagnostic.update(stage='location', reason='bollinger_extreme', position=bb_pos)
                    logger.warning(f"🚫 {pair} {timeframe} BLOCKED - SHORT at lower BB ({bb_pos:.2f})")
                    return None
        
        # Determine side with timeframe-specific rules
        side = SignalSide.NONE
        signal_reason = ""
        
        market_wait = self._market_admission_wait(adx, market_health.score, timeframe, tf_params)
        if prediction == 1 and confidence >= min_confidence:
            # Additional validation for LONG
            # ADX check - use WAIT instead of blocking for low ADX
            if adx < min_adx and timeframe != 'D1':
                # Still allow signal but with WAIT if ADX is not too low
                if market_wait != 'adx':  # Give 5 point buffer
                    signal_reason = f"Low ADX ({adx:.1f}), proceed with caution"
                    side = SignalSide.LONG  # Still signal, but noted
                else:
                    signal_reason = f"ADX too low ({adx:.1f} < {min_adx})"
                    side = SignalSide.WAIT  # Changed from NONE to WAIT
            elif market_health.score < min_market_health:
                # Market health as soft filter - still signal but WAIT
                if market_wait != 'market_health':
                    signal_reason = f"ML LONG conf={confidence:.1%}, ADX={adx:.1f} (health: {market_health.score})"
                    side = SignalSide.LONG
                else:
                    signal_reason = f"Market health low ({market_health.score} < {min_market_health})"
                    side = SignalSide.WAIT
            else:
                side = SignalSide.LONG
                signal_reason = f"ML LONG conf={confidence:.1%}, ADX={adx:.1f}"
                
        elif prediction == -1 and confidence >= min_confidence:
            # Additional validation for SHORT
            if adx < min_adx and timeframe != 'D1':
                if market_wait != 'adx':
                    signal_reason = f"Low ADX ({adx:.1f}), proceed with caution"
                    side = SignalSide.SHORT
                else:
                    signal_reason = f"ADX too low ({adx:.1f} < {min_adx})"
                    side = SignalSide.WAIT
            elif market_health.score < min_market_health:
                if market_wait != 'market_health':
                    signal_reason = f"ML SHORT conf={confidence:.1%}, ADX={adx:.1f} (health: {market_health.score})"
                    side = SignalSide.SHORT
                else:
                    signal_reason = f"Market health low ({market_health.score} < {min_market_health})"
                    side = SignalSide.WAIT

            else:
                side = SignalSide.SHORT
                signal_reason = f"ML SHORT conf={confidence:.1%}, ADX={adx:.1f}"
        
        elif confidence < min_confidence:
            signal_reason = f"Low confidence ({confidence:.1%} < {min_confidence:.0%})"
            side = SignalSide.NONE
            
        elif market_health.score < min_market_health:
            signal_reason = f"Poor market conditions"
            side = SignalSide.WAIT
        
        if prediction == 0:
            signal_reason = 'Model predicts neutral; no directional setup'
            diagnostic.update(stage='prediction', reason='prediction_neutral')
        elif confidence < min_confidence:
            diagnostic.update(stage='confidence', reason='confidence_below_floor', threshold=min_confidence)
        elif side == SignalSide.WAIT:
            diagnostic.update(stage='market', reason='market_health_wait', market_health=market_health.score)
        else:
            diagnostic.update(stage='generation', reason='actionable_signal')
        diagnostic['signal_reason'] = signal_reason

        # Log signal decision reason
        if side != SignalSide.NONE and side != SignalSide.WAIT:
            logger.debug(f"Signal decision: {signal_reason}")
        
        # Calculate SL/TP (pair-specific settings for XAU/XAG)
        sl_tp = self._calculate_sl_tp(df, side, timeframe, pair)
        
        # Get entry price - prefer MT5 real-time tick price for precision
        # Even with MT5 OHLCV data, the last close might be slightly stale vs live tick
        data_price = float(df['close'].iloc[-1])
        entry_price = data_price
        
        mt5_trader = _get_mt5_trader()
        if mt5_trader and mt5_trader.connected:
            is_buy = side == SignalSide.LONG
            mt5_price = mt5_trader.get_current_price(pair, is_buy)
            if mt5_price:
                price_diff = abs(mt5_price - data_price)
                price_diff_pct = (price_diff / data_price) * 100
                
                # If price differs significantly (> 0.1%), use MT5 tick price and adjust SL/TP
                if price_diff_pct > 0.1:
                    logger.info(f"📊 {pair} Price diff: data={data_price:.5f} vs MT5 tick={mt5_price:.5f} ({price_diff_pct:.2f}%)")
                    
                    # Adjust SL/TP by the price difference
                    if sl_tp['stop_loss']:
                        if side == SignalSide.LONG:
                            sl_tp['stop_loss'] = sl_tp['stop_loss'] - (data_price - mt5_price)
                        else:
                            sl_tp['stop_loss'] = sl_tp['stop_loss'] + (mt5_price - data_price)
                    
                    if sl_tp['take_profit']:
                        if side == SignalSide.LONG:
                            sl_tp['take_profit'] = sl_tp['take_profit'] - (data_price - mt5_price)
                        else:
                            sl_tp['take_profit'] = sl_tp['take_profit'] + (mt5_price - data_price)
                    
                    # Adjust TP levels
                    for tp_level in sl_tp['tp_levels']:
                        if side == SignalSide.LONG:
                            tp_level['price'] = tp_level['price'] - (data_price - mt5_price)
                        else:
                            tp_level['price'] = tp_level['price'] + (mt5_price - data_price)
                    
                    entry_price = mt5_price
                    logger.info(f"📊 {pair} Using MT5 real-time tick: {mt5_price:.5f} (adjusted SL/TP)")
        
        # Pip value calculation (display/risk math)
        # XAU/XAG: industry standard 1 pip = $1 movement (price digit before decimal)
        pip_value = 0.01 if 'JPY' in pair else 0.0001
        if pair == 'XAUUSD':
            pip_value = 1.0  # Gold: $1 = 1 pip (standard)
        elif pair == 'XAGUSD':
            pip_value = 0.01  # Silver: $0.01 = 1 pip (standard)
        
        # Smaller "zone unit" for entry zone calculation (must stay tight)
        # XAU pip_value=1.0 is too large for ±10 pip zones → use 0.10 (10 cents) for zone math
        if pair == 'XAUUSD':
            zone_unit = 0.10
        elif pair == 'XAGUSD':
            zone_unit = 0.001
        else:
            zone_unit = pip_value
        
        # Calculate entry zone based on ATR and timeframe
        atr = df['atr'].iloc[-1] if 'atr' in df.columns and not pd.isna(df['atr'].iloc[-1]) else 0
        
        # Entry zone: ±0.3 ATR or minimum 5-10 pips based on timeframe
        zone_multiplier = {'M15': 0.2, 'M30': 0.25, 'H1': 0.3, 'H4': 0.35, 'D1': 0.4}.get(timeframe, 0.3)
        zone_buffer = atr * zone_multiplier if atr > 0 else zone_unit * 10  # Fallback to 10 pips
        
        # Minimum zone based on timeframe (in pips)
        min_zone_pips = {'M15': 5, 'M30': 7, 'H1': 10, 'H4': 15, 'D1': 20}.get(timeframe, 10)
        min_zone = min_zone_pips * zone_unit
        zone_buffer = max(zone_buffer, min_zone)
        
        # For LONG: entry zone below current price, for SHORT: above current price
        if side == SignalSide.LONG:
            entry_zone_min = entry_price - zone_buffer
            entry_zone_max = entry_price + (zone_buffer * 0.3)  # Smaller upside tolerance
        elif side == SignalSide.SHORT:
            entry_zone_min = entry_price - (zone_buffer * 0.3)  # Smaller downside tolerance
            entry_zone_max = entry_price + zone_buffer
        else:
            entry_zone_min = entry_price
            entry_zone_max = entry_price
        
        # Calculate pip distances
        sl_pips = abs(entry_price - sl_tp['stop_loss']) / pip_value if sl_tp['stop_loss'] else 0
        tp_pips = abs(sl_tp['take_profit'] - entry_price) / pip_value if sl_tp['take_profit'] else 0
        
        # Calculate position size
        is_buy_signal = (side == SignalSide.LONG)
        position_size = self._calculate_position_size(
            entry_price,
            sl_tp['stop_loss'],
            pair,
            confidence=confidence,
            is_probationary=is_probation,
            live_perf_multiplier=live_lot_mult,
            is_buy=is_buy_signal,
        )
        
        # Calculate potential profit/loss using broker monetary abstraction
        potential_loss = 0.0 if position_size == 0.0 else None
        potential_profit = 0.0 if position_size == 0.0 else None
        if position_size > 0 and mt5_trader and getattr(mt5_trader, 'connected', False):
            order_type = 0 if is_buy_signal else 1
            estimate_loss_fn = getattr(mt5_trader, 'estimate_stop_loss_risk', None) or getattr(mt5_trader, '_estimate_stop_loss_risk', None)
            if sl_tp.get('stop_loss') and estimate_loss_fn:
                try:
                    sl_risk = estimate_loss_fn(
                        pair, order_type, position_size, entry_price, sl_tp['stop_loss']
                    )
                    if sl_risk is not None and math.isfinite(sl_risk) and sl_risk > 0:
                        potential_loss = sl_risk
                except Exception as exc:
                    logger.warning(f"[{pair}] Error calculating potential loss: {exc}")
                    potential_loss = None

            estimate_prof_fn = getattr(mt5_trader, 'estimate_profit', None)
            if sl_tp.get('take_profit') and estimate_prof_fn:
                try:
                    tp_profit = estimate_prof_fn(
                        pair, order_type, position_size, entry_price, sl_tp['take_profit']
                    )
                    if tp_profit is not None and math.isfinite(tp_profit) and tp_profit > 0:
                        potential_profit = tp_profit
                except Exception as exc:
                    logger.warning(f"[{pair}] Error calculating potential profit: {exc}")
                    potential_profit = None
        
        # Build rationale
        rationale = self._build_rationale(df, side, indicators)
        if signal_reason:
            rationale.insert(0, signal_reason)
        rationale.insert(0, f"ML confidence: {confidence:.2%}")
        rationale.insert(0, f"Direction: {side.value.upper()}")
        
        # Calculate RR ratio
        rr_ratio = 0.0
        if sl_tp['stop_loss'] and sl_tp['take_profit']:
            risk = abs(entry_price - sl_tp['stop_loss'])
            reward = abs(sl_tp['take_profit'] - entry_price)
            rr_ratio = reward / risk if risk > 0 else 0
        
        # Calculate signal validity - extend based on timeframe
        # Pro trader style: signal valid for multiple candles, not just current one
        candle_close = (_bar_open_utc(source_bar_open) + pd.Timedelta(TIMEFRAMES[timeframe])).to_pydatetime().astimezone().replace(tzinfo=None)
        validity_extension = {
            'M15': timedelta(hours=1),      # Valid for 4 more M15 candles
            'M30': timedelta(hours=2),      # Valid for 4 more M30 candles
            'H1': timedelta(hours=4),       # Valid for 4 more H1 candles
            'H4': timedelta(hours=12),      # Valid for 3 more H4 candles
            'D1': timedelta(days=2),        # Valid for 2 more D1 candles
        }.get(timeframe, timedelta(hours=4))
        valid_until = candle_close + validity_extension
        
        # Extract TP levels
        tp1 = sl_tp['tp_levels'][0]['price'] if len(sl_tp['tp_levels']) > 0 else None
        tp2 = sl_tp['tp_levels'][1]['price'] if len(sl_tp['tp_levels']) > 1 else None
        tp3 = sl_tp['tp_levels'][2]['price'] if len(sl_tp['tp_levels']) > 2 else None
        
        # Build technical analysis data
        technical_analysis = self._build_technical_analysis(df, indicators)
        candlestick_patterns = self._detect_candlestick_patterns(df)
        indicator_values = self._build_indicator_values(indicators, df)
        indicators_used = self._get_indicators_used()
        
        signal = Signal(
            id=str(uuid.uuid4())[:8],
            pair=pair,
            timeframe=timeframe,
            side=side,
            confidence=confidence,
            confidence_level=self._get_confidence_level(confidence),
            entry_price=round(entry_price, 5),
            entry_zone_min=round(entry_zone_min, 5),
            entry_zone_max=round(entry_zone_max, 5),
            stop_loss=sl_tp['stop_loss'],
            take_profit=sl_tp['take_profit'],
            take_profit_1=round(tp1, 5) if tp1 else None,
            take_profit_2=round(tp2, 5) if tp2 else None,
            take_profit_3=round(tp3, 5) if tp3 else None,
            take_profit_levels=sl_tp['tp_levels'],
            risk_reward_ratio=round(rr_ratio, 2),
            position_size=position_size,
            pip_value=pip_value,
            sl_pips=round(sl_pips, 1),
            tp_pips=round(tp_pips, 1),
            potential_loss=round(potential_loss, 2) if potential_loss is not None else None,
            potential_profit=round(potential_profit, 2) if potential_profit is not None else None,
            indicators=indicator_values,
            technical_analysis=technical_analysis,
            candlestick_patterns=candlestick_patterns,
            indicators_used=indicators_used,
            market_health=market_health,
            rationale=rationale,
            created_at=datetime.now(),
            valid_until=valid_until,
            notified=False,
            is_probationary=is_probation,
            live_perf_ratio=float(live_perf.get('ratio')) if live_perf.get('applicable') else None,
            live_perf_multiplier=float(live_lot_mult),
            strategy_mode=sl_tp.get('strategy_mode'),
        )
        
        logger.info(f"Signal generated: {pair} {timeframe} -> {side.value} ({confidence:.2%})")
        
        return signal
    
    def generate_multi_timeframe_signal(self, pair: str) -> MultiTimeframeSignal:
        """
        Generate multi-timeframe signal with confluence analysis
        
        Args:
            pair: Trading pair symbol
            
        Returns:
            MultiTimeframeSignal with confluence score
        """
        logger.info(f"Generating MTF signal for {pair}")
        
        mtf_signal = MultiTimeframeSignal(pair=pair)
        
        long_score = 0.0
        short_score = 0.0
        wait_count = 0
        
        for tf, weight in TIMEFRAME_WEIGHTS.items():
            signal = self.generate_signal(pair, tf)
            
            if signal is None:
                continue
            
            mtf_signal.signals[tf] = signal
            
            if signal.side == SignalSide.LONG:
                long_score += weight * signal.confidence
            elif signal.side == SignalSide.SHORT:
                short_score += weight * signal.confidence
            elif signal.side == SignalSide.WAIT:
                wait_count += 1
            
            # Primary timeframe signal
            if tf == PRIMARY_TIMEFRAME:
                mtf_signal.primary_signal = signal
        
        # Calculate confluence
        total_score = max(long_score, short_score)
        mtf_signal.confluence_score = total_score
        
        # Determine overall direction
        if wait_count >= 3:
            mtf_signal.overall_direction = SignalSide.WAIT
            mtf_signal.recommendation = "Multiple timeframes suggest waiting"
        elif long_score > short_score and long_score >= 0.5:
            mtf_signal.overall_direction = SignalSide.LONG
            mtf_signal.recommendation = f"Bullish confluence ({long_score:.2%})"
        elif short_score > long_score and short_score >= 0.5:
            mtf_signal.overall_direction = SignalSide.SHORT
            mtf_signal.recommendation = f"Bearish confluence ({short_score:.2%})"
        else:
            mtf_signal.overall_direction = SignalSide.NONE
            mtf_signal.recommendation = "No clear confluence"
        
        return mtf_signal


# Global instance
signal_generator = SignalGenerator()
