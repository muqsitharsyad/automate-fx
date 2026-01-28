"""
Signal Generator Module - Generate trading signals with confidence scoring
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import uuid
from loguru import logger

from ..config import get_settings, TRADING_PAIRS, PAIR_NAMES, TIMEFRAMES, TIMEFRAME_WEIGHTS, PRIMARY_TIMEFRAME
from ..schemas import (
    Signal, SignalSide, ConfidenceLevel, MarketHealth, MultiTimeframeSignal,
    IndicatorValues, TechnicalAnalysis, CandlestickPattern
)
from ..data.fetcher import data_fetcher
from ..indicators.technical import compute_all_indicators, TechnicalIndicators
from ..ml.trainer import get_trainer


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


class SignalGenerator:
    """Generate trading signals using ML models and technical analysis"""
    
    def __init__(self):
        self.settings = get_settings()
    
    def _get_timeframe_params(self, timeframe: str) -> Dict[str, Any]:
        """Get timeframe-specific parameters for signal generation
        
        Optimized for balance between signal frequency and accuracy:
        - ADX threshold lowered to catch more trends (main cause of low signals)
        - Market health as soft filter
        - Confidence uses .env MIN_CONFIDENCE as base (high = fewer but better signals)
        """
        # Use MIN_CONFIDENCE from .env as the base (user controlled)
        base_confidence = self.settings.MIN_CONFIDENCE  # From .env (default 0.70)
        
        params = {
            'H1': {
                'min_confidence': base_confidence,  # From .env
                'min_adx': 15,           # Lowered from 20 - catch early trends
                'min_market_health': 35, # Lowered - use as soft filter
                'max_hold_candles': 24,  # 24 hours
                'min_realistic_wr': 45,  # Trust model if > 45% WR
            },
            'H4': {
                'min_confidence': base_confidence,  # From .env
                'min_adx': 15,           # Lowered from 20
                'min_market_health': 35, # Lowered from 45
                'max_hold_candles': 18,  # 72 hours (18 x 4h)
                'min_realistic_wr': 45,
            },
            'D1': {
                'min_confidence': max(base_confidence - 0.05, 0.60),  # Slightly lower for D1
                'min_adx': 12,           # Lowered from 15 - daily often ranges
                'min_market_health': 30, # Lowered - D1 more reliable
                'max_hold_candles': 5,   # 5 days
                'min_realistic_wr': 45,
            }
        }
        return params.get(timeframe, params['H1'])
    
    def _compute_market_health(self, df: pd.DataFrame) -> MarketHealth:
        """Compute market health score"""
        if df.empty or len(df) < 50:
            return MarketHealth(
                score=0,
                trend_strength=0,
                volatility="unknown",
                momentum="neutral",
                recommendation="Insufficient data"
            )
        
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
        tp_strategy = getattr(self.settings, 'TP_STRATEGY', 'CONSERVATIVE').upper()
        
        # Determine mode: AGGRESSIVE, HYBRID, or PRO_TRADER
        strategy_mode = 'PRO_TRADER'  # Default
        
        if tp_strategy == 'AUTO':
            # Auto-adaptive based on account balance
            account_size = self.settings.ACCOUNT_SIZE
            aggressive_threshold = getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500)
            pro_trader_threshold = getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000)
            
            if account_size < aggressive_threshold:
                strategy_mode = 'AGGRESSIVE'
                logger.debug(f"AUTO mode: AGGRESSIVE (balance ${account_size:.0f} < ${aggressive_threshold})")
            elif account_size >= pro_trader_threshold:
                strategy_mode = 'PRO_TRADER'
                logger.debug(f"AUTO mode: PRO TRADER (balance ${account_size:.0f} >= ${pro_trader_threshold})")
            else:
                strategy_mode = 'HYBRID'
                logger.debug(f"AUTO mode: HYBRID (balance ${account_size:.0f}, between thresholds)")
        elif tp_strategy == 'AGGRESSIVE':
            strategy_mode = 'AGGRESSIVE'
        elif tp_strategy == 'HYBRID':
            strategy_mode = 'HYBRID'
        else:
            strategy_mode = 'PRO_TRADER'
        
        # ====== MAXIMUM SL LIMITS (adaptive based on strategy mode) ======
        # AGGRESSIVE: tighter SL for quick trades
        # HYBRID: moderate SL
        # PRO_TRADER: wider SL for swing trading
        
        if is_jpy_pair:
            # JPY pairs: 0.01 = 1 pip
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 0.20, 'M30': 0.35, 'H1': 0.50, 'H4': 0.80, 'D1': 1.20}.get(timeframe, 0.50)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 0.25, 'M30': 0.40, 'H1': 0.60, 'H4': 1.00, 'D1': 1.50}.get(timeframe, 0.60)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 0.30, 'M30': 0.50, 'H1': 0.80, 'H4': 1.20, 'D1': 2.00}.get(timeframe, 0.80)
                
        elif is_gold:
            # Gold: $1 = 1 point
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 3.0, 'M30': 5.0, 'H1': 8.0, 'H4': 12.0, 'D1': 20.0}.get(timeframe, 8.0)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 4.0, 'M30': 6.0, 'H1': 10.0, 'H4': 16.0, 'D1': 28.0}.get(timeframe, 10.0)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 5.0, 'M30': 8.0, 'H1': 12.0, 'H4': 20.0, 'D1': 35.0}.get(timeframe, 12.0)
                
        elif is_silver:
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'H1': 0.15, 'H4': 0.25, 'D1': 0.40}.get(timeframe, 0.15)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'H1': 0.20, 'H4': 0.30, 'D1': 0.50}.get(timeframe, 0.20)
            else:  # PRO_TRADER
                max_sl_distance = {'H1': 0.25, 'H4': 0.40, 'D1': 0.60}.get(timeframe, 0.25)
                
        else:
            # Regular pairs (EURUSD, GBPUSD, etc): 0.0001 = 1 pip
            if strategy_mode == 'AGGRESSIVE':
                max_sl_distance = {'M15': 0.0015, 'M30': 0.0020, 'H1': 0.0030, 'H4': 0.0050, 'D1': 0.0080}.get(timeframe, 0.0030)
            elif strategy_mode == 'HYBRID':
                max_sl_distance = {'M15': 0.0018, 'M30': 0.0025, 'H1': 0.0040, 'H4': 0.0065, 'D1': 0.0100}.get(timeframe, 0.0040)
            else:  # PRO_TRADER
                max_sl_distance = {'M15': 0.0020, 'M30': 0.0030, 'H1': 0.0050, 'H4': 0.0080, 'D1': 0.0120}.get(timeframe, 0.0050)
        
        # ====== PAIR-SPECIFIC ATR MULTIPLIERS & RR RATIOS ======
        if is_gold:
            # Gold: ATR multipliers based on strategy mode
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'M15': 0.6, 'M30': 0.8, 'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
                rr_ratio = 1.3
            elif strategy_mode == 'HYBRID':
                atr_mult = {'M15': 0.7, 'M30': 0.9, 'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(timeframe, 1.1)
                rr_ratio = 1.5
            else:  # PRO_TRADER
                atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(timeframe, 1.2)
                rr_ratio = 1.8
            lookback = {'M15': 10, 'M30': 12, 'H1': 15, 'H4': 20, 'D1': 25}.get(timeframe, 15)
            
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
            # ====== JPY PAIRS: Reduced multipliers ======
            # JPY pairs have large ATR values (1.0-2.0), need tighter multipliers
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {
                    'M15': 0.6,
                    'M30': 0.8,
                    'H1': 1.0,
                    'H4': 1.2,
                    'D1': 1.5
                }.get(timeframe, 1.0)
                rr_ratio = {'M15': 1.2, 'M30': 1.3, 'H1': 1.5, 'H4': 1.5, 'D1': 1.8}.get(timeframe, 1.5)
            elif strategy_mode == 'HYBRID':
                atr_mult = {
                    'M15': 0.7,
                    'M30': 0.9,
                    'H1': 1.1,
                    'H4': 1.4,
                    'D1': 1.8
                }.get(timeframe, 1.1)
                rr_ratio = {'M15': 1.5, 'M30': 1.6, 'H1': 1.8, 'H4': 1.8, 'D1': 2.0}.get(timeframe, 1.8)
            else:  # PRO_TRADER
                atr_mult = {
                    'M15': 0.8,
                    'M30': 1.0,
                    'H1': 1.2,
                    'H4': 1.5,
                    'D1': 2.0
                }.get(timeframe, 1.2)
                rr_ratio = {'M15': 1.8, 'M30': 1.8, 'H1': 2.0, 'H4': 2.5, 'D1': 3.0}.get(timeframe, 2.0)
            
            lookback = {'M15': 10, 'M30': 12, 'H1': 15, 'H4': 18, 'D1': 20}.get(timeframe, 15)
            
        elif strategy_mode == 'AGGRESSIVE':
            # ====== AGGRESSIVE MODE: Tight TP for all pairs ======
            # Best for: < $500 accounts, quick compound, high win rate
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
                'H4': 1.5,
                'D1': 1.8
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
            # Medium ATR = medium SL distance
            # Medium RR = decent profit with reasonable win rate
            atr_mult = {
                'M15': 1.1,
                'M30': 1.3,
                'H1': 1.6,   # Between 1.4 (aggressive) and 1.8 (pro)
                'H4': 2.0,   # Between 1.8 (aggressive) and 2.2 (pro)
                'D1': 2.6    # Between 2.2 (aggressive) and 3.0 (pro)
            }.get(timeframe, 1.6)
            
            rr_ratio = {
                'M15': 1.5,
                'M30': 1.6,
                'H1': 1.8,   # Between 1.5 (aggressive) and 2.0 (pro)
                'H4': 1.8,
                'D1': 2.0
            }.get(timeframe, 1.8)
            
            lookback = {
                'M15': 12,
                'M30': 14,
                'H1': 18,    # Between 15 (aggressive) and 20 (pro)
                'H4': 22,
                'D1': 28
            }.get(timeframe, 18)
            
        else:
            # ====== PRO TRADER MODE: Wide TP ======
            # Best for: > $1000 accounts, patient swing trading
            atr_mult = {
                'M15': 1.2,
                'M30': 1.5,
                'H1': 1.8,
                'H4': 2.2,
                'D1': 3.0
            }.get(timeframe, 1.5)
            
            # Wide RR per timeframe - consistent with other modes
            rr_ratio = {
                'M15': 1.8,
                'M30': 1.8,
                'H1': 2.0,
                'H4': 2.5,
                'D1': 3.0
            }.get(timeframe, 2.0)
            
            lookback = {
                'M15': 15,
                'M30': 15,
                'H1': 20,
                'H4': 25,
                'D1': 30
            }.get(timeframe, 20)
        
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
            
            risk = close - stop_loss
            take_profit = close + (risk * rr_ratio)
            
            tp_levels = [
                {'r': 1.0, 'price': close + risk, 'size': 0.33},
                {'r': 2.0, 'price': close + (risk * 2), 'size': 0.33},
                {'r': 3.0, 'price': close + (risk * 3), 'size': 0.34}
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
            
            risk = stop_loss - close
            take_profit = close - (risk * rr_ratio)
            
            tp_levels = [
                {'r': 1.0, 'price': close - risk, 'size': 0.33},
                {'r': 2.0, 'price': close - (risk * 2), 'size': 0.33},
                {'r': 3.0, 'price': close - (risk * 3), 'size': 0.34}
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
    
    def _calculate_position_size(self, entry: float, stop_loss: float, pair: str) -> float:
        """Calculate position size based on risk
        
        Risk per trade is adaptive based on strategy mode:
        - AGGRESSIVE: Higher risk (1.5-2%) for faster compounding
        - HYBRID: Medium risk (1.2-1.5%) balanced
        - PRO_TRADER: Lower risk (1%) to protect capital
        """
        if stop_loss is None:
            return 0.0
        
        account_size = self.settings.ACCOUNT_SIZE
        base_risk = self.settings.RISK_PER_TRADE
        
        # Get strategy mode for adaptive risk
        tp_strategy = getattr(self.settings, 'TP_STRATEGY', 'CONSERVATIVE').upper()
        
        if tp_strategy == 'AUTO':
            aggressive_threshold = getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500)
            pro_trader_threshold = getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000)
            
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
        
        # Adaptive risk per trade based on strategy mode
        if strategy_mode == 'AGGRESSIVE':
            # Higher risk for small accounts to compound faster
            risk_per_trade = max(base_risk, 0.02)  # At least 2%
        elif strategy_mode == 'HYBRID':
            # Medium risk for balanced growth
            risk_per_trade = max(base_risk, 0.015)  # At least 1.5%
        else:  # PRO_TRADER
            # Conservative risk to protect capital
            risk_per_trade = min(base_risk, 0.01)  # Max 1%
        
        risk_amount = account_size * risk_per_trade
        
        distance = abs(entry - stop_loss)
        if distance <= 0:
            return 0.0
        
        # Pip value and pip USD value per lot varies by pair
        if pair == 'XAUUSD':
            pip_value = 0.01  # 1 pip = $0.01 movement
            pip_usd_per_lot = 1  # $1 per pip per lot for gold
        elif pair == 'XAGUSD':
            pip_value = 0.01  # 1 pip = $0.01 movement
            pip_usd_per_lot = 5  # $5 per pip per lot for silver
        elif 'JPY' in pair:
            pip_value = 0.01
            pip_usd_per_lot = 10  # ~$10 per pip per lot
        else:
            pip_value = 0.0001
            pip_usd_per_lot = 10  # $10 per pip per lot
        
        pips = distance / pip_value
        
        # Position size = Risk Amount / (Pips * $ per pip per lot)
        position_size = risk_amount / (pips * pip_usd_per_lot) if pips > 0 else 0
        
        return round(position_size, 2)
    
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
        logger.info(f"Generating signal for {pair} {timeframe}")
        
        # Get timeframe-specific parameters
        tf_params = self._get_timeframe_params(timeframe)
        
        # Fetch data with timeframe-optimized lookback
        from ..config import get_lookback_bars
        lookback = get_lookback_bars(timeframe)
        df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=lookback)
        
        if df.empty or len(df) < 100:
            logger.warning(f"Insufficient data for {pair} {timeframe}")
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
        
        # Check model reliability before generating signal
        model_reliability = trainer.get_reliability_score()
        realistic_wr = model_reliability.get('realistic_win_rate') or 0
        min_wr = tf_params['min_realistic_wr']
        
        # BLOCK model with low realistic win rate (< min_wr threshold)
        if realistic_wr > 0 and realistic_wr < min_wr:
            logger.warning(f"🚫 {pair} {timeframe} BLOCKED - Low realistic WR: {realistic_wr:.1f}% < {min_wr}%")
            return None  # Block signal generation for unreliable models
        
        try:
            prediction, confidence, probabilities = trainer.predict(df)
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None
        
        # Get ADX for trend strength validation
        adx = float(indicators['adx'].iloc[-1]) if 'adx' in indicators else 25
        min_adx = tf_params['min_adx']
        min_confidence = tf_params['min_confidence']
        min_market_health = tf_params['min_market_health']
        
        # Determine side with timeframe-specific rules
        side = SignalSide.NONE
        signal_reason = ""
        
        if prediction == 1 and confidence >= min_confidence:
            # Additional validation for LONG
            # ADX check - use WAIT instead of blocking for low ADX
            if adx < min_adx and timeframe != 'D1':
                # Still allow signal but with WAIT if ADX is not too low
                if adx >= min_adx - 5:  # Give 5 point buffer
                    signal_reason = f"Low ADX ({adx:.1f}), proceed with caution"
                    side = SignalSide.LONG  # Still signal, but noted
                else:
                    signal_reason = f"ADX too low ({adx:.1f} < {min_adx})"
                    side = SignalSide.WAIT  # Changed from NONE to WAIT
            elif market_health.score < min_market_health:
                # Market health as soft filter - still signal but WAIT
                if market_health.score >= min_market_health - 10:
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
                if adx >= min_adx - 5:
                    signal_reason = f"Low ADX ({adx:.1f}), proceed with caution"
                    side = SignalSide.SHORT
                else:
                    signal_reason = f"ADX too low ({adx:.1f} < {min_adx})"
                    side = SignalSide.WAIT
            elif market_health.score < min_market_health:
                if market_health.score >= min_market_health - 10:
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
        
        # Log signal decision reason
        if side != SignalSide.NONE and side != SignalSide.WAIT:
            logger.debug(f"Signal decision: {signal_reason}")
        
        # Calculate SL/TP (pair-specific settings for XAU/XAG)
        sl_tp = self._calculate_sl_tp(df, side, timeframe, pair)
        
        entry_price = float(df['close'].iloc[-1])
        
        # Pip value calculation
        pip_value = 0.01 if 'JPY' in pair else 0.0001
        if pair in ['XAUUSD', 'XAGUSD']:
            pip_value = 0.01  # Gold/Silver uses 0.01
        
        # Calculate entry zone based on ATR and timeframe
        atr = df['atr'].iloc[-1] if 'atr' in df.columns and not pd.isna(df['atr'].iloc[-1]) else 0
        
        # Entry zone: ±0.3 ATR or minimum 5-10 pips based on timeframe
        zone_multiplier = {'M15': 0.2, 'M30': 0.25, 'H1': 0.3, 'H4': 0.35, 'D1': 0.4}.get(timeframe, 0.3)
        zone_buffer = atr * zone_multiplier if atr > 0 else pip_value * 10  # Fallback to 10 pips
        
        # Minimum zone based on timeframe (in pips)
        min_zone_pips = {'M15': 5, 'M30': 7, 'H1': 10, 'H4': 15, 'D1': 20}.get(timeframe, 10)
        min_zone = min_zone_pips * pip_value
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
        position_size = self._calculate_position_size(
            entry_price,
            sl_tp['stop_loss'],
            pair
        )
        
        # Calculate potential profit/loss
        if pair == 'XAUUSD':
            pip_value_usd = 1  # $1 per pip per lot for gold
        elif pair == 'XAGUSD':
            pip_value_usd = 5  # $5 per pip per lot for silver (5000 oz contract)
        elif 'JPY' in pair:
            pip_value_usd = 10  # ~$10 per pip per lot
        else:
            pip_value_usd = 10  # $10 per pip per lot
        potential_loss = sl_pips * pip_value_usd * position_size if position_size else 0
        potential_profit = tp_pips * pip_value_usd * position_size if position_size else 0
        
        # Build rationale
        rationale = self._build_rationale(df, side, indicators)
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
        candle_close = self._calculate_candle_close_time(timeframe)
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
            potential_loss=round(potential_loss, 2),
            potential_profit=round(potential_profit, 2),
            indicators=indicator_values,
            technical_analysis=technical_analysis,
            candlestick_patterns=candlestick_patterns,
            indicators_used=indicators_used,
            market_health=market_health,
            rationale=rationale,
            created_at=datetime.now(),
            valid_until=valid_until,
            notified=False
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
