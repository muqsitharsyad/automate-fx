"""
Feature Engineering Module - Prepare features for ML models
"""
import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger

from ..indicators.technical import compute_all_indicators, TechnicalIndicators


def create_features(df: pd.DataFrame, normalize: bool = True) -> pd.DataFrame:
    """
    Create comprehensive feature set for ML models
    
    Enhanced with:
    - Trend-following features for better direction prediction
    - Momentum divergence detection
    - Market regime classification
    - Feature normalization for better model performance
    
    Args:
        df: DataFrame with OHLCV data
        normalize: Whether to normalize features (recommended)
        
    Returns:
        DataFrame with all features
    """
    if df.empty or len(df) < 100:
        logger.warning("Insufficient data for feature creation")
        return pd.DataFrame()
    
    features = pd.DataFrame(index=df.index)
    
    # ========== RAW PRICES (will be normalized later) ==========
    close = df['close']
    open_price = df['open']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Returns
    features['return_1'] = df['close'].pct_change(1)
    features['return_3'] = df['close'].pct_change(3)
    features['return_5'] = df['close'].pct_change(5)
    features['return_10'] = df['close'].pct_change(10)
    features['return_20'] = df['close'].pct_change(20)
    
    # Volatility features
    features['volatility_5'] = features['return_1'].rolling(5).std()
    features['volatility_10'] = features['return_1'].rolling(10).std()
    features['volatility_20'] = features['return_1'].rolling(20).std()
    
    # Price ratios
    features['high_low_ratio'] = df['high'] / (df['low'] + 1e-10)
    features['close_open_ratio'] = df['close'] / (df['open'] + 1e-10)
    
    # Candle features
    features['body_size'] = abs(df['close'] - df['open'])
    features['upper_shadow'] = df['high'] - df[['close', 'open']].max(axis=1)
    features['lower_shadow'] = df[['close', 'open']].min(axis=1) - df['low']
    features['body_to_range'] = features['body_size'] / (df['high'] - df['low'] + 1e-10)
    
    # Trend features
    ti = TechnicalIndicators()
    close = df['close']
    
    features['ema9'] = ti.ema(close, 9)
    features['ema21'] = ti.ema(close, 21)
    features['ema50'] = ti.ema(close, 50)
    features['ema200'] = ti.ema(close, 200)
    
    # EMA crossover signals
    features['ema9_21_diff'] = features['ema9'] - features['ema21']
    features['ema21_50_diff'] = features['ema21'] - features['ema50']
    features['ema50_200_diff'] = features['ema50'] - features['ema200']
    
    # Price vs EMAs
    features['close_ema9_ratio'] = close / (features['ema9'] + 1e-10)
    features['close_ema21_ratio'] = close / (features['ema21'] + 1e-10)
    features['close_ema50_ratio'] = close / (features['ema50'] + 1e-10)
    
    # Momentum indicators
    features['rsi14'] = ti.rsi(close, 14)
    features['rsi7'] = ti.rsi(close, 7)
    features['rsi_diff'] = features['rsi14'].diff()
    
    macd_data = ti.macd(close)
    features['macd'] = macd_data['macd']
    features['macd_signal'] = macd_data['macd_signal']
    features['macd_hist'] = macd_data['macd_hist']
    features['macd_hist_diff'] = features['macd_hist'].diff()
    
    stoch_data = ti.stochastic(df)
    features['stoch_k'] = stoch_data['stoch_k']
    features['stoch_d'] = stoch_data['stoch_d']
    features['stoch_diff'] = features['stoch_k'] - features['stoch_d']
    
    features['cci'] = ti.cci(df, 20)
    features['williams_r'] = ti.williams_r(df, 14)
    
    # Volatility indicators
    features['atr14'] = ti.atr(df, 14)
    features['atr_ratio'] = features['atr14'] / close
    
    bb_data = ti.bollinger_bands(close, 20, 2)
    features['bb_upper'] = bb_data['bb_upper']
    features['bb_middle'] = bb_data['bb_middle']
    features['bb_lower'] = bb_data['bb_lower']
    features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / (features['bb_middle'] + 1e-10)
    features['bb_position'] = (close - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'] + 1e-10)
    
    # ADX
    adx_data = ti.adx(df, 14)
    features['adx'] = adx_data['adx']
    features['plus_di'] = adx_data['plus_di']
    features['minus_di'] = adx_data['minus_di']
    features['di_diff'] = features['plus_di'] - features['minus_di']
    
    # Volume features (if available)
    if df['volume'].sum() > 0:
        features['volume_sma'] = ti.sma(df['volume'], 20)
        features['volume_ratio'] = df['volume'] / (features['volume_sma'] + 1e-10)
        features['obv'] = ti.obv(df)
        features['obv_diff'] = features['obv'].diff()
    
    # Support/Resistance features
    features['highest_20'] = df['high'].rolling(20).max()
    features['lowest_20'] = df['low'].rolling(20).min()
    features['close_to_high20'] = close / (features['highest_20'] + 1e-10)
    features['close_to_low20'] = close / (features['lowest_20'] + 1e-10)
    
    # Lag features
    for lag in [1, 2, 3, 5]:
        features[f'close_lag_{lag}'] = close.shift(lag)
        features[f'return_lag_{lag}'] = features['return_1'].shift(lag)
        features[f'rsi_lag_{lag}'] = features['rsi14'].shift(lag)
    
    # ========== ENHANCED TREND FEATURES ==========
    # Trend strength using multiple EMAs
    features['trend_strength'] = (
        (close > features['ema9']).astype(int) +
        (close > features['ema21']).astype(int) +
        (close > features['ema50']).astype(int) +
        (close > features['ema200']).astype(int) +
        (features['ema9'] > features['ema21']).astype(int) +
        (features['ema21'] > features['ema50']).astype(int) +
        (features['ema50'] > features['ema200']).astype(int)
    ) / 7  # Normalized 0-1
    
    # Trend consistency (same direction over multiple periods)
    features['trend_consistency_5'] = (features['return_1'].rolling(5).apply(
        lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
    ))
    features['trend_consistency_10'] = (features['return_1'].rolling(10).apply(
        lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
    ))
    
    # ========== MOMENTUM DIVERGENCE ==========
    # Price making new high but RSI not = bearish divergence signal
    price_high_20 = (close == close.rolling(20).max()).astype(int)
    rsi_high_20 = (features['rsi14'] == features['rsi14'].rolling(20).max()).astype(int)
    features['bearish_divergence'] = (price_high_20 == 1) & (rsi_high_20 == 0)
    features['bearish_divergence'] = features['bearish_divergence'].astype(int)
    
    price_low_20 = (close == close.rolling(20).min()).astype(int)
    rsi_low_20 = (features['rsi14'] == features['rsi14'].rolling(20).min()).astype(int)
    features['bullish_divergence'] = (price_low_20 == 1) & (rsi_low_20 == 0)
    features['bullish_divergence'] = features['bullish_divergence'].astype(int)
    
    # ========== MARKET REGIME ==========
    # Classify market: trending up (1), trending down (-1), ranging (0)
    adx_threshold = 25
    features['is_trending'] = (features['adx'] > adx_threshold).astype(int)
    features['trend_direction'] = np.where(
        features['plus_di'] > features['minus_di'], 1,
        np.where(features['plus_di'] < features['minus_di'], -1, 0)
    )
    features['market_regime'] = features['is_trending'] * features['trend_direction']
    
    # ========== SUPPORT/RESISTANCE PROXIMITY ==========
    range_20 = features['highest_20'] - features['lowest_20']
    features['proximity_to_resistance'] = (features['highest_20'] - close) / (range_20 + 1e-10)
    features['proximity_to_support'] = (close - features['lowest_20']) / (range_20 + 1e-10)
    
    # ========== MOMENTUM ACCELERATION ==========
    features['rsi_acceleration'] = features['rsi_diff'].diff()
    features['macd_acceleration'] = features['macd_hist_diff'].diff()
    
    # ========== OVERBOUGHT/OVERSOLD ZONES ==========
    features['rsi_overbought'] = (features['rsi14'] > 70).astype(int)
    features['rsi_oversold'] = (features['rsi14'] < 30).astype(int)
    features['stoch_overbought'] = (features['stoch_k'] > 80).astype(int)
    features['stoch_oversold'] = (features['stoch_k'] < 20).astype(int)
    
    # ========== VOLATILITY REGIME ==========
    atr_mean = features['atr14'].rolling(50).mean()
    features['volatility_regime'] = features['atr14'] / (atr_mean + 1e-10)
    features['is_high_volatility'] = (features['volatility_regime'] > 1.5).astype(int)
    features['is_low_volatility'] = (features['volatility_regime'] < 0.5).astype(int)
    
    # ========== CANDLE PATTERN SCORES ==========
    # Bullish candle: close > open, strong body
    features['bullish_candle'] = ((close > open_price) & (features['body_to_range'] > 0.6)).astype(int)
    features['bearish_candle'] = ((close < open_price) & (features['body_to_range'] > 0.6)).astype(int)
    
    # ========== TEMPORAL FEATURES ==========
    # Trading behavior varies by day of week and time of day
    if hasattr(df.index, 'dayofweek'):
        features['day_of_week'] = df.index.dayofweek / 6.0  # 0=Mon..1=Sun, normalized
        features['is_monday'] = (df.index.dayofweek == 0).astype(int)
        features['is_friday'] = (df.index.dayofweek == 4).astype(int)
    elif 'date' in df.columns or 'datetime' in df.columns:
        dt_series = pd.to_datetime(df['date'] if 'date' in df.columns else df['datetime'])
        features['day_of_week'] = dt_series.dt.dayofweek / 6.0
        features['is_monday'] = (dt_series.dt.dayofweek == 0).astype(int)
        features['is_friday'] = (dt_series.dt.dayofweek == 4).astype(int)
    else:
        features['day_of_week'] = 0.5
        features['is_monday'] = 0
        features['is_friday'] = 0
    
    if hasattr(df.index, 'hour'):
        hour = df.index.hour
        features['hour_of_day'] = hour / 23.0  # Normalized 0-1
        # Trading sessions (UTC): Asian=0-8, London=7-16, NY=12-21
        features['session_asian'] = ((hour >= 0) & (hour < 8)).astype(int)
        features['session_london'] = ((hour >= 7) & (hour < 16)).astype(int)
        features['session_ny'] = ((hour >= 12) & (hour < 21)).astype(int)
        # Overlap sessions (highest liquidity)
        features['session_london_ny_overlap'] = ((hour >= 12) & (hour < 16)).astype(int)
    elif 'date' in df.columns or 'datetime' in df.columns:
        hour = pd.to_datetime(df['date'] if 'date' in df.columns else df['datetime']).dt.hour
        features['hour_of_day'] = hour / 23.0  # Normalized 0-1
        features['session_asian'] = ((hour >= 0) & (hour < 8)).astype(int)
        features['session_london'] = ((hour >= 7) & (hour < 16)).astype(int)
        features['session_ny'] = ((hour >= 12) & (hour < 21)).astype(int)
        features['session_london_ny_overlap'] = ((hour >= 12) & (hour < 16)).astype(int)
    else:
        features['hour_of_day'] = 0.5
        features['session_asian'] = 0
        features['session_london'] = 0
        features['session_ny'] = 0
        features['session_london_ny_overlap'] = 0
    
    # ========== DXY STRENGTH PROXY ==========
    # Approximate USD strength from price action of USD pairs in the data
    # For USD-base pairs (USDJPY, USDCAD, USDCHF): rising = strong USD
    # For USD-quote pairs (EURUSD, GBPUSD, AUDUSD, NZDUSD): falling = strong USD
    # Use return momentum as USD strength proxy
    usd_strength = features['return_5'].copy()  # Base: 5-bar return as proxy
    features['usd_momentum_5'] = features['return_5']
    features['usd_momentum_10'] = features['return_10']
    features['usd_momentum_20'] = features['return_20']
    
    # Defragment DataFrame before final features (built column-by-column above)
    features = features.copy()
    
    # Cross-rate volatility proxy: ratio of short-term to long-term vol
    # High ratio = increasing volatility = potential breakout
    features['vol_expansion'] = features['volatility_5'] / (features['volatility_20'] + 1e-10)
    
    # Mean-reversion indicator: how far price is from 20-period mean relative to ATR
    if 'atr14' in features.columns:
        sma20 = ti.sma(close, 20)
        features['mean_reversion_score'] = (close - sma20) / (features['atr14'] + 1e-10)
    
    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.ffill().fillna(0)
    
    # ========== FEATURE NORMALIZATION ==========
    if normalize:
        # Normalize price-based features relative to close price
        price_cols = ['close', 'open', 'high', 'low', 'ema9', 'ema21', 'ema50', 'ema200',
                      'bb_upper', 'bb_middle', 'bb_lower', 'highest_20', 'lowest_20']
        for col in price_cols:
            if col in features.columns:
                features[col] = features[col] / close - 1  # Relative to current close
        
        # Drop raw lag prices, constant 'close' (0.0), and duplicate usd_momentum_* aliases
        drop_cols = [c for c in features.columns if c.startswith('close_lag_')]
        drop_cols.extend(['close', 'usd_momentum_5', 'usd_momentum_10', 'usd_momentum_20'])
        features = features.drop(columns=drop_cols, errors='ignore')
    
    return features


def _get_label_sl_tp_params(pair: str = None, timeframe: str = None, settings: object = None) -> Dict:
    """Get SL/TP ATR multipliers matching live trading parameters.
    
    This ensures labels are created with the SAME SL/TP logic as live signal generation,
    preventing label-signal mismatch that causes false confidence in entries.
    
    Returns:
        Dict with 'atr_mult' (SL multiplier) and 'tp1_r' (TP1 as R-multiple)
    """
    if settings is None:
        from app.config import get_settings
        settings = get_settings()

    from ..mode_policy import resolve_strategy_mode, get_target_tp1_r

    strategy_mode = resolve_strategy_mode(settings)
    tp1_r = get_target_tp1_r(strategy_mode)

    # Detect pair type
    is_gold = pair and 'XAU' in pair.upper()
    is_jpy = pair and 'JPY' in pair.upper()
    tf = (timeframe or 'H1').upper()

    # ATR multipliers matching generator.py _calculate_sl_tp exactly
    if is_gold:
        if strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 0.6, 'M30': 0.8, 'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(tf, 1.0)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 0.7, 'M30': 0.9, 'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(tf, 1.1)
        else:
            atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.3, 'H4': 1.5, 'D1': 2.0}.get(tf, 1.3)
    elif is_jpy:
        if strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 0.6, 'M30': 0.8, 'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(tf, 1.0)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 0.7, 'M30': 0.9, 'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(tf, 1.1)
        else:
            atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(tf, 1.2)
    else:
        # Regular forex pairs
        if strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.4, 'H4': 1.8, 'D1': 2.2}.get(tf, 1.4)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 1.1, 'M30': 1.3, 'H1': 1.6, 'H4': 2.0, 'D1': 2.6}.get(tf, 1.6)
        else:
            atr_mult = {'M15': 1.2, 'M30': 1.5, 'H1': 1.8, 'H4': 2.2, 'D1': 3.0}.get(tf, 1.8)

    return {'atr_mult': atr_mult, 'tp1_r': tp1_r}


def _get_spread_cost(pair: str = None, settings: object = None) -> float:
    """Get spread cost in price units for the pair.
    
    Returns spread as a price distance (not pips) so it can be directly
    subtracted from TP distance / added to SL distance during labeling.
    This prevents the model from learning "profitable" trades that would
    actually lose money after spread.
    """
    if settings is None:
        from app.config import get_settings
        settings = get_settings()
    
    p = (pair or "").upper()
    if "XAU" in p:
        spread_pips = getattr(settings, 'BACKTEST_SPREAD_PIPS_GOLD', 3.5)
        pip_size = 0.1  # Gold: 1 pip = $0.10
    elif "JPY" in p:
        spread_pips = getattr(settings, 'BACKTEST_SPREAD_PIPS_JPY', 1.8)
        pip_size = 0.01
    elif "XAG" in p:
        spread_pips = getattr(settings, 'BACKTEST_SPREAD_PIPS_DEFAULT', 1.5)
        pip_size = 0.01
    else:
        spread_pips = getattr(settings, 'BACKTEST_SPREAD_PIPS_DEFAULT', 1.5)
        pip_size = 0.0001
    
    slippage_pips = getattr(settings, 'BACKTEST_SLIPPAGE_PIPS', 0.5)
    return (spread_pips + slippage_pips) * pip_size


def create_labels(df: pd.DataFrame, n_bars: int = 4, threshold: float = 0.001, 
                  use_trend_labels: bool = True, pair: str = None, 
                  timeframe: str = None) -> pd.Series:
    """
    Create labels for ML training
    
    Enhanced with trend-following labels:
    - Instead of just future return, considers trend continuation
    - Uses SL/TP-like logic matching LIVE TRADING parameters per pair/timeframe
    - SPREAD-AWARE: subtracts spread+slippage cost from TP, adds to SL
      so only trades that are profitable AFTER costs get labeled as signals
    
    Args:
        df: DataFrame with OHLCV data
        n_bars: Number of bars to look ahead
        threshold: Minimum return threshold
        use_trend_labels: Use enhanced trend-following labels
        pair: Trading pair (for strategy-aware SL/TP matching)
        timeframe: Timeframe (for strategy-aware SL/TP matching)
        
    Returns:
        Series with labels: 1 (long), -1 (short), 0 (neutral)
    """
    close = df['close']
    high = df['high']
    low = df['low']
    
    # Get spread cost in price units
    spread_cost = _get_spread_cost(pair)
    
    if not use_trend_labels:
        # Original simple label creation — now spread-aware
        future_close = close.shift(-n_bars)
        # Subtract spread cost from absolute returns before labeling
        raw_returns = (future_close - close)
        # LONG profit reduced by spread, SHORT profit reduced by spread
        net_long_return = (raw_returns - spread_cost) / close
        net_short_return = (-raw_returns - spread_cost) / close
        
        labels = pd.Series(0, index=df.index)
        labels[net_long_return > threshold] = 1
        labels[net_short_return > threshold] = -1
        return labels
    
    # ========== SPREAD-AWARE TREND-FOLLOWING LABELS ==========
    # Simulate: did price hit TP before SL within n_bars?
    # SL/TP matches LIVE trading parameters per pair/timeframe/strategy
    # Spread+slippage cost shrinks TP and widens effective SL
    
    labels = pd.Series(0, index=df.index)
    
    # Calculate ATR for dynamic thresholds
    from ..indicators.technical import TechnicalIndicators
    ti = TechnicalIndicators()
    atr = ti.atr(df, 14)
    
    # Get strategy-aware SL/TP parameters matching live trading
    sl_tp_params = _get_label_sl_tp_params(pair=pair, timeframe=timeframe)
    atr_mult = sl_tp_params['atr_mult']
    tp1_r = sl_tp_params['tp1_r']
    
    for i in range(len(df) - n_bars):
        entry = close.iloc[i]
        current_atr = atr.iloc[i] if not pd.isna(atr.iloc[i]) else entry * 0.001
        
        # Dynamic SL/TP based on ATR — MATCHES LIVE TRADING
        sl_distance = current_atr * atr_mult
        tp_distance = sl_distance * tp1_r
        
        # SPREAD-AWARE: spread eats into profit and makes SL effectively closer.
        # For LONG: entry at ask (higher), exit at bid (lower).
        # Net effect: TP needs EXTRA spread distance to net profit; SL triggers
        # sooner because entry already lost the spread.
        # So TP is FARTHER (harder to hit), SL is CLOSER (easier to hit).
        effective_tp = tp_distance + spread_cost  # FARTHER — need extra move to profit after spread
        effective_sl = sl_distance - spread_cost  # CLOSER — already paid spread, less move needed to lose
        
        # Skip if trade is fundamentally unviable after spread
        if effective_tp <= 0 or effective_sl <= 0:
            continue
        
        # For LONG: check if high hits TP before low hits SL
        long_tp = entry + effective_tp
        long_sl = entry - effective_sl
        
        # For SHORT: check if low hits TP before high hits SL
        short_tp = entry - effective_tp
        short_sl = entry + effective_sl
        
        long_hit_tp = False
        long_hit_sl = False
        short_hit_tp = False
        short_hit_sl = False
        
        # Look forward n_bars
        for j in range(1, min(n_bars + 1, len(df) - i)):
            future_high = high.iloc[i + j]
            future_low = low.iloc[i + j]
            
            # Check LONG outcome
            if not long_hit_tp and not long_hit_sl:
                if future_low <= long_sl:
                    long_hit_sl = True
                elif future_high >= long_tp:
                    long_hit_tp = True
            
            # Check SHORT outcome
            if not short_hit_tp and not short_hit_sl:
                if future_high >= short_sl:
                    short_hit_sl = True
                elif future_low <= short_tp:
                    short_hit_tp = True
        
        # Determine label based on which setup would have worked AFTER COSTS
        if long_hit_tp and not long_hit_sl:
            labels.iloc[i] = 1  # LONG would have profited after spread
        elif short_hit_tp and not short_hit_sl:
            labels.iloc[i] = -1  # SHORT would have profited after spread
        else:
            # Both or neither worked - use spread-adjusted return as tiebreaker
            if i + n_bars < len(close):
                future_return = (close.iloc[i + n_bars] - entry) / entry
                net_return = abs(future_return) - (spread_cost / entry)
                if net_return > threshold:
                    if future_return > 0 and not long_hit_sl:
                        labels.iloc[i] = 1
                    elif future_return < 0 and not short_hit_sl:
                        labels.iloc[i] = -1
                # else: stays 0 (neutral) — not enough profit after spread
    
    return labels


def prepare_training_data(df: pd.DataFrame, n_bars: int = 4, threshold: float = 0.001,
                          pair: str = None, timeframe: str = None,
                          use_execution_outcomes: bool = False,
                          settings: Optional[Any] = None,
                          execution_contract: Optional[Dict[str, Any]] = None,
                          **kwargs) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and labels for training
    
    Args:
        df: DataFrame with OHLCV data
        n_bars: Bars to look ahead for labels
        threshold: Return threshold for label classification
        pair: Trading pair (passed to create_labels for strategy-aware SL/TP)
        timeframe: Timeframe (passed to create_labels for strategy-aware SL/TP)
        use_execution_outcomes: If True, uses execution-outcome-aligned labels
        settings: Optional settings override
        execution_contract: Optional contract override
        **kwargs: Extra arguments passed to label creation
        
    Returns:
        Tuple of (features DataFrame, labels Series)
    """
    features = create_features(df)
    if use_execution_outcomes:
        from .execution_outcome import create_execution_outcome_labels
        from .evaluation import replay_execution_contract
        if settings is None:
            from app.config import get_settings
            settings = get_settings()
        if execution_contract is None:
            contract = replay_execution_contract(settings, timeframe or 'H1', pair)
        else:
            contract = dict(execution_contract)
        if n_bars is not None:
            contract['max_hold_bars'] = int(n_bars)
        effective_horizon = int(contract['max_hold_bars'])
        labels = create_execution_outcome_labels(
            df, pair=pair, timeframe=timeframe,
            settings=settings,
            execution_contract=contract,
            **kwargs
        )
    else:
        effective_horizon = int(n_bars)
        labels = create_labels(df, n_bars, threshold, pair=pair, timeframe=timeframe)
    
    # Remove last effective_horizon rows (no future data for labels)
    features = features.iloc[:-effective_horizon]
    labels = labels.iloc[:-effective_horizon]
    
    # Drop rows with NaN
    valid_idx = features.dropna().index.intersection(labels.dropna().index)
    features = features.loc[valid_idx]
    labels = labels.loc[valid_idx]
    
    return features, labels


def get_feature_columns() -> List[str]:
    """Get list of feature column names used in training"""
    return [
        'return_1', 'return_3', 'return_5', 'return_10', 'return_20',
        'volatility_5', 'volatility_10', 'volatility_20',
        'high_low_ratio', 'close_open_ratio',
        'body_size', 'upper_shadow', 'lower_shadow', 'body_to_range',
        'ema9_21_diff', 'ema21_50_diff', 'ema50_200_diff',
        'close_ema9_ratio', 'close_ema21_ratio', 'close_ema50_ratio',
        'rsi14', 'rsi7', 'rsi_diff',
        'macd', 'macd_signal', 'macd_hist', 'macd_hist_diff',
        'stoch_k', 'stoch_d', 'stoch_diff',
        'cci', 'williams_r',
        'atr_ratio',
        'bb_width', 'bb_position',
        'adx', 'plus_di', 'minus_di', 'di_diff',
        'close_to_high20', 'close_to_low20',
        'close_lag_1', 'close_lag_2', 'close_lag_3', 'close_lag_5',
        'return_lag_1', 'return_lag_2', 'return_lag_3', 'return_lag_5',
        'rsi_lag_1', 'rsi_lag_2', 'rsi_lag_3', 'rsi_lag_5'
    ]
