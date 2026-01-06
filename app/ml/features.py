"""
Feature Engineering Module - Prepare features for ML models
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from loguru import logger

from ..indicators.technical import compute_all_indicators, TechnicalIndicators


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create comprehensive feature set for ML models
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        DataFrame with all features
    """
    if df.empty or len(df) < 100:
        logger.warning("Insufficient data for feature creation")
        return pd.DataFrame()
    
    features = pd.DataFrame(index=df.index)
    
    # Price features
    features['close'] = df['close']
    features['open'] = df['open']
    features['high'] = df['high']
    features['low'] = df['low']
    features['volume'] = df['volume']
    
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
    
    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.ffill().fillna(0)
    
    return features


def create_labels(df: pd.DataFrame, n_bars: int = 4, threshold: float = 0.001) -> pd.Series:
    """
    Create labels for ML training
    
    Args:
        df: DataFrame with OHLCV data
        n_bars: Number of bars to look ahead
        threshold: Minimum return threshold
        
    Returns:
        Series with labels: 1 (long), -1 (short), 0 (neutral)
    """
    close = df['close']
    future_close = close.shift(-n_bars)
    returns = (future_close - close) / close
    
    labels = pd.Series(0, index=df.index)
    labels[returns > threshold] = 1
    labels[returns < -threshold] = -1
    
    return labels


def prepare_training_data(df: pd.DataFrame, n_bars: int = 4, threshold: float = 0.001) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and labels for training
    
    Args:
        df: DataFrame with OHLCV data
        n_bars: Bars to look ahead for labels
        threshold: Return threshold for label classification
        
    Returns:
        Tuple of (features DataFrame, labels Series)
    """
    features = create_features(df)
    labels = create_labels(df, n_bars, threshold)
    
    # Remove last n_bars rows (no future data for labels)
    features = features.iloc[:-n_bars]
    labels = labels.iloc[:-n_bars]
    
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
