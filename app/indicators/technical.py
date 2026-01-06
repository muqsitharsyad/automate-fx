"""
Technical Indicators Module - Using TA-Lib for accurate calculations
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from loguru import logger

# Try to import TA-Lib
try:
    import talib
    HAS_TALIB = True
    logger.info("TA-Lib loaded successfully")
except ImportError:
    HAS_TALIB = False
    logger.warning("TA-Lib not available. Install with: pip install ta_lib-0.6.3-cp311-cp311-win_amd64.whl")


def ensure_talib():
    """Ensure TA-Lib is available"""
    if not HAS_TALIB:
        raise RuntimeError(
            "TA-Lib not available. Please install the local wheel:\n"
            "pip install ta_lib-0.6.3-cp311-cp311-win_amd64.whl"
        )


def to_double(data) -> np.ndarray:
    """Convert data to float64 (double) for TA-Lib compatibility"""
    if isinstance(data, pd.Series):
        return data.astype(np.float64).values
    elif isinstance(data, pd.DataFrame):
        return data.astype(np.float64).values
    elif isinstance(data, np.ndarray):
        return data.astype(np.float64)
    return np.asarray(data, dtype=np.float64)


class TechnicalIndicators:
    """Calculate technical indicators using TA-Lib for trading analysis"""
    
    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average"""
        if HAS_TALIB:
            result = talib.EMA(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        return series.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average"""
        if HAS_TALIB:
            result = talib.SMA(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        return series.rolling(window=period, min_periods=1).mean()
    
    @staticmethod
    def rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        if HAS_TALIB:
            result = talib.RSI(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        # Fallback implementation
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta.where(delta < 0, 0))
        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """MACD - Moving Average Convergence Divergence"""
        if HAS_TALIB:
            macd_line, signal_line, histogram = talib.MACD(
                to_double(series), fastperiod=fast, slowperiod=slow, signalperiod=signal
            )
            return {
                'macd': pd.Series(macd_line, index=series.index),
                'macd_signal': pd.Series(signal_line, index=series.index),
                'macd_hist': pd.Series(histogram, index=series.index)
            }
        # Fallback
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return {'macd': macd_line, 'macd_signal': signal_line, 'macd_hist': histogram}
    
    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average True Range"""
        if HAS_TALIB:
            result = talib.ATR(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            return pd.Series(result, index=df.index)
        # Fallback
        high, low, close = df['high'], df['low'], df['close']
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> Dict[str, pd.Series]:
        """Bollinger Bands"""
        if HAS_TALIB:
            upper, middle, lower = talib.BBANDS(
                to_double(series), timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev, matype=0
            )
            return {
                'bb_upper': pd.Series(upper, index=series.index),
                'bb_middle': pd.Series(middle, index=series.index),
                'bb_lower': pd.Series(lower, index=series.index)
            }
        # Fallback
        middle = series.rolling(window=period, min_periods=1).mean()
        std = series.rolling(window=period, min_periods=1).std()
        return {
            'bb_upper': middle + (std_dev * std),
            'bb_middle': middle,
            'bb_lower': middle - (std_dev * std)
        }
    
    @staticmethod
    def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> Dict[str, pd.Series]:
        """Stochastic Oscillator"""
        if HAS_TALIB:
            slowk, slowd = talib.STOCH(
                to_double(df['high']), to_double(df['low']), to_double(df['close']),
                fastk_period=k_period, slowk_period=d_period, slowk_matype=0,
                slowd_period=d_period, slowd_matype=0
            )
            return {
                'stoch_k': pd.Series(slowk, index=df.index),
                'stoch_d': pd.Series(slowd, index=df.index)
            }
        # Fallback
        low_min = df['low'].rolling(window=k_period, min_periods=1).min()
        high_max = df['high'].rolling(window=k_period, min_periods=1).max()
        stoch_k = 100 * ((df['close'] - low_min) / (high_max - low_min + 1e-10))
        stoch_d = stoch_k.rolling(window=d_period, min_periods=1).mean()
        return {'stoch_k': stoch_k, 'stoch_d': stoch_d}
    
    @staticmethod
    def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
        """Commodity Channel Index"""
        if HAS_TALIB:
            result = talib.CCI(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            return pd.Series(result, index=df.index)
        # Fallback
        tp = (df['high'] + df['low'] + df['close']) / 3
        sma_tp = tp.rolling(window=period, min_periods=1).mean()
        mad = tp.rolling(window=period, min_periods=1).apply(
            lambda x: np.abs(x - x.mean()).mean(), raw=True
        )
        return (tp - sma_tp) / (0.015 * mad + 1e-10)
    
    @staticmethod
    def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Williams %R"""
        if HAS_TALIB:
            result = talib.WILLR(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            return pd.Series(result, index=df.index)
        # Fallback
        highest_high = df['high'].rolling(window=period, min_periods=1).max()
        lowest_low = df['low'].rolling(window=period, min_periods=1).min()
        return -100 * ((highest_high - df['close']) / (highest_high - lowest_low + 1e-10))
    
    @staticmethod
    def adx(df: pd.DataFrame, period: int = 14) -> Dict[str, pd.Series]:
        """Average Directional Index"""
        if HAS_TALIB:
            adx_val = talib.ADX(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            plus_di = talib.PLUS_DI(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            minus_di = talib.MINUS_DI(to_double(df['high']), to_double(df['low']), to_double(df['close']), timeperiod=period)
            return {
                'adx': pd.Series(adx_val, index=df.index),
                'plus_di': pd.Series(plus_di, index=df.index),
                'minus_di': pd.Series(minus_di, index=df.index)
            }
        # Fallback
        high, low, close = df['high'], df['low'], df['close']
        plus_dm = high.diff()
        minus_dm = low.diff().abs()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(span=period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10))
        minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10))
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10))
        adx_val = dx.ewm(span=period, adjust=False).mean()
        return {'adx': adx_val, 'plus_di': plus_di, 'minus_di': minus_di}
    
    @staticmethod
    def obv(df: pd.DataFrame) -> pd.Series:
        """On-Balance Volume"""
        if HAS_TALIB:
            result = talib.OBV(to_double(df['close']), to_double(df['volume']))
            return pd.Series(result, index=df.index)
        return (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
    
    @staticmethod
    def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Money Flow Index"""
        if HAS_TALIB:
            result = talib.MFI(to_double(df['high']), to_double(df['low']), to_double(df['close']), to_double(df['volume']), timeperiod=period)
            return pd.Series(result, index=df.index)
        # Fallback - simplified
        tp = (df['high'] + df['low'] + df['close']) / 3
        mf = tp * df['volume']
        positive_mf = mf.where(tp > tp.shift(), 0).rolling(period).sum()
        negative_mf = mf.where(tp < tp.shift(), 0).rolling(period).sum()
        mfi = 100 - (100 / (1 + positive_mf / (negative_mf + 1e-10)))
        return mfi
    
    @staticmethod
    def roc(series: pd.Series, period: int = 10) -> pd.Series:
        """Rate of Change"""
        if HAS_TALIB:
            result = talib.ROC(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        return ((series - series.shift(period)) / series.shift(period)) * 100
    
    @staticmethod
    def mom(series: pd.Series, period: int = 10) -> pd.Series:
        """Momentum"""
        if HAS_TALIB:
            result = talib.MOM(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        return series - series.shift(period)
    
    @staticmethod
    def dema(series: pd.Series, period: int = 30) -> pd.Series:
        """Double Exponential Moving Average"""
        if HAS_TALIB:
            result = talib.DEMA(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        ema1 = series.ewm(span=period, adjust=False).mean()
        ema2 = ema1.ewm(span=period, adjust=False).mean()
        return 2 * ema1 - ema2
    
    @staticmethod
    def tema(series: pd.Series, period: int = 30) -> pd.Series:
        """Triple Exponential Moving Average"""
        if HAS_TALIB:
            result = talib.TEMA(to_double(series), timeperiod=period)
            return pd.Series(result, index=series.index)
        ema1 = series.ewm(span=period, adjust=False).mean()
        ema2 = ema1.ewm(span=period, adjust=False).mean()
        ema3 = ema2.ewm(span=period, adjust=False).mean()
        return 3 * ema1 - 3 * ema2 + ema3
    
    @staticmethod
    def sar(df: pd.DataFrame, acceleration: float = 0.02, maximum: float = 0.2) -> pd.Series:
        """Parabolic SAR"""
        if HAS_TALIB:
            result = talib.SAR(to_double(df['high']), to_double(df['low']), acceleration=acceleration, maximum=maximum)
            return pd.Series(result, index=df.index)
        # SAR is complex - return None if TA-Lib not available
        return pd.Series(np.nan, index=df.index)
    
    @staticmethod
    def cdl_patterns(df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Candlestick Pattern Recognition"""
        patterns = {}
        if HAS_TALIB:
            o = to_double(df['open'])
            h = to_double(df['high'])
            l = to_double(df['low'])
            c = to_double(df['close'])
            
            # Bullish patterns
            patterns['cdl_hammer'] = pd.Series(talib.CDLHAMMER(o, h, l, c), index=df.index)
            patterns['cdl_engulfing'] = pd.Series(talib.CDLENGULFING(o, h, l, c), index=df.index)
            patterns['cdl_morning_star'] = pd.Series(talib.CDLMORNINGSTAR(o, h, l, c), index=df.index)
            patterns['cdl_three_white'] = pd.Series(talib.CDL3WHITESOLDIERS(o, h, l, c), index=df.index)
            
            # Bearish patterns
            patterns['cdl_shooting_star'] = pd.Series(talib.CDLSHOOTINGSTAR(o, h, l, c), index=df.index)
            patterns['cdl_evening_star'] = pd.Series(talib.CDLEVENINGSTAR(o, h, l, c), index=df.index)
            patterns['cdl_three_black'] = pd.Series(talib.CDL3BLACKCROWS(o, h, l, c), index=df.index)
            patterns['cdl_hanging_man'] = pd.Series(talib.CDLHANGINGMAN(o, h, l, c), index=df.index)
            
            # Continuation/reversal
            patterns['cdl_doji'] = pd.Series(talib.CDLDOJI(o, h, l, c), index=df.index)
            patterns['cdl_marubozu'] = pd.Series(talib.CDLMARUBOZU(o, h, l, c), index=df.index)
        
        return patterns
    
    @staticmethod
    def vwap(df: pd.DataFrame) -> pd.Series:
        """Volume Weighted Average Price (approximation for FX)"""
        tp = (df['high'] + df['low'] + df['close']) / 3
        return (tp * df['volume']).cumsum() / (df['volume'].cumsum() + 1e-10)
    
    @staticmethod
    def pivot_points(df: pd.DataFrame) -> Dict[str, float]:
        """Calculate pivot points from previous bar"""
        if len(df) < 2:
            return {}
        prev = df.iloc[-2]
        pivot = (prev['high'] + prev['low'] + prev['close']) / 3
        return {
            'pivot': pivot,
            'r1': 2 * pivot - prev['low'],
            'r2': pivot + (prev['high'] - prev['low']),
            'r3': prev['high'] + 2 * (pivot - prev['low']),
            's1': 2 * pivot - prev['high'],
            's2': pivot - (prev['high'] - prev['low']),
            's3': prev['low'] - 2 * (prev['high'] - pivot)
        }
    
    @staticmethod
    def keltner_channels(df: pd.DataFrame, ema_period: int = 20, atr_period: int = 10, multiplier: float = 2.0) -> Dict[str, pd.Series]:
        """Keltner Channels"""
        close = df['close']
        middle = TechnicalIndicators.ema(close, ema_period)
        atr = TechnicalIndicators.atr(df, atr_period)
        return {
            'kc_upper': middle + (multiplier * atr),
            'kc_middle': middle,
            'kc_lower': middle - (multiplier * atr)
        }
    
    @staticmethod
    def ichimoku(df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Ichimoku Cloud"""
        high, low, close = df['high'], df['low'], df['close']
        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(26)
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
        chikou = close.shift(-26)
        return {
            'tenkan': tenkan,
            'kijun': kijun,
            'senkou_a': senkou_a,
            'senkou_b': senkou_b,
            'chikou': chikou
        }


def compute_all_indicators(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute all technical indicators for a DataFrame using TA-Lib
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        Dictionary of indicator values
    """
    if df.empty or len(df) < 50:
        logger.warning("Insufficient data for indicator calculation")
        return {}
    
    # Ensure all numeric columns are float64 for TA-Lib compatibility
    df = df.copy()
    for col in ['open', 'high', 'low', 'close', 'volume']:
        if col in df.columns:
            df[col] = df[col].astype(np.float64)
    
    ti = TechnicalIndicators()
    close = df['close']
    
    indicators = {}
    
    # Trend Indicators (Moving Averages)
    indicators['ema9'] = ti.ema(close, 9)
    indicators['ema21'] = ti.ema(close, 21)
    indicators['ema50'] = ti.ema(close, 50)
    indicators['ema200'] = ti.ema(close, 200)
    indicators['sma20'] = ti.sma(close, 20)
    indicators['sma50'] = ti.sma(close, 50)
    indicators['dema'] = ti.dema(close, 30)
    indicators['tema'] = ti.tema(close, 30)
    
    # Momentum Indicators
    indicators['rsi14'] = ti.rsi(close, 14)
    indicators['rsi7'] = ti.rsi(close, 7)
    indicators.update(ti.macd(close))
    indicators.update(ti.stochastic(df))
    indicators['cci20'] = ti.cci(df, 20)
    indicators['williams_r'] = ti.williams_r(df, 14)
    indicators['roc'] = ti.roc(close, 10)
    indicators['mom'] = ti.mom(close, 10)
    
    # Money Flow
    if df['volume'].sum() > 0:
        indicators['mfi'] = ti.mfi(df, 14)
    
    # Volatility Indicators
    indicators['atr14'] = ti.atr(df, 14)
    indicators.update(ti.bollinger_bands(close, 20, 2))
    indicators.update(ti.keltner_channels(df))
    
    # Trend Strength
    adx_data = ti.adx(df, 14)
    indicators.update(adx_data)
    
    # Parabolic SAR
    indicators['sar'] = ti.sar(df)
    
    # Volume Indicators
    if df['volume'].sum() > 0:
        indicators['obv'] = ti.obv(df)
        indicators['volume_sma'] = ti.sma(df['volume'], 20)
    
    # Ichimoku Cloud
    if len(df) >= 52:
        indicators.update(ti.ichimoku(df))
    
    # Candlestick Patterns (if TA-Lib available)
    if HAS_TALIB:
        patterns = ti.cdl_patterns(df)
        indicators.update(patterns)
    
    return indicators


def get_latest_indicators(df: pd.DataFrame) -> Dict[str, float]:
    """Get the latest values of all indicators"""
    indicators = compute_all_indicators(df)
    
    latest = {}
    for key, value in indicators.items():
        if isinstance(value, pd.Series):
            latest[key] = float(value.iloc[-1]) if not pd.isna(value.iloc[-1]) else 0.0
        else:
            latest[key] = float(value) if not pd.isna(value) else 0.0
    
    return latest
