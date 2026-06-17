"""
Data Fetcher - Retrieves market data from various sources

Priority: MT5 (real-time, no delay) → yfinance (fallback)
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict
import asyncio
import time
import random
import logging
import warnings
import sys
import os
from contextlib import contextmanager
from loguru import logger

# Suppress yfinance verbose error messages
logging.getLogger('yfinance').setLevel(logging.CRITICAL)
warnings.filterwarnings('ignore', category=FutureWarning, module='yfinance')


@contextmanager
def suppress_stdout():
    """Temporarily suppress stdout (yfinance prints errors to stdout)"""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    logger.warning("yfinance not installed")

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

from ..config import YFINANCE_TICKERS, TIMEFRAMES, DATA_DIR


# MT5 timeframe mapping
MT5_TIMEFRAMES = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
    "W1": "TIMEFRAME_W1",
    "MN1": "TIMEFRAME_MN1",
}


class DataFetcher:
    """Fetches market data from MT5 (primary) or yfinance (fallback)"""
    
    def __init__(self):
        self._cache: Dict[str, pd.DataFrame] = {}
        self._cache_time: Dict[str, datetime] = {}
        self._cache_source: Dict[str, str] = {}  # 'mt5' or 'yfinance'
        self._cache_duration = timedelta(minutes=1)
        self._max_retries = 3
        self._base_delay = 2.0  # Base delay in seconds for retry
        self._mt5_symbol_cache: Dict[str, str] = {}  # pair -> MT5 symbol name
        # MT5 availability cooldown: avoid hammering MT5 health checks when terminal
        # is briefly unavailable (e.g., reconnecting). Skip MT5 attempts for N seconds
        # after the last failed availability probe.
        self._mt5_last_fail_time: Optional[datetime] = None
        self._mt5_cooldown_seconds: int = 30
    
    # ========== MT5 DATA METHODS ==========
    
    def _is_mt5_available(self) -> bool:
        """Check if MT5 is connected and available for data fetching"""
        if not HAS_MT5:
            return False

        # Check cooldown: skip MT5 probe if we recently failed
        if self._mt5_last_fail_time is not None:
            elapsed = (datetime.now(timezone.utc) - self._mt5_last_fail_time).total_seconds()
            if elapsed < self._mt5_cooldown_seconds:
                return False

        try:
            # Check if MT5 is initialized by getting terminal info
            terminal_info = mt5.terminal_info()
            if terminal_info is not None:
                # MT5 is available, reset cooldown
                self._mt5_last_fail_time = None
                return True
            else:
                self._mt5_last_fail_time = datetime.now(timezone.utc)
                return False
        except Exception:
            self._mt5_last_fail_time = datetime.now(timezone.utc)
            return False
    
    def _get_mt5_timeframe(self, timeframe: str):
        """Convert timeframe string to MT5 timeframe constant"""
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
            "W1": mt5.TIMEFRAME_W1,
            "MN1": mt5.TIMEFRAME_MN1,
        }
        return tf_map.get(timeframe)
    
    def _resolve_mt5_symbol(self, pair: str) -> Optional[str]:
        """Resolve the actual MT5 symbol name (handles broker suffixes like 'm', '.s', etc.)"""
        if pair in self._mt5_symbol_cache:
            return self._mt5_symbol_cache[pair]
        
        suffixes = ['', 'm', '.s', 'pro', '.m', '_m']
        for suffix in suffixes:
            symbol_name = f"{pair}{suffix}"
            info = mt5.symbol_info(symbol_name)
            if info is not None:
                # Ensure symbol is visible in Market Watch
                if not info.visible:
                    mt5.symbol_select(symbol_name, True)
                self._mt5_symbol_cache[pair] = symbol_name
                return symbol_name
        
        return None
    
    def _fetch_from_mt5(self, pair: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Fetch OHLCV data directly from MT5 terminal
        
        Args:
            pair: Trading pair (e.g., EURUSD)
            timeframe: Timeframe string (H1, H4, D1, etc.)
            limit: Number of bars to fetch
            
        Returns:
            DataFrame with columns: open, high, low, close, volume
            Empty DataFrame if MT5 unavailable or fetch fails
        """
        if not self._is_mt5_available():
            return pd.DataFrame()
        
        mt5_tf = self._get_mt5_timeframe(timeframe)
        if mt5_tf is None:
            logger.debug(f"Unsupported MT5 timeframe: {timeframe}")
            return pd.DataFrame()
        
        symbol = self._resolve_mt5_symbol(pair)
        if symbol is None:
            logger.debug(f"MT5 symbol not found for {pair}")
            return pd.DataFrame()
        
        try:
            # Fetch rates from current position backwards
            rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, limit)
            
            if rates is None or len(rates) == 0:
                logger.debug(f"MT5 returned no data for {pair} {timeframe}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(rates)
            
            # Convert time column to datetime index
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            
            # Rename columns to standard format
            df = df.rename(columns={
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'tick_volume': 'volume',  # MT5 uses tick_volume for forex
                'real_volume': 'real_volume',
            })
            
            # Keep only OHLCV columns
            keep_cols = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns]
            
            # If no volume column from tick_volume, try real_volume
            if 'volume' not in keep_cols and 'real_volume' in df.columns:
                df['volume'] = df['real_volume']
                keep_cols.append('volume')
            
            # If still no volume, create zero volume
            if 'volume' not in keep_cols:
                df['volume'] = 0
                keep_cols.append('volume')
            
            df = df[keep_cols].copy()
            df = df.dropna()
            
            logger.info(f"Fetched {len(df)} bars for {pair} {timeframe} from MT5")
            return df
            
        except Exception as e:
            logger.debug(f"MT5 data fetch failed for {pair} {timeframe}: {e}")
            return pd.DataFrame()
    
    # ========== YFINANCE DATA METHODS ==========
    
    def _get_yf_ticker(self, pair: str) -> str:
        """Get yfinance ticker symbol"""
        return YFINANCE_TICKERS.get(pair, f"{pair}=X")
    
    def _get_yf_interval(self, timeframe: str) -> str:
        """Convert timeframe to yfinance interval"""
        return TIMEFRAMES.get(timeframe, "1h")
    
    def _get_period(self, timeframe: str, limit: int) -> str:
        """Calculate appropriate period based on timeframe and limit"""
        tf_minutes = {
            "M5": 5,
            "M15": 15,
            "M30": 30,
            "H1": 60,
            "H4": 240,
            "D1": 1440,
        }
        minutes = tf_minutes.get(timeframe, 60)
        total_minutes = minutes * limit
        days = (total_minutes // 1440) + 10  # Add buffer
        
        if days <= 7:
            return "7d"
        elif days <= 30:
            return "1mo"
        elif days <= 90:
            return "3mo"
        elif days <= 180:
            return "6mo"
        elif days <= 365:
            return "1y"
        else:
            return "2y"
    
    def _calculate_start_end_dates(self, timeframe: str, limit: int):
        """Calculate explicit start and end dates with yfinance limits"""
        tf_minutes = {
            "M5": 5,
            "M15": 15,
            "M30": 30,
            "H1": 60,
            "H4": 240,
            "D1": 1440,
        }
        minutes = tf_minutes.get(timeframe, 60)
        total_minutes = minutes * limit
        
        # Use timezone-aware datetimes
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(minutes=total_minutes + (1440 * 5))  # Add 5 days buffer
        
        # yfinance data limits:
        # - Intraday (M15, M30, H1, H4): max 730 days
        # - Daily: max 5+ years
        max_days_back = {
            "M5": 60,     # ~60 days for 5min
            "M15": 60,    # ~60 days for 15min
            "M30": 60,    # ~60 days for 30min
            "H1": 730,    # ~2 years for hourly
            "H4": 730,    # ~2 years for 4h
            "D1": 1825,   # ~5 years for daily
        }
        
        max_days = max_days_back.get(timeframe, 730)
        earliest_allowed = end_date - timedelta(days=max_days - 5)  # Buffer of 5 days
        
        if start_date < earliest_allowed:
            start_date = earliest_allowed
        
        return start_date, end_date
    
    def fetch_ohlcv(self, pair: str, timeframe: str = "H1", limit: int = 500) -> pd.DataFrame:
        """
        Fetch OHLCV data for a trading pair
        
        Priority: MT5 (real-time) → yfinance (fallback) → cache
        
        Args:
            pair: Trading pair symbol (e.g., EURUSD)
            timeframe: Timeframe (M15, M30, H1, H4, D1)
            limit: Number of bars to fetch
            
        Returns:
            DataFrame with columns: open, high, low, close, volume
        """
        cache_key = f"{pair}_{timeframe}"

        # Check cache
        if cache_key in self._cache:
            cache_time = self._cache_time.get(cache_key)
            if cache_time and datetime.now(timezone.utc) - cache_time < self._cache_duration:
                # If cached data came from yfinance but MT5 is now available,
                # invalidate the cache so we re-fetch from MT5 (real-time, no delay)
                cached_source = self._cache_source.get(cache_key)
                if cached_source == 'yfinance' and self._is_mt5_available():
                    logger.debug(f"Invalidating yfinance cache for {cache_key} (MT5 now available)")
                    self._cache.pop(cache_key, None)
                    self._cache_time.pop(cache_key, None)
                    self._cache_source.pop(cache_key, None)
                else:
                    logger.debug(f"Using cached data for {cache_key}")
                    return self._cache[cache_key].tail(limit)

        # ========== PRIORITY 1: MT5 (real-time, no delay) ==========
        df = self._fetch_from_mt5(pair, timeframe, limit)

        if df is not None and not df.empty and len(df) >= min(limit * 0.5, 100):
            # MT5 data is good - cache and return
            self._cache[cache_key] = df
            self._cache_time[cache_key] = datetime.now(timezone.utc)
            self._cache_source[cache_key] = 'mt5'
            return df.tail(limit)
        elif df is not None and not df.empty:
            # MT5 returned some data but not enough (e.g., limited history)
            logger.info(f"MT5 returned only {len(df)} bars for {pair} {timeframe} (need {limit}), trying yfinance for more history")

        # ========== PRIORITY 2: yfinance (fallback) ==========
        df = self._fetch_from_yfinance(pair, timeframe, limit)

        if df is not None and not df.empty:
            self._cache[cache_key] = df
            self._cache_time[cache_key] = datetime.now(timezone.utc)
            self._cache_source[cache_key] = 'yfinance'
            return df.tail(limit)
        
        # ========== PRIORITY 3: cache ==========
        if cache_key in self._cache:
            logger.info(f"Using cached data for {pair}")
            return self._cache[cache_key].tail(limit)
        
        return pd.DataFrame()
    
    def _fetch_from_yfinance(self, pair: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Fetch OHLCV data from yfinance (fallback source)
        
        Args:
            pair: Trading pair symbol
            timeframe: Timeframe string
            limit: Number of bars
            
        Returns:
            DataFrame with OHLCV data or empty DataFrame
        """
        if not HAS_YFINANCE:
            logger.error("yfinance not installed")
            return pd.DataFrame()
        
        ticker = self._get_yf_ticker(pair)
        interval = self._get_yf_interval(timeframe)
        
        logger.info(f"Fetching {pair} {timeframe} data from yfinance")
        
        # Use explicit start/end dates to avoid yfinance datetime bug
        start_date, end_date = self._calculate_start_end_dates(timeframe, limit)
        
        df = pd.DataFrame()
        last_error = None
        
        # Retry loop with exponential backoff
        for attempt in range(self._max_retries):
            try:
                # Add small random delay to avoid rate limiting
                if attempt > 0:
                    delay = self._base_delay * (2 ** attempt) + random.uniform(0.5, 1.5)
                    logger.debug(f"Retry {attempt + 1}/{self._max_retries} for {pair} after {delay:.1f}s delay")
                    time.sleep(delay)
                
                # Method 1: Try yf.download first (suppress yfinance stdout errors)
                with suppress_stdout():
                    df = yf.download(
                        ticker,
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        interval=interval,
                        progress=False,
                        auto_adjust=True,
                        prepost=False
                    )
                
                # If download returns empty, try Ticker.history as fallback
                if df is None or df.empty:
                    logger.debug(f"yf.download returned empty for {pair}, trying Ticker.history")
                    with suppress_stdout():
                        ticker_obj = yf.Ticker(ticker)
                        df = ticker_obj.history(
                            start=start_date.strftime('%Y-%m-%d'),
                            end=end_date.strftime('%Y-%m-%d'),
                            interval=interval,
                            auto_adjust=True,
                            prepost=False
                        )
                
                # Check if we got valid data
                if df is not None and not df.empty:
                    break
                    
            except TypeError as e:
                # Known yfinance 1.0 issue: 'NoneType' object is not subscriptable
                last_error = e
                logger.debug(f"Attempt {attempt + 1} failed for {pair}: {e}")
                continue
            except Exception as e:
                last_error = e
                logger.debug(f"Attempt {attempt + 1} failed for {pair}: {e}")
                continue
        
        if df is None or df.empty:
            if last_error:
                logger.warning(f"No data from yfinance for {pair} after {self._max_retries} attempts: {last_error}")
            else:
                logger.warning(f"No data from yfinance for {pair}")
            return pd.DataFrame()
        
        try:
            # Handle multi-level columns from yf.download (yfinance 1.0+)
            if isinstance(df.columns, pd.MultiIndex):
                # yfinance 1.0 format: (Price, Ticker) -> take first level (Price)
                df = df.droplevel(level=1, axis=1)
            
            # Standardize column names to lowercase
            df.columns = [c.lower() if isinstance(c, str) else str(c).lower() for c in df.columns]
            
            # Keep only OHLCV columns
            required_cols = ["open", "high", "low", "close", "volume"]
            available_cols = [c for c in required_cols if c in df.columns]
            
            if len(available_cols) < 4:  # At minimum need OHLC
                logger.warning(f"Insufficient columns for {pair}: {df.columns.tolist()}")
                return pd.DataFrame()
            
            df = df[available_cols].copy()
            df = df.dropna()
            
            logger.info(f"Fetched {len(df)} bars for {pair} {timeframe} from yfinance")
            return df.tail(limit)
            
        except Exception as e:
            logger.error(f"Error processing yfinance data for {pair}: {e}")
            return pd.DataFrame()
    
    async def fetch_ohlcv_async(self, pair: str, timeframe: str = "H1", limit: int = 500) -> pd.DataFrame:
        """Async wrapper for fetch_ohlcv"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch_ohlcv, pair, timeframe, limit)
    
    def fetch_multi_timeframe(self, pair: str, timeframes: list = None, limit: int = 500) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple timeframes
        
        Args:
            pair: Trading pair symbol
            timeframes: List of timeframes to fetch
            limit: Number of bars per timeframe
            
        Returns:
            Dict mapping timeframe to DataFrame
        """
        if timeframes is None:
            timeframes = list(TIMEFRAMES.keys())
        
        result = {}
        for tf in timeframes:
            df = self.fetch_ohlcv(pair, tf, limit)
            if not df.empty:
                result[tf] = df
        
        return result
    
    def clear_cache(self, pair: str = None, timeframe: str = None):
        """Clear data cache

        Args:
            pair: Trading pair (e.g., EURUSD). If None, clear all cache.
            timeframe: Timeframe (e.g., H1). Requires pair if specified.
        """
        if pair and timeframe:
            cache_key = f"{pair}_{timeframe}"
            self._cache.pop(cache_key, None)
            self._cache_time.pop(cache_key, None)
            self._cache_source.pop(cache_key, None)
        elif pair:
            keys_to_remove = [k for k in self._cache.keys() if k.startswith(f"{pair}_")]
            for k in keys_to_remove:
                self._cache.pop(k, None)
                self._cache_time.pop(k, None)
                self._cache_source.pop(k, None)
        else:
            self._cache.clear()
            self._cache_time.clear()
            self._cache_source.clear()

    def is_mt5_source(self) -> bool:
        """Check if MT5 is available and the most recent fetch was from MT5.

        Returns:
            True if MT5 is currently available. Note: this doesn't track which
            source was used for a specific pair; use _cache_source for that.
        """
        return self._is_mt5_available()


# Global instance
data_fetcher = DataFetcher()
