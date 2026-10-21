"""
Market data fetcher.

Primary source is the local MetaTrader 5 terminal so training and live signals
use broker-aligned candles. yfinance is kept as a best-effort fallback for
manual analysis when MT5 is unavailable; cloud training calls _fetch_from_mt5
directly and therefore never falls back silently.
"""
from __future__ import annotations

from datetime import datetime
import threading
import time
from typing import Dict, Optional, Tuple

import pandas as pd
from loguru import logger

from ..config import TIMEFRAMES, YFINANCE_TICKERS, get_settings
from ..trade_evidence import account_scope


def broker_frame_matches(frame, settings):
    scope = account_scope(settings)
    return scope is not None and frame.attrs.get('data_source') == 'mt5' and frame.attrs.get('account_scope') == scope


class DataFetcher:
    def __init__(self):
        self.settings = get_settings()
        self._cache: Dict[Tuple[str, str, int], Tuple[datetime, pd.DataFrame]] = {}
        self._cache_ttl_seconds = 60
        self._mt5_lock = threading.RLock()

    def clear_cache(self, pair: Optional[str] = None) -> None:
        if pair is None:
            self._cache.clear()
            return
        pair_u = pair.upper().replace("/", "")
        for key in list(self._cache.keys()):
            if key[0] == pair_u:
                self._cache.pop(key, None)

    def fetch_ohlcv(self, pair: str, timeframe: str = "H1", limit: int = 500, use_cache: bool = True) -> pd.DataFrame:
        pair = pair.upper().replace("/", "")
        timeframe = timeframe.upper()
        scope = account_scope(self.settings) or {}
        key = (pair, timeframe, int(limit), scope.get('account_login'), scope.get('account_server'),
               getattr(self.settings, 'MT5_TERMINAL_PATH', None),
               bool(getattr(self.settings, 'ENABLE_YFINANCE_FALLBACK', False)))

        if use_cache:
            cached = self._cache.get(key)
            if cached:
                ts, df = cached
                if ((datetime.now() - ts).total_seconds() < self._cache_ttl_seconds
                        and (df.attrs.get('data_source') != 'mt5' or broker_frame_matches(df, self.settings))):
                    return df.copy()

        df = self._fetch_from_mt5(pair, timeframe, limit)
        if not df.empty and not broker_frame_matches(df, self.settings):
            df = pd.DataFrame()
        source = 'mt5'
        if df.empty and bool(getattr(self.settings, "ENABLE_YFINANCE_FALLBACK", False)):
            logger.warning(f"MT5 data unavailable for {pair} {timeframe}; trying yfinance fallback")
            df = self._fetch_from_yfinance(pair, timeframe, limit)
            source = 'yfinance'

        if account_scope(self.settings) != (scope or None):
            return pd.DataFrame()

        if not df.empty:
            df = self._normalize_ohlcv(df).tail(limit)
            df.attrs.update(data_source=source, data_timezone='UTC')
            if use_cache:
                self._cache[key] = (datetime.now(), df.copy())
        return df

    def _fetch_from_mt5(self, pair: str, timeframe: str = "H1", limit: int = 500) -> pd.DataFrame:
        try:
            import MetaTrader5 as mt5
        except ImportError:
            logger.debug("MetaTrader5 package not installed")
            return pd.DataFrame()

        tf = self._mt5_timeframe(mt5, timeframe)
        if tf is None:
            logger.warning(f"Unsupported MT5 timeframe: {timeframe}")
            return pd.DataFrame()

        with self._mt5_lock:
            if not self._ensure_mt5_initialized(mt5):
                return pd.DataFrame()

            expected = account_scope(self.settings)
            account = mt5.account_info()
            if expected is None or account is None or {
                    'account_login': str(account.login), 'account_server': account.server} != expected:
                logger.warning('Broker candle identity unavailable or mismatched; no data returned')
                return pd.DataFrame()

            symbol = self._resolve_mt5_symbol(mt5, pair)
            if not symbol:
                logger.warning(f"MT5 symbol not found for {pair}")
                return pd.DataFrame()

            for attempt in range(1, 4):
                try:
                    rates = mt5.copy_rates_from_pos(symbol, tf, 0, int(limit))
                    after = mt5.account_info()
                    if account_scope(self.settings) != expected or after is None or {
                            'account_login': str(after.login), 'account_server': after.server} != expected:
                        logger.warning('Broker identity changed during candle fetch; no data returned')
                        return pd.DataFrame()
                    if rates is not None and len(rates) > 0:
                        df = pd.DataFrame(rates)
                        df["time"] = pd.to_datetime(df["time"], unit="s")
                        df.set_index("time", inplace=True)
                        df.rename(columns={"tick_volume": "volume"}, inplace=True)
                        df = self._normalize_ohlcv(df)
                        df.attrs.update(data_source='mt5', data_timezone='UTC', account_scope=expected)
                        return df

                    last_error = mt5.last_error()
                    logger.warning(
                        f"No MT5 rates returned for {symbol} {timeframe} "
                        f"(attempt {attempt}/3): {last_error}"
                    )
                    time.sleep(0.35 * attempt)
                except Exception as e:
                    logger.warning(f"MT5 fetch attempt {attempt}/3 failed for {pair} {timeframe}: {e}")
                    time.sleep(0.35 * attempt)

            logger.error(f"MT5 fetch failed for {pair} {timeframe} after retries")
            return pd.DataFrame()

    def _fetch_from_yfinance(self, pair: str, timeframe: str = "H1", limit: int = 500) -> pd.DataFrame:
        ticker = YFINANCE_TICKERS.get(pair)
        if not ticker:
            return pd.DataFrame()

        try:
            import yfinance as yf
        except ImportError:
            logger.debug("yfinance package not installed")
            return pd.DataFrame()

        interval = TIMEFRAMES.get(timeframe.upper(), "1h")
        yf_interval = "1h" if timeframe.upper() == "H4" else interval
        fetch_limit = int(limit) * 4 if timeframe.upper() == "H4" else int(limit)
        period = self._yfinance_period(timeframe.upper(), fetch_limit)

        try:
            df = yf.download(ticker, period=period, interval=yf_interval, progress=False, auto_adjust=False)
            if df is None or df.empty:
                return pd.DataFrame()

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]

            df = df.rename(columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            })
            df = self._normalize_ohlcv(df)

            if timeframe.upper() == "H4" and not df.empty:
                df = df.resample("4H").agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }).dropna()

            return df.tail(limit)
        except Exception as e:
            logger.error(f"yfinance fetch failed for {pair} {timeframe}: {e}")
            return pd.DataFrame()

    def _ensure_mt5_initialized(self, mt5) -> bool:
        try:
            if mt5.terminal_info() is not None:
                return True

            # Only pass the terminal path to initialize(). Passing login /
            # password / server here together makes MT5 try to CREATE the
            # process with credentials, which fails with -10003 on non-standard
            # installs. Login is the MT5Trader's responsibility and is done via
            # mt5.login() after initialize() succeeds.
            terminal_path = getattr(self.settings, "MT5_TERMINAL_PATH", "") or None
            ok = mt5.initialize(path=terminal_path) if terminal_path else mt5.initialize()
            if not ok:
                logger.warning(f"MT5 initialize failed: {mt5.last_error()}")
            return bool(ok)
        except Exception as e:
            logger.warning(f"MT5 initialize error: {e}")
            return False

    def _resolve_mt5_symbol(self, mt5, pair: str) -> Optional[str]:
        candidates = [
            pair,
            f"{pair}m",
            f"{pair}.m",
            f"{pair}.s",
            f"{pair}pro",
            f"{pair}.pro",
        ]

        for symbol in candidates:
            info = mt5.symbol_info(symbol)
            if info:
                mt5.symbol_select(symbol, True)
                return symbol

        try:
            matches = mt5.symbols_get(f"*{pair}*") or []
            for item in matches:
                name = getattr(item, "name", "")
                if pair in name.upper().replace("/", ""):
                    mt5.symbol_select(name, True)
                    return name
        except Exception:
            pass

        return None

    @staticmethod
    def _mt5_timeframe(mt5, timeframe: str):
        mapping = {
            "M5": getattr(mt5, "TIMEFRAME_M5", None),
            "M15": getattr(mt5, "TIMEFRAME_M15", None),
            "M30": getattr(mt5, "TIMEFRAME_M30", None),
            "H1": getattr(mt5, "TIMEFRAME_H1", None),
            "H4": getattr(mt5, "TIMEFRAME_H4", None),
            "D1": getattr(mt5, "TIMEFRAME_D1", None),
        }
        return mapping.get(timeframe.upper())

    @staticmethod
    def _yfinance_period(timeframe: str, limit: int) -> str:
        if timeframe == "M5":
            return "30d"
        if timeframe in {"M15", "M30"}:
            return "60d"
        if timeframe in {"H1", "H4"}:
            days = max(60, min(730, int(limit / 24) + 30))
            return f"{days}d"
        if timeframe == "D1":
            days = max(365, min(3650, int(limit) + 30))
            return f"{days}d"
        return "730d"

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        if "volume" not in df.columns:
            df["volume"] = 0

        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            logger.warning(f"OHLCV data missing columns: {missing}")
            return pd.DataFrame()

        df = df[required].apply(pd.to_numeric, errors="coerce").dropna()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df


data_fetcher = DataFetcher()
