"""
Configuration module for Automate Analysis Forex
"""
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Telegram Configuration
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    
    # Trading Configuration
    MIN_CONFIDENCE: float = 0.75
    MONITOR_INTERVAL_SECONDS: int = 60
    ACCOUNT_SIZE: float = 10000.0
    RISK_PER_TRADE: float = 0.01
    
    # Signal Settings
    RR_RATIO: float = 2.0
    MAX_SIGNALS_PER_DAY: int = 10
    
    # Model Settings
    RETRAIN_INTERVAL_HOURS: int = 6
    LOOKBACK_BARS: int = 1000
    
    # MT5 Auto Trading Configuration
    MT5_ACCOUNT: int = 0  # MT5 account number
    MT5_PASSWORD: str = ""  # MT5 password
    MT5_SERVER: str = ""  # MT5 server (e.g., "Exness-MT5Real", "ForexIMF-MT5")
    MT5_AUTO_TRADE: bool = False  # Enable/disable auto trading
    MT5_AUTO_BREAKEVEN: bool = True  # Auto move SL to breakeven after TP1
    MT5_PARTIAL_CLOSE: bool = True  # Enable partial close at TP levels
    MT5_TRAILING_STOP: bool = True  # Enable trailing stop
    MT5_TRAILING_STOP_PIPS: int = 20  # Trailing stop distance in pips
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
HISTORY_DIR = BASE_DIR / "history"

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, HISTORY_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# Supported Trading Pairs
TRADING_PAIRS = [
    "EURUSD",  # EUR/USD
    "GBPUSD",  # GBP/USD
    "USDJPY",  # USD/JPY
    "AUDUSD",  # AUD/USD
    "USDCAD",  # USD/CAD
    "USDCHF",  # USD/CHF
    "XAUUSD",  # XAU/USD (Gold)
]

# Pair display names
PAIR_NAMES = {
    "EURUSD": "EUR/USD",
    "GBPUSD": "GBP/USD",
    "USDJPY": "USD/JPY",
    "AUDUSD": "AUD/USD",
    "USDCAD": "USD/CAD",
    "USDCHF": "USD/CHF",
    "XAUUSD": "XAU/USD",
}

# yfinance ticker mapping
YFINANCE_TICKERS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "XAUUSD": "GC=F",  # Gold futures
}

# Timeframes for analysis
TIMEFRAMES = {
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H4": "4h",
    "D1": "1d",
}

# Primary timeframe for signals
PRIMARY_TIMEFRAME = "H1"

# Timeframes used for signal generation
SIGNAL_TIMEFRAMES = ["H1", "H4", "D1"]

# Timeframe weights for confluence
TIMEFRAME_WEIGHTS = {
    "M15": 0.10,
    "M30": 0.15,
    "H1": 0.30,
    "H4": 0.25,
    "D1": 0.20,
}
