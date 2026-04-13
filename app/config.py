"""
Configuration module for Automate Analysis Forex
"""
from pathlib import Path
from typing import List
from datetime import datetime, timedelta
from pydantic_settings import BaseSettings
from functools import lru_cache
from loguru import logger


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Telegram Configuration
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    
    # Trading Configuration
    MIN_CONFIDENCE: float = 0.70
    MONITOR_INTERVAL_SECONDS: int = 60  # Legacy - kept for compatibility
    POSITION_CHECK_INTERVAL: int = 30   # How often to check positions (trailing, breakeven, partial close)
    SIGNAL_CHECK_INTERVAL: int = 180    # How often to generate new signals (3 min for faster entry)
    ACCOUNT_SIZE: float = 10000.0
    RISK_PER_TRADE: float = 0.01
    
    # Signal Settings
    RR_RATIO: float = 2.0  # Legacy - each strategy mode now has own RR values
    MAX_SIGNALS_PER_DAY: int = 10
    TP_STRATEGY: str = "AUTO"  # AUTO, AGGRESSIVE, HYBRID, or CONSERVATIVE
    AGGRESSIVE_THRESHOLD: float = 500.0   # AUTO mode: Below this = AGGRESSIVE
    PRO_TRADER_THRESHOLD: float = 1000.0  # AUTO mode: Above this = PRO_TRADER, between = HYBRID
    
    # Risk Management
    MAX_OPEN_POSITIONS: int = 4  # Max concurrent positions
    MAX_DAILY_RISK_PERCENT: float = 5.0  # Max daily risk as % of account
    MAX_DAILY_LOSS_PERCENT: float = 3.0  # Stop trading after this % loss in a day
    BLOCK_CORRELATED_PAIRS: bool = True  # Don't open if correlated pair already open
    
    # ML Model Quality Safeguards
    MIN_CV_ACCURACY: float = 0.35  # Minimum cross-validation accuracy (reject models below this)
    MIN_REALISTIC_WIN_RATE: float = 0.45  # Minimum realistic backtest win rate to trust model
    MAX_CONSECUTIVE_LOSSES: int = 3  # Stop trading after this many consecutive SL hits
    CONSECUTIVE_LOSS_COOLDOWN_HOURS: int = 4  # Hours to wait after hitting consecutive loss limit
    REQUIRE_TREND_ALIGNMENT: bool = True  # Only trade in direction of major trend
    
    # Multi-Timeframe Confluence Settings
    ENABLE_MTF_CONFLUENCE: bool = True  # Require multiple timeframes to agree before signal
    MTF_MIN_AGREEMENT: int = 1  # Min 1 TF agreement (more signals for small account growth)
    ONLY_TRADE_TRENDING: bool = True  # Only trade when ADX indicates trending market
    
    # Disable specific timeframes from auto-trading (still used for confluence analysis)
    # Comma-separated, e.g. "H4" or "H4,M15"
    DISABLED_TRADE_TIMEFRAMES: str = ""  # e.g. "H4" to disable H4 trading
    
    # Trading Session Filter (UTC hours)
    # Best trading hours for major pairs
    TRADING_SESSION_START: int = 2   # 2 AM UTC (Asian session start)
    TRADING_SESSION_END: int = 21    # 9 PM UTC (NY close + buffer)
    ENABLE_SESSION_FILTER: bool = True  # Enable/disable session filter
    
    # Weekend Protection
    # Block new H4 entries after this hour (UTC) on Friday to avoid weekend gap risk
    WEEKEND_H4_CUTOFF_HOUR: int = 12  # Friday 12:00 UTC = no new H4 after this
    WEEKEND_H1_CUTOFF_HOUR: int = 18  # Friday 18:00 UTC = no new H1 after this
    ENABLE_WEEKEND_PROTECTION: bool = True  # Enable/disable weekend entry protection
    PRE_WEEKEND_CLOSE_H4: bool = True  # Auto-close H4 positions before weekend if in profit
    
    # Model Settings
    RETRAIN_INTERVAL_HOURS: int = 6  # Retrain if model older than this
    RETRAIN_CHECK_INTERVAL_HOURS: int = 4  # How often to check for outdated models (default 4h)
    LOOKBACK_BARS: int = 1000  # Legacy fallback
    
    # Per-Timeframe LOOKBACK_BARS (optimal for each timeframe)
    LOOKBACK_BARS_H1: int = 3000   # H1: ~4 months of data (3000 hours)
    LOOKBACK_BARS_H4: int = 1800   # H4: ~10 months of data (7200 hours)
    LOOKBACK_BARS_D1: int = 1000   # D1: ~4 years of data (1000 days)
    
    RETRAIN_ON_STARTUP: bool = True  # Retrain outdated models before first signal (delays startup)
    FORCE_RETRAIN_AFTER_HOURS: int = 48  # FORCE retrain if model older than this (no signal until retrained)
    
    # Backtest Settings (days of recent data to test)
    BACKTEST_DAYS_H1: int = 14   # H1: backtest last 2 weeks
    BACKTEST_DAYS_H4: int = 30   # H4: backtest last 1 month
    BACKTEST_DAYS_D1: int = 60   # D1: backtest last 2 months
    
    # MT5 Auto Trading Configuration
    MT5_ACCOUNT: int = 0  # MT5 account number
    MT5_PASSWORD: str = ""  # MT5 password
    MT5_SERVER: str = ""  # MT5 server (e.g., "Exness-MT5Real", "ForexIMF-MT5")
    MT5_AUTO_TRADE: bool = False  # Enable/disable auto trading
    MT5_AUTO_BREAKEVEN: bool = True  # Auto move SL to breakeven after TP1
    MT5_PARTIAL_CLOSE: bool = True  # Enable partial close at TP levels
    MT5_TRAILING_STOP: bool = True  # Enable trailing stop
    MT5_TRAILING_STOP_PIPS: int = 15  # Trailing stop distance in pips (H1 default, adaptive per TF)
    MT5_TRAILING_STOP_PIPS_H4: int = 25  # H4: wider trailing for swing trades
    MT5_TRAILING_STOP_PIPS_D1: int = 50  # D1: much wider trailing for daily trades
    MT5_TRAILING_STEP_PIPS: int = 5  # Move trailing stop every X pips of profit
    MT5_TRAILING_AFTER_TP1: bool = True  # Only start trailing after TP1 hit
    MT5_LOT_SIZE: float = 0.01  # Default lot size for trades
    MT5_LOT_SIZE_XAUUSD: float = 0.01  # Reduced lot for Gold (high volatility)
    MT5_CENT_ACCOUNT: bool = False  # True jika menggunakan akun Standard Cent (lot 1,000 units)
    
    # Max Trade Age per Timeframe (Pro Trader Style)
    # Trade will be auto-closed if older than this (in hours)
    MT5_MAX_TRADE_AGE_H1: int = 24   # H1: max 1 day (intraday)
    MT5_MAX_TRADE_AGE_H4: int = 72   # H4: max 3 days (short swing)
    MT5_MAX_TRADE_AGE_D1: int = 120  # D1: max 5 days (swing)
    MT5_MAX_TRADE_AGE_DEFAULT: int = 48  # Default for other timeframes
    
    # Training Resource Configuration
    # Set based on your PC specs - higher values = faster training but more CPU/RAM usage
    TRAINING_N_JOBS: int = 1        # Number of parallel jobs (-1 = all cores, 1 = single core)
    TRAINING_N_ESTIMATORS: int = 100    # Number of trees in ensemble (more = better but slower)
    TRAINING_MAX_DEPTH: int = 6     # Max depth of trees (deeper = more complex but slower)
    TRAINING_HIGH_PERFORMANCE: bool = False  # Enable high performance mode (uses all resources)
    BLOCK_SIGNALS_IF_OUTDATED: bool = True  # Block signals if models are outdated, retrain first
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    def update_account_size(self, new_size: float):
        """Update account size dynamically (from MT5 balance)"""
        self.ACCOUNT_SIZE = new_size


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


def sync_account_size_from_mt5():
    """Sync account size from MT5 balance if connected
    
    Standard Cent accounts report balance in cents (USC).
    e.g., $100 deposit → MT5 shows 10,000 USC.
    We convert to real USD for all internal calculations.
    """
    try:
        from app.trading.mt5_trader import mt5_trader
        
        if mt5_trader.connected:
            account_info = mt5_trader.get_account_info()
            if account_info and account_info.get('balance'):
                new_balance = account_info['balance']
                settings = get_settings()
                
                # Cent account: convert from cents to USD
                if settings.MT5_CENT_ACCOUNT:
                    new_balance = new_balance / 100.0
                
                old_balance = settings.ACCOUNT_SIZE
                
                # Update if balance changed significantly (>1% difference)
                if abs(new_balance - old_balance) / max(old_balance, 1) > 0.01:
                    settings.update_account_size(new_balance)
                    from loguru import logger
                    logger.info(f"💰 Account size updated: ${old_balance:.2f} → ${new_balance:.2f}"
                               f"{' (cent→USD)' if settings.MT5_CENT_ACCOUNT else ''}")
                    return True
        return False
    except Exception as e:
        from loguru import logger
        logger.error(f"Error syncing account size from MT5: {e}")
        return False


def get_lookback_bars(timeframe: str) -> int:
    """
    Get optimal LOOKBACK_BARS for specific timeframe.
    
    Args:
        timeframe: Trading timeframe (H1, H4, D1, etc.)
    
    Returns:
        Number of bars to fetch for training/analysis
    """
    settings = get_settings()
    
    timeframe_upper = timeframe.upper()
    
    if timeframe_upper == "H1":
        return getattr(settings, 'LOOKBACK_BARS_H1', 3000)
    elif timeframe_upper == "H4":
        return getattr(settings, 'LOOKBACK_BARS_H4', 1500)
    elif timeframe_upper == "D1":
        return getattr(settings, 'LOOKBACK_BARS_D1', 750)
    else:
        # Fallback to legacy LOOKBACK_BARS for other timeframes
        return getattr(settings, 'LOOKBACK_BARS', 1000)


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
    "EURUSD",  # EUR/USD - Spread rendah, paling liquid
    "GBPUSD",  # GBP/USD - Spread rendah
    "USDJPY",  # USD/JPY - Spread rendah
    "AUDUSD",  # AUD/USD - Spread rendah
    "USDCAD",  # USD/CAD - Spread rendah
    "USDCHF",  # USD/CHF - Spread rendah
    "NZDUSD",  # NZD/USD - Low SL (~90 pips)
    "EURGBP",  # EUR/GBP - Very Low SL (~72 pips)
    "AUDNZD",  # AUD/NZD - Very Low SL (~63 pips)
    "EURAUD",  # EUR/AUD - Low SL (~117 pips)
    "EURJPY",  # EUR/JPY - Liquid, bagus untuk account kecil
    "GBPJPY",  # GBP/JPY - Volatile tapi liquid, good RR
    "XAUUSD",  # XAU/USD (Gold) - Lot 0.01 saja untuk account kecil
    # "XAGUSD",  # XAG/USD (Silver) - Uncomment jika modal $500+
]

# Pair display names
PAIR_NAMES = {
    "EURUSD": "EUR/USD",
    "GBPUSD": "GBP/USD",
    "USDJPY": "USD/JPY",
    "AUDUSD": "AUD/USD",
    "USDCAD": "USD/CAD",
    "USDCHF": "USD/CHF",
    "NZDUSD": "NZD/USD",
    "EURGBP": "EUR/GBP",
    "AUDNZD": "AUD/NZD",
    "EURAUD": "EUR/AUD",
    "EURJPY": "EUR/JPY",
    "GBPJPY": "GBP/JPY",
    "XAUUSD": "XAU/USD",
    "XAGUSD": "XAG/USD",
}

# yfinance ticker mapping
YFINANCE_TICKERS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "USDCHF": "USDCHF=X",
    "NZDUSD": "NZDUSD=X",
    "EURGBP": "EURGBP=X",
    "AUDNZD": "AUDNZD=X",
    "EURAUD": "EURAUD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "XAUUSD": "GC=F",  # Gold futures (CME)
    "XAGUSD": "SI=F",  # Silver futures (CME)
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

# Correlated pairs - avoid trading highly correlated pairs simultaneously
# Correlation coefficient > 0.75 considered high
CORRELATED_PAIRS = {
    "EURUSD": ["GBPUSD", "EURGBP", "EURAUD"],
    "GBPUSD": ["EURUSD", "EURGBP"],
    "AUDUSD": ["NZDUSD", "AUDNZD", "EURAUD"],
    "NZDUSD": ["AUDUSD", "AUDNZD"],
    "USDCAD": ["USDCHF"],
    "USDCHF": ["USDCAD"],
    "USDJPY": [],  # Low correlation with others
    "EURGBP": ["EURUSD", "GBPUSD"],
    "AUDNZD": ["AUDUSD", "NZDUSD"],
    "EURAUD": ["EURUSD", "AUDUSD"],
}


def cleanup_old_logs(max_age_days: int = 3) -> int:
    """
    Delete log files older than specified days
    
    Args:
        max_age_days: Maximum age of log files to keep (default 3 days)
        
    Returns:
        Number of files deleted
    """
    deleted_count = 0
    cutoff_date = datetime.now() - timedelta(days=max_age_days)
    cutoff_date_errors = datetime.now() - timedelta(days=7)  # Error logs kept 7 days
    
    try:
        # Clean up app logs (3 days retention)
        for log_file in LOGS_DIR.glob("app_*.log"):
            # Get file modification time
            file_mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
            
            if file_mtime < cutoff_date:
                log_file.unlink()
                deleted_count += 1
                logger.debug(f"Deleted old log: {log_file.name}")
        
        # Clean up error logs (7 days retention)
        for log_file in LOGS_DIR.glob("errors_*.log"):
            file_mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
            
            if file_mtime < cutoff_date_errors:
                log_file.unlink()
                deleted_count += 1
                logger.debug(f"Deleted old error log: {log_file.name}")
        
        if deleted_count > 0:
            logger.info(f"🗑️ Cleaned up {deleted_count} old log files (app: {max_age_days}d, errors: 7d)")
        
        return deleted_count
    except Exception as e:
        logger.error(f"Error cleaning up logs: {e}")
        return 0

