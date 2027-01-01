"""
Configuration module for Automate Analysis Forex
"""
import math
from pathlib import Path
from typing import List
from datetime import datetime, timedelta
from pydantic import ConfigDict, field_validator
from pydantic_settings import BaseSettings
from functools import lru_cache
from loguru import logger


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    # Telegram Configuration
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    GITHUB_TOKEN: str = ""
    GITHUB_USERNAME: str = ""
    GITHUB_REPO: str = ""
    GITHUB_WORKFLOW_REF: str = "main"
    FMP_API_KEY: str = ""

    # Trading Configuration
    MIN_CONFIDENCE: float = 0.60  # Lowered from 0.70 to get more daily trades (compensated by smaller lots)
    # Confidence "sweet spot" upper cap. Empirically (2 weeks of live data),
    # signals with confidence > 0.82 produced negative expectancy (model overfit).
    # Set to 1.0 to disable the upper cap.
    # Raised to 0.95: improved calibration (isotonic) makes very-high-confidence
    # signals trustworthy again; previous 0.82 cap was discarding genuine wins.
    MAX_CONFIDENCE: float = 0.95
    MONITOR_INTERVAL_SECONDS: int = 60  # Legacy - kept for compatibility
    POSITION_CHECK_INTERVAL: int = 30   # How often to check positions (trailing, breakeven, partial close)
    SIGNAL_CHECK_INTERVAL: int = 60    # Check every 1 min (was 3) to not miss fast entries
    SIGNAL_WORKER_THREADS: int = 2  # Dedicated signal workers so dashboard requests stay responsive
    ACCOUNT_SIZE: float = 10000.0
    RISK_PER_TRADE: float = 0.015  # 1.5% per trade (was 1.0%) - balanced for $10/day target

    # Dynamic Lot Sizing
    # When True (default), lot size is calculated from RISK_PER_TRADE × balance / SL distance.
    # When False, MT5_LOT_SIZE is used as a fixed lot regardless of SL distance.
    ENABLE_DYNAMIC_LOT_SIZING: bool = True
    # Confidence-based lot scaling: scale lot up/down based on signal confidence quality.
    # Sweet-spot signals (75-80%) get a multiplier; outside-band signals get reduced lot.
    # Set 1.0 to disable scaling (uniform lot from risk calc).
    LOT_SWEET_SPOT_MULTIPLIER: float = 1.5   # 75-80% confidence = 1.5x lot
    LOT_LOW_CONFIDENCE_MULTIPLIER: float = 0.5  # 60-70% confidence = 0.5x lot (play safe on weak signals)
    LOT_SWEET_SPOT_MIN: float = 0.70   # Lower bound of sweet spot
    LOT_SWEET_SPOT_MAX: float = 0.85   # Upper bound of sweet spot

    # Signal Settings
    RR_RATIO: float = 2.0  # Legacy - each strategy mode now has own RR values
    MAX_SIGNALS_PER_DAY: int = 10
    TP_STRATEGY: str = "AUTO"  # AUTO, AGGRESSIVE, HYBRID, or CONSERVATIVE
    AGGRESSIVE_THRESHOLD: float = 500.0   # AUTO mode: Below this = AGGRESSIVE
    PRO_TRADER_THRESHOLD: float = 1000.0  # AUTO mode: Above this = PRO_TRADER, between = HYBRID

    # ===== Adaptive ATR Multipliers per Pair Type =====
    # Tuned from live trading data: JPY pairs (EURJPY/GBPJPY/USDJPY) showed -$42.91
    # combined PnL despite 57-74% WR — root cause: SL too tight for JPY noise.
    # Wider SL on JPY reduces premature stops; trade-off is slightly lower RR which
    # is compensated by JPY_RR_ADJUSTMENT below.
    ATR_MULT_JPY_BONUS: float = 1.20      # Multiplier applied to JPY ATR multipliers (+20%)
    ATR_MULT_GOLD_BONUS: float = 1.0      # Gold currently profitable; configurable but no change
    MIN_SL_DISTANCE_GOLD_H1: float = 6.0  # Was 5.0 — extra breathing room during H1 spikes
    JPY_RR_ADJUSTMENT: float = 0.85       # JPY pairs use 85% of standard RR (wider SL = closer TP)

    # Risk Management
    REAL_TRADING_SAFETY_MODE: bool = True  # First real-account phase: cap risk/entries until live stats prove stable
    SAFETY_MODE_AUTO_SCALE: bool = False  # Keep explicit safety caps; AI may tune base limits but cannot exceed caps
    SAFETY_MAX_RISK_PER_TRADE: float = 0.0025  # 0.25% max risk per trade while safety mode is active
    SAFETY_MAX_OPEN_POSITIONS: int = 4
    SAFETY_MAX_SIGNALS_PER_DAY: int = 8
    SAFETY_MAX_DAILY_LOSS_PERCENT: float = 2.0
    SAFETY_MIN_CONFIDENCE: float = 0.70
    MAX_OPEN_POSITIONS: int = 4  # Max concurrent positions
    MAX_DAILY_RISK_PERCENT: float = 5.0  # Max daily risk as % of account
    MAX_DAILY_LOSS_PERCENT: float = 3.0  # Stop trading after this % loss in a day
    DAILY_PROFIT_TARGET_MODE: str = "AUTO"  # AUTO = percentage of balance, FIXED = DAILY_PROFIT_TARGET_USD
    DAILY_PROFIT_TARGET_PERCENT: float = 5.0  # AUTO target as % of current balance per day
    DAILY_PROFIT_TARGET_MIN_USD: float = 5.0  # Minimum AUTO target; aggressive small-account target
    DAILY_PROFIT_TARGET_MAX_USD: float = 250.0  # Maximum AUTO target; 0 disables cap
    DAILY_PROFIT_TARGET_USD: float = 10.0  # FIXED fallback target
    DAILY_TARGET_ACTION: str = "PROTECT"  # PROTECT = keep trading stronger setups, STOP = stop new entries
    POST_TARGET_MIN_CONFIDENCE: float = 0.80
    POST_TARGET_RISK_MULTIPLIER: float = 0.5
    STOP_TRADING_AFTER_DAILY_TARGET: bool = False  # Legacy override; prefer DAILY_TARGET_ACTION=STOP
    BLOCK_CORRELATED_PAIRS: bool = True  # Don't open if correlated pair already open

    # ML Model Quality Safeguards
    MIN_CV_ACCURACY: float = 0.45  # Minimum cross-validation accuracy (lowered to 0.45 to allow more models)
    MIN_REALISTIC_WIN_RATE: float = 0.45  # Minimum realistic backtest win rate (45% + RR 1:2 = Profitable)
    MAX_CONSECUTIVE_LOSSES: int = 4  # Stop trading after this many consecutive SL hits
    CONSECUTIVE_LOSS_COOLDOWN_HOURS: int = 4  # Hours to wait after hitting consecutive loss limit
    MAX_DAILY_SL_PER_PAIR: int = 2  # Hard cap on SL losses per pair per UTC day
    POST_LOSS_REVERSAL_MIN_CONFIDENCE: float = 0.82  # Min confidence for opposite-direction reversal during cooldown
    POST_LOSS_REVERSAL_MIN_MINUTES: int = 30  # Min wait after SL before allowing opposite-direction reversal
    REQUIRE_TREND_ALIGNMENT: bool = False  # Disabled to allow reversal/counter-trend signals (more entries)

    # ML Training Enhancements
    ENABLE_PROBABILITY_CALIBRATION: bool = True  # Calibrate ensemble probabilities (isotonic) on a holdout slice
    CALIBRATION_HOLDOUT_FRACTION: float = 0.15   # Fraction of training data reserved for calibration
    BALANCE_CLASS_SAMPLE_WEIGHT: bool = True     # Apply inverse-frequency sample weights to all base models

    # Multi-Timeframe Confluence Settings
    ENABLE_MTF_CONFLUENCE: bool = True  # Require multiple timeframes to agree before signal
    MTF_MIN_AGREEMENT: int = 1  # Min 1 TF agreement (more signals for small account growth)
    ONLY_TRADE_TRENDING: bool = True  # Only trade when ADX indicates trending market

    # Disable specific timeframes/pairs from auto-trading (still used for confluence analysis)
    # Comma-separated, e.g. "H4" or "H4,M15".
    DISABLED_TRADE_TIMEFRAMES: str = ""  # Re-enabled all timeframes for maximum entry opportunities
    DISABLED_TRADE_PAIRS: str = ""  # Comma-separated pairs excluded from auto-trading
    ENABLE_SMALL_ACCOUNT_UNIVERSE_GUARD: bool = False
    SMALL_ACCOUNT_GUARD_THRESHOLD: float = 500.0
    SMALL_ACCOUNT_DISABLED_TIMEFRAMES: str = "H4,D1"
    SMALL_ACCOUNT_DISABLED_PAIRS: str = "XAUUSD,XAGUSD"

    # Trading Session Filter (UTC hours)
    # Optimized from 134 live trades: hours 02-06 UTC are net losers (-$73.74),
    # while London open (07-08) and NY session (16-19) are profitable.
    # D1 signals are less time-sensitive, so they get an earlier start window.
    TRADING_SESSION_START: int = 7   # 7 AM UTC (London open — proven winning zone)
    TRADING_SESSION_END: int = 21    # 9 PM UTC (NY close + buffer)
    TRADING_SESSION_EARLY_START: int = 5  # 5 AM UTC (D1 signals only — less time-sensitive)
    ENABLE_SESSION_FILTER: bool = True  # Enable/disable session filter

    # Weekend Protection
    # Block new H4 entries after this hour (UTC) on Friday to avoid weekend gap risk
    WEEKEND_H4_CUTOFF_HOUR: int = 12  # Friday 12:00 UTC = no new H4 after this
    WEEKEND_H1_CUTOFF_HOUR: int = 18  # Friday 18:00 UTC = no new H1 after this
    ENABLE_WEEKEND_PROTECTION: bool = True  # Enable/disable weekend entry protection
    PRE_WEEKEND_CLOSE_H4: bool = True  # Auto-close H4 positions before weekend if in profit

    # Model Settings
    RETRAIN_INTERVAL_HOURS: int = 30  # Cloud-trained models stay valid across the 24h training cycle
    MODEL_FRESHNESS_HOURS_M5: int = 48
    MODEL_FRESHNESS_HOURS_M15: int = 72
    MODEL_FRESHNESS_HOURS_M30: int = 96
    MODEL_FRESHNESS_HOURS_H1: int = 168
    MODEL_FRESHNESS_HOURS_H4: int = 336
    MODEL_FRESHNESS_HOURS_D1: int = 720
    RETRAIN_CHECK_INTERVAL_HOURS: int = 4  # How often to check for outdated models (default 4h)
    LOOKBACK_BARS: int = 1000  # Legacy fallback

    # Per-Timeframe LOOKBACK_BARS (optimal for each timeframe)
    LOOKBACK_BARS_M5: int = 8000   # M5: ~27 days of data (scalping)
    LOOKBACK_BARS_M15: int = 2500  # M15: broker terminal may reject larger history requests
    LOOKBACK_BARS_M30: int = 4000  # M30: ~83 days of data
    LOOKBACK_BARS_H1: int = 3000   # H1: ~4 months of data (3000 hours)
    LOOKBACK_BARS_H4: int = 1800   # H4: ~10 months of data (7200 hours)
    LOOKBACK_BARS_D1: int = 1500   # D1: ~6 years of data (1500 days)

    RETRAIN_ON_STARTUP: bool = False  # Retrain outdated models before first signal (delays startup, disabled by default to save PC resources)
    FORCE_RETRAIN_AFTER_HOURS: int = 72  # FORCE retrain only after cloud training missed multiple cycles
    ENABLE_AUTO_RETRAIN: bool = False # Enable/disable automatic background retraining (disable to save PC resources)
    ENABLE_CLOUD_TRAINING: bool = True  # Run MT5 export + GitHub cloud training from app scheduler
    CLOUD_TRAINING_INTERVAL_HOURS: int = 24  # Backward-compatible status value; scheduler uses fixed UTC clock below
    CLOUD_TRAINING_UTC_HOUR: int = 22
    CLOUD_TRAINING_UTC_MINUTE: int = 30
    CLOUD_TRAINING_DAYS_OF_WEEK: str = "*"  # "*" = daily, or e.g. "tue,fri" to conserve GitHub Actions minutes
    CLOUD_TRAINING_RUN_ON_STARTUP: bool = False
    CLOUD_TRAINING_TIMEOUT_MINUTES: int = 185
    REQUIRE_ALL_MODELS_ON_STARTUP: bool = True
    STARTUP_TRAIN_MISSING_MODELS: bool = True
    STARTUP_ALLOW_MISSING_MODELS: bool = False

    # Backtest Settings (days of recent data to test)
    # Larger windows = more reliable WR estimate (less noise) but slower & may include stale regime
    BACKTEST_DAYS_M5: int = 7     # M5: 1 week
    BACKTEST_DAYS_M15: int = 14   # M15: 2 weeks
    BACKTEST_DAYS_M30: int = 21   # M30: 3 weeks
    BACKTEST_DAYS_H1: int = 60    # H1: 2 months (was 14)
    BACKTEST_DAYS_H4: int = 120   # H4: 4 months (was 30)
    BACKTEST_DAYS_D1: int = 730   # D1: 2 years (was 365 — more bars for stable WR)

    # Backtest Realism Settings
    BACKTEST_SPREAD_PIPS_DEFAULT: float = 1.5    # Average spread for FX majors (pips)
    BACKTEST_SPREAD_PIPS_JPY: float = 1.8        # JPY pairs slightly wider
    BACKTEST_SPREAD_PIPS_GOLD: float = 3.5       # XAUUSD wider spread (pips = 0.1 USD each)
    BACKTEST_SLIPPAGE_PIPS: float = 0.5          # Average entry/exit slippage (pips)
    BACKTEST_USE_NEXT_BAR_OPEN: bool = True      # Entry at next bar open (realistic) vs current close
    BACKTEST_WALK_FORWARD_WINDOWS: int = 3       # Split test data into N chronological windows for stability check
    MIN_BACKTEST_TRADES: int = 20                # Minimum trades needed for reliable WR estimate
    MIN_BACKTEST_TRADES_M5: int = 20
    MIN_BACKTEST_TRADES_M15: int = 20
    MIN_BACKTEST_TRADES_M30: int = 12
    MIN_BACKTEST_TRADES_H1: int = 12
    MIN_BACKTEST_TRADES_H4: int = 8
    MIN_BACKTEST_TRADES_D1: int = 6
    USE_WILSON_LOWER_BOUND: bool = True          # Use Wilson 95% lower bound when sample is small

    # ===== Probationary Mode (Option B: Smart Fallback) =====
    # Allow models that would be blocked due to insufficient backtest evidence
    # (0 trades, small sample, etc.) to still generate signals — but with REDUCED
    # lot size — IF their CV accuracy is high enough to suggest the model itself
    # is sound. This balances "no proof" against "model looks promising on training".
    ENABLE_PROBATIONARY_MODE: bool = True
    PROBATIONARY_MIN_CV_ACCURACY: float = 0.50   # Model needs at least 50% CV to enter probation
    PROBATIONARY_LOT_MULTIPLIER: float = 0.5     # Probationary signals use 50% of normal lot
    # If realistic WR is below this in probation, still allow (but with reduced lot)
    # because we don't yet have enough samples to trust the WR number.
    PROBATIONARY_ALLOW_NEGATIVE_PNL: bool = False  # If True, also allow models with avg_pnl_r <= 0 in probation

    # ===== Pair Performance Blacklist =====
    # Auto-disable pairs that are consistently losing money based on trade history.
    # Pairs are re-enabled automatically when performance improves.
    ENABLE_PAIR_BLACKLIST: bool = True
    BLACKLIST_LOOKBACK_DAYS: int = 14       # Evaluate last 14 days of trades (Faster learning)
    BLACKLIST_MIN_TRADES: int = 3           # Need at least 3 trades to evaluate
    BLACKLIST_WIN_RATE_THRESHOLD: float = 0.40   # Disable if WR < 40%
    BLACKLIST_PNL_THRESHOLD: float = -10.0  # Disable if total PnL < -$10
    BLACKLIST_COOLDOWN_HOURS: int = 24      # Re-check every 24 hours
    BLACKLIST_RECOVERY_WIN_RATE: float = 0.50    # Re-enable if WR > 50%
    BLACKLIST_RECOVERY_PNL: float = 0.0     # Re-enable if PnL > $0
    BLACKLIST_EXEMPT_PAIRS: str = "XAUUSD"  # Comma-separated pairs that cannot be blacklisted
    BLACKLIST_ALLOW_HIGH_SCORE_OVERRIDE: bool = True
    BLACKLIST_OVERRIDE_MIN_CONFIDENCE: float = 0.85
    BLACKLIST_OVERRIDE_MIN_PAIR_TF_SCORE: float = 80.0

    # ===== Live Performance Tracker (Layer 4: Self-Correcting Feedback) =====
    # After enough live trades, auto-adjust lot size based on real WR vs backtest WR.
    # Models that consistently underperform vs backtest expectations get throttled
    # automatically; models meeting expectations stay at full lot.
    ENABLE_LIVE_PERFORMANCE_ADJUSTMENT: bool = True
    LIVE_PERFORMANCE_LOOKBACK_DAYS: int = 14      # Window of recent live history to evaluate (Faster learning)
    MIN_LIVE_TRADES_FOR_ADJUSTMENT: int = 5       # Need ≥ 5 closed live trades before adjusting
    LIVE_PERF_BLOCK_RATIO: float = 0.60           # If live WR < 60% of backtest WR, BLOCK signals

    # Pair-timeframe scoring
    ENABLE_PAIR_TIMEFRAME_SCORING: bool = True
    PAIR_TF_MIN_SCORE: float = 45.0
    PAIR_TF_MIN_LIVE_TRADES: int = 4

    # Cloud model promotion
    ENABLE_MODEL_PROMOTION: bool = True
    MODEL_PROMOTION_MIN_SCORE_DELTA: float = -5.0  # Allow small regressions for freshness, block large regressions
    # Opt-in experiment mode: promotes valid untouched-holdout artifacts & admits
    # holdout-verified models in reduced-lot probationary mode regardless of sample/WR/PnL.
    # Default False keeps strict fail-closed quality gates active.
    ALLOW_UNFILTERED_MODEL_BASELINE: bool = False

    # ===== Data Source Settings =====
    ENFORCE_MT5_FOR_TRAINING: bool = True  # Require MT5 data for model training (not yfinance)
    ENABLE_YFINANCE_FALLBACK: bool = False  # Keep live signals broker-aligned; fallback only for manual research

    # ===== News Event Filter =====
    # Block trading around high-impact news events (NFP, CPI, FOMC, etc.)
    ENABLE_NEWS_FILTER: bool = True
    NEWS_BLOCK_MINUTES_BEFORE: int = 30   # Stop trading X minutes before news
    NEWS_BLOCK_MINUTES_AFTER: int = 30    # Resume trading X minutes after news
    NEWS_IMPACT_LEVELS: str = "high"      # Comma-separated: "high,medium" or "high" only

    # ===== Drawdown Recovery =====
    # Reduce risk when account is in drawdown, restore when recovered
    ENABLE_DRAWDOWN_RECOVERY: bool = True
    DRAWDOWN_THRESHOLD_PERCENT: float = 5.0      # Trigger when equity < balance - 5%
    DRAWDOWN_RISK_MULTIPLIER: float = 0.5        # Use 50% of normal risk during drawdown
    RECOVERY_THRESHOLD_PERCENT: float = 98.0     # Restore normal risk when equity ≥ 98% of balance

    # ===== Compounding Boost =====
    # Increase risk as account grows (profit-compounding)
    ENABLE_COMPOUNDING_BOOST: bool = True
    COMPOUNDING_GROWTH_TIERS: str = "20,40,60,100"   # % growth from baseline
    COMPOUNDING_RISK_BONUS: str = "0.005,0.010,0.015,0.020"  # Risk bonus per tier
    COMPOUNDING_INITIAL_BALANCE: float = 0.0     # 0 = auto-detect from first run

    # ===== Time-of-Day Filter =====
    # Block trading during historically unprofitable hours, boost during good hours
    ENABLE_TIME_OF_DAY_FILTER: bool = True
    TIME_TRACKER_MIN_TRADES: int = 5            # Need ≥ N trades per hour before evaluating
    TIME_TRACKER_BLOCK_THRESHOLD: float = 0.30  # Block hour if WR < 30%
    TIME_TRACKER_BOOST_THRESHOLD: float = 0.65  # Boost lot if WR > 65%

    # ===== Auto-Tuner Lock =====
    # Prevent auto-tuner from modifying these settings (comma-separated)
    AUTO_TUNER_LOCKED_SETTINGS: str = "DISABLED_TRADE_TIMEFRAMES,DISABLED_TRADE_PAIRS"

    # MT5 Auto Trading Configuration
    MT5_ACCOUNT: int = 0  # MT5 account number
    MT5_PASSWORD: str = ""  # MT5 password
    MT5_SERVER: str = ""  # MT5 server (e.g., "Exness-MT5Real", "ForexIMF-MT5")
    # Full path to terminal64.exe. Required when the terminal is installed at a
    # non-standard location (e.g. "C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe").
    # Without it mt5.initialize() cannot attach to the terminal and returns -6.
    MT5_TERMINAL_PATH: str = ""
    MT5_AUTO_TRADE: bool = False  # Enable/disable auto trading
    MT5_AUTO_BREAKEVEN: bool = True  # Auto move SL to breakeven after TP1
    # Early breakeven: lock SL to (entry + small buffer) once unrealized profit
    # reaches this many R-multiples (where 1R = SL distance), even before TP1.
    # 0.0 disables. 0.5 means: as soon as price moves 50% of the way to TP1, lock breakeven.
    MT5_EARLY_BREAKEVEN_R: float = 0.7
    MT5_EARLY_BREAKEVEN_BUFFER_PIPS: int = 2  # SL placed entry + 2 pips when early breakeven triggers
    MT5_PARTIAL_CLOSE: bool = True  # Enable partial close at TP levels
    MT5_SMALL_LOT_FULL_CLOSE_TP1: bool = True  # If lot is too small for partials, close fully at TP1 to avoid BE/$0 exits
    MT5_SMALL_LOT_TARGET_TP: int = 1  # Small-lot target TP level (1=legacy close at TP1, 2=lock at TP1 & run to TP2)
    MT5_TRAILING_STOP: bool = True  # Enable trailing stop
    MT5_TRAILING_STOP_PIPS: int = 15  # Trailing stop distance in pips (H1 default, adaptive per TF)
    MT5_TRAILING_STOP_PIPS_H4: int = 25  # H4: wider trailing for swing trades
    MT5_TRAILING_STOP_PIPS_D1: int = 50  # D1: much wider trailing for daily trades
    MT5_TRAILING_STEP_PIPS: int = 5  # Move trailing stop every X pips of profit
    MT5_TRAILING_AFTER_TP1: bool = True  # Only start trailing after TP1 hit

    # ===== R-based Tiered Profit Lock & Trailing (anti-noise) =====
    # After TP1 hits, instead of moving SL to TP1 price (which gets stopped out
    # by spread/noise for tiny profit), lock SL at entry + (R fraction × initial risk).
    # This locks a portion of the gain as profit while leaving room to breathe.
    MT5_TP1_LOCK_R_H1: float = 0.3   # H1: lock 30% of risk as profit after TP1
    MT5_TP1_LOCK_R_H4: float = 0.4   # H4: lock 40% (slightly more room for swing)
    MT5_TP1_LOCK_R_D1: float = 0.5   # D1: lock 50% (most room for daily noise)

    # R-based trailing distances (fraction of initial risk).
    # Phase 1 (after early BE, before TP1): trail at entry + 0.2R (protect capital)
    # Phase 2 (after TP1 hit): trail at MFE - PHASE2_R (lock half of run-up)
    # Phase 3 (after TP2 hit): trail at MFE - PHASE3_R (tighter, lock more)
    MT5_TRAIL_PHASE1_R: float = 0.2
    MT5_TRAIL_PHASE2_R: float = 0.5
    MT5_TRAIL_PHASE3_R: float = 0.3
    MT5_LOT_SIZE: float = 0.01  # Default lot size for trades
    MT5_LOT_SIZE_XAUUSD: float = 0.01  # Reduced lot for Gold (high volatility)
    MT5_CENT_ACCOUNT: bool = False  # True jika menggunakan akun Standard Cent (lot 1,000 units)

    # Max Trade Age per Timeframe (Pro Trader Style)
    # Trade will be auto-closed if older than this (in hours)
    MT5_MAX_TRADE_AGE_H1: int = 24   # H1: max 1 day (intraday)
    MT5_MAX_TRADE_AGE_H4: int = 72   # H4: max 3 days (short swing)
    MT5_MAX_TRADE_AGE_D1: int = 120  # D1: max 5 days (swing)
    MT5_MAX_TRADE_AGE_DEFAULT: int = 48  # Default for other timeframes
    MT5_MAX_TRADE_AGE_MIN_PROFIT_R: float = 0.5  # Min unrealized R before closing an aged profitable trade

    # Training Resource Configuration
    # Set based on your PC specs - higher values = faster training but more CPU/RAM usage
    TRAINING_N_JOBS: int = 1        # Number of parallel jobs (-1 = all cores, 1 = single core)
    TRAINING_N_ESTIMATORS: int = 100    # Number of trees in ensemble (more = better but slower)
    TRAINING_MAX_DEPTH: int = 6     # Max depth of trees (deeper = more complex but slower)
    TRAINING_HIGH_PERFORMANCE: bool = False  # Enable high performance mode (uses all resources)
    BLOCK_SIGNALS_IF_OUTDATED: bool = True  # Block signals if models are outdated, retrain first

    # ===== AI Supervisor (LLM sanity check) =====
    # Runs after auto-tuner and signal postmortem to review current bot state.
    # Auto-apply is opt-in and disabled by default.
    ENABLE_AI_SUPERVISOR: bool = False  # Set true after configuring API_URL + KEY
    AI_SUPERVISOR_API_URL: str = ""     # OpenAI-compatible base URL, e.g. https://openrouter.ai/api/v1
    AI_SUPERVISOR_API_KEY: str = ""     # API key (Bearer token)
    AI_SUPERVISOR_MODEL: str = "free-forever"  # 9router free-forever combo; e.g. gpt-4o-mini, anthropic/claude-3.5-sonnet
    AI_SUPERVISOR_AUTO_APPLY: bool = False
    AI_SUPERVISOR_INTERVAL_HOURS: int = 6
    AI_SUPERVISOR_INITIAL_DELAY_MINUTES: int = 30

    # ===== Per-Signal AI Review =====
    # Pre-order sanity check per candidate signal.
    # Mode: "OFF" (default, preserves existing behavior), "SHADOW" (records advice, never blocks), "REQUIRED" (fails closed unless valid APPROVE)
    SIGNAL_AI_REVIEW_MODE: str = "OFF"
    SIGNAL_AI_REVIEW_API_URL: str = ""   # Falls back to AI_SUPERVISOR_API_URL if empty
    SIGNAL_AI_REVIEW_API_KEY: str = ""   # Falls back to AI_SUPERVISOR_API_KEY if empty
    SIGNAL_AI_REVIEW_MODEL: str = ""     # Falls back to AI_SUPERVISOR_MODEL if empty
    SIGNAL_AI_REVIEW_TIMEOUT_SECONDS: float = 10.0  # Total wall-clock timeout (1.0 to 30.0s)
    SIGNAL_AI_REVIEW_MAX_CONCURRENCY: int = 2       # Max concurrent in-flight requests (1 to 5)
    SIGNAL_AI_REVIEW_CACHE_TTL_SECONDS: int = 180   # Approval cache TTL (10 to 600s)
    SIGNAL_AI_REVIEW_MAX_CACHE_ENTRIES: int = 100   # Max in-memory cache size

    @field_validator("SIGNAL_AI_REVIEW_MODE")
    @classmethod
    def validate_signal_ai_review_mode(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError(f"SIGNAL_AI_REVIEW_MODE must be a string, got {type(v)}")
        mode = v.upper().strip()
        allowed = {"OFF", "SHADOW", "REQUIRED"}
        if mode not in allowed:
            raise ValueError(f"Invalid SIGNAL_AI_REVIEW_MODE '{v}'. Must be one of {allowed}")
        return mode

    # Required for every HTTP mutation, including broker and training routes.
    ADMIN_API_KEY: str = ""

    LOG_LEVEL: str = "INFO"

    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def update_account_size(self, new_size: float):
        """Update account size dynamically (from MT5 balance)"""
        self.ACCOUNT_SIZE = new_size


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


def get_dynamic_daily_profit_target(account_size: float | None = None) -> float:
    """Return the active daily profit target based on account balance."""
    settings = get_settings()
    mode = str(getattr(settings, "DAILY_PROFIT_TARGET_MODE", "AUTO")).upper()
    fixed_target = float(getattr(settings, "DAILY_PROFIT_TARGET_USD", 10.0))

    if mode != "AUTO":
        return round(max(fixed_target, 0.0), 2)

    balance = float(account_size if account_size is not None else getattr(settings, "ACCOUNT_SIZE", 0.0))
    percent = max(float(getattr(settings, "DAILY_PROFIT_TARGET_PERCENT", 5.0)), 0.0)
    target = balance * percent / 100.0
    target = max(target, float(getattr(settings, "DAILY_PROFIT_TARGET_MIN_USD", 5.0)))

    max_target = float(getattr(settings, "DAILY_PROFIT_TARGET_MAX_USD", 250.0))
    if max_target > 0:
        target = min(target, max_target)

    return round(max(target, 0.0), 2)


def get_balance_scaled_safety_limits(account_size: float | None = None) -> dict:
    """Return safety caps scaled to the current account balance.

    Values are caps, not targets. Larger balances get more room, but the
    highest tier protects capital by avoiding unlimited risk growth.
    """
    settings = get_settings()
    if not bool(getattr(settings, "SAFETY_MODE_AUTO_SCALE", True)):
        return {
            "max_risk_per_trade": float(getattr(settings, "SAFETY_MAX_RISK_PER_TRADE", 0.005)),
            "max_open_positions": int(getattr(settings, "SAFETY_MAX_OPEN_POSITIONS", 2)),
            "max_signals_per_day": int(getattr(settings, "SAFETY_MAX_SIGNALS_PER_DAY", 5)),
            "max_daily_loss_percent": float(getattr(settings, "SAFETY_MAX_DAILY_LOSS_PERCENT", 1.5)),
            "min_confidence": float(getattr(settings, "SAFETY_MIN_CONFIDENCE", 0.70)),
        }

    balance = float(account_size if account_size is not None else getattr(settings, "ACCOUNT_SIZE", 0.0))
    is_cent = bool(getattr(settings, "MT5_CENT_ACCOUNT", False))
    if is_cent:
        if balance < 200:
            limits = (0.003, 2, 4, 1.0, 0.70)
        elif balance < 500:
            limits = (0.005, 2, 5, 1.5, 0.70)
        elif balance < 1000:
            limits = (0.0075, 3, 7, 2.0, 0.68)
        elif balance < 5000:
            limits = (0.010, 4, 10, 2.5, 0.67)
        else:
            limits = (0.010, 5, 12, 2.0, 0.68)
    else:
        if balance < 200:
            limits = (0.020, 4, 6, 4.0, 0.65)
        elif balance < 500:
            limits = (0.015, 4, 7, 3.0, 0.65)
        elif balance < 1000:
            limits = (0.0125, 4, 8, 2.5, 0.65)
        elif balance < 5000:
            limits = (0.010, 4, 10, 2.5, 0.65)
        else:
            limits = (0.010, 5, 12, 2.0, 0.68)

    risk, positions, signals, daily_loss, min_confidence = limits
    return {
        "max_risk_per_trade": risk,
        "max_open_positions": positions,
        "max_signals_per_day": signals,
        "max_daily_loss_percent": daily_loss,
        "min_confidence": min_confidence,
    }


def _validate_positive_int(raw: object, name: str) -> int:
    if type(raw) is bool or raw is None:
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 1 or not val.is_integer():
            raise ValueError(f"{name} must be a positive integer")
        return int(val)
    raise ValueError(f"{name} must be a positive integer")


def get_min_backtest_trades(
    timeframe: str | None = None,
    settings: object | None = None,
) -> int:
    """Return required backtest trade count for overall or timeframe-specific gates."""
    cfg = settings if settings is not None else get_settings()
    if not hasattr(cfg, "MIN_BACKTEST_TRADES"):
        raise ValueError("MIN_BACKTEST_TRADES is missing")
    base_val = _validate_positive_int(getattr(cfg, "MIN_BACKTEST_TRADES"), "MIN_BACKTEST_TRADES")
    tf_upper = str(timeframe or "").upper().strip()
    if tf_upper:
        attr = f"MIN_BACKTEST_TRADES_{tf_upper}"
        if hasattr(cfg, attr):
            raw_tf = getattr(cfg, attr)
            if raw_tf is not None:
                tf_val = _validate_positive_int(raw_tf, attr)
                return min(base_val, tf_val)
    return base_val


def _parse_csv_tokens(raw: object) -> set[str]:
    if not raw or not isinstance(raw, str):
        return set()
    return {token.strip().upper() for token in raw.split(",") if token.strip()}


def get_effective_disabled_trade_universe(
    account_size: float | None = None,
    settings: object | None = None,
) -> dict[str, set[str]]:
    """Return disabled timeframes and pairs for live execution and scan gating."""
    cfg = settings if settings is not None else get_settings()
    disabled_tfs = _parse_csv_tokens(getattr(cfg, "DISABLED_TRADE_TIMEFRAMES", ""))
    disabled_pairs = _parse_csv_tokens(getattr(cfg, "DISABLED_TRADE_PAIRS", ""))

    guard_enabled = bool(getattr(cfg, "ENABLE_SMALL_ACCOUNT_UNIVERSE_GUARD", False))
    is_cent = bool(getattr(cfg, "MT5_CENT_ACCOUNT", False))
    if guard_enabled and not is_cent:
        balance_raw = account_size if account_size is not None else getattr(cfg, "ACCOUNT_SIZE", 0.0)
        try:
            balance = float(balance_raw)
        except (TypeError, ValueError):
            balance = 0.0
        threshold = float(getattr(cfg, "SMALL_ACCOUNT_GUARD_THRESHOLD", 500.0) or 500.0)
        if not math.isfinite(balance) or balance < threshold:
            disabled_tfs |= _parse_csv_tokens(
                getattr(cfg, "SMALL_ACCOUNT_DISABLED_TIMEFRAMES", "H4,D1")
            )
            disabled_pairs |= _parse_csv_tokens(
                getattr(cfg, "SMALL_ACCOUNT_DISABLED_PAIRS", "XAUUSD,XAGUSD")
            )

    return {"timeframes": disabled_tfs, "pairs": disabled_pairs}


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

    if timeframe_upper == "M5":
        return getattr(settings, 'LOOKBACK_BARS_M5', 8000)
    elif timeframe_upper == "M15":
        return getattr(settings, 'LOOKBACK_BARS_M15', 2500)
    elif timeframe_upper == "M30":
        return getattr(settings, 'LOOKBACK_BARS_M30', 4000)
    elif timeframe_upper == "H1":
        return getattr(settings, 'LOOKBACK_BARS_H1', 3000)
    elif timeframe_upper == "H4":
        return getattr(settings, 'LOOKBACK_BARS_H4', 1800)
    elif timeframe_upper == "D1":
        return getattr(settings, 'LOOKBACK_BARS_D1', 1500)
    else:
        # Fallback to legacy LOOKBACK_BARS for other timeframes
        return getattr(settings, 'LOOKBACK_BARS', 1000)


DEFAULT_MODEL_FRESHNESS_HOURS = {
    "M5": 48,
    "M15": 72,
    "M30": 96,
    "H1": 168,
    "H4": 336,
    "D1": 720,
}


def get_model_freshness_hours(
    timeframe: str,
    settings: object | None = None,
    fallback_hours: float | None = None,
) -> float:
    """Return freshness TTL in hours for a verified model in the given timeframe."""
    cfg = settings if settings is not None else get_settings()
    tf_upper = str(timeframe or "").upper().strip()
    attr = f"MODEL_FRESHNESS_HOURS_{tf_upper}"
    raw = getattr(cfg, attr, None)
    if raw is not None and not isinstance(raw, bool):
        try:
            val = float(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    if tf_upper in DEFAULT_MODEL_FRESHNESS_HOURS:
        return float(DEFAULT_MODEL_FRESHNESS_HOURS[tf_upper])
    if fallback_hours is not None:
        return float(fallback_hours)
    return float(getattr(cfg, "RETRAIN_INTERVAL_HOURS", 30))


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
    "EURCHF",  # EUR/CHF - Cross defensif, relatif stabil
    "EURCAD",  # EUR/CAD - Cross EUR commodity currency
    "AUDJPY",  # AUD/JPY - Risk sentiment cross
    "CADJPY",  # CAD/JPY - Oil/risk sentiment cross
    "NZDJPY",  # NZD/JPY - Risk sentiment cross
    "GBPAUD",  # GBP/AUD - Volatile cross, filtered by scoring gate
    "XAUUSD",  # XAU/USD (Gold) - Lot 0.01 saja untuk account kecil
    "XAGUSD",  # XAG/USD (Silver) - available on this Exness MT5, lot capped like gold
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
    "EURCHF": "EUR/CHF",
    "EURCAD": "EUR/CAD",
    "AUDJPY": "AUD/JPY",
    "CADJPY": "CAD/JPY",
    "NZDJPY": "NZD/JPY",
    "GBPAUD": "GBP/AUD",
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
    "EURCHF": "EURCHF=X",
    "EURCAD": "EURCAD=X",
    "AUDJPY": "AUDJPY=X",
    "CADJPY": "CADJPY=X",
    "NZDJPY": "NZDJPY=X",
    "GBPAUD": "GBPAUD=X",
    "XAUUSD": "XAUUSD=X",  # Gold spot (was GC=F futures — spot ticker more reliable for FX brokers)
    "XAGUSD": "SI=F",  # Silver futures (CME)
}

# Timeframes for analysis
TIMEFRAMES = {
    "M5": "5m",
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H4": "4h",
    "D1": "1d",
}

# Primary timeframe for signals
PRIMARY_TIMEFRAME = "H1"

# Active timeframes for monitoring. M15/M30 add more opportunities; M5 stays
# inactive by default because spread/noise is harsher for a small daily target.
SIGNAL_TIMEFRAMES = ["M15", "M30", "H1", "H4", "D1"]

# Timeframe weights for confluence
TIMEFRAME_WEIGHTS = {
    "M5": 0.05,
    "M15": 0.10,
    "M30": 0.15,
    "H1": 0.30,
    "H4": 0.25,
    "D1": 0.15,
}

# Correlated pairs - avoid trading highly correlated pairs simultaneously
# Correlation coefficient > 0.75 considered high
CORRELATED_PAIRS = {
    "EURUSD": ["GBPUSD", "EURGBP", "EURAUD", "EURCHF", "EURCAD"],
    "GBPUSD": ["EURUSD", "EURGBP", "GBPAUD"],
    "AUDUSD": ["NZDUSD", "AUDNZD", "EURAUD", "AUDJPY", "GBPAUD"],
    "NZDUSD": ["AUDUSD", "AUDNZD", "NZDJPY"],
    "USDCAD": ["USDCHF", "EURCAD", "CADJPY"],
    "USDCHF": ["USDCAD", "EURCHF"],
    "USDJPY": ["EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "NZDJPY"],
    "EURGBP": ["EURUSD", "GBPUSD"],
    "AUDNZD": ["AUDUSD", "NZDUSD"],
    "EURAUD": ["EURUSD", "AUDUSD", "GBPAUD"],
    "EURJPY": ["USDJPY", "GBPJPY", "AUDJPY", "CADJPY", "NZDJPY"],
    "GBPJPY": ["USDJPY", "EURJPY", "AUDJPY", "CADJPY", "NZDJPY"],
    "EURCHF": ["EURUSD", "USDCHF"],
    "EURCAD": ["EURUSD", "USDCAD"],
    "AUDJPY": ["USDJPY", "EURJPY", "GBPJPY", "NZDJPY", "AUDUSD"],
    "CADJPY": ["USDJPY", "EURJPY", "GBPJPY", "USDCAD"],
    "NZDJPY": ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDUSD"],
    "GBPAUD": ["GBPUSD", "AUDUSD", "EURAUD"],
}


def _parse_log_date(filename: str) -> datetime | None:
    """Parse date from log filename (e.g. app_2026-04-29_14-31-30_470558.log).

    Using filename date is more reliable than mtime on Windows, where mtime
    can be updated when a file is opened/read, making old files appear recent.
    """
    try:
        # Format: app_YYYY-MM-DD_HH-MM-SS_microseconds.log
        parts = filename.split("_")
        date_str = parts[1]  # YYYY-MM-DD
        return datetime.strptime(date_str, "%Y-%m-%d")
    except (IndexError, ValueError):
        return None


def cleanup_old_logs(max_age_days: int = 3) -> int:
    """
    Delete log files older than specified days.
    Uses filename date (not mtime) for reliable detection on Windows.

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
            file_date = _parse_log_date(log_file.name)
            if file_date is None:
                # Fallback to mtime if filename format is unexpected
                file_date = datetime.fromtimestamp(log_file.stat().st_mtime)

            if file_date < cutoff_date:
                log_file.unlink()
                deleted_count += 1
                logger.debug(f"Deleted old log: {log_file.name}")

        # Clean up error logs (7 days retention)
        for log_file in LOGS_DIR.glob("errors_*.log"):
            file_date = _parse_log_date(log_file.name)
            if file_date is None:
                file_date = datetime.fromtimestamp(log_file.stat().st_mtime)

            if file_date < cutoff_date_errors:
                log_file.unlink()
                deleted_count += 1
                logger.debug(f"Deleted old error log: {log_file.name}")

        if deleted_count > 0:
            logger.info(f"🗑️ Cleaned up {deleted_count} old log files (app: {max_age_days}d, errors: 7d)")

        return deleted_count
    except Exception as e:
        logger.error(f"Error cleaning up logs: {e}")
        return 0

