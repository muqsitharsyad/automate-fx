"""
Data models and schemas for the application
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class SignalSide(str, Enum):
    LONG = "long"
    SHORT = "short"
    WAIT = "wait"
    NONE = "none"


class ConfidenceLevel(str, Enum):
    HIGH = "high"      # > 85%
    MEDIUM = "medium"  # 75-85%
    LOW = "low"        # < 75%


class TradingPair(BaseModel):
    """Trading pair information"""
    symbol: str
    display_name: str
    is_active: bool = True


class MarketData(BaseModel):
    """Market data point"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class IndicatorValues(BaseModel):
    """Technical indicator values"""
    ema9: Optional[float] = None
    ema21: Optional[float] = None
    ema50: Optional[float] = None
    ema200: Optional[float] = None
    rsi14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    atr14: Optional[float] = None
    adx: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None
    pivot: Optional[float] = None
    support_1: Optional[float] = None
    resistance_1: Optional[float] = None


class MarketHealth(BaseModel):
    """Market health assessment"""
    score: float = Field(..., ge=0, le=100)
    trend_strength: float
    volatility: str  # low, normal, high
    momentum: str    # bullish, bearish, neutral
    recommendation: str


class TechnicalAnalysis(BaseModel):
    """Technical analysis summary"""
    trend_direction: str = "neutral"  # bullish, bearish, neutral
    trend_strength: str = "weak"  # weak, moderate, strong
    price_position: str = "middle"  # above_ema, below_ema, at_ema
    momentum: str = "neutral"  # bullish, bearish, neutral
    support_levels: List[float] = []
    resistance_levels: List[float] = []
    key_levels: List[str] = []  # Human readable key levels


class CandlestickPattern(BaseModel):
    """Candlestick pattern detected"""
    name: str
    type: str  # bullish, bearish, neutral
    strength: str  # strong, moderate, weak
    description: str


class Signal(BaseModel):
    """Trading signal"""
    id: Optional[str] = None
    pair: str
    timeframe: str
    side: SignalSide
    confidence: float = Field(..., ge=0, le=1)
    confidence_level: ConfidenceLevel
    entry_price: float
    entry_zone_min: Optional[float] = None  # Lower bound of entry zone
    entry_zone_max: Optional[float] = None  # Upper bound of entry zone
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    take_profit_1: Optional[float] = None  # TP1 - Conservative
    take_profit_2: Optional[float] = None  # TP2 - Normal
    take_profit_3: Optional[float] = None  # TP3 - Aggressive
    take_profit_levels: List[Dict[str, float]] = []
    risk_reward_ratio: float
    position_size: Optional[float] = None
    pip_value: float = 0.0001  # Default for most pairs
    sl_pips: Optional[float] = None
    tp_pips: Optional[float] = None
    potential_loss: Optional[float] = None
    potential_profit: Optional[float] = None
    indicators: Optional[IndicatorValues] = None
    technical_analysis: Optional[TechnicalAnalysis] = None
    candlestick_patterns: List[CandlestickPattern] = []
    indicators_used: List[str] = []  # List of indicators used
    market_health: Optional[MarketHealth] = None
    rationale: List[str] = []
    created_at: datetime = Field(default_factory=datetime.now)
    valid_until: Optional[datetime] = None  # Signal expiry time
    notified: bool = False
    traded: bool = False  # True if trade was actually executed in MT5
    trade_ticket: Optional[int] = None  # MT5 trade ticket number


class MultiTimeframeSignal(BaseModel):
    """Multi-timeframe signal with confluence"""
    pair: str
    signals: Dict[str, Signal] = {}  # timeframe -> signal
    confluence_score: float = 0.0
    primary_signal: Optional[Signal] = None
    overall_direction: SignalSide = SignalSide.NONE
    recommendation: str = ""


class TrainRequest(BaseModel):
    """Model training request"""
    pair: Optional[str] = None
    timeframes: List[str] = ["H1"]
    force_retrain: bool = False


class TrainResult(BaseModel):
    """Model training result"""
    pair: str
    timeframe: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    feature_importance: Dict[str, float] = {}
    trained_at: datetime = Field(default_factory=datetime.now)


class MonitorStatus(BaseModel):
    """Monitoring status"""
    is_running: bool
    started_at: Optional[datetime] = None
    last_check: Optional[datetime] = None
    signals_sent_today: int = 0
    active_signals_count: int = 0
    next_check: Optional[datetime] = None


class RiskManagementStatus(BaseModel):
    """Risk management status"""
    open_positions: int = 0
    max_positions: int = 4
    daily_risk_percent: float = 0.0
    max_daily_risk_percent: float = 5.0
    positions_available: int = 4
    risk_available_percent: float = 5.0
    correlation_warnings: List[str] = []
    strategy_mode: str = "AUTO"  # AGGRESSIVE, HYBRID, or PRO_TRADER


class SystemStatus(BaseModel):
    """System status"""
    status: str
    version: str = "2.0.0"
    uptime_seconds: float
    monitor: MonitorStatus
    risk_management: Optional[RiskManagementStatus] = None
    models_loaded: Dict[str, bool] = {}
    telegram_connected: bool = False
    last_signals: Dict[str, Signal] = {}
    account_size: Optional[float] = None  # Current account size (auto-synced from MT5)


class TelegramMessage(BaseModel):
    """Telegram notification message"""
    signal: Signal
    message_type: str = "signal"  # signal, alert, info


class SignalHistory(BaseModel):
    """Signal history entry"""
    id: str
    signal: Signal
    outcome: Optional[str] = None  # win, loss, pending
    actual_exit_price: Optional[float] = None
    profit_loss_pips: Optional[float] = None
    created_at: datetime
    closed_at: Optional[datetime] = None
