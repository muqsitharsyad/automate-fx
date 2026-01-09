# Automate Analysis Forex - Real-Time Trading Signal System

🚀 **Automated Forex Analysis & Trading Signal Generator with Telegram Notifications**

This is an enhanced, optimized version of the analisis-fx project with higher forecasting accuracy and real-time market monitoring.

## Features

- 📊 **Real-Time Market Monitoring** - Continuous monitoring of forex pairs every minute
- 🤖 **Advanced ML Ensemble** - XGBoost + LightGBM + CatBoost ensemble for better predictions
- 📈 **Multi-Timeframe Analysis** - Analyzes M15, M30, H1, H4, D1 for confluence
- 📱 **Telegram Notifications** - Automatic alerts when high-confidence signals detected
- 🎯 **High Accuracy Signals** - Only sends signals with confidence > 75%
- ⚡ **Optimized Performance** - Async processing for faster analysis

## Supported Pairs

| Pair    | Description                   | Risk Level      |
| ------- | ----------------------------- | --------------- |
| EUR/USD | Euro / US Dollar              | ⭐ Moderate     |
| GBP/USD | British Pound / US Dollar     | ⚠️ High         |
| USD/JPY | US Dollar / Japanese Yen      | ⚠️ Moderate-High|
| AUD/USD | Australian Dollar / US Dollar | ⭐ Low-Moderate |
| USD/CAD | US Dollar / Canadian Dollar   | ⭐ Low          |
| USD/CHF | US Dollar / Swiss Franc       | ⭐ Low          |
| NZD/USD | New Zealand Dollar / US Dollar| ⭐ Low          |
| EUR/GBP | Euro / British Pound          | ⭐ Very Low     |
| AUD/NZD | Australian Dollar / NZ Dollar | ⭐ Very Low     |
| EUR/AUD | Euro / Australian Dollar      | ⭐ Low-Moderate |

> ⚠️ **Note**: XAU/USD (Gold) is disabled by default for small accounts due to high SL requirements.

## Quick Start (Windows)

1. **Clone the repository and navigate to the project folder**

2. **Create and configure `.env` file:**

```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
MIN_CONFIDENCE=0.75
MONITOR_INTERVAL_SECONDS=60
ACCOUNT_SIZE=10000
RISK_PER_TRADE=0.01
MAX_OPEN_POSITIONS=4
MAX_DAILY_RISK_PERCENT=5.0
```

3. **Install and run:**

```powershell
.\install_windows.bat
.\start_windows.bat
```

## API Endpoints

| Method | Endpoint             | Description                       |
| ------ | -------------------- | --------------------------------- |
| GET    | `/api/status`        | System status and monitoring info |
| GET    | `/api/pairs`         | List available trading pairs      |
| GET    | `/api/signals`       | Get current signals for all pairs |
| GET    | `/api/signal/{pair}` | Get signal for specific pair      |
| POST   | `/api/train`         | Train/retrain models              |
| POST   | `/api/train/{pair}`  | Train model for specific pair     |
| GET    | `/api/health/{pair}` | Get market health for pair        |
| GET    | `/api/history`       | Signal history                    |
| POST   | `/api/telegram/test` | Test Telegram connection          |
| POST   | `/api/monitor/start` | Start real-time monitoring        |
| POST   | `/api/monitor/stop`  | Stop monitoring                   |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Real-Time Monitoring Loop                     │
│  ┌─────────┐   ┌──────────────┐   ┌─────────────┐               │
│  │ Data    │──▶│ Feature      │──▶│ ML Ensemble │               │
│  │ Fetcher │   │ Engineering  │   │ Prediction  │               │
│  └─────────┘   └──────────────┘   └─────────────┘               │
│       │                                  │                       │
│       ▼                                  ▼                       │
│  ┌─────────┐   ┌──────────────┐   ┌─────────────┐               │
│  │ Multi   │   │ Confluence   │   │ Signal      │               │
│  │ TF Data │──▶│ Analysis     │──▶│ Generator   │               │
│  └─────────┘   └──────────────┘   └─────────────┘               │
│                                          │                       │
│                                          ▼                       │
│                                   ┌─────────────┐               │
│                                   │ Telegram    │               │
│                                   │ Notifier    │               │
│                                   └─────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

## Signal Confidence Levels

| Level     | Confidence | Action                       |
| --------- | ---------- | ---------------------------- |
| 🟢 HIGH   | > 85%      | Strong signal, auto-notified |
| 🟡 MEDIUM | 75-85%     | Good signal, auto-notified   |
| 🔴 LOW    | < 75%      | Weak signal, not notified    |

## Risk Management System

The system implements comprehensive risk management to protect your trading account:

### 1. Position Sizing
- **Automatic calculation** based on account size and risk percentage
- Each trade risks only **1% of account** by default
- Position size adjusted for Stop Loss distance
- Formula: `position_size = risk_amount / (pips × pip_value_per_lot)`

### 2. Max Concurrent Positions
- **Maximum 4 open positions** at any time (configurable)
- Prevents over-exposure to the market
- Helps maintain focus on quality trades
- Setting: `MAX_OPEN_POSITIONS=4`

### 3. Daily Risk Limit
- **Maximum 5% total risk per day** (configurable)
- Calculated from all open positions' stop losses
- Stops new trades when daily limit reached
- Prevents catastrophic drawdowns
- Setting: `MAX_DAILY_RISK_PERCENT=5.0`

### 4. Correlation Filter
- **Prevents trading highly correlated pairs** simultaneously
- Correlation threshold: > 0.75
- Examples:
  - Won't open AUDUSD + NZDUSD together
  - Won't open EURUSD + GBPUSD together
- Reduces portfolio risk concentration

### 5. Signal Quality Filters
- Minimum confidence: 75%
- Market health score: > 50
- Maximum signals per day: 10
- Signal cooldown based on timeframe validity

### Risk Management Example (Account: $100)

| Scenario | Action | Reason |
|----------|--------|--------|
| 3 open positions, new signal | ✅ Allow | Under max (4) positions |
| 4 open positions, new signal | ❌ Block | Max positions reached |
| Daily risk 4.5%, new $1 trade | ✅ Allow | Under 5% daily limit |
| Daily risk 4.8%, new $0.5 trade | ❌ Block | Would exceed 5% limit |
| AUDUSD open, NZDUSD signal | ❌ Block | High correlation (0.87) |
| AUDUSD open, EURUSD signal | ✅ Allow | Low correlation |

## Technical Indicators Used (TA-Lib)

- **Trend**: EMA (9, 21, 50, 200), SMA, DEMA, TEMA, Parabolic SAR, MACD
- **Momentum**: RSI, Stochastic, CCI, Williams %R, ROC, Momentum, MFI
- **Volatility**: ATR, Bollinger Bands, Keltner Channels
- **Trend Strength**: ADX, +DI, -DI
- **Volume**: OBV, Volume SMA
- **Ichimoku**: Tenkan, Kijun, Senkou A/B, Chikou
- **Candlestick Patterns**: Hammer, Engulfing, Morning/Evening Star, Doji, Marubozu, etc.

> ⚠️ **Note**: This project uses TA-Lib for accurate technical analysis calculations.
> The wheel file `ta_lib-0.6.3-cp311-cp311-win_amd64.whl` is included in the project.

## MT5 Auto Trading (New!)

The system now supports automatic trading via MetaTrader 5:

- **Auto Entry** - Automatically open trades when high-confidence signals detected
- **Partial Close** - Close 33% at TP1, 33% at TP2, 34% at TP3
- **Auto Breakeven** - Move SL to breakeven after TP1 hit
- **Trailing Stop** - Dynamic trailing stop after breakeven

### MT5 Configuration

Add to your `.env` file:

```env
# MT5 Auto Trading
MT5_ACCOUNT=your_account_number
MT5_PASSWORD=your_password
MT5_SERVER=your_broker_server
MT5_AUTO_TRADE=true
MT5_AUTO_BREAKEVEN=true
MT5_PARTIAL_CLOSE=true
MT5_TRAILING_STOP=true
MT5_TRAILING_STOP_PIPS=20

# Risk Management
ACCOUNT_SIZE=100
RISK_PER_TRADE=0.01
MAX_OPEN_POSITIONS=4
MAX_DAILY_RISK_PERCENT=5.0
```

> ⚠️ **Note**: Requires MetaTrader 5 terminal installed and running on the same PC.

## Model Training

The system uses an ensemble of:

- **XGBoost** - Gradient boosting for structured data
- **LightGBM** - Fast gradient boosting
- **CatBoost** - Handles categorical features well
- **Random Forest** - Baseline ensemble

Models are retrained automatically every 6 hours.

## Storage

- `data/` - Active signals, MT5 trade data
- `models/` - Trained ML models (\*.joblib)
- `logs/` - Application logs
- `history/` - Trade history, partial closes, signal history
- `catboost_info/` - CatBoost training artifacts

## Dashboard Features

- **Monitor Status** - Start/stop monitoring, view uptime
- **Trading Signals** - Real-time signals with confidence levels
- **Active Positions** - Live view of open MT5 positions with TP levels
- **Trading Statistics** - Win rate, realized/floating P/L, TP hits
- **Signal History** - Historical signal records
- **Model Training** - Train/retrain models per pair
- **Model Reliability** - Backtest results and accuracy metrics

## Requirements

- Python 3.11+ (required for TA-Lib wheel compatibility)
- TA-Lib 0.6.3 (included wheel file, installed automatically)
- MetaTrader 5 terminal (optional, for auto trading)
- Internet connection for market data
- Telegram Bot (for notifications)

> 💡 The TA-Lib wheel `ta_lib-0.6.3-cp311-cp311-win_amd64.whl` is included and will be installed automatically by `install_windows.bat`

## License

MIT License
