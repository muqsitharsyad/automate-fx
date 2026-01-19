# Automate Analysis Forex - Real-Time Trading Signal System

🚀 **Automated Forex Analysis & Trading Signal Generator with Telegram Notifications**

This is an enhanced, optimized version of the analisis-fx project with higher forecasting accuracy and real-time market monitoring.

## Features

- 📊 **Real-Time Market Monitoring** - Continuous monitoring of forex pairs every minute
- 🤖 **Advanced ML Ensemble** - XGBoost + LightGBM + CatBoost ensemble for better predictions
- 📈 **Multi-Timeframe Analysis** - Analyzes H1, H4, D1 with timeframe-specific parameters
- 📱 **Telegram Notifications** - Automatic alerts when high-confidence signals detected
- 🎯 **High Accuracy Signals** - Only sends signals with confidence > 75%
- ⚡ **Optimized Performance** - Async processing for faster analysis
- 🛡️ **Realistic Backtesting** - Simulates actual SL/TP hits for accurate win rates
- 🕐 **Smart Session Filter** - Only trades during optimal market hours (7-20 UTC)
- 📉 **Daily Loss Protection** - Stops trading after 3% daily loss
- 🔗 **Correlation Blocking** - Prevents trading highly correlated pairs simultaneously
- ⏰ **Weekend Detection** - Automatically pauses during market closure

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
RISK_PER_TRADE=0.015
RR_RATIO=2.0
MAX_OPEN_POSITIONS=4
MAX_DAILY_RISK_PERCENT=5.0
MAX_DAILY_LOSS_PERCENT=3.0
ENABLE_SESSION_FILTER=true
TRADING_SESSION_START=7
TRADING_SESSION_END=20
```

3. **Install and run:**

```powershell
.\install_windows.bat
.\start_windows.bat
```

## API Endpoints

| Method | Endpoint                        | Description                            |
| ------ | ------------------------------- | -------------------------------------- |
| GET    | `/api/status`                   | System status and monitoring info      |
| GET    | `/api/pairs`                    | List available trading pairs           |
| GET    | `/api/signals`                  | Get current signals for all pairs      |
| GET    | `/api/signal/{pair}`            | Get signal for specific pair           |
| POST   | `/api/train`                    | Train/retrain models                   |
| POST   | `/api/train/{pair}`             | Train model for specific pair          |
| GET    | `/api/health/{pair}`            | Get market health for pair             |
| GET    | `/api/history`                  | Signal history                         |
| POST   | `/api/telegram/test`            | Test Telegram connection               |
| POST   | `/api/monitor/start`            | Start real-time monitoring             |
| POST   | `/api/monitor/stop`             | Stop monitoring                        |
| GET    | `/api/models/reliability-summary` | Model reliability with realistic WR  |
| GET    | `/api/mt5/status`               | MT5 connection and positions           |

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
│                   ┌──────────────────────┼──────────────────┐   │
│                   ▼                      ▼                  ▼   │
│            ┌─────────────┐        ┌─────────────┐    ┌─────────┐│
│            │ Telegram    │        │ MT5 Auto    │    │Dashboard││
│            │ Notifier    │        │ Trader      │    │   UI    ││
│            └─────────────┘        └─────────────┘    └─────────┘│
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
- Each trade risks only **1.5% of account** by default
- Risk/Reward ratio: **1:2** (TP = 2× SL distance)
- Position size adjusted for Stop Loss distance
- Formula: `position_size = risk_amount / (pips × pip_value_per_lot)`

### 2. Max Trade Age (Pro Trader Style)
Trades are auto-closed based on timeframe to prevent holding too long:

| Timeframe | Max Age | Strategy |
|-----------|---------|----------|
| H1        | 24 hours | Intraday |
| H4        | 72 hours | Short Swing |
| D1        | 120 hours | Swing |

> **Close Only If Profit**: Trades only close early if in profit. Let SL handle losses.

### 3. Max Concurrent Positions
- **Maximum 4 open positions** at any time (configurable)
- Prevents over-exposure to the market
- Helps maintain focus on quality trades
- Setting: `MAX_OPEN_POSITIONS=4`

### 4. Daily Risk Limit
- **Maximum 5% total risk per day** (configurable)
- Calculated from all open positions' stop losses
- Stops new trades when daily limit reached
- Prevents catastrophic drawdowns
- Setting: `MAX_DAILY_RISK_PERCENT=5.0`

### 5. Daily Loss Limit (NEW!)
- **Stop trading after 3% realized loss** in a day
- Prevents revenge trading
- Protects capital during losing streaks
- Setting: `MAX_DAILY_LOSS_PERCENT=3.0`

### 6. Session Filter (NEW!)
- **Only trades during optimal hours**: 7 AM - 8 PM UTC
- Covers London + New York sessions (highest liquidity)
- Avoids thin Asian session for major pairs
- Settings: `ENABLE_SESSION_FILTER=true`, `TRADING_SESSION_START=7`, `TRADING_SESSION_END=20`

### 7. Weekend Market Detection (NEW!)
- **Auto-pauses during market closure**
- Forex closes: Friday 10 PM UTC
- Forex opens: Sunday 10 PM UTC
- No analysis or signals during weekend

### 8. Correlation Filter
- **Prevents trading highly correlated pairs** simultaneously
- Correlation threshold: > 0.75
- Examples:
  - Won't open AUDUSD + NZDUSD together
  - Won't open EURUSD + GBPUSD together
- Reduces portfolio risk concentration

### 9. Signal Quality Filters
- Minimum confidence: 75%
- Market health score: > 50
- Maximum signals per day: 10
- Signal cooldown based on timeframe validity
- **Model reliability validation**: Blocks if realistic win rate < 40%

### Risk Management Example (Account: $286)

| Scenario | Action | Reason |
|----------|--------|--------|
| 3 open positions, new signal | ✅ Allow | Under max (4) positions |
| 4 open positions, new signal | ❌ Block | Max positions reached |
| Daily risk 4.5%, new $4 trade | ✅ Allow | Under 5% daily limit |
| Today's loss -2.8%, new signal | ✅ Allow | Under 3% loss limit |
| Today's loss -3.2%, new signal | ❌ Block | Daily loss limit reached |
| Saturday 12:00 UTC, new signal | ❌ Block | Market closed (weekend) |
| Monday 05:00 UTC, new signal | ❌ Block | Outside session (7-20 UTC) |
| Monday 09:00 UTC, new signal | ✅ Allow | Within session |
| AUDUSD open, NZDUSD signal | ❌ Block | High correlation (0.87) |

## Realistic Backtesting (NEW!)

Previous backtest showed 100% win rate but real trading lost money. Now fixed:

### How It Works
- **Simulates actual trading**: Tracks each trade from entry to exit
- **TP/SL Hit Detection**: Checks if price hit TP or SL during hold period
- **Max Hold Period**: Per timeframe (H1: 4 bars, H4: 3 bars, D1: 2 bars)
- **Expired Trades**: Closed at market price after max hold

### Metrics Shown
| Metric | Description |
|--------|-------------|
| Realistic WR | Win rate based on TP/SL hits |
| TP Hits | Number of trades hitting Take Profit |
| SL Hits | Number of trades hitting Stop Loss |
| Expired | Trades closed after max hold period |

### Dashboard Display
```
Model Reliability (Realistic Backtest)
┌────────┬────────┬────────────┬──────────────┐
│ Pair   │ TF     │ Realistic  │ TP/SL/Exp    │
│        │        │ WR         │              │
├────────┼────────┼────────────┼──────────────┤
│ EURUSD │ H1     │ 67%        │ 42/21/37     │
│ EURUSD │ H4     │ 72%        │ 36/14/50     │
│ GBPUSD │ D1     │ 85%        │ 28/5/67      │
└────────┴────────┴────────────┴──────────────┘
```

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

## MT5 Auto Trading

The system supports automatic trading via MetaTrader 5:

- **Auto Entry** - Automatically open trades when high-confidence signals detected
- **Partial Close** - Close 33% at TP1, 33% at TP2, 34% at TP3
- **Auto Breakeven** - Move SL to breakeven after TP1 hit
- **Trailing Stop** - Dynamic trailing stop after breakeven (20 pips distance)
- **Max Trade Age** - Auto-close trades based on timeframe (H1: 24h, H4: 72h, D1: 120h)
- **Close Only If Profit** - Expired trades only close if in profit; let SL handle losses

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

# Max Trade Age (hours)
MT5_MAX_TRADE_AGE_H1=24
MT5_MAX_TRADE_AGE_H4=72
MT5_MAX_TRADE_AGE_D1=120

# Risk Management
ACCOUNT_SIZE=286
RISK_PER_TRADE=0.015
RR_RATIO=2.0
MAX_OPEN_POSITIONS=4
MAX_DAILY_RISK_PERCENT=5.0
MAX_DAILY_LOSS_PERCENT=3.0

# Session Filter
ENABLE_SESSION_FILTER=true
TRADING_SESSION_START=7
TRADING_SESSION_END=20
```

> ⚠️ **Note**: Requires MetaTrader 5 terminal installed and running on the same PC.

## Model Training

The system uses an ensemble of:

- **XGBoost** - Gradient boosting for structured data
- **LightGBM** - Fast gradient boosting
- **CatBoost** - Handles categorical features well
- **Random Forest** - Baseline ensemble

### Timeframe-Specific Training Parameters

| Timeframe | n_bars | Threshold | Max Hold |
|-----------|--------|-----------|----------|
| H1        | 4      | 0.15%     | 4 bars   |
| H4        | 3      | 0.20%     | 3 bars   |
| D1        | 2      | 0.40%     | 2 bars   |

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
- **Model Reliability** - Realistic backtest results (TP/SL/Expired)

## Requirements

- Python 3.11+ (required for TA-Lib wheel compatibility)
- TA-Lib 0.6.3 (included wheel file, installed automatically)
- MetaTrader 5 terminal (optional, for auto trading)
- Internet connection for market data
- Telegram Bot (for notifications)

> 💡 The TA-Lib wheel `ta_lib-0.6.3-cp311-cp311-win_amd64.whl` is included and will be installed automatically by `install_windows.bat`

## Changelog

### v2.0.0 (January 2026)
- ✅ **Realistic Backtesting** - Simulates actual TP/SL hits instead of just predicting direction
- ✅ **Max Trade Age** - Auto-close trades per timeframe (H1: 24h, H4: 72h, D1: 120h)
- ✅ **Close Only If Profit** - Expired trades only close in profit; SL handles losses
- ✅ **Session Filter** - Only trade during London + NY hours (7-20 UTC)
- ✅ **Weekend Detection** - Auto-pause during market closure (Fri 10PM - Sun 10PM UTC)
- ✅ **Daily Loss Limit** - Stop trading after 3% daily loss
- ✅ **Model Reliability Validation** - Block signals if realistic WR < 40%
- ✅ **Timeframe-Specific Parameters** - Optimized training for each timeframe
- ✅ **Extended Signal Validity** - H1: 4h, H4: 12h, D1: 2 days after candle close
- ✅ **Dashboard Updates** - Shows realistic WR, TP/SL/Expired metrics

### v1.0.0 (Initial Release)
- Real-time market monitoring
- ML ensemble predictions
- Telegram notifications
- MT5 auto trading
- Partial close & trailing stop

## License

MIT License
