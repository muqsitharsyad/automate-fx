# Automate Analysis Forex

📈 **Real-time Forex Analysis & Trading Signal Generator with Telegram Notifications**

## Project Structure

```
automate_analysis_forex/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application entry point
│   │   ├── config.py            # Configuration and settings
│   │   ├── schemas.py           # Pydantic models
│   │   ├── ai_supervisor.py     # LLM sanity check for auto-tuner (AI Supervisor)
│   ├── data/
│   │   ├── __init__.py
│   │   └── fetcher.py       # Market data fetcher (yfinance)
│   ├── indicators/
│   │   ├── __init__.py
│   │   └── technical.py     # Technical indicators
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── features.py      # Feature engineering
│   │   └── trainer.py       # ML model training
│   ├── signals/
│   │   ├── __init__.py
│   │   └── generator.py     # Signal generation
│   ├── notifications/
│   │   ├── __init__.py
│   │   └── telegram.py      # Telegram notifications
│   ├── monitor/
│   │   ├── __init__.py
│   │   └── monitor.py       # Real-time monitoring
│   └── static/
│       └── index.html       # Dashboard UI
├── tests/
│   ├── __init__.py
│   ├── test_signals.py
│   └── test_notifications.py
├── data/                    # Cached market data
├── models/                  # Trained ML models
├── logs/                    # Application logs
├── history/                 # Signal history
├── requirements.txt
├── install_windows.bat
├── start_windows.bat
├── .env.example
├── .gitignore
├── pytest.ini
└── README.MD
```

## Features

### 1. Real-Time Monitoring

- Continuous market monitoring every 60 seconds (configurable)
- Automatic data refresh and caching
- Multi-pair analysis in parallel

### 2. Advanced ML Models

- **XGBoost** - Primary gradient boosting model
- **LightGBM** - Fast gradient boosting (optional)
- **CatBoost** - Robust to categorical features (optional)
- **Random Forest** - Baseline ensemble
- **Voting Ensemble** - Combines all models

### 3. Technical Indicators

- **Trend**: EMA (9, 21, 50, 200), SMA, MACD
- **Momentum**: RSI, Stochastic, CCI, Williams %R
- **Volatility**: ATR, Bollinger Bands, Keltner Channels
- **Trend Strength**: ADX, +DI, -DI
- **Volume**: OBV, Volume SMA
- **Advanced**: Ichimoku Cloud

### 4. Signal Generation

- ML-based prediction with confidence scoring
- Multi-timeframe confluence analysis
- Automatic SL/TP calculation
- Position sizing based on risk

### 5. Telegram Notifications

- Automatic alerts for high-confidence signals
- Formatted trade recommendations
- Daily summaries
- Test connection endpoint

## API Endpoints

### Status

- `GET /api/status` - System status
- `GET /api/health` - Health check

### Pairs

- `GET /api/pairs` - List supported pairs

### Signals

- `GET /api/signals` - Get all signals
- `GET /api/signal/{pair}` - Get signal for pair
- `GET /api/signal/{pair}/mtf` - Multi-timeframe signal

### Training

- `POST /api/train` - Train all models
- `POST /api/train/{pair}` - Train specific pair

### Monitoring

- `POST /api/monitor/start` - Start monitoring
- `POST /api/monitor/stop` - Stop monitoring
- `GET /api/monitor/status` - Monitor status
- `POST /api/monitor/analyze` - Manual analysis

### Telegram

- `POST /api/telegram/test` - Test connection
- `POST /api/telegram/send` - Send custom message

### Data

- `GET /api/data/{pair}` - Get market data
- `POST /api/data/refresh` - Clear cache

## Configuration

Edit `.env` file:

```env
# Telegram (Required for notifications)
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id

# Trading
MIN_CONFIDENCE=0.75      # Minimum confidence for signals
MONITOR_INTERVAL_SECONDS=60
ACCOUNT_SIZE=10000
RISK_PER_TRADE=0.01      # 1% risk per trade
RR_RATIO=2.0             # Risk:Reward ratio

# Model
RETRAIN_INTERVAL_HOURS=6
LOOKBACK_BARS=1000

# MT5 Auto Trading
MT5_LOT_SIZE=0.02                 # Default lot size (minimum floor for risk-based calculation)
MT5_LOT_SIZE_XAUUSD=0.01         # Separate lot cap for Gold (high volatility)
DISABLED_TRADE_TIMEFRAMES=H4     # Disable H4 auto-trading (comma-separated)
```

### New Settings (v2.5.0)

| Setting | Default | Description |
|---------|---------|-------------|
| `MT5_LOT_SIZE` | `0.01` | Minimum lot floor. Risk calculation may produce higher lots. |
| `MT5_LOT_SIZE_XAUUSD` | `0.01` | Lot size cap for XAUUSD/XAGUSD (high volatility pairs) |
| `MT5_TRAILING_STOP_PIPS_H4` | `40` | H4-specific trailing stop distance (pips) |
| `MT5_TRAILING_STOP_PIPS_D1` | `70` | D1-specific trailing stop distance (pips) |
| `DISABLED_TRADE_TIMEFRAMES` | `""` | Comma-separated timeframes to disable for auto-trading |
| `ENABLE_WEEKEND_PROTECTION` | `true` | Block new entries near weekend close |
| `PRE_WEEKEND_CLOSE_H4` | `true` | Auto-close H4 positions before weekend if in profit |

## Getting Telegram Credentials

1. **Create Bot**: Message @BotFather on Telegram

   - Send `/newbot`
   - Follow instructions
   - Copy the bot token

2. **Get Chat ID**:
   - Message your bot
   - Visit: `https://api.telegram.org/bot<TOKEN>/getUpdates`
   - Find your chat_id in the response

## Running

```bash
# Install
.\install_windows.bat

# Start
.\start_windows.bat
```

Access dashboard: http://localhost:8000/static/index.html

## License

MIT
