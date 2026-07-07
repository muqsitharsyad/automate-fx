# Automate Analysis Forex - Real-Time Trading Signal System

## Current Automation Update

- **One-click Windows start:** use `start_windows.bat` to check/download cloud models, train missing models in GitHub Actions before monitoring starts, start FastAPI, open monitoring at `http://localhost:8000`, and auto-restart the server if it crashes.
- **Cloud training:** local Windows MT5 exports broker OHLCV data, GitHub Actions trains models, then the PC downloads trained models back into `models/`.
- **Training schedule:** cloud training runs daily at 22:30 UTC / 05:30 WIB by default (`CLOUD_TRAINING_UTC_HOUR=22`, `CLOUD_TRAINING_UTC_MINUTE=30`) so it avoids London/NY trading windows.
- **Active universe:** 20 instruments across major FX, selected liquid crosses, Gold, and Silver.
- **Active timeframes:** `M15`, `M30`, `H1`, `H4`, and `D1`.
- **Signal safeguards:** pair-timeframe scoring blocks weak combinations, model promotion prevents worse cloud models from overwriting better local models, and the daily target guard uses a balance-aware target while still allowing stronger post-target entries in `PROTECT` mode.
- **Signal Postmortem:** every closed trade is auto-analyzed for win/loss patterns, R-multiple, duration, TP/SL behavior, and common issues (fast SL, spread/spike, TP1 then loss). Insights feed into AI Supervisor for smarter future entries.
- **Trade management:** small lots below `0.03` close fully at TP1 to avoid BE/$0 exits; larger lots use TP partials again automatically.
- **Dashboard monitoring:** the dashboard includes a `Trade Ops` summary, `Automation` panel, AI status, process-flow status, and a `Cloud Train` button for manual cloud training.
- **AI Supervisor:** optional LLM-based review layer that checks bot state after auto-tuner and signal postmortem every 6 hours (rate-limited 4 calls/day). Sends Telegram notifications with reasoning. Auto-applies safe setting overrides when confidence ≥ 70%. Requires OpenAI-compatible API endpoint (`AI_SUPERVISOR_API_URL`). Enabled by setting `ENABLE_AI_SUPERVISOR=true` in `.env`. All decisions logged to `history/ai_supervisor_log.json`.
- **Secret handling:** `.env` is ignored by git and must not be committed. Keep GitHub tokens, Telegram tokens, and MT5 credentials only in `.env`.
- **Broker-aligned data:** live signals use MT5 data by default. yfinance fallback is disabled unless `ENABLE_YFINANCE_FALLBACK=true`.

🚀 **Automated Forex Analysis & Trading Signal Generator with Telegram Notifications**

This is an enhanced, optimized version of the analisis-fx project with higher forecasting accuracy and real-time market monitoring.

For unattended deployment on another Windows PC, read [docs/OPERATIONS.md](docs/OPERATIONS.md).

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
- 🛡️ **Weekend Protection** - Blocks new entries near Friday close, auto-closes H4 in profit
- 🔄 **Timeframe Auto-Evaluation** - Disabled timeframes auto re-enable when performance criteria are met
- 🎯 **Smart Profit Lock** - after TP1 hit, SL locks tiered R-based profit instead of returning to breakeven
- 💰 **Per-Pair Lot Size** - Separate lot cap for volatile pairs (XAUUSD)
- 🤖 **AI Supervisor** - LLM sanity check auto-tuner decisions, auto-apply safe overrides, Telegram review notifications (every 6h, max 4 calls/day)
- 🔬 **Spread-Aware Labels** - Training labels account for real spread cost, preventing the model from learning signals that lose money after spread
- 🎛️ **Optuna Auto-Tuning** - Per pair+timeframe hyperparameter optimization (XGBoost/LightGBM/CatBoost) with automatic fallback if Optuna is not installed
- 📊 **Signal Postmortem** - Auto-analyzes every closed trade (win/loss pattern, R-multiple, duration, TP/SL behavior, issue detection) and feeds insights to AI Supervisor for smarter future entries

## Supported Pairs

| Pair     | Description                   | Risk Level      | SL Range (pips) |
| -------- | ----------------------------- | --------------- | --------------- |
| EUR/USD  | Euro / US Dollar              | ⭐ Moderate     | 150-200         |
| GBP/USD  | British Pound / US Dollar     | ⚠️ High         | 180-250         |
| USD/JPY  | US Dollar / Japanese Yen      | ⚠️ Moderate-High| 140-180         |
| AUD/USD  | Australian Dollar / US Dollar | ⭐ Low-Moderate | 120-170         |
| USD/CAD  | US Dollar / Canadian Dollar   | ⭐ Low          | 110-150         |
| USD/CHF  | US Dollar / Swiss Franc       | ⭐ Low          | 130-160         |
| NZD/USD  | New Zealand Dollar / US Dollar| ⭐ Low          | 90-130          |
| EUR/GBP  | Euro / British Pound          | ⭐ Very Low     | 72-100          |
| AUD/NZD  | Australian Dollar / NZ Dollar | ⭐ Very Low     | 63-95           |
| EUR/AUD  | Euro / Australian Dollar      | ⭐ Low-Moderate | 117-160         |
| **EUR/JPY** | **Euro / Japanese Yen** (NEW) | ⭐ Moderate  | 100-150         |
| **GBP/JPY** | **British Pound / Yen** (NEW) | ⚠️ High      | 150-200         |
| XAU/USD  | Gold / US Dollar              | 🔥 Very High   | 200-500         |

> ⚠️ **Note**: XAG/USD (Silver) is disabled by default for accounts < $500 due to extreme volatility ($5 per pip).
> 💡 **Recommended for small accounts ($300)**: Focus on forex pairs. XAU/USD only with 0.01 lot size.

## Quick Start (Windows)

Current pair note: XAG/USD is supported by the current cloud-training setup, but it should be treated as a high-volatility metal. Keep lot sizing conservative and make sure the symbol is visible in MT5 Market Watch.

1. **Clone the repository and navigate to the project folder**

2. **Create and configure `.env` file:**

Copy `.env.example` to `.env`, then fill credentials. Do not commit `.env`.

```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
GITHUB_TOKEN=your_github_token_here
GITHUB_USERNAME=your_github_username_here
GITHUB_REPO=your_repo_name_here
GITHUB_WORKFLOW_REF=main
MT5_AUTO_TRADE=false
DAILY_PROFIT_TARGET_MODE=AUTO
DAILY_PROFIT_TARGET_PERCENT=5.0
DAILY_PROFIT_TARGET_MIN_USD=5.0
DAILY_PROFIT_TARGET_USD=10.0
```

3. **Install and run:**

```powershell
.\install_windows.bat
.\start_windows.bat
```

Keep MT5 open and logged in before running `start_windows.bat`. The application reads broker data from the local MT5 terminal, but heavy model training is handled by GitHub Actions so the office PC does not need to train models locally.

## Cloud Training Workflow

The recommended unattended flow is:

1. Run `start_windows.bat`.
2. The app checks the GitHub `latest-models` release and downloads newer models when available.
3. If any required pair/timeframe model is missing, the batch file triggers cloud training and waits for models before monitoring starts.
4. FastAPI starts the web dashboard at `http://localhost:8000` and the batch file restarts it automatically if the process exits.
5. The scheduler exports fresh MT5 broker data and triggers GitHub Actions every 24 hours.
6. GitHub Actions trains models in the cloud.
7. The Windows PC downloads trained models back to `models/`.
8. The model cache is cleared so updated models can be used without manual setup.

Manual cloud training is also available:

```powershell
.\run_cloud_training_one_click.bat
```

The dashboard `Automation` panel also has a `Cloud Train` button.

Required `.env` values for cloud training:

```env
GITHUB_TOKEN=your_github_token_here
GITHUB_USERNAME=your_github_username_here
GITHUB_REPO=your_repo_name_here
GITHUB_WORKFLOW_REF=main
ENABLE_CLOUD_TRAINING=true
CLOUD_TRAINING_INTERVAL_HOURS=24
CLOUD_TRAINING_RUN_ON_STARTUP=false
CLOUD_TRAINING_TIMEOUT_MINUTES=120
```

Important:

- Do not commit `.env`. It contains secrets and is ignored by git.
- When moving the app to another PC by copy-paste, include hidden folders such as `.github`; `.github/workflows/auto_train.yml` is the GitHub Actions pipeline file.
- If a local hidden workflow file is missing, the uploader skips syncing that file and uses the version already committed in GitHub, if present.
- Cloud MT5 data is uploaded to GitHub Release tag `latest-mt5-data`.
- Cloud models are downloaded from GitHub Release tag `latest-models`.
- New cloud models are promoted only when their score is not significantly worse than the current local model.
- Promotion history is stored locally in `data/model_promotion_log.json`.

## Backtest Strategy

Backtest is part of cloud training. Each model is trained and then auto-backtested before it is saved into the model artifact. This means the heavy validation work runs in GitHub Actions together with training, not on the office PC.

The backtest uses the same core signal rules as live generation for confidence gates and SL/TP calculation. It also simulates the current R-based TP1 lock/trailing behavior so model reliability is not based on an outdated exit model.

Use local backtest only for manual checks from the dashboard/API when you want to inspect a specific pair/timeframe. For unattended operation, the normal flow is:

1. MT5 exports broker candles locally.
2. GitHub Actions trains and backtests every model.
3. The model artifact stores `backtest_results`.
4. The Windows app downloads the model and uses those stored results for reliability gates, pair-timeframe scoring, and dashboard summaries.

Daily cloud training is intentionally conservative. It is frequent enough to adapt to market changes, but not so frequent that it wastes GitHub Actions minutes or constantly churns models.

## Active Timeframes and Signal Gate

Active signal universe:

```text
EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD,
EURGBP, AUDNZD, EURAUD, EURJPY, GBPJPY,
EURCHF, EURCAD, AUDJPY, CADJPY, NZDJPY, GBPAUD,
XAUUSD, XAGUSD
```

Active signal timeframes:

```text
M15, M30, H1, H4, D1
```

M15 and M30 increase signal opportunities, while H1/H4/D1 keep higher-timeframe context. M5 support exists in code, but it is not enabled by default because spread and noise risk are higher.

The additional crosses are a phase-1 expansion. They increase opportunity count, but every new pair must still pass model reliability, backtest, pair-timeframe score, correlation, risk, and MT5 data availability checks before any entry is allowed.

Pair-timeframe scoring evaluates each pair/timeframe combination using recent live trade history and model backtest metadata. Weak combinations are blocked before entry.

Relevant settings:

```env
ENABLE_PAIR_TIMEFRAME_SCORING=true
PAIR_TF_MIN_SCORE=45.0
PAIR_TF_MIN_LIVE_TRADES=4
DAILY_PROFIT_TARGET_MODE=AUTO
DAILY_PROFIT_TARGET_PERCENT=5.0
DAILY_PROFIT_TARGET_MIN_USD=5.0
DAILY_PROFIT_TARGET_MAX_USD=250.0
DAILY_PROFIT_TARGET_USD=10.0
DAILY_TARGET_ACTION=PROTECT
POST_TARGET_MIN_CONFIDENCE=0.80
POST_TARGET_RISK_MULTIPLIER=0.5
STOP_TRADING_AFTER_DAILY_TARGET=false
ENABLE_MODEL_PROMOTION=true
MODEL_PROMOTION_MIN_SCORE_DELTA=-5.0
ENABLE_YFINANCE_FALLBACK=false
REQUIRE_ALL_MODELS_ON_STARTUP=true
STARTUP_TRAIN_MISSING_MODELS=true
STARTUP_ALLOW_MISSING_MODELS=false
RETRAIN_INTERVAL_HOURS=30
FORCE_RETRAIN_AFTER_HOURS=72
```

The daily target guard can follow balance automatically. With the current aggressive `AUTO` mode, the app uses `5%` of the current MT5 balance, with a `$5` minimum and `$250` maximum cap. Examples: `$100` balance = `$5/day`, `$1,000` balance = `$50/day`, `$5,000` balance = `$250/day` cap. This is an aggressive target objective, not a guaranteed result. With `DAILY_TARGET_ACTION=PROTECT`, the app can keep trading after the minimum target is reached, but only accepts stronger setups and reduces risk using `POST_TARGET_MIN_CONFIDENCE` and `POST_TARGET_RISK_MULTIPLIER`.

## Real Account Safety Mode

Before testing on a real account, keep safety mode enabled:

```env
REAL_TRADING_SAFETY_MODE=true
SAFETY_MODE_AUTO_SCALE=false
SAFETY_MAX_RISK_PER_TRADE=0.0025
SAFETY_MAX_OPEN_POSITIONS=4
SAFETY_MAX_SIGNALS_PER_DAY=8
SAFETY_MAX_DAILY_LOSS_PERCENT=2.0
SAFETY_MIN_CONFIDENCE=0.70
MAX_OPEN_POSITIONS=10
AUTO_TUNER_LOCKED_SETTINGS=DISABLED_TRADE_TIMEFRAMES
```

This keeps the app automatic but caps risk while live data is still being collected. Current default uses explicit safety caps: max 4 open positions, 8 signals/day, 0.25% risk/trade, and 2% daily loss cap. `MAX_OPEN_POSITIONS=10` remains a tunable base value for AI/auto-tuner, but final live exposure is still capped by `SAFETY_MAX_OPEN_POSITIONS=4`. If you set `SAFETY_MODE_AUTO_SCALE=true`, caps follow MT5 balance instead; balances below `$200` can open up to 2 positions. Do not raise caps just to force more entries; more entries only help when the model, spread, pair-timeframe score, and live performance are healthy.

Pair blacklist remains active to protect against combinations that recently lost money. A blacklisted pair can still be traded only when `BLACKLIST_ALLOW_HIGH_SCORE_OVERRIDE=true`, confidence is at least `BLACKLIST_OVERRIDE_MIN_CONFIDENCE`, and the pair-timeframe score is at least `BLACKLIST_OVERRIDE_MIN_PAIR_TF_SCORE`.

The dashboard includes an `Ops Insights` card backed by `GET /api/ops/insights`. It summarizes the active daily target/protect rules, stale model count, blocked pair/timeframe reasons, and live-vs-backtest gaps so remote monitoring does not require shell access.

## API Endpoints

| Method | Endpoint                        | Description                            |
| ------ | ------------------------------- | -------------------------------------- |
| GET    | `/api/status`                   | System status and monitoring info      |
| GET    | `/api/pairs`                    | List available trading pairs           |
| GET    | `/api/signals`                  | Get current signals for all pairs      |
| GET    | `/api/signal/{pair}`            | Get signal for specific pair           |
| POST   | `/api/train`                    | Train/retrain models                   |
| POST   | `/api/train/{pair}`             | Train model for specific pair          |
| GET    | `/api/cloud-training/status`    | Cloud training status and next run     |
| POST   | `/api/cloud-training/start`     | Trigger cloud training in background   |
| GET    | `/api/pair-timeframe/scores`    | Pair/timeframe scoring state           |
| POST   | `/api/pair-timeframe/evaluate`  | Refresh pair/timeframe scores          |
| GET    | `/api/ops/insights`             | Dashboard ops insight summary          |
| GET    | `/api/health/{pair}`            | Get market health for pair             |
| GET    | `/api/history`                  | Signal history                         |
| POST   | `/api/telegram/test`            | Test Telegram connection               |
| POST   | `/api/monitor/start`            | Start real-time monitoring             |
| POST   | `/api/monitor/stop`             | Stop monitoring                        |
| GET    | `/api/models/reliability-summary` | Model reliability with realistic WR  |
| GET    | `/api/mt5/status`               | MT5 connection and positions           |
| POST   | `/api/auto-tune/run`             | Trigger auto-tuner cycle               |
| GET    | `/api/auto-tune/current`         | Current auto-tuned settings            |
| GET    | `/api/auto-tune/log`             | Auto-tuner history                     |
| POST   | `/api/ai-supervisor/run`         | Trigger AI Supervisor review           |
| GET    | `/api/ai-supervisor/log`         | AI Supervisor history                  |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Real-Time Monitoring Loop                    │
│  ┌─────────┐   ┌──────────────┐   ┌─────────────┐               │
│  │ Data    │──▶│ Feature      │──▶│ ML Ensemble│               │
│  │ Fetcher │   │ Engineering  │   │ Prediction  │               │
│  └─────────┘   └──────────────┘   └─────────────┘               │
│       │                                  │                      │
│       ▼                                  ▼                      │
│  ┌─────────┐   ┌──────────────┐   ┌─────────────┐               │
│  │ Multi   │   │ Confluence   │   │ Signal      │               │
│  │ TF Data │──▶│ Analysis     │──▶│ Generator  │               │
│  └─────────┘   └──────────────┘   └─────────────┘               │
│                                          │                      │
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

### 0. Adaptive Strategy Mode (NEW!)
Automatically adjusts trading parameters based on account balance:

| Mode | Balance | RR Ratio | Risk/Trade | Max Positions | Signals/Day |
|------|---------|----------|------------|---------------|-------------|
| 🔥 AGGRESSIVE | < $500 | 1.5 | 2% | 5 | 15 |
| ⚖️ HYBRID | $500-$1000 | 1.8 | 1.5% | 4 | 12 |
| 🛡️ PRO_TRADER | > $1000 | 2.0 | 1% | 4 | 10 |

> 💡 Set `TP_STRATEGY=AUTO` to enable automatic switching based on balance.

### 1. Position Sizing
- **Automatic calculation** based on account size and risk percentage
- Risk per trade **adaptive** based on strategy mode (1-2%)
- Risk/Reward ratio **adaptive** (1.5-2.0 based on mode)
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
- **Maximum 7 open positions** at any time (configurable)
- Prevents over-exposure to the market
- Helps maintain focus on quality trades
- Setting: `MAX_OPEN_POSITIONS=7`

### 4. Daily Risk Limit
- **Maximum 12% total risk per day** (configurable)
- Calculated from all open positions' stop losses
- Stops new trades when daily limit reached
- Prevents catastrophic drawdowns
- Setting: `MAX_DAILY_RISK_PERCENT=12.0`

### 5. Daily Loss Limit (NEW!)
- **Stop trading after 3% realized loss** in a day
- Prevents revenge trading
- Protects capital during losing streaks
- Setting: `MAX_DAILY_LOSS_PERCENT=3.0`

### 6. Session Filter
- **Disabled by default** - D1 (daily) signals don't need session filtering
- Can be enabled for H1/M30 intraday trading
- Optimal hours: 7 AM - 8 PM UTC (London + NY sessions)
- Settings: `ENABLE_SESSION_FILTER=false`, `TRADING_SESSION_START=7`, `TRADING_SESSION_END=20`
- 💡 **Note**: Session filter is designed for intraday timeframes (H1, M30), not swing trades (D1)

### 7. Weekend Market Detection
- **Auto-pauses during market closure**
- Forex closes: Friday 10 PM UTC
- Forex opens: Sunday 10 PM UTC
- No analysis or signals during weekend

### 7b. Weekend Protection (NEW!)
- **Blocks new H4 entries** after Friday 12:00 UTC (configurable: `WEEKEND_H4_CUTOFF_HOUR`)
- **Blocks new H1 entries** after Friday 18:00 UTC (configurable: `WEEKEND_H1_CUTOFF_HOUR`)
- **Auto-closes H4 positions in profit** before Friday 20:00 UTC (`PRE_WEEKEND_CLOSE_H4=true`)
- Prevents weekend gap risk on swing trades
- Settings: `ENABLE_WEEKEND_PROTECTION=true`

### 8. Correlation Filter
- **Prevents trading highly correlated pairs** simultaneously
- Correlation threshold: > 0.75
- Examples:
  - Won't open AUDUSD + NZDUSD together
  - Won't open EURUSD + GBPUSD together
- Reduces portfolio risk concentration

### 9. No Pyramiding
- **Only 1 position per pair** at any time
- Signal skipped entirely if position already exists
- No telegram notification sent for duplicate pairs
- Prevents double exposure and simplifies management
- Check happens BEFORE telegram → no false notifications

### 10. Trade Retry on Startup (NEW!)
- Signals with `notified=true` but `traded=false` are retried
- Handles MT5 connection failures or temporary errors
- Only retries within signal validity period
- Logs success/failure of retry attempts

### 12. Timeframe Auto-Management (NEW!)
- **Disable underperforming timeframes** via `DISABLED_TRADE_TIMEFRAMES=H4`
- Disabled timeframes still contribute to **multi-timeframe confluence analysis**
- System **auto-evaluates every 6 hours** to check if re-enabling is warranted
- **Re-enable criteria** (all must be met):
  - Active timeframes have ≥ 30 trades in last 14 days
  - Win rate ≥ 55%
  - Positive expectancy (average profit per trade > $0)
  - At least 5 models exist for the disabled timeframe
- **Weekly Telegram report** (Monday morning) with evaluation status
- When re-enabled at runtime, Telegram notification is sent

### 13. Smart Trade Management (NEW!)
- **TP1 tiered profit lock**: after TP1 hit, SL locks profit by timeframe (`H1=0.3R`, `H4=0.4R`, `D1=0.5R`) instead of returning to $0 breakeven.
- **R-based trailing**: after TP1/TP2, trailing follows max favorable excursion using configured R distances.
- **Small-lot TP1 full close**: positions below `0.03` lot cannot partial-close reliably, so they full close at TP1 by default (`MT5_SMALL_LOT_FULL_CLOSE_TP1=true`).
- **Optimized TP distribution**: 25% at TP1, 35% at TP2, 40% at TP3 when position volume is at least `0.03` lot.
  - Lets more volume run to higher TP levels for better reward.
  - For small lots (`0.01` or `0.02`), TP1 full close protects realized profit.
- **Per-pair lot sizing**: XAUUSD/XAGUSD capped separately (`MT5_LOT_SIZE_XAUUSD`)
- **Lot size floor**: `MT5_LOT_SIZE` ensures minimum lot even when risk calculation is small

### 11. Signal Quality Filters
- Minimum confidence: 75%
- Market health score: > 50
- Maximum signals per day: 10
- Signal cooldown based on timeframe validity
- **Model reliability validation**: Blocks if realistic win rate < 40%

### Risk Management Example (Account: $287)

| Scenario | Action | Reason |
|----------|--------|--------|
| Account $250, new signal | 🔥 AGGRESSIVE | Auto-mode: RR 1.5, 2% risk |
| Account $750, new signal | ⚖️ HYBRID | Auto-mode: RR 1.8, 1.5% risk |
| Account $1500, new signal | 🛡️ PRO_TRADER | Auto-mode: RR 2.0, 1% risk |
| 5 open positions, new signal | ✅ Allow | Under max positions |
| NZDUSD open, NZDUSD signal | ❌ Block | Position already exists (no pyramiding) |
| Signal sent, MT5 failed | ✅ Retry | Auto-retry on next startup |
| Entry slipped 5 pips | ✅ Recalculate | TP adjusted to maintain RR |
| Today's loss -3.2%, new signal | ❌ Block | Daily loss limit reached |
| Saturday 12:00 UTC, new signal | ❌ Block | Market closed (weekend) |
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
- **Partial Close** - For volume `>= 0.03`, close 25% at TP1, 35% at TP2, 40% at TP3.
- **Small-Lot TP1 Full Close** - For volume `< 0.03`, close the full position at TP1 to avoid BE/$0 exits.
- **Smart Profit Lock** - After TP1, lock tiered profit (`H1=0.3R`, `H4=0.4R`, `D1=0.5R`).
- **R-Based Trailing Stop** - Trail by risk multiple after breakeven/TP1/TP2.
- **Per-Pair Lot Size** - `MT5_LOT_SIZE_XAUUSD` caps Gold lot size separately (high volatility)
- **Lot Size Floor** - `MT5_LOT_SIZE` acts as minimum lot when risk calculation produces smaller amount
- **Max Trade Age** - Auto-close trades based on timeframe (H1: 12h, H4: 48h, D1: 96h)
- **Close Only If Profit** - Expired trades only close if in profit; let SL handle losses
- **Weekend Protection** - Block new H4 after Fri 12:00 UTC, H1 after Fri 18:00 UTC
- **Pre-Weekend Close** - Auto-close H4 positions in profit before Friday 20:00 UTC
- **Timeframe Disabling** - Disable underperforming timeframes via `DISABLED_TRADE_TIMEFRAMES`
- **Auto Re-enable** - System evaluates disabled TF every 6h, re-enables when criteria met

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
MT5_SMALL_LOT_FULL_CLOSE_TP1=true   # Small lot: full close at TP1 to avoid BE/$0 trailing exits
MT5_TRAILING_STOP=true
MT5_TP1_LOCK_R_H1=0.3
MT5_TP1_LOCK_R_H4=0.4
MT5_TP1_LOCK_R_D1=0.5
MT5_TRAIL_PHASE1_R=0.2
MT5_TRAIL_PHASE2_R=0.5
MT5_TRAIL_PHASE3_R=0.3
MT5_LOT_SIZE=0.01                 # Default lot size (minimum floor)
MT5_LOT_SIZE_XAUUSD=0.01         # Separate lot cap for Gold
DISABLED_TRADE_TIMEFRAMES=        # e.g. "H4" to disable H4 trading

# Max Trade Age (hours)
MT5_MAX_TRADE_AGE_H1=12
MT5_MAX_TRADE_AGE_H4=48
MT5_MAX_TRADE_AGE_D1=96

# Risk Management
ACCOUNT_SIZE=287
RISK_PER_TRADE=0.015
RR_RATIO=2.0
MAX_OPEN_POSITIONS=7
MAX_DAILY_RISK_PERCENT=12.0
MAX_DAILY_LOSS_PERCENT=3.0

# Session Filter
ENABLE_SESSION_FILTER=true
TRADING_SESSION_START=7
TRADING_SESSION_END=21

# Monitoring Intervals
POSITION_CHECK_INTERVAL=30    # Check positions every 30 seconds
SIGNAL_CHECK_INTERVAL=60      # Generate signals every 1 minute

# Training Configuration
TRAINING_HIGH_PERFORMANCE=true
TRAINING_N_JOBS=-1
TRAINING_N_ESTIMATORS=200
TRAINING_MAX_DEPTH=8
RETRAIN_INTERVAL_HOURS=30
RETRAIN_CHECK_INTERVAL_HOURS=4
BLOCK_SIGNALS_IF_OUTDATED=true

# Per-Timeframe LOOKBACK_BARS (optimal per timeframe)
LOOKBACK_BARS_H1=3000   # H1: ~4 bulan data
LOOKBACK_BARS_H4=1800   # H4: ~10 bulan data
LOOKBACK_BARS_D1=1500   # D1: ~6 tahun data
LOOKBACK_BARS_M15=2500
LOOKBACK_BARS_M30=4000

# Backtest Settings
BACKTEST_DAYS_H1=60
BACKTEST_DAYS_H4=120
BACKTEST_DAYS_D1=730
BACKTEST_DAYS_M15=14
BACKTEST_DAYS_M30=21
```

> ⚠️ **Note**: Requires MetaTrader 5 terminal installed and running on the same PC.

## Model Training

The system uses an ensemble of:

- **XGBoost** - Gradient boosting for structured data
- **LightGBM** - Fast gradient boosting
- **CatBoost** - Handles categorical features well
- **Random Forest** - Baseline ensemble

### Timeframe-Specific Training Parameters

| Timeframe | Backtest Days | Notes |
|-----------|---------------|-------|
| M15       | 14 days       | Fast intraday signal validation |
| M30       | 21 days       | Intraday confirmation |
| H1        | 60 days       | Main intraday model window |
| H4        | 120 days      | Swing validation |
| D1        | 730 days      | Long horizon validation |

**Training Configuration:**
- `TRAINING_HIGH_PERFORMANCE=true` - Use all CPU cores for faster training
- `TRAINING_N_JOBS=-1` - Parallel processing (-1 = all cores)
- `TRAINING_N_ESTIMATORS=200` - Number of trees per model
- `TRAINING_MAX_DEPTH=8` - Tree depth for balance between speed and accuracy
- `RETRAIN_INTERVAL_HOURS=30` - Model freshness window for the 24-hour cloud training cycle
- `RETRAIN_CHECK_INTERVAL_HOURS=4` - How often to check for outdated models (default 4h)
- `BLOCK_SIGNALS_IF_OUTDATED=true` - Force retrain before generating signals if models are outdated

**Per-Timeframe LOOKBACK_BARS** (optimal data amount per timeframe):
- `LOOKBACK_BARS_H1=3000` - H1: ~4 bulan data (3000 jam)
- `LOOKBACK_BARS_H4=1800` - H4: ~10 bulan data
- `LOOKBACK_BARS_D1=1500` - D1: ~6 tahun data
- `LOOKBACK_BARS_M15=2500`
- `LOOKBACK_BARS_M30=4000`

Normal operation uses GitHub Actions cloud training every 24 hours. `RETRAIN_INTERVAL_HOURS` is a freshness window, not a local training schedule. Local training is a fallback/manual path only.

## Storage

- `data/` - Active signals (`active_signals.json`), MT5 trade data (`mt5_trades.json`)
- `models/` - Trained ML models (\*.joblib)
- `logs/` - Application logs (`app_*.log`, `errors_*.log`)
- `history/` - Trade records:
  - `trade_history.json` - Fully closed trades (wins/losses)
  - `partial_closes.json` - TP1/TP2/TP3 partial close history
  - `signal_history.json` - All generated signals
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

### v2.6.0 (June 17, 2026)
- Added one-click cloud training workflow for Windows + MT5 + GitHub Actions.
- `start_windows.bat` now checks/downloads cloud models before starting the server.
- Added `run_cloud_training_one_click.bat` for manual cloud training.
- Added GitHub Release based MT5 data upload/download pipeline.
- Added cloud model promotion gate so weaker cloud models do not blindly overwrite stronger local models.
- Added M15 and M30 to active signal timeframes.
- Added XAGUSD model/timeframe support.
- Added pair-timeframe scoring with automatic blocking for weak combinations.
- Added balance-scaled daily profit target guard via `DAILY_PROFIT_TARGET_MODE=AUTO`.
- Added dashboard Automation panel and `Cloud Train` button.
- Added API endpoints for cloud training status/start and pair-timeframe scoring.
- Updated model freshness policy to `RETRAIN_INTERVAL_HOURS=30` and `FORCE_RETRAIN_AFTER_HOURS=72` for the 24-hour cloud training cycle.
- Updated default daily minimum target to `$5`.
- Added small-lot TP1 full close to prevent `$0`/breakeven trailing exits on `0.01`/`0.02` lot positions.
- Fixed Telegram TP notification realized-profit double counting.
- Aligned cloud backtest SL/TP and trailing simulation with live signal/trade management.

### v2.5.0 (April 13, 2026)
- ✅ **Weekend Protection** - Block new entries near Friday close to avoid gap risk
  - H4 entries blocked after Friday 12:00 UTC (`WEEKEND_H4_CUTOFF_HOUR`)
  - H1 entries blocked after Friday 18:00 UTC (`WEEKEND_H1_CUTOFF_HOUR`)
  - Auto-close H4 positions in profit before Friday 20:00 UTC (`PRE_WEEKEND_CLOSE_H4`)
- **Smart Profit Lock** - after TP1 hit, SL locks tiered R-based profit instead of returning to breakeven
- ✅ **Optimized TP Distribution** - Changed from 33/33/34% to 25/35/40%
  - Less volume closed at TP1, more runs to TP2/TP3 for better reward
- ✅ **Per-Pair Lot Size** - `MT5_LOT_SIZE_XAUUSD` caps Gold/Silver lot separately
  - Prevents over-exposure on high-volatility metals
- ✅ **Lot Size Floor** - `MT5_LOT_SIZE` now acts as minimum lot floor
  - Risk calculation producing smaller lot is bumped up to configured minimum
- ✅ **Timeframe Disabling** - `DISABLED_TRADE_TIMEFRAMES=H4` disables auto-trading for specific TFs
  - Disabled TFs still used for multi-timeframe confluence analysis
- ✅ **Auto Re-enable Evaluation** - System checks every 6 hours if disabled TF should be re-enabled
  - Criteria: ≥30 trades, ≥55% win rate, positive expectancy, models exist
  - Weekly Telegram evaluation report on Mondays
- ✅ **Fix Closed Position Detection on Weekends** - `_check_closed_positions()` now runs before weekend guard
- ✅ **Fix Time Exit Trade History** - Time exit trades now recorded to `trade_history.json` (was only partial_closes)
- ✅ **Fix ML 2-Class Prediction Crash** - Handle models with <3 classes using `model.classes_` mapping
- ✅ **Fix UTF-8 BOM in trade_history.json** - All file readers now use `encoding='utf-8-sig'`
- **R-Based Trailing Stop** - `MT5_TRAIL_PHASE1_R`, `MT5_TRAIL_PHASE2_R`, and `MT5_TRAIL_PHASE3_R` control trailing by risk multiple

### v2.4.0 (February 20, 2026)
- ✅ **Fix Backtest SL/TP Simulation** - Perbaiki bug yang menampilkan TP/SL/Expired = 0/0/0
  - Penyebab: `compute_all_indicators()` mengembalikan dict, bukan DataFrame
  - Solusi: Konversi dict indicators ke kolom DataFrame di trainer.py
- ✅ **Fix asyncio.CancelledError** - Hapus duplicate `import asyncio` lokal di monitor.py yang meng-shadow module-level import
- ✅ **Fix Telegram Blocking Startup** - Koneksi Telegram sekarang non-blocking dengan timeout 15 detik
- ✅ **Sync Backtest dengan Real Trade**:
  - Trend Alignment: Update backtest untuk include EMA200 + weak_bullish/weak_bearish (sama dengan generator.py)
  - ATR Multipliers: Tambah pair-specific multipliers di backtest:
    - Gold/Silver: 1.2x (volatilitas tinggi)
    - JPY pairs: 1.1x
    - Regular pairs: 1.0x
- ✅ **Dynamic CV Accuracy Threshold** - `is_model_reliable()` sekarang menggunakan threshold dari config, bukan flag tersimpan
  - Perubahan threshold langsung berlaku tanpa perlu retrain
- ✅ **Lower CV Threshold** - `MIN_CV_ACCURACY` diturunkan dari 38% → 35% untuk mengaktifkan lebih banyak model

**Filter Signal Aktif (Konsisten di Backtest & Real Trade):**
| Filter | Fungsi | Default |
|--------|--------|---------|
| `ONLY_TRADE_TRENDING` | Block jika ADX < 20 | Enabled |
| `REQUIRE_TREND_ALIGNMENT` | Block counter-trend signal | Enabled |
| `ENABLE_MTF_CONFLUENCE` | Require H4+D1 setuju | Enabled |
| `MIN_CV_ACCURACY` | Block model CV < 35% | 0.35 |
| `MIN_REALISTIC_WIN_RATE` | Block jika backtest WR < 45% | 0.45 |

### v2.3.1 (January 28, 2026)
- ✅ **Pagination UI** - Trade History dan Model Reliability menampilkan 5 item per halaman dengan navigasi Prev/Next
- ✅ **F-String Format Fix** - Perbaiki error format specifier pada notifikasi TP hit di Telegram
- ✅ **Improved Deal History** - `_get_close_info()` sekarang mencari 7 hari ke belakang untuk data profit yang lebih akurat
- ✅ **Legacy Trade Handling** - API mendeteksi trade dengan data tidak lengkap dan menampilkan "⚠️ N/A" di UI
- ✅ **Better Error Logging** - Position monitor error sekarang menyertakan traceback untuk debugging lebih mudah
- ✅ **Trade History API** - Normalisasi data untuk handle `close_reason` dan `sl_hit` yang missing pada trade lama

### v2.3.0 (January 26, 2026)
- ✅ **Adaptive TP Strategy** - Auto-switch between AGGRESSIVE/HYBRID/PRO_TRADER based on account balance
  - AGGRESSIVE (<$500): RR 1.5, 2% risk, max 5 positions, 15 signals/day
  - HYBRID ($500-$1000): RR 1.8, 1.5% risk, max 4 positions, 12 signals/day
  - PRO_TRADER (>$1000): RR 2.0, 1% risk, max 4 positions, 10 signals/day
- ✅ **Trade Retry on Startup** - Signals with `notified=true` but `traded=false` are retried automatically
- ✅ **TP Recalculation** - TP levels recalculated based on actual entry price (not signal entry) to maintain proper RR
- ✅ **Trade History Tracking** - Fully closed trades recorded to `history/trade_history.json` for accurate statistics
- ✅ **Statistics API Fix** - Fixed 500 error caused by buy/sell vs long/short side normalization
- ✅ **No Pyramiding** - Signal skipped entirely (no telegram) if position already exists for that pair
- ✅ **Validate Stops Fix** - Fixed negative TP bug by capping min_distance to 5% of price
- ✅ **Sync Deals Enhancement** - Auto-detect fully closed trades and move from mt5_trades.json to trade_history.json

### v2.2.0 (January 23, 2026)
- ✅ **Anti-Hedging Protection** - Mencegah BUY dan SELL pada pair yang sama secara bersamaan
- ✅ **Best Signal Per Pair** - Jika H1 BUY dan H4 SELL, hanya ambil yang confidence tertinggi
- ✅ **Timeframe Display** - Dashboard menampilkan timeframe (H1/H4/D1) pada Active Positions
- ✅ **Position Age Display** - Menampilkan durasi posisi (5h, 2d 3h) dengan warna sesuai status
- ✅ **CatBoost I/O Fix** - Perbaiki error "I/O operation on closed file" dengan `logging_level='Silent'`
- ✅ **Training Lock System** - Mencegah training duplikat dengan threading locks
- ✅ **Shutdown Protection** - Training berhenti graceful saat aplikasi di-shutdown (`atexit.register`)
- ✅ **Separate Error Log** - File `logs/errors_*.log` khusus WARNING/ERROR (retention 7 hari)
- ✅ **LOG_LEVEL from .env** - Terminal dan file log menggunakan setting dari `.env`
- ✅ **Training Non-Blocking** - Position monitoring tetap berjalan selama training (scheduler terpisah)
- ✅ **Retrain Progress Flag** - Skip signal cycle jika training sudah berjalan, hindari duplikasi

### v2.1.0 (January 21, 2026)
- ✅ **EURJPY & GBPJPY Added** - Two new liquid JPY pairs for better signal diversity
- ✅ **XAUUSD (Gold) Support** - Added with proper pip value handling ($1 per pip per 0.01 lot)
- ✅ **XAGUSD (Silver) Ready** - Disabled by default, uncomment for accounts $500+
- ✅ **Critical MT5 Bug Fixed** - SL/TP validation logic was reversed, causing "Invalid stops" errors
- ✅ **Session Filter Improvements** - Now properly disabled for D1 swing trading
- ✅ **Dual Monitoring Intervals** - Position check: 30s, Signal generation: 5 minutes
- ✅ **Training Optimization** - Lowered thresholds (H1: 0.10%, H4: 0.15%, D1: 0.30%)
- ✅ **Backtest Period Settings** - Configurable per timeframe (H1: 14d, H4: 30d, D1: 60d)
- ✅ **Signal Filter Optimization** - ADX threshold lowered to 15 (H1/H4) for more signals
- ✅ **MIN_CONFIDENCE from .env** - User can now adjust confidence threshold (default 75%)
- ✅ **Enhanced Comments** - All configuration files with clear Indonesian explanations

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
