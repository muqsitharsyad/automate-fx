# Operations Guide

This guide describes the current unattended Windows + MT5 + GitHub Actions flow.

## One-Click Startup

Use `start_windows.bat` for normal operation.

What it does:

1. Activates `.venv`.
2. Creates runtime folders if missing.
3. Checks required models for all configured pairs/timeframes.
4. Triggers GitHub cloud training if required models are missing.
5. Starts FastAPI at `http://localhost:8000`.
6. Restarts the server automatically if it exits.

MT5 must be installed, logged in, connected to Exness, and the configured symbols must be visible in Market Watch.

## Required Local Setup

Run once on a new PC:

```powershell
.\install_windows.bat
```

Then copy `.env.example` to `.env` and fill secrets:

- `GITHUB_TOKEN`
- `GITHUB_USERNAME`
- `GITHUB_REPO`
- `GITHUB_WORKFLOW_REF`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `MT5_ACCOUNT`
- `MT5_PASSWORD`
- `MT5_SERVER`

Do not commit `.env`.

## AI Supervisor (Optional)

The AI Supervisor is a LLM-based review layer that scrutinises auto-tuner decisions every 6 hours. It uses an OpenAI-compatible API (OpenRouter, OpenAI, local LM, etc.) to analyse current bot state and suggest setting adjustments.

### Prerequisites
- An OpenAI-compatible API endpoint (OpenRouter, OpenAI, local LLM serving OpenAI API)
- The API model must support structured JSON output (response_format)

### Setup

Add to `.env`:

```env
ENABLE_AI_SUPERVISOR=true
AI_SUPERVISOR_API_URL=http://host.docker.internal:20128/v1
AI_SUPERVISOR_API_KEY=sk-or-v1-...
AI_SUPERVISOR_MODEL=openai/gpt-4o-mini
```

### Behaviour
- Runs every 6 hours after auto-tuner and signal postmortem review fresh state
- Max 4 calls/day to control cost
- Sends Telegram notification with reasoning after each review
- Auto-applies safe overrides when LLM confidence ≥ 70% and verdict is OVERRIDE
- All decisions logged to `history/ai_supervisor_log.json`
- Fail-safe: if LLM API is unreachable, cycle is silently skipped
- Only whitelisted settings can be overridden (see `ALLOWED_OVERRIDES` in `app/ai_supervisor.py`)
- Applies overrides also persist to `history/ai_supervisor_overrides.json` so they survive restart
- On next startup, `restore_overrides()` re-applies them from disk — no gap between restarts

## Automation Scheduler Flow

Heavy jobs are staggered so model sync, scoring, tuning, postmortem, and AI review do not run on top of each other:

```text
startup
  -> monitor positions every POSITION_CHECK_INTERVAL seconds
  -> scan signals every SIGNAL_CHECK_INTERVAL seconds

every 6 hours, staggered
  +05m  download cloud models
  +10m  refresh pair-timeframe scores
  +15m  evaluate timeframe performance
  +20m  run auto-tuner
  +25m  run signal postmortem
  +30m  run AI Supervisor, if enabled

every 24 hours by default
  +40m  request cloud training, if enabled
```

Order is intentional: newer models and score gates come first, auto-tuner updates settings next, postmortem summarizes closed trades, AI Supervisor reviews the latest state last.

### Manual Trigger

```bash
curl -X POST https://your-ngrok-url/api/ai-supervisor/run
curl -X POST http://localhost:8000/api/ai-supervisor/run   # local
```

### View History

```text
GET /api/ai-supervisor/log?limit=10
```

## If moving the app to another PC
The workflow file `.github/workflows/auto_train.yml` is part of the cloud training pipeline.
The current app can skip missing local sync files and use the committed GitHub version, but a complete copy or GitHub ZIP/clone is still the safest transfer method.

## GitHub Remote

The local PC does not need a configured `git remote` for cloud training. The app uses GitHub API credentials from `.env`. A local remote is only a fallback for owner/repo detection.

## Cloud Training And Backtest

Cloud training is enabled by:

```env
ENABLE_AUTO_RETRAIN=false
ENABLE_CLOUD_TRAINING=true
CLOUD_TRAINING_INTERVAL_HOURS=24  # status/backward compatibility
CLOUD_TRAINING_UTC_HOUR=22
CLOUD_TRAINING_UTC_MINUTE=30
STARTUP_TRAIN_MISSING_MODELS=true
STARTUP_ALLOW_MISSING_MODELS=false
```

Backtest runs in the GitHub workflow after training and before model artifacts are saved. The backtest uses the same core confidence gate and SL/TP calculation as live signal generation, plus the current R-based TP1 lock/trailing simulation.

`ENABLE_AUTO_RETRAIN=false` only disables local PC training. It does not disable model refresh. The app still downloads newer cloud models and triggers GitHub cloud training when startup or signal generation detects expired models.

## Daily Target

Default target policy:

```env
DAILY_PROFIT_TARGET_MODE=AUTO
DAILY_PROFIT_TARGET_PERCENT=5.0
DAILY_PROFIT_TARGET_MIN_USD=5.0
DAILY_TARGET_ACTION=PROTECT
POST_TARGET_MIN_CONFIDENCE=0.80
POST_TARGET_RISK_MULTIPLIER=0.5
```

`$5` is the current aggressive minimum target. If balance grows, the AUTO target can grow with balance. `PROTECT` means the bot can still take stronger setups after target is reached, but with stricter confidence and reduced risk.

## Dashboard Ops Insights

Use these read-only endpoints for remote checks through ngrok:

```text
GET /api/ops/insights
GET /api/logs/recent?limit=80&important_only=true
GET /api/pair-timeframe/scores
GET /api/models/reliability-summary
```

`/api/ops/insights` powers the dashboard `Ops Insights` card and summarizes:

- current daily target and post-target protect rules
- blocked pair/timeframe count and reason
- stale model count (`>30h`) and critical model count (`>72h`)
- live-vs-backtest win-rate gaps and lot multiplier impact

## TP And Trailing Rules

Partial close depends on position volume:

- `< 0.03 lot`: full close at TP1 by default.
- `>= 0.03 lot`: partial close ladder is active.

Current defaults:

```env
MT5_SMALL_LOT_FULL_CLOSE_TP1=true
MT5_TP1_LOCK_R_H1=0.3
MT5_TP1_LOCK_R_H4=0.4
MT5_TP1_LOCK_R_D1=0.5
MT5_TRAIL_PHASE1_R=0.2
MT5_TRAIL_PHASE2_R=0.5
MT5_TRAIL_PHASE3_R=0.3
```

This avoids small-lot trades returning to `$0` after touching TP1.

## Profit Recalculation

If older Telegram messages showed doubled `Total Realized`, update the code and run this API once:

```text
POST /api/mt5/recalculate-profits
```

It recalculates `realized_profit` from `history/partial_closes.json`.

## Safe Real-Account Rollout

Recommended first live run:

- Use small capital first.
- Keep `REAL_TRADING_SAFETY_MODE=true`.
- Keep `MT5_AUTO_TRADE=false` until all required models exist and dashboard status is healthy.
- Start with minimum lot behavior.
- Monitor dashboard and Telegram for the first sessions.
