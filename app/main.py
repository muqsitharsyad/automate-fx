"""
Automate Analysis Forex - Main Application
Real-time Forex Analysis and Trading Signal Generator
"""
import asyncio
import math
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Dict, Optional
import time
import re

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pathlib import Path
import json
import numpy as np

from .config import get_settings, TRADING_PAIRS, PAIR_NAMES, TIMEFRAMES, LOGS_DIR, cleanup_old_logs
from .schemas import (
    Signal, TradingPair, TrainRequest, TrainResult,
    SystemStatus, MonitorStatus, SignalSide
)
from .signals.generator import signal_generator
from .monitor.monitor import market_monitor
from .notifications.telegram import telegram_notifier
from .data.fetcher import data_fetcher
from .ml.trainer import train_model, get_trainer, get_all_models_info
from .monitor.pair_timeframe_score import evaluate_pair_timeframe_scores, load_pair_timeframe_scores


class NaNSafeJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NaN, Inf, and numpy types"""
    def default(self, obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj) if not (math.isnan(obj) or math.isinf(obj)) else None
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

    def encode(self, obj):
        return super().encode(self._sanitize(obj))

    def _sanitize(self, obj):
        if isinstance(obj, dict):
            return {k: self._sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sanitize(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        elif isinstance(obj, (np.floating, np.integer)):
            val = float(obj)
            return None if (math.isnan(val) or math.isinf(val)) else val
        return obj


class NaNSafeJSONResponse(JSONResponse):
    """JSONResponse that handles NaN and Inf values"""
    def render(self, content) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            cls=NaNSafeJSONEncoder,
            default=str  # Fallback for datetime etc
        ).encode("utf-8")


def sanitize_float(value, default=None):
    """Sanitize float values for JSON serialization (NaN/Inf not allowed)"""
    if value is None:
        return default
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return default
    return value


def format_human_datetime(value) -> Optional[str]:
    """Return dashboard-friendly local date/time without changing stored raw value."""
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    dt = datetime.strptime(text[:19], fmt)
                    break
                except ValueError:
                    continue
            else:
                return text
    return dt.strftime("%d %b %Y %H:%M")


IMPORTANT_LOG_LEVELS = {"WARNING", "ERROR", "CRITICAL"}
IMPORTANT_LOG_KEYWORDS = (
    "failed", "error", "warning", "blocked", "skip", "rejected", "executed", "closed",
    "daily", "risk", "target", "mt5", "ai supervisor", "trade", "signal",
)
SECRET_RE = re.compile(r"(?i)(api[_-]?key|token|password|secret|authorization)(\s*[=:]\s*)([^\s,;]+)")


def redact_log_line(line: str) -> str:
    return SECRET_RE.sub(r"\1\2[REDACTED]", line).strip()


def parse_log_line(line: str) -> dict:
    text = redact_log_line(line)
    parts = [p.strip() for p in text.split(" | ", 2)]
    if len(parts) == 3:
        timestamp, level, rest = parts
        source, _, message = rest.partition(" - ")
        source = source or None
        message = message or rest
    else:
        timestamp, level, source, message = None, "INFO", None, text

    return {
        "timestamp": timestamp,
        "timestamp_human": format_human_datetime(timestamp),
        "level": level.strip().upper(),
        "source": source,
        "message": message,
    }


def is_important_log(entry: dict) -> bool:
    level = entry.get("level", "").upper()
    message = (entry.get("message") or "").lower()
    return level in IMPORTANT_LOG_LEVELS or any(keyword in message for keyword in IMPORTANT_LOG_KEYWORDS)


def ensure_signal_generation_allowed():
    if market_monitor.get_cloud_training_status().get("in_progress"):
        raise HTTPException(
            status_code=409,
            detail="Cloud training is running; signal generation is paused until refreshed models are ready",
        )


# Get settings for log level
_settings = get_settings()

# Configure logging - use LOG_LEVEL from .env
logger.remove()  # Remove default handler

# Terminal output
logger.add(
    sys.stderr,
    level=_settings.LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)

# Main log file — WARNING+ only, single rotating file (no per-restart clutter)
logger.add(
    LOGS_DIR / "app.log",
    rotation="00:00",
    retention="7 days",
    level="WARNING",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)

# Errors-only log — quick reference for critical issues
logger.add(
    LOGS_DIR / "errors.log",
    rotation="00:00",
    retention="14 days",
    level="ERROR",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
)

# Track startup time
START_TIME = time.time()
_MT5_STATUS_CACHE = {"timestamp": 0.0, "data": None}
_MT5_STATUS_CACHE_SECONDS = 2.0
_MODEL_SUMMARY_CACHE = {"timestamp": 0.0, "data": None}
_MODEL_SUMMARY_CACHE_SECONDS = 30.0
_monitor_start_task: asyncio.Task | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    logger.info("Starting Automate Analysis Forex...")

    # Cleanup old logs on startup
    cleanup_old_logs(max_age_days=3)

    # Restore AI Supervisor overrides from last cycle (survive restart)
    try:
        from .ai_supervisor import restore_overrides
        restored = restore_overrides()
        if restored:
            logger.info(f"🔁 AI Supervisor: restored {restored} setting(s) from disk")
        else:
            logger.debug("[ai_supervisor] No persisted overrides to restore")
    except Exception as e:
        logger.warning(f"[ai_supervisor] Startup restore skipped: {e}")

    async def start_monitor_background():
        try:
            await market_monitor.start()
        except asyncio.CancelledError:
            logger.warning("Monitor startup task cancelled")
            raise
        except Exception as e:
            logger.error(f"Failed to start monitor: {e}")

    global _monitor_start_task
    _monitor_start_task = asyncio.create_task(start_monitor_background())

    yield

    # Cleanup
    logger.info("Shutting down...")
    try:
        if _monitor_start_task and not _monitor_start_task.done():
            _monitor_start_task.cancel()
        await market_monitor.stop()
    except asyncio.CancelledError:
        logger.warning("Shutdown was cancelled")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")


# Create FastAPI app with custom JSON response that handles NaN/Inf
app = FastAPI(
    title="Automate Analysis Forex",
    description="Real-time Forex Analysis and Trading Signal Generator with Telegram Notifications",
    version="2.0.0",
    lifespan=lifespan,
    default_response_class=NaNSafeJSONResponse
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")


# ============== Root Endpoint ==============

@app.get("/")
async def root():
    """Redirect to dashboard"""
    return RedirectResponse(url="/static/index.html")


# ============== Config Endpoints ==============

@app.get("/api/config/pairs")
async def get_configured_pairs():
    """Get configured trading pairs and trained models"""
    # Get trained models from disk
    trained_pairs = set()
    models_dir = Path("models")
    if models_dir.exists():
        for model_file in models_dir.glob("*.joblib"):
            # Parse pair from filename like EURUSD_H1.joblib
            parts = model_file.stem.split("_")
            if len(parts) >= 1:
                trained_pairs.add(parts[0])

    return {
        "pairs": TRADING_PAIRS,
        "pair_names": PAIR_NAMES,
        "timeframes": TIMEFRAMES,
        "trained_pairs": list(trained_pairs)
    }


# ============== Status Endpoints ==============

@app.get("/api/status", response_model=SystemStatus)
async def get_status():
    """Get system status"""
    settings = get_settings()

    models_dir = Path("models")
    models_loaded = {
        pair: (models_dir / f"{pair}_H1.joblib").exists()
        for pair in TRADING_PAIRS
    }

    # Get risk management status
    risk_status = market_monitor.get_risk_management_status()

    return SystemStatus(
        status="running",
        version="2.0.0",
        uptime_seconds=time.time() - START_TIME,
        monitor=market_monitor.get_status(),
        risk_management=risk_status,
        models_loaded=models_loaded,
        telegram_connected=telegram_notifier._connected,
        last_signals={k: v for k, v in market_monitor.get_last_signals().items()},
        account_size=settings.ACCOUNT_SIZE,
        risk_per_trade=settings.RISK_PER_TRADE
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/api/logs/recent")
async def get_recent_logs(limit: int = 80, important_only: bool = True):
    """Return recent redacted operational logs for remote dashboard diagnostics."""
    limit = max(1, min(limit, 300))
    entries = []
    log_files = sorted(LOGS_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:6]

    for log_file in log_files:
        try:
            lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-500:]
        except OSError:
            continue
        for line in reversed(lines):
            entry = parse_log_line(line)
            if important_only and not is_important_log(entry):
                continue
            entry["file"] = log_file.name
            entries.append(entry)
            if len(entries) >= limit:
                return {"entries": entries, "limit": limit, "important_only": important_only}

    return {"entries": entries, "limit": limit, "important_only": important_only}


@app.post("/api/logs/cleanup")
async def cleanup_logs_endpoint(max_age_days: int = 3):
    """Manually trigger log cleanup"""
    try:
        deleted_count = cleanup_old_logs(max_age_days)
        return {
            "success": True,
            "deleted": deleted_count,
            "message": f"Deleted {deleted_count} log files older than {max_age_days} days"
        }
    except Exception as e:
        logger.error(f"Error in cleanup endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Pairs Endpoints ==============

@app.get("/api/pairs", response_model=List[TradingPair])
async def get_pairs():
    """Get list of available trading pairs"""
    return [
        TradingPair(symbol=pair, display_name=PAIR_NAMES.get(pair, pair))
        for pair in TRADING_PAIRS
    ]


# ============== Signal Endpoints ==============

@app.get("/api/signals")
async def get_all_signals():
    """Return cached dashboard signals without triggering analysis."""
    return {k: v.model_dump() for k, v in market_monitor.get_last_signals().items()}


@app.get("/api/signal/{pair}")
async def get_signal(pair: str, timeframe: str = "H1"):
    """Get signal for a specific pair"""
    ensure_signal_generation_allowed()
    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Invalid timeframe: {timeframe}")

    signal = signal_generator.generate_signal(pair, timeframe)

    if signal is None:
        raise HTTPException(status_code=500, detail="Failed to generate signal")

    return signal


@app.get("/api/signal/{pair}/mtf")
async def get_multi_timeframe_signal(pair: str):
    """Get multi-timeframe signal with confluence analysis"""
    ensure_signal_generation_allowed()
    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    mtf_signal = signal_generator.generate_multi_timeframe_signal(pair)

    return mtf_signal


@app.get("/api/health/{pair}")
async def get_market_health(pair: str, timeframe: str = "H1"):
    """Get market health for a pair"""
    ensure_signal_generation_allowed()
    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=500)

    if df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch data")

    signal = signal_generator.generate_signal(pair, timeframe)

    if signal and signal.market_health:
        return signal.market_health

    return {"error": "Could not compute market health"}


# ============== Training Endpoints ==============

@app.post("/api/train")
async def train_all_models(background_tasks: BackgroundTasks, request: TrainRequest = None):
    """Train models for all pairs"""

    async def train_task():
        results = []
        pairs = [request.pair] if request and request.pair else TRADING_PAIRS
        timeframes = request.timeframes if request and request.timeframes else ["H1"]

        for pair in pairs:
            for tf in timeframes:
                try:
                    df = data_fetcher.fetch_ohlcv(pair, tf, limit=1000)
                    if not df.empty:
                        result = train_model(df, pair, tf)
                        results.append(result)
                except Exception as e:
                    logger.error(f"Training error for {pair} {tf}: {e}")
                    results.append({"pair": pair, "timeframe": tf, "error": str(e)})

        return results

    # Run training in background
    background_tasks.add_task(train_task)

    return {"message": "Training started in background", "pairs": TRADING_PAIRS}


@app.post("/api/train/{pair}")
async def train_pair_model(pair: str, timeframe: str = "H1"):
    """Train model for a specific pair"""
    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=1000)

    if df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch data")

    result = train_model(df, pair, timeframe)

    return result


@app.get("/api/models")
async def get_models_info():
    """Get info about all trained models"""
    from .ml.trainer import get_training_models

    models = get_all_models_info()
    settings = get_settings()
    retrain_hours = settings.RETRAIN_INTERVAL_HOURS

    # Get currently training models
    training_models = get_training_models()
    training_keys = {m['key'] for m in training_models}

    # Calculate summary
    total = len(models)
    trained = sum(1 for m in models if m['exists'])
    # Up-to-date = trained and age < RETRAIN_INTERVAL_HOURS
    up_to_date = sum(1 for m in models if m['exists'] and m['age_hours'] is not None and m['age_hours'] <= retrain_hours)
    # Need retrain = trained but age > RETRAIN_INTERVAL_HOURS
    need_retrain = sum(1 for m in models if m['exists'] and (m['age_hours'] is None or m['age_hours'] > retrain_hours))
    training_count = len(training_models)

    # Add training status to each model
    for model in models:
        key = f"{model['pair']}_{model['timeframe']}"
        model['is_training'] = key in training_keys
        # Find elapsed time if training
        for tm in training_models:
            if tm['key'] == key:
                model['training_elapsed'] = tm['elapsed_seconds']
                break

    return {
        "summary": {
            "total": total,
            "trained": up_to_date,  # "trained" now means "up to date"
            "outdated": need_retrain,  # "outdated" means "need retrain"
            "not_trained": total - trained,
            "training": training_count  # Currently training
        },
        "models": models,
        "training_models": training_models  # List of models currently training
    }


@app.get("/api/training/status")
async def get_training_status():
    """Get status of models currently being trained"""
    from .ml.trainer import get_training_models, is_any_training_in_progress

    training_models = get_training_models()

    return {
        "is_training": is_any_training_in_progress(),
        "training_count": len(training_models),
        "training_models": training_models
    }


@app.post("/api/retrain/outdated")
async def retrain_outdated_models(background_tasks: BackgroundTasks):
    """Manually trigger retraining of outdated models"""
    from .ml.trainer import get_outdated_models

    outdated = get_outdated_models(get_settings().RETRAIN_INTERVAL_HOURS)

    if not outdated:
        return {
            "message": "All models are up-to-date",
            "outdated_count": 0,
            "models": []
        }

    async def retrain_task():
        await market_monitor._check_and_retrain_outdated_models()

    background_tasks.add_task(retrain_task)

    return {
        "message": f"Retraining {len(outdated)} outdated models in background",
        "outdated_count": len(outdated),
        "models": [{"pair": m['pair'], "timeframe": m['timeframe'], "age_hours": m['age_hours']} for m in outdated]
    }


@app.get("/api/cloud-training/status")
async def get_cloud_training_status():
    """Get cloud training pipeline status for one-click Windows operation."""
    return market_monitor.get_cloud_training_status()


@app.post("/api/cloud-training/start")
async def start_cloud_training():
    """Trigger cloud training in the background."""
    result = await market_monitor.trigger_cloud_training()
    return result


@app.get("/api/pair-timeframe/scores")
async def get_pair_timeframe_scores():
    """Get pair/timeframe operational scores used by the signal gate."""
    return load_pair_timeframe_scores()


@app.post("/api/pair-timeframe/evaluate")
async def evaluate_pair_timeframe_scores_endpoint():
    """Refresh pair/timeframe operational scores now."""
    return evaluate_pair_timeframe_scores()


@app.get("/api/ops/insights")
async def get_ops_insights():
    """Compact dashboard insights for target, blocked gates, model age, and live-vs-backtest gap."""
    from .config import get_dynamic_daily_profit_target, get_settings
    from .monitor import live_performance
    from .trading.mt5_trader import mt5_trader

    settings = get_settings()
    account = mt5_trader.get_account_info() if getattr(mt5_trader, "connected", False) else None
    balance = float((account or {}).get("balance") or settings.ACCOUNT_SIZE)
    if bool(getattr(settings, "MT5_CENT_ACCOUNT", False)) and account:
        balance = balance / 100.0

    target_usd = get_dynamic_daily_profit_target(balance)
    target = {
        "balance": round(balance, 2),
        "daily_target_usd": round(float(target_usd), 2),
        "daily_target_percent": float(getattr(settings, "DAILY_PROFIT_TARGET_PERCENT", 0.0)),
        "action": getattr(settings, "DAILY_TARGET_ACTION", "PROTECT"),
        "post_target_min_confidence": float(getattr(settings, "POST_TARGET_MIN_CONFIDENCE", 0.0)),
        "post_target_risk_multiplier": float(getattr(settings, "POST_TARGET_RISK_MULTIPLIER", 1.0)),
    }

    scores = load_pair_timeframe_scores()
    blocked = sorted(
        [v for v in scores.get("scores", {}).values() if v.get("blocked")],
        key=lambda x: (x.get("reason") != "poor_live_performance", x.get("score", 0)),
    )[:8]
    blocked_summary = [{
        "pair": b.get("pair"),
        "timeframe": b.get("timeframe"),
        "score": b.get("score"),
        "source": b.get("source"),
        "reason": b.get("reason"),
        "live_trades": (b.get("live") or {}).get("trades", 0),
        "live_win_rate": (b.get("live") or {}).get("win_rate", 0.0),
        "live_total_profit": (b.get("live") or {}).get("total_profit", 0.0),
    } for b in blocked]

    model_payload = await get_all_models_reliability()
    models = model_payload.get("models", [])
    stale_30h = sum(1 for m in models if float(m.get("age_hours") or 0) > settings.RETRAIN_INTERVAL_HOURS)
    stale_72h = sum(1 for m in models if float(m.get("age_hours") or 0) > settings.FORCE_RETRAIN_AFTER_HOURS)

    gaps = []
    for model in models:
        backtest_wr = float(model.get("realistic_win_rate") or model.get("win_rate") or 0) / 100.0
        if backtest_wr <= 0:
            continue
        live = live_performance.evaluate_live_performance(model["pair"], model["timeframe"], backtest_wr)
        if not live.get("applicable"):
            continue
        stats = live.get("live_stats", {})
        gaps.append({
            "pair": model["pair"],
            "timeframe": model["timeframe"],
            "backtest_wr": round(backtest_wr * 100, 1),
            "live_wr": round(float(stats.get("live_win_rate", 0.0)) * 100, 1),
            "ratio": round(float(live.get("ratio", 0.0)) * 100, 1),
            "lot_multiplier": live.get("lot_multiplier"),
            "blocked": live.get("should_block", False),
            "reason": live.get("reason"),
        })
    gaps.sort(key=lambda x: (not x["blocked"], x["ratio"]))

    return {
        "target": target,
        "blocked_count": len(scores.get("blocked", [])),
        "blocked": blocked_summary,
        "model_age": {"stale_30h": stale_30h, "critical_72h": stale_72h, "total": len(models)},
        "live_backtest_gaps": gaps[:8],
    }


@app.get("/api/scheduler/status")
async def get_scheduler_status():
    """Get scheduler status and job information"""
    if not market_monitor.scheduler:
        return {
            "running": False,
            "message": "Scheduler not initialized"
        }

    jobs = []
    for job in market_monitor.scheduler.get_jobs():
        next_run = job.next_run_time.isoformat() if job.next_run_time else None
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run": next_run,
            "trigger": str(job.trigger)
        })

    return {
        "running": market_monitor.scheduler.running,
        "jobs": jobs,
        "monitor_running": market_monitor.is_running
    }


@app.post("/api/account/sync-balance")
async def sync_account_balance():
    """Manually sync account size from MT5 balance"""
    from app.config import sync_account_size_from_mt5
    from app.trading.mt5_trader import mt5_trader

    if not mt5_trader.connected:
        raise HTTPException(status_code=400, detail="MT5 not connected")

    success = sync_account_size_from_mt5()
    account_info = mt5_trader.get_account_info()

    # Convert cent balance to USD for display
    is_cent = getattr(_settings, 'MT5_CENT_ACCOUNT', False)

    if success and account_info:
        display_balance = account_info['balance'] / 100.0 if is_cent else account_info['balance']
        display_equity = account_info['equity'] / 100.0 if is_cent else account_info['equity']
        return {
            "success": True,
            "message": "Account balance synced",
            "balance": display_balance,
            "equity": display_equity,
            "is_cent_account": is_cent
        }
    else:
        raw_balance = account_info['balance'] if account_info else None
        display_balance = raw_balance / 100.0 if (is_cent and raw_balance) else raw_balance
        return {
            "success": False,
            "message": "No significant change or sync failed",
            "balance": display_balance
        }


@app.get("/api/models/{pair}/{timeframe}/reliability")
async def get_model_reliability(pair: str, timeframe: str = "H1"):
    """Get model reliability score and metrics"""
    pair = pair.upper()

    trainer = get_trainer(pair, timeframe)
    if not trainer.models:
        raise HTTPException(status_code=404, detail=f"Model not found for {pair} {timeframe}")

    reliability = trainer.get_reliability_score()
    metrics = trainer.get_metrics()

    return {
        "pair": pair,
        "timeframe": timeframe,
        "reliability": reliability,
        "training_metrics": metrics,
        "backtest_results": trainer.backtest_results,
        "trained_at": trainer.trained_at.isoformat() if trainer.trained_at else None
    }


@app.post("/api/models/{pair}/{timeframe}/backtest")
async def run_backtest(pair: str, timeframe: str = "H1", test_size: float = 0.2):
    """Run backtest on a model to evaluate its out-of-sample performance"""
    pair = pair.upper()

    trainer = get_trainer(pair, timeframe)
    if not trainer.models:
        raise HTTPException(status_code=404, detail=f"Model not found for {pair} {timeframe}")

    # Fetch data (sync function, run in thread pool)
    loop = asyncio.get_event_loop()
    df = await loop.run_in_executor(None, lambda: data_fetcher.fetch_ohlcv(pair, timeframe, limit=2000))
    if df is None or df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch data for backtesting")

    # Run backtest with correct timeframe parameters
    results = trainer.backtest(df, test_size=test_size, timeframe=timeframe)

    if 'error' in results:
        raise HTTPException(status_code=400, detail=results['error'])

    # Save updated model with backtest results
    trainer.save(pair, timeframe)

    return {
        "pair": pair,
        "timeframe": timeframe,
        "backtest_results": results,
        "reliability": trainer.get_reliability_score()
    }


@app.get("/api/models/reliability-summary")
async def get_all_models_reliability(refresh: bool = False):
    """Get reliability summary for all models

    Args:
        refresh: If True, force reload models from file to get latest backtest results
    """
    from .config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    now = time.time()
    if (
        not refresh
        and _MODEL_SUMMARY_CACHE.get("data") is not None
        and now - float(_MODEL_SUMMARY_CACHE.get("timestamp", 0.0)) < _MODEL_SUMMARY_CACHE_SECONDS
    ):
        return _MODEL_SUMMARY_CACHE["data"]

    results = []

    for pair in TRADING_PAIRS:
        for tf in SIGNAL_TIMEFRAMES:
            # Use force_reload when refresh=True to get latest backtest results
            trainer = get_trainer(pair, tf, force_reload=refresh)
            if trainer.models:
                reliability = trainer.get_reliability_score()
                results.append({
                    "pair": pair,
                    "timeframe": tf,
                    "score": sanitize_float(reliability['score'], 0),
                    "rating": reliability['rating'],
                    "cv_accuracy": sanitize_float(reliability.get('cv_accuracy')),
                    "f1_score": sanitize_float(reliability.get('f1_score')),
                    "backtest_accuracy": sanitize_float(reliability.get('backtest_accuracy')),
                    # Trading simulation (real trading accuracy)
                    "trading_accuracy": sanitize_float(reliability.get('trading_accuracy')),
                    "win_rate": sanitize_float(reliability.get('win_rate')),
                    # REALISTIC backtest metrics (SL/TP simulation)
                    "realistic_win_rate": sanitize_float(reliability.get('realistic_win_rate')),
                    "tp_hits": reliability.get('tp_hits'),
                    "sl_hits": reliability.get('sl_hits'),
                    "expired_trades": reliability.get('expired_trades'),
                    "total_trades": reliability.get('total_trades'),
                    "needs_backtest": not bool(trainer.backtest_results)
                })

    # Sort by realistic_win_rate first, then score
    results.sort(key=lambda x: (sanitize_float(x.get('realistic_win_rate'), 0), sanitize_float(x['score'], 0)), reverse=True)

    # Calculate overall stats
    if results:
        # Only include models with valid scores in average
        valid_scores = [r['score'] for r in results if r['score'] and r['score'] > 0]
        avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0

        # Calculate average realistic win rate
        valid_wr = [r['realistic_win_rate'] for r in results if r.get('realistic_win_rate') and r['realistic_win_rate'] > 0]
        avg_realistic_wr = sum(valid_wr) / len(valid_wr) if valid_wr else 0

        excellent = sum(1 for r in results if r['rating'] == 'Excellent')
        good = sum(1 for r in results if r['rating'] == 'Good')
        fair = sum(1 for r in results if r['rating'] == 'Fair')
        poor = sum(1 for r in results if r['rating'] == 'Poor')
        unknown = sum(1 for r in results if r['rating'] == 'Unknown')

        # Total TP/SL hits
        total_tp = sum(r.get('tp_hits') or 0 for r in results)
        total_sl = sum(r.get('sl_hits') or 0 for r in results)
    else:
        avg_score = 0
        avg_realistic_wr = 0
        excellent = good = fair = poor = unknown = 0
        total_tp = total_sl = 0

    from .ml.trainer import is_any_training_in_progress, get_retrain_epoch

    payload = {
        "summary": {
            "average_score": sanitize_float(round(avg_score, 1), 0),
            "average_realistic_wr": sanitize_float(round(avg_realistic_wr, 1), 0),
            "total_tp_hits": total_tp,
            "total_sl_hits": total_sl,
            "excellent": excellent,
            "good": good,
            "fair": fair,
            "poor": poor,
            "unknown": unknown,
            "total": len(results)
        },
        "training_in_progress": is_any_training_in_progress(),
        "retrain_epoch": get_retrain_epoch(),
        "models": results
    }
    _MODEL_SUMMARY_CACHE["timestamp"] = now
    _MODEL_SUMMARY_CACHE["data"] = payload
    return payload


# ============== Auto-Tuner Endpoints ==============

@app.post("/api/auto-tune/run")
async def run_auto_tuner_endpoint():
    """Manually trigger an auto-tuning cycle. Returns the snapshot of changes."""
    from .auto_tuner import run_auto_tune
    import asyncio as _asyncio
    loop = _asyncio.get_event_loop()
    snapshot = await loop.run_in_executor(None, run_auto_tune)
    return {
        "message": "Auto-tune cycle complete",
        "applied_count": len(snapshot.get("applied_changes", {})),
        "snapshot": snapshot,
    }


@app.get("/api/auto-tune/log")
async def get_auto_tune_log(limit: int = 10):
    """Return the last N auto-tuning cycle snapshots for audit/inspection."""
    from .auto_tuner import get_last_tune_log
    return {"entries": get_last_tune_log(limit=limit)}


@app.get("/api/auto-tune/current")
async def get_current_tuned_settings():
    """Return the current effective values of all auto-tuned settings."""
    from .config import get_balance_scaled_safety_limits, get_dynamic_daily_profit_target, get_settings
    s = get_settings()
    keys = [
        # Balance-tier driven
        "ACCOUNT_SIZE",
        "RISK_PER_TRADE",
        "MAX_OPEN_POSITIONS",
        "MAX_DAILY_LOSS_PERCENT",
        "MAX_SIGNALS_PER_DAY",
        "MAX_CONSECUTIVE_LOSSES",
        "CONSECUTIVE_LOSS_COOLDOWN_HOURS",
        "REAL_TRADING_SAFETY_MODE",
        "SAFETY_MODE_AUTO_SCALE",
        "SAFETY_MAX_RISK_PER_TRADE",
        "SAFETY_MAX_OPEN_POSITIONS",
        "SAFETY_MAX_SIGNALS_PER_DAY",
        "SAFETY_MAX_DAILY_LOSS_PERCENT",
        "SAFETY_MIN_CONFIDENCE",
        "DAILY_PROFIT_TARGET_MODE",
        "DAILY_PROFIT_TARGET_PERCENT",
        "DAILY_PROFIT_TARGET_MIN_USD",
        "DAILY_PROFIT_TARGET_MAX_USD",
        "DAILY_PROFIT_TARGET_USD",
        "DAILY_TARGET_ACTION",
        "POST_TARGET_MIN_CONFIDENCE",
        "POST_TARGET_RISK_MULTIPLIER",
        "PROBATIONARY_LOT_MULTIPLIER",
        "TP_STRATEGY",
        # History driven
        "MIN_CONFIDENCE",
        "MAX_CONFIDENCE",
        "MTF_MIN_AGREEMENT",
        "MT5_EARLY_BREAKEVEN_R",
        "MT5_TRAILING_STOP_PIPS",
        "MT5_TRAILING_STOP_PIPS_H4",
        "MT5_TRAILING_STOP_PIPS_D1",
        "LIVE_PERF_BLOCK_RATIO",
        "DISABLED_TRADE_TIMEFRAMES",
    ]
    current = {k: getattr(s, k, None) for k in keys}
    current["DAILY_PROFIT_TARGET_CURRENT_USD"] = get_dynamic_daily_profit_target(s.ACCOUNT_SIZE)
    current["SAFETY_LIMITS_CURRENT"] = get_balance_scaled_safety_limits(s.ACCOUNT_SIZE)
    return {"current": current}


# ============== AI Supervisor Endpoints ==============

@app.post("/api/ai-supervisor/run")
async def run_ai_supervisor_endpoint():
    """Manually trigger an AI supervisor review cycle."""
    from .ai_supervisor import run_ai_supervisor
    snapshot = await run_ai_supervisor()
    return {"message": "AI Supervisor cycle complete", "snapshot": snapshot}


@app.get("/api/ai-supervisor/log")
async def get_ai_supervisor_log(limit: int = 10):
    """Return the last N AI supervisor review snapshots."""
    from .ai_supervisor import get_last_supervisor_log
    return {"entries": get_last_supervisor_log(limit=limit)}


@app.get("/api/ai-supervisor/status")
async def get_ai_supervisor_status():
    """Return AI Supervisor status summary for dashboard."""
    from .config import get_settings
    from .ai_supervisor import get_last_supervisor_log
    s = get_settings()
    log = get_last_supervisor_log(limit=100)
    last = log[-1] if log else None
    configured = bool(s.AI_SUPERVISOR_API_URL and s.AI_SUPERVISOR_API_KEY and s.AI_SUPERVISOR_MODEL)
    last_verdict = last.get("verdict") if last else None
    connection_state = "OFF"
    if s.ENABLE_AI_SUPERVISOR:
        if not configured:
            connection_state = "MISCONFIGURED"
        elif last_verdict == "ERROR":
            connection_state = "ERROR"
        elif last:
            connection_state = "OK"
        else:
            connection_state = "READY"
    return {
        "enabled": bool(s.ENABLE_AI_SUPERVISOR),
        "configured": configured,
        "connected": connection_state in {"OK", "READY"},
        "connection_state": connection_state,
        "last_review": last.get("timestamp") if last else None,
        "last_verdict": last_verdict,
        "last_error": last.get("reasoning") if last_verdict == "ERROR" else None,
        "last_changes": len(last.get("applied_changes", {})) if last else 0,
        "total_reviews": len(log),
        "api_url": s.AI_SUPERVISOR_API_URL or None,
        "model": s.AI_SUPERVISOR_MODEL or None,
    }


# ============== Monitor Endpoints ==============

@app.post("/api/monitor/start")
async def start_monitor():
    """Start real-time monitoring"""
    if market_monitor.is_running:
        return {"message": "Monitor already running", "status": market_monitor.get_status().model_dump()}

    await market_monitor.start()
    return {"message": "Monitor started", "status": market_monitor.get_status().model_dump()}


@app.post("/api/monitor/stop")
async def stop_monitor():
    """Stop real-time monitoring"""
    if not market_monitor.is_running:
        return {"message": "Monitor not running"}

    await market_monitor.stop()
    return {"message": "Monitor stopped"}


@app.get("/api/monitor/status")
async def get_monitor_status():
    """Get monitor status"""
    return market_monitor.get_status()


@app.post("/api/monitor/analyze")
async def trigger_analysis(pair: str = None):
    """Manually trigger analysis"""
    if pair:
        pair = pair.upper().replace("/", "")
        if pair not in TRADING_PAIRS:
            raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    signals = await market_monitor.analyze_now(pair)

    return {"analyzed": len(signals), "signals": {k: v.model_dump() for k, v in signals.items()}}


# ============== Telegram Endpoints ==============

@app.post("/api/telegram/test")
async def test_telegram():
    """Test Telegram connection"""
    result = await telegram_notifier.test_connection()
    return result


@app.post("/api/telegram/send")
async def send_telegram_message(message: str):
    """Send a custom message to Telegram"""
    if not message:
        raise HTTPException(status_code=400, detail="Message required")

    sent = await telegram_notifier.send_message(message)
    return {"sent": sent}


# ============== Data Endpoints ==============

@app.get("/api/data/{pair}")
async def get_market_data(pair: str, timeframe: str = "H1", limit: int = 100):
    """Get market data for a pair"""
    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=limit)

    if df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch data")

    # Convert to list of records
    df = df.reset_index()
    df.columns = df.columns.str.lower()

    return df.to_dict(orient='records')


@app.post("/api/data/refresh")
async def refresh_data(pair: str = None):
    """Clear data cache and refresh"""
    data_fetcher.clear_cache(pair)
    return {"message": f"Cache cleared for {'all pairs' if not pair else pair}"}


# ============== History Endpoints ==============

@app.get("/api/history")
async def get_signal_history(pair: str = None, limit: int = 50):
    """Get signal history"""
    # For now, return last signals from monitor
    # In a full implementation, this would query a database
    signals = market_monitor.get_last_signals()

    if pair:
        pair = pair.upper().replace("/", "")
        signals = {k: v for k, v in signals.items() if k.startswith(pair)}

    return {"signals": {k: v.model_dump() for k, v in signals.items()}}


# ============== MT5 Trading Endpoints ==============

@app.get("/api/mt5/status")
async def get_mt5_status():
    """Get MT5 connection status and positions"""
    from .trading import mt5_trader

    settings = get_settings()

    if not settings.MT5_AUTO_TRADE:
        return {
            "enabled": False,
            "connected": False,
            "message": "MT5 Auto Trading is disabled in settings"
        }

    now = time.time()
    cached = _MT5_STATUS_CACHE.get("data")
    if cached is not None and now - float(_MT5_STATUS_CACHE.get("timestamp", 0.0)) < _MT5_STATUS_CACHE_SECONDS:
        return cached

    status = await asyncio.to_thread(mt5_trader.get_status)
    _MT5_STATUS_CACHE["timestamp"] = now
    _MT5_STATUS_CACHE["data"] = status
    return status


@app.get("/api/mt5/account")
async def get_mt5_account():
    """Get MT5 account information (balance, equity, etc.)"""
    from .trading import mt5_trader

    settings = get_settings()

    if not settings.MT5_AUTO_TRADE:
        return {
            "connected": False,
            "account": None,
            "message": "MT5 Auto Trading is disabled"
        }

    if not mt5_trader.connected:
        return {
            "connected": False,
            "account": None,
            "message": "MT5 not connected"
        }

    account_info = await asyncio.to_thread(mt5_trader.get_account_info)
    return {
        "connected": True,
        "account": account_info
    }


@app.get("/api/mt5/positions")
async def get_mt5_positions():
    """Get current MT5 positions"""
    from .trading import mt5_trader

    settings = get_settings()

    if not settings.MT5_AUTO_TRADE:
        return {"positions": [], "message": "MT5 Auto Trading is disabled"}

    positions = await asyncio.to_thread(mt5_trader.get_positions)
    return {"positions": positions}


@app.post("/api/mt5/connect")
async def connect_mt5():
    """Manually connect to MT5"""
    from .trading import mt5_trader

    settings = get_settings()

    if not settings.MT5_ACCOUNT or not settings.MT5_PASSWORD or not settings.MT5_SERVER:
        raise HTTPException(status_code=400, detail="MT5 credentials not configured")

    connected = await mt5_trader.connect()

    if connected:
        return {"success": True, "message": "Connected to MT5"}
    else:
        raise HTTPException(status_code=500, detail="Failed to connect to MT5")


@app.post("/api/mt5/disconnect")
async def disconnect_mt5():
    """Manually disconnect from MT5"""
    from .trading import mt5_trader

    mt5_trader.disconnect()
    return {"success": True, "message": "Disconnected from MT5"}


@app.post("/api/mt5/close/{ticket}")
async def close_mt5_position(ticket: int):
    """Close a specific MT5 position"""
    from .trading import mt5_trader

    result = await mt5_trader.close_position(ticket)

    if result.get('success'):
        return result
    else:
        raise HTTPException(status_code=400, detail=result.get('error', 'Failed to close position'))


@app.post("/api/mt5/close-all")
async def close_all_mt5_positions():
    """Close all MT5 positions"""
    from .trading import mt5_trader

    results = await mt5_trader.close_all_positions()
    return {"results": results}


@app.post("/api/mt5/breakeven/{ticket}")
async def move_to_breakeven(ticket: int):
    """Manually move SL to breakeven for a position"""
    from .trading import mt5_trader

    result = await mt5_trader.move_to_breakeven(ticket)

    if result.get('success'):
        return result
    else:
        raise HTTPException(status_code=400, detail=result.get('error', 'Failed to move SL to breakeven'))


@app.post("/api/mt5/test-trade/{pair}")
async def test_mt5_trade(pair: str, side: str = "buy", timeframe: str = "H1"):
    """
    Test MT5 trading by executing current signal for a pair.
    This bypasses cooldown to test if MT5 trading works.
    """
    ensure_signal_generation_allowed()
    from .trading import mt5_trader

    settings = get_settings()

    if not settings.MT5_AUTO_TRADE:
        raise HTTPException(status_code=400, detail="MT5 Auto Trading is disabled")

    pair = pair.upper().replace("/", "")

    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")

    # Generate fresh signal
    signal = signal_generator.generate_signal(pair, timeframe)

    if signal is None:
        raise HTTPException(status_code=500, detail="Failed to generate signal")

    # Override signal side if specified
    if side.lower() == "buy":
        signal.side = SignalSide.LONG
    elif side.lower() == "sell":
        signal.side = SignalSide.SHORT

    # Execute trade
    result = await mt5_trader.execute_signal(signal)

    return {
        "signal": {
            "pair": signal.pair,
            "side": signal.side.value,
            "entry": signal.entry_price,
            "sl": signal.stop_loss,
            "tp1": signal.take_profit_1,
            "position_size": signal.position_size
        },
        "trade_result": result
    }


@app.delete("/api/signals/reset-cooldown")
async def reset_signal_cooldown():
    """Reset all signal cooldowns to allow re-sending signals"""
    market_monitor.last_signals.clear()
    market_monitor._signal_cooldown.clear()

    # Delete the persisted signals file
    from .config import DATA_DIR
    active_signals_file = DATA_DIR / "active_signals.json"
    if active_signals_file.exists():
        active_signals_file.unlink()

    return {"success": True, "message": "All signal cooldowns reset"}


@app.post("/api/mt5/trades/cleanup")
async def cleanup_mt5_trades():
    """
    Cleanup stale trade data that no longer have corresponding MT5 positions.
    This removes orphaned trade info from mt5_trades.json
    """
    from .trading import mt5_trader
    from .config import DATA_DIR
    import json

    trades_file = DATA_DIR / "mt5_trades.json"

    if not trades_file.exists():
        return {"success": True, "message": "No trade file to cleanup", "removed": 0}

    # Load current trades
    try:
        with open(trades_file, 'r') as f:
            trades_info = json.load(f)
    except:
        return {"success": False, "error": "Failed to read trades file"}

    # Get current MT5 positions
    if not mt5_trader.connected:
        return {"success": False, "error": "MT5 not connected"}

    positions = await asyncio.to_thread(mt5_trader.get_positions)
    active_tickets = {str(pos['ticket']) for pos in positions}

    # Find stale trades
    stale_tickets = [ticket for ticket in trades_info.keys() if ticket not in active_tickets]

    # Remove stale trades
    removed = []
    for ticket in stale_tickets:
        trade = trades_info.pop(ticket)
        removed.append({
            "ticket": ticket,
            "pair": trade.get("pair"),
            "side": trade.get("side"),
            "realized_profit": trade.get("realized_profit", 0)
        })

    # Save cleaned trades
    if removed:
        with open(trades_file, 'w') as f:
            json.dump(trades_info, f, indent=2)

    return {
        "success": True,
        "message": f"Removed {len(removed)} stale trade records",
        "removed": len(removed),
        "removed_trades": removed,
        "remaining": len(trades_info)
    }


# ============== Active Positions with Trade Info ==============

@app.get("/api/mt5/positions/detailed")
async def get_mt5_positions_detailed():
    """Get current MT5 positions with trade management info"""
    from .trading import mt5_trader
    from .config import DATA_DIR
    import json

    settings = get_settings()

    if not settings.MT5_AUTO_TRADE:
        return {"positions": [], "message": "MT5 Auto Trading is disabled"}

    positions = mt5_trader.get_positions()

    # Load trade info from file
    trades_file = DATA_DIR / "mt5_trades.json"
    trades_info = {}
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                trades_info = json.load(f)
        except:
            pass

    # Merge position data with trade info
    detailed_positions = []
    for pos in positions:
        ticket = str(pos.get('ticket', ''))
        trade_info = trades_info.get(ticket, {})

        detailed_positions.append({
            **pos,
            "timeframe": trade_info.get("timeframe", "?"),
            "tp1": trade_info.get("tp1"),
            "tp2": trade_info.get("tp2"),
            "tp3": trade_info.get("tp3"),
            "tp1_hit": trade_info.get("tp1_hit", False),
            "tp2_hit": trade_info.get("tp2_hit", False),
            "tp3_hit": trade_info.get("tp3_hit", False),
            "tp1_profit": trade_info.get("tp1_profit", 0),
            "tp2_profit": trade_info.get("tp2_profit", 0),
            "realized_profit": trade_info.get("realized_profit", 0),
            "breakeven_set": trade_info.get("breakeven_set", False),
            "signal_id": trade_info.get("signal_id", ""),
            "opened_at": trade_info.get("opened_at", ""),
            "recovered": trade_info.get("recovered", False)
        })

    return {"positions": detailed_positions}


@app.post("/api/mt5/sync-deals")
async def sync_mt5_deals():
    """Sync deal history from MT5 to update realized profits"""
    from .trading import mt5_trader
    from .config import DATA_DIR, HISTORY_DIR
    import json

    try:
        import MetaTrader5 as mt5
    except ImportError:
        return {"success": False, "error": "MetaTrader5 not installed"}

    if not mt5_trader.connected:
        return {"success": False, "error": "Not connected to MT5"}

    # Load current trades
    trades_file = DATA_DIR / "mt5_trades.json"
    trades_info = {}
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                trades_info = json.load(f)
        except:
            pass

    # Load existing partial closes to check for duplicates
    partial_closes_file = HISTORY_DIR / "partial_closes.json"
    existing_closes = []
    if partial_closes_file.exists():
        try:
            with open(partial_closes_file, 'r') as f:
                existing_closes = json.load(f)
        except:
            pass

    # Build set of already processed deal tickets (ensure they are integers for comparison)
    existing_deal_tickets = set()
    for pc in existing_closes:
        dt = pc.get("deal_ticket")
        if dt is not None:
            existing_deal_tickets.add(int(dt))

    # Also check processed_deals in trades_info
    for ticket, trade_info in trades_info.items():
        for dt in trade_info.get("processed_deals", []):
            existing_deal_tickets.add(int(dt))

    # Get deals from MT5 (last 30 days)
    from datetime import datetime, timedelta
    from_date = datetime.now() - timedelta(days=30)
    to_date = datetime.now()

    deals = mt5.history_deals_get(from_date, to_date)

    if deals is None:
        return {"success": False, "error": "Failed to get deals from MT5"}

    updated_tickets = []
    new_partial_closes = []
    skipped_duplicates = 0

    for deal in deals:
        # Only look at partial close deals (our magic number, DEAL_ENTRY_OUT)
        if deal.magic != mt5_trader.magic_number:
            continue
        if deal.entry != 1:  # DEAL_ENTRY_OUT = 1
            continue

        # Skip if this deal was already processed (compare as int)
        if int(deal.ticket) in existing_deal_tickets:
            skipped_duplicates += 1
            continue

        position_id = str(deal.position_id)

        # Check if this position is in our trades
        if position_id in trades_info:
            trade_info = trades_info[position_id]

            # Record this as a partial close
            partial_close_entry = {
                "ticket": position_id,
                "deal_ticket": int(deal.ticket),  # Store as int
                "symbol": deal.symbol,
                "pair": trade_info.get("pair", deal.symbol.replace("m", "")),
                "side": trade_info.get("side", "unknown"),
                "volume": deal.volume,
                "close_price": deal.price,
                "profit": deal.profit,
                "reason": deal.comment if deal.comment else "Partial close",
                "closed_at": datetime.fromtimestamp(deal.time).isoformat(),
                "type": "partial"
            }
            new_partial_closes.append(partial_close_entry)

            # Update trade info with realized profit (only for NEW deals)
            if "realized_profit" not in trade_info:
                trade_info["realized_profit"] = 0
            trade_info["realized_profit"] += deal.profit

            # Track processed deals in trade_info to prevent future duplicates
            if "processed_deals" not in trade_info:
                trade_info["processed_deals"] = []
            trade_info["processed_deals"].append(int(deal.ticket))

            # Determine which TP this was
            if "TP1" in (deal.comment or "") and "tp1_profit" not in trade_info:
                trade_info["tp1_profit"] = deal.profit
            elif "TP2" in (deal.comment or "") and "tp2_profit" not in trade_info:
                trade_info["tp2_profit"] = deal.profit

            if position_id not in updated_tickets:
                updated_tickets.append(position_id)

    # Save updated trades info
    if updated_tickets:
        with open(trades_file, 'w') as f:
            json.dump(trades_info, f, indent=2)

    # Save new partial closes to history
    if new_partial_closes:
        existing_closes.extend(new_partial_closes)
        with open(partial_closes_file, 'w') as f:
            json.dump(existing_closes, f, indent=2)

    # ================== DETECT FULLY CLOSED TRADES ==================
    # Compare trades in mt5_trades.json with current MT5 positions
    # If a trade is in our records but NOT in MT5 positions, it's fully closed
    positions = mt5_trader.get_positions()
    active_tickets = {str(pos['ticket']) for pos in positions}

    # Load trade history for recording closed trades
    history_file = HISTORY_DIR / "trade_history.json"
    trade_history = []
    if history_file.exists():
        try:
            with open(history_file, 'r', encoding='utf-8-sig') as f:
                trade_history = json.load(f)
        except:
            pass

    # Get already recorded history tickets
    history_tickets = {str(h.get('ticket', '')) for h in trade_history}

    closed_trades = []
    tickets_to_remove = []

    for ticket, trade_info in trades_info.items():
        # Skip if still open in MT5
        if ticket in active_tickets:
            continue

        # Skip if already in trade history
        if ticket in history_tickets:
            tickets_to_remove.append(ticket)
            continue

        # This trade is fully closed - record it
        realized = trade_info.get('realized_profit', 0)

        history_entry = {
            "ticket": int(ticket),
            "pair": trade_info.get("pair", "UNKNOWN"),
            "timeframe": trade_info.get("timeframe", "?"),
            "side": trade_info.get("side", "unknown"),
            "entry_price": trade_info.get("entry_price", 0),
            "stop_loss": trade_info.get("stop_loss"),
            "profit": realized,
            "tp1_hit": trade_info.get("tp1_hit", False),
            "tp2_hit": trade_info.get("tp2_hit", False),
            "tp3_hit": trade_info.get("tp3_hit", False),
            "breakeven_set": trade_info.get("breakeven_set", False),
            "opened_at": trade_info.get("opened_at"),
            "closed_at": datetime.now().isoformat()
        }

        trade_history.append(history_entry)
        closed_trades.append(ticket)
        tickets_to_remove.append(ticket)

        logger.info(f"📊 Trade {ticket} ({trade_info.get('pair')}) fully closed, profit=${realized:.2f}")

    # Save updated trade history
    if closed_trades:
        with open(history_file, 'w') as f:
            json.dump(trade_history, f, indent=2)

    # Remove closed trades from mt5_trades.json
    if tickets_to_remove:
        for ticket in tickets_to_remove:
            if ticket in trades_info:
                del trades_info[ticket]
        with open(trades_file, 'w') as f:
            json.dump(trades_info, f, indent=2)

    return {
        "success": True,
        "deals_found": len([d for d in deals if d.magic == mt5_trader.magic_number and d.entry == 1]),
        "new_closes_synced": len(new_partial_closes),
        "closed_trades_recorded": len(closed_trades),
        "skipped_duplicates": skipped_duplicates,
        "updated_tickets": updated_tickets
    }


@app.post("/api/mt5/recalculate-profits")
async def recalculate_profits():
    """Recalculate realized profits from partial_closes.json to fix duplicate counting"""
    from .config import DATA_DIR, HISTORY_DIR
    import json

    trades_file = DATA_DIR / "mt5_trades.json"
    partial_closes_file = HISTORY_DIR / "partial_closes.json"

    # Load current trades
    trades_info = {}
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                trades_info = json.load(f)
        except:
            pass

    # Load partial closes
    partial_closes = []
    if partial_closes_file.exists():
        try:
            with open(partial_closes_file, 'r') as f:
                partial_closes = json.load(f)
        except:
            pass

    # STEP 1: Deduplicate partial_closes
    # Priority: entries with deal_ticket > entries without
    seen_deal_tickets = set()  # For entries with deal_ticket
    unique_by_deal = []  # Entries with unique deal_ticket
    entries_without_deal = []  # Entries without deal_ticket
    duplicates_removed = 0

    for pc in partial_closes:
        deal_ticket = pc.get("deal_ticket")

        if deal_ticket is not None:
            deal_ticket_int = int(deal_ticket)
            if deal_ticket_int not in seen_deal_tickets:
                seen_deal_tickets.add(deal_ticket_int)
                # Normalize deal_ticket to int
                pc["deal_ticket"] = deal_ticket_int
                unique_by_deal.append(pc)
            else:
                duplicates_removed += 1
        else:
            entries_without_deal.append(pc)

    # STEP 2: For entries without deal_ticket, check if there's a matching synced version
    cleaned_closes = unique_by_deal.copy()

    for pc in entries_without_deal:
        ticket = str(pc.get("ticket", ""))
        profit = pc.get("profit", 0)

        # Check if a synced version exists with similar profit
        has_synced_version = False
        for synced in unique_by_deal:
            if str(synced.get("ticket", "")) == ticket:
                # Same ticket, check if profit is similar (within 0.5)
                if abs(synced.get("profit", 0) - profit) < 0.5:
                    has_synced_version = True
                    break

        if has_synced_version:
            duplicates_removed += 1
        else:
            cleaned_closes.append(pc)

    # STEP 3: Reset and recalculate realized_profit for each trade
    recalculated = {}
    for ticket, trade_info in trades_info.items():
        old_profit = trade_info.get("realized_profit", 0)

        # Reset
        trade_info["realized_profit"] = 0
        trade_info["processed_deals"] = []

        # Sum up profits from cleaned partial closes for this ticket
        for pc in cleaned_closes:
            pc_ticket = str(pc.get("ticket", ""))
            if pc_ticket == ticket:
                trade_info["realized_profit"] += pc.get("profit", 0)
                deal_ticket = pc.get("deal_ticket")
                if deal_ticket is not None:
                    trade_info["processed_deals"].append(int(deal_ticket))

        # Round for comparison
        trade_info["realized_profit"] = round(trade_info["realized_profit"], 2)

        if round(old_profit, 2) != trade_info["realized_profit"]:
            recalculated[ticket] = {
                "old": round(old_profit, 2),
                "new": trade_info["realized_profit"]
            }

    # Save cleaned partial closes
    with open(partial_closes_file, 'w') as f:
        json.dump(cleaned_closes, f, indent=2)

    # Save updated trades info
    with open(trades_file, 'w') as f:
        json.dump(trades_info, f, indent=2)

    return {
        "success": True,
        "duplicates_removed": duplicates_removed,
        "remaining_closes": len(cleaned_closes),
        "recalculated_trades": recalculated
    }


# ============== Signal History & Statistics ==============

@app.get("/api/signals/history")
async def get_signal_history():
    """Get signal history from logs"""
    from .config import LOGS_DIR, HISTORY_DIR
    import json
    import re

    history = []

    # Try to load from history file first
    history_file = HISTORY_DIR / "signal_history.json"
    if history_file.exists():
        try:
            with open(history_file, 'r') as f:
                history = json.load(f)
        except:
            pass

    # Parse recent logs for signals sent
    log_files = sorted(LOGS_DIR.glob("*.log"), reverse=True)[:5]  # Last 5 log files

    signal_pattern = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*Signal sent: (\w+) (\w+) \(([0-9.]+)%\)')
    trade_pattern = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*Trade executed: (\w+) (\w+) ([0-9.]+) lots @ ([0-9.]+)')

    signals_from_logs = []
    trades_from_logs = {}

    for log_file in log_files:
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    # Parse signal sent
                    match = signal_pattern.search(line)
                    if match:
                        timestamp, pair, side, confidence = match.groups()
                        signals_from_logs.append({
                            "timestamp": timestamp,
                            "pair": pair,
                            "side": side,
                            "confidence": float(confidence),
                            "status": "sent",
                            "trade_executed": False
                        })

                    # Parse trade executed
                    trade_match = trade_pattern.search(line)
                    if trade_match:
                        timestamp, pair, side, lots, price = trade_match.groups()
                        key = f"{pair}_{timestamp[:10]}"  # pair + date as key
                        trades_from_logs[key] = {
                            "lots": float(lots),
                            "entry_price": float(price)
                        }
        except:
            continue

    # Mark signals that were traded
    for signal in signals_from_logs:
        key = f"{signal['pair']}_{signal['timestamp'][:10]}"
        if key in trades_from_logs:
            signal["trade_executed"] = True
            signal["entry_price"] = trades_from_logs[key]["entry_price"]
            signal["lots"] = trades_from_logs[key]["lots"]

    # Combine with saved history
    all_signals = signals_from_logs + history

    # Remove duplicates based on timestamp + pair
    seen = set()
    unique_signals = []
    for s in all_signals:
        key = f"{s.get('timestamp', '')}_{s.get('pair', '')}"
        if key not in seen:
            seen.add(key)
            s["timestamp_human"] = format_human_datetime(s.get("timestamp"))
            unique_signals.append(s)

    # Sort by timestamp descending
    unique_signals.sort(key=lambda x: x.get('timestamp', ''), reverse=True)

    return {"history": unique_signals[:100]}  # Last 100 signals


@app.get("/api/signals/statistics")
async def get_signal_statistics():
    """Get signal statistics and win rate"""
    from .trading import mt5_trader
    from .config import DATA_DIR, HISTORY_DIR
    import json

    stats = {
        "total_signals": 0,
        "total_trades": 0,
        "open_positions": 0,
        "closed_trades": 0,
        "partial_closes": 0,
        "winning_trades": 0,
        "losing_trades": 0,
        "breakeven_trades": 0,
        "tp1_hits": 0,
        "tp2_hits": 0,
        "tp3_hits": 0,
        "win_rate": 0.0,
        "total_profit": 0.0,
        "total_loss": 0.0,
        "realized_profit": 0.0,  # From partial closes
        "floating_profit": 0.0,  # From open positions
        "net_profit": 0.0,
        "avg_profit_per_trade": 0.0,
        "best_trade": 0.0,
        "worst_trade": 0.0,
        "by_pair": {},
        "by_side": {"long": {"wins": 0, "losses": 0}, "short": {"wins": 0, "losses": 0}}
    }

    # Load active trades info (from mt5_trades.json)
    trades_file = DATA_DIR / "mt5_trades.json"
    active_trades = {}
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                active_trades = json.load(f)
        except:
            pass

    # Count TP hits from active trades and calculate realized profit
    for ticket, trade_info in active_trades.items():
        pair = trade_info.get("pair", "UNKNOWN")

        # Initialize pair stats if not exists
        if pair not in stats["by_pair"]:
            stats["by_pair"][pair] = {"wins": 0, "losses": 0, "profit": 0, "partial_profit": 0}

        if trade_info.get("tp1_hit", False):
            stats["tp1_hits"] += 1
            # Use recorded realized profit or estimate from tp1_profit
            if "realized_profit" in trade_info:
                realized = trade_info.get("realized_profit", 0)
                stats["realized_profit"] += realized
                stats["by_pair"][pair]["partial_profit"] += realized
            elif "tp1_profit" in trade_info:
                tp1_profit = trade_info.get("tp1_profit", 0)
                stats["realized_profit"] += tp1_profit
                stats["by_pair"][pair]["partial_profit"] += tp1_profit

        if trade_info.get("tp2_hit", False):
            stats["tp2_hits"] += 1
            if "tp2_profit" in trade_info:
                tp2_profit = trade_info.get("tp2_profit", 0)
                stats["realized_profit"] += tp2_profit
                stats["by_pair"][pair]["partial_profit"] += tp2_profit

        if trade_info.get("tp3_hit", False):
            stats["tp3_hits"] += 1

    # Load partial closes history
    partial_closes_file = HISTORY_DIR / "partial_closes.json"
    partial_closes = []
    if partial_closes_file.exists():
        try:
            with open(partial_closes_file, 'r') as f:
                partial_closes = json.load(f)
        except:
            pass

    # Calculate realized profit from partial closes (avoid double counting)
    recorded_tickets = set()
    for pc in partial_closes:
        profit = pc.get("profit", 0)
        pair = pc.get("pair", "UNKNOWN")
        ticket = str(pc.get("ticket", ""))

        # Avoid double counting if already counted from mt5_trades.json
        pc_key = f"{ticket}_{pc.get('reason', '')}"
        if pc_key in recorded_tickets:
            continue
        recorded_tickets.add(pc_key)

        stats["partial_closes"] += 1

        # Only add if not already counted from trade_info
        if ticket not in active_trades or "realized_profit" not in active_trades.get(ticket, {}):
            stats["realized_profit"] += profit

            if pair not in stats["by_pair"]:
                stats["by_pair"][pair] = {"wins": 0, "losses": 0, "profit": 0, "partial_profit": 0}
            stats["by_pair"][pair]["partial_profit"] += profit

    # Load trade history (fully closed trades)
    history_file = HISTORY_DIR / "trade_history.json"
    trade_history = []
    if history_file.exists():
        try:
            with open(history_file, 'r', encoding='utf-8-sig') as f:
                trade_history = json.load(f)
        except:
            pass

    # Count current positions and floating profit
    if mt5_trader.connected:
        positions = mt5_trader.get_positions()
        stats["open_positions"] = len(positions)

        # Sum floating profit
        for pos in positions:
            profit = pos.get("profit", 0)
            stats["floating_profit"] += profit

    # Analyze trade history (fully closed trades)
    for trade in trade_history:
        # Use total_profit (from _record_trade_history) with fallback to profit
        profit = trade.get("total_profit", trade.get("final_profit", trade.get("profit", 0))) or 0
        pair = trade.get("pair", "UNKNOWN")
        side = trade.get("side", "long")

        # Normalize side to long/short
        if side in ("buy", "long"):
            side = "long"
        elif side in ("sell", "short"):
            side = "short"
        else:
            side = "long"  # Default

        stats["closed_trades"] += 1

        # Handle SL hit with 0 profit (missing deal data)
        sl_hit = trade.get("sl_hit", False) or trade.get("close_reason") == "SL"

        if profit > 0:
            stats["winning_trades"] += 1
            stats["total_profit"] += profit
            stats["by_side"][side]["wins"] = stats["by_side"][side].get("wins", 0) + 1
        elif profit < 0:
            stats["losing_trades"] += 1
            stats["total_loss"] += abs(profit)
            stats["by_side"][side]["losses"] = stats["by_side"][side].get("losses", 0) + 1
        elif sl_hit:
            # SL hit but profit=0 means deal data missing, still a loss
            stats["losing_trades"] += 1
            stats["by_side"][side]["losses"] = stats["by_side"][side].get("losses", 0) + 1
        else:
            stats["breakeven_trades"] += 1

        if profit > stats["best_trade"]:
            stats["best_trade"] = profit
        if profit < stats["worst_trade"]:
            stats["worst_trade"] = profit

        # By pair
        if pair not in stats["by_pair"]:
            stats["by_pair"][pair] = {"wins": 0, "losses": 0, "profit": 0, "partial_profit": 0}

        if profit > 0:
            stats["by_pair"][pair]["wins"] += 1
        elif profit < 0:
            stats["by_pair"][pair]["losses"] += 1
        stats["by_pair"][pair]["profit"] += profit

    # Calculate rates
    stats["total_trades"] = stats["closed_trades"] + stats["open_positions"]

    # Trading P/L = closed trades profit - loss (total_profit already from deal history)
    trading_pl = stats["total_profit"] - stats["total_loss"]

    # Net profit = closed trades P/L + realized from open partials + floating
    # Note: realized_profit is from ACTIVE open positions' partial closes only
    stats["net_profit"] = trading_pl + stats["realized_profit"] + stats["floating_profit"]

    # Also expose trading_pl separately for the dashboard
    stats["trading_pl"] = trading_pl

    # Win rate based on closed trades only (more accurate than mixing TP hits)
    total_closed = stats["winning_trades"] + stats["losing_trades"] + stats["breakeven_trades"]

    if total_closed > 0:
        stats["win_rate"] = (stats["winning_trades"] / total_closed) * 100

    if stats["closed_trades"] > 0:
        stats["avg_profit_per_trade"] = (stats["total_profit"] - stats["total_loss"]) / stats["closed_trades"]

    # Get signal count from monitor
    stats["total_signals"] = market_monitor.signals_sent_today

    return stats


@app.post("/api/trades/rebuild-history")
async def rebuild_trade_history():
    """Rebuild trade history from actual MT5 deal data.

    Re-reads each trade's deals from MT5 to fix incorrect profit values
    and close reasons. Creates a backup before modifying.
    """
    from .trading.mt5_trader import mt5_trader

    if not mt5_trader or not mt5_trader.connected:
        return {"error": "MT5 not connected", "success": False}

    result = await mt5_trader.rebuild_trade_history_from_mt5()
    result["success"] = "error" not in result
    return result


@app.get("/api/trades/history")
async def get_trade_history(
    pair: str = None,
    limit: int = 50,
    include_active: bool = False
):
    """Get detailed trade history with SL/TP information

    Args:
        pair: Filter by currency pair (e.g., 'EURUSD')
        limit: Maximum number of trades to return (default 50)
        include_active: Include currently active trades
    """
    from .config import DATA_DIR, HISTORY_DIR
    import json

    result = {
        "history": [],
        "active": [],
        "stats": {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "total_profit": 0.0,
            "tp1_hits": 0,
            "tp2_hits": 0,
            "tp3_hits": 0,
            "sl_hits": 0
        }
    }

    # Load trade history
    history_file = HISTORY_DIR / "trade_history.json"
    history = []
    if history_file.exists():
        try:
            with open(history_file, 'r', encoding='utf-8-sig') as f:
                history = json.load(f)
        except:
            pass

    # Filter by pair if specified
    if pair:
        pair = pair.upper().replace("/", "")
        history = [h for h in history if pair in h.get("pair", "").upper()]

    # Sort by closed_at descending (most recent first)
    history.sort(key=lambda x: x.get("closed_at", ""), reverse=True)

    # Normalize and calculate stats
    normalized_history = []
    for trade in history:
        result["stats"]["total_trades"] += 1
        profit = trade.get("total_profit", trade.get("final_profit", trade.get("profit", 0))) or 0

        # Check if this trade has data issue (close_price equals entry_price with 0 profit)
        # Use relative tolerance for different price ranges (XAUUSD ~4500, EURUSD ~1.1)
        close_price = trade.get("close_price", 0)
        entry_price = trade.get("entry_price", 0)
        if entry_price and entry_price > 0:
            relative_diff = abs(close_price - entry_price) / entry_price if close_price else 1
        else:
            relative_diff = 1

        # Data issue = profit is exactly 0 AND close price is suspiciously close to entry
        # But NOT if SL was explicitly hit (that's a real trade, just missing profit data)
        sl_hit_explicit = trade.get("sl_hit", False) or trade.get("close_reason") == "SL"
        has_data_issue = (profit == 0 and relative_diff < 0.0001 and not sl_hit_explicit)

        # Add to total profit
        result["stats"]["total_profit"] += profit

        # Infer close_reason for legacy trades
        close_reason = trade.get("close_reason")
        if not close_reason:
            if profit < 0:
                close_reason = "SL"
            elif trade.get("tp3_hit"):
                close_reason = "TP3"
            elif profit > 0:
                close_reason = "PROFIT"
            else:
                close_reason = "CLOSED"

        # Infer sl_hit for legacy trades
        sl_hit = trade.get("sl_hit", False)
        if not sl_hit and profit < 0 and not trade.get("tp1_hit") and not trade.get("tp2_hit"):
            sl_hit = True

        # Normalize trade data
        opened_at = trade.get("opened_at") or trade.get("created_at")
        closed_at = trade.get("closed_at")
        normalized_trade = {
            **trade,
            "close_reason": close_reason,
            "sl_hit": sl_hit,
            "has_data_issue": has_data_issue,
            "opened_at_human": format_human_datetime(opened_at),
            "closed_at_human": format_human_datetime(closed_at),
        }
        normalized_history.append(normalized_trade)

        # Count wins/losses
        if profit > 0:
            result["stats"]["winning_trades"] += 1
        elif profit < 0:
            result["stats"]["losing_trades"] += 1
        elif sl_hit:
            # SL hit with 0 profit = missing data, count as loss
            result["stats"]["losing_trades"] += 1
        elif has_data_issue:
            # Genuine data issue (not SL), don't count
            pass
        else:
            # Breakeven
            pass

        if trade.get("tp1_hit"):
            result["stats"]["tp1_hits"] += 1
        if trade.get("tp2_hit"):
            result["stats"]["tp2_hits"] += 1
        if trade.get("tp3_hit") or close_reason == "TP3":
            result["stats"]["tp3_hits"] += 1
        if sl_hit:
            result["stats"]["sl_hits"] += 1

    # Limit results
    result["history"] = normalized_history[:limit]

    # Include active trades if requested
    if include_active:
        trades_file = DATA_DIR / "mt5_trades.json"
        if trades_file.exists():
            try:
                with open(trades_file, 'r') as f:
                    all_trades = json.load(f)
                for ticket, trade in all_trades.items():
                    if pair and pair not in trade.get("pair", "").upper():
                        continue
                    trade["ticket"] = int(ticket)
                    result["active"].append(trade)
            except:
                pass

    return result


@app.post("/api/trades/record-close")
async def record_trade_close(ticket: int, profit: float, close_price: float):
    """Record a closed trade for statistics"""
    from .config import DATA_DIR, HISTORY_DIR
    import json

    # Load trade info
    trades_file = DATA_DIR / "mt5_trades.json"
    trade_info = {}
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                all_trades = json.load(f)
                trade_info = all_trades.get(str(ticket), {})
        except:
            pass

    # Create history entry
    history_entry = {
        "ticket": ticket,
        "pair": trade_info.get("pair", "UNKNOWN"),
        "side": trade_info.get("side", "unknown"),
        "entry_price": trade_info.get("entry_price", 0),
        "close_price": close_price,
        "profit": profit,
        "tp1_hit": trade_info.get("tp1_hit", False),
        "tp2_hit": trade_info.get("tp2_hit", False),
        "breakeven_set": trade_info.get("breakeven_set", False),
        "closed_at": datetime.now().isoformat()
    }

    # Load and update history
    history_file = HISTORY_DIR / "trade_history.json"
    history = []
    if history_file.exists():
        try:
            with open(history_file, 'r', encoding='utf-8-sig') as f:
                history = json.load(f)
        except:
            pass

    history.append(history_entry)

    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)

    # Remove from active trades
    if trades_file.exists():
        try:
            with open(trades_file, 'r') as f:
                all_trades = json.load(f)
            if str(ticket) in all_trades:
                del all_trades[str(ticket)]
                with open(trades_file, 'w') as f:
                    json.dump(all_trades, f, indent=2)
        except:
            pass

    return {"success": True, "entry": history_entry}


# Run with: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
