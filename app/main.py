"""
Automate Analysis Forex - Main Application
Real-time Forex Analysis and Trading Signal Generator
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Dict, Optional
import time

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pathlib import Path

from .config import get_settings, TRADING_PAIRS, PAIR_NAMES, TIMEFRAMES, LOGS_DIR
from .schemas import (
    Signal, TradingPair, TrainRequest, TrainResult, 
    SystemStatus, MonitorStatus, SignalSide
)
from .signals.generator import signal_generator
from .monitor.monitor import market_monitor
from .notifications.telegram import telegram_notifier
from .data.fetcher import data_fetcher
from .ml.trainer import train_model, get_trainer, get_all_models_info


# Configure logging
logger.add(
    LOGS_DIR / "app_{time}.log",
    rotation="1 day",
    retention="7 days",
    level="INFO"
)

# Track startup time
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler"""
    logger.info("Starting Automate Analysis Forex...")
    
    # Start market monitor automatically
    try:
        await market_monitor.start()
    except Exception as e:
        logger.error(f"Failed to start monitor: {e}")
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")
    await market_monitor.stop()


# Create FastAPI app
app = FastAPI(
    title="Automate Analysis Forex",
    description="Real-time Forex Analysis and Trading Signal Generator with Telegram Notifications",
    version="2.0.0",
    lifespan=lifespan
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


# ============== Status Endpoints ==============

@app.get("/api/status", response_model=SystemStatus)
async def get_status():
    """Get system status"""
    settings = get_settings()
    
    # Check which models are loaded
    models_loaded = {}
    for pair in TRADING_PAIRS:
        trainer = get_trainer(pair, "H1")
        models_loaded[pair] = bool(trainer.models)
    
    return SystemStatus(
        status="running",
        version="2.0.0",
        uptime_seconds=time.time() - START_TIME,
        monitor=market_monitor.get_status(),
        models_loaded=models_loaded,
        telegram_connected=telegram_notifier._connected,
        last_signals={k: v for k, v in market_monitor.get_last_signals().items()}
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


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
    """Get current signals for all pairs"""
    signals = {}
    
    for pair in TRADING_PAIRS:
        try:
            signal = signal_generator.generate_signal(pair, "H1")
            if signal:
                signals[pair] = signal.model_dump()
        except Exception as e:
            logger.error(f"Error generating signal for {pair}: {e}")
            signals[pair] = {"error": str(e)}
    
    return signals


@app.get("/api/signal/{pair}")
async def get_signal(pair: str, timeframe: str = "H1"):
    """Get signal for a specific pair"""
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
    pair = pair.upper().replace("/", "")
    
    if pair not in TRADING_PAIRS:
        raise HTTPException(status_code=404, detail=f"Pair {pair} not supported")
    
    mtf_signal = signal_generator.generate_multi_timeframe_signal(pair)
    
    return mtf_signal


@app.get("/api/health/{pair}")
async def get_market_health(pair: str, timeframe: str = "H1"):
    """Get market health for a pair"""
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
    models = get_all_models_info()
    
    # Calculate summary
    total = len(models)
    trained = sum(1 for m in models if m['exists'])
    outdated = sum(1 for m in models if m['age_hours'] and m['age_hours'] > 6)
    
    return {
        "summary": {
            "total": total,
            "trained": trained,
            "outdated": outdated,
            "not_trained": total - trained
        },
        "models": models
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
    
    # Run backtest
    results = trainer.backtest(df, test_size=test_size)
    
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
async def get_all_models_reliability():
    """Get reliability summary for all models"""
    from .config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    
    results = []
    
    for pair in TRADING_PAIRS:
        for tf in SIGNAL_TIMEFRAMES:
            trainer = get_trainer(pair, tf)
            if trainer.models:
                reliability = trainer.get_reliability_score()
                results.append({
                    "pair": pair,
                    "timeframe": tf,
                    "score": reliability['score'],
                    "rating": reliability['rating'],
                    "cv_accuracy": reliability.get('cv_accuracy'),
                    "f1_score": reliability.get('f1_score'),
                    "backtest_accuracy": reliability.get('backtest_accuracy'),
                    # Trading simulation (real trading accuracy)
                    "trading_accuracy": reliability.get('trading_accuracy'),
                    "win_rate": reliability.get('win_rate'),
                    "total_trades": reliability.get('total_trades'),
                    "needs_backtest": not bool(trainer.backtest_results)
                })
    
    # Sort by score descending
    results.sort(key=lambda x: x['score'], reverse=True)
    
    # Calculate overall stats
    if results:
        # Only include models with valid scores in average
        valid_scores = [r['score'] for r in results if r['score'] > 0]
        avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0
        excellent = sum(1 for r in results if r['rating'] == 'Excellent')
        good = sum(1 for r in results if r['rating'] == 'Good')
        fair = sum(1 for r in results if r['rating'] == 'Fair')
        poor = sum(1 for r in results if r['rating'] == 'Poor')
        unknown = sum(1 for r in results if r['rating'] == 'Unknown')
    else:
        avg_score = 0
        excellent = good = fair = poor = unknown = 0
    
    return {
        "summary": {
            "average_score": round(avg_score, 1),
            "excellent_count": excellent,
            "good_count": good,
            "fair_count": fair,
            "poor_count": poor,
            "unknown_count": unknown,
            "total": len(results)
        },
        "models": results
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


# Run with: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
