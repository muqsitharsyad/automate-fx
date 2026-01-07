"""
Market Monitor Module - Continuous real-time market monitoring
"""
import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from loguru import logger

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from ..config import get_settings, TRADING_PAIRS, TIMEFRAMES, PRIMARY_TIMEFRAME, SIGNAL_TIMEFRAMES, DATA_DIR
from ..schemas import Signal, SignalSide, MonitorStatus
from ..signals.generator import signal_generator
from ..notifications.telegram import telegram_notifier, send_signal_notification
from ..data.fetcher import data_fetcher
from ..trading import mt5_trader


# File path for persisting active signals
ACTIVE_SIGNALS_FILE = DATA_DIR / "active_signals.json"


class MarketMonitor:
    """Real-time market monitoring and signal generation"""
    
    def __init__(self):
        self.settings = get_settings()
        self.scheduler: Optional[AsyncIOScheduler] = None
        self.is_running = False
        self.started_at: Optional[datetime] = None
        self.last_check: Optional[datetime] = None
        self.signals_sent_today = 0
        self.last_signals: Dict[str, Signal] = {}
        self._signal_cooldown: Dict[str, datetime] = {}
        self._daily_reset_date: Optional[datetime] = None
        
        # Load persisted signals on init
        self._load_active_signals()
    
    def _load_active_signals(self):
        """Load active signals from disk on startup"""
        if not ACTIVE_SIGNALS_FILE.exists():
            logger.debug("No active signals file found")
            return
        
        try:
            with open(ACTIVE_SIGNALS_FILE, 'r') as f:
                data = json.load(f)
            
            now = datetime.now()
            loaded_count = 0
            expired_count = 0
            
            for key, signal_data in data.items():
                # Parse valid_until
                valid_until_str = signal_data.get('valid_until')
                if valid_until_str:
                    valid_until = datetime.fromisoformat(valid_until_str)
                    
                    # Skip expired signals
                    if now >= valid_until:
                        expired_count += 1
                        continue
                    
                    # Reconstruct Signal object
                    signal_data['valid_until'] = valid_until
                    signal_data['created_at'] = datetime.fromisoformat(signal_data.get('created_at', now.isoformat()))
                    signal_data['side'] = SignalSide(signal_data['side'])
                    
                    # Handle market_health if present
                    if 'market_health' in signal_data and signal_data['market_health']:
                        from ..schemas import MarketHealth
                        signal_data['market_health'] = MarketHealth(**signal_data['market_health'])
                    
                    # Handle confidence_level enum
                    if 'confidence_level' in signal_data:
                        from ..schemas import ConfidenceLevel
                        signal_data['confidence_level'] = ConfidenceLevel(signal_data['confidence_level'])
                    
                    signal = Signal(**signal_data)
                    self.last_signals[key] = signal
                    
                    # Set cooldown for restored signals to prevent re-sending
                    pair, tf = key.split('_', 1)
                    self._set_signal_cooldown(pair, tf)
                    
                    loaded_count += 1
            
            if loaded_count > 0:
                logger.info(f"Loaded {loaded_count} active signals from disk (expired: {expired_count})")
                
                # Count signals sent today from loaded signals
                today = now.date()
                signals_today = sum(
                    1 for s in self.last_signals.values() 
                    if s.notified and s.created_at.date() == today
                )
                self.signals_sent_today = signals_today
                # Set daily reset date so _reset_daily_counter doesn't reset our restored counter
                self._daily_reset_date = today
                if signals_today > 0:
                    logger.info(f"Restored signals_sent_today counter: {signals_today}")
            
            # Clean up expired signals from file
            if expired_count > 0:
                self._save_active_signals()
                
        except Exception as e:
            logger.error(f"Error loading active signals: {e}")
    
    def _save_active_signals(self):
        """Save active (notified & valid) signals to disk"""
        try:
            now = datetime.now()
            signals_to_save = {}
            
            for key, signal in self.last_signals.items():
                # Only save notified signals that are still valid
                if (signal.notified 
                    and signal.side not in [SignalSide.NONE, SignalSide.WAIT]
                    and signal.valid_until is not None 
                    and now < signal.valid_until):
                    
                    # Convert to dict for JSON serialization
                    signal_dict = signal.model_dump()
                    signal_dict['side'] = signal.side.value
                    signal_dict['confidence_level'] = signal.confidence_level.value
                    signal_dict['valid_until'] = signal.valid_until.isoformat()
                    signal_dict['created_at'] = signal.created_at.isoformat()
                    
                    # Handle market_health
                    if signal.market_health:
                        signal_dict['market_health'] = signal.market_health.model_dump()
                    
                    signals_to_save[key] = signal_dict
            
            with open(ACTIVE_SIGNALS_FILE, 'w') as f:
                json.dump(signals_to_save, f, indent=2, default=str)
            
            logger.debug(f"Saved {len(signals_to_save)} active signals to disk")
            
        except Exception as e:
            logger.error(f"Error saving active signals: {e}")
    
    def _reset_daily_counter(self):
        """Reset daily signal counter"""
        today = datetime.now().date()
        if self._daily_reset_date != today:
            self.signals_sent_today = 0
            self._daily_reset_date = today
    
    def _is_signal_cooldown(self, pair: str, timeframe: str, new_side: SignalSide) -> bool:
        """Check if signal is in cooldown period based on validity time
        
        Cooldown applies only if:
        - There's an existing notified signal that's still valid
        - AND the new signal is the SAME direction as the existing one
        
        If the signal direction changes (e.g., SHORT -> LONG), no cooldown applies.
        """
        key = f"{pair}_{timeframe}"
        
        # Check if there's an existing valid signal for this pair/timeframe
        if key in self.last_signals:
            existing = self.last_signals[key]
            # If existing signal was notified and still valid
            if (existing.notified 
                and existing.side not in [SignalSide.NONE, SignalSide.WAIT]
                and existing.valid_until 
                and datetime.now() < existing.valid_until):
                # Only cooldown if SAME direction
                if existing.side == new_side:
                    return True
                else:
                    # Different direction - no cooldown, new signal should be sent
                    logger.info(f"Signal direction changed: {existing.side.value} -> {new_side.value} for {pair} {timeframe}")
                    return False
        
        return False
    
    def _set_signal_cooldown(self, pair: str, timeframe: str):
        """Set cooldown for a signal - now handled by validity time"""
        # Cooldown is now based on signal's valid_until, no need to track separately
        pass
    
    def _should_send_signal(self, signal: Signal) -> bool:
        """Determine if signal should be sent to Telegram"""
        # Check daily limit
        self._reset_daily_counter()
        if self.signals_sent_today >= self.settings.MAX_SIGNALS_PER_DAY:
            logger.debug("Daily signal limit reached")
            return False
        
        # Check signal quality
        if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
            return False
        
        if signal.confidence < self.settings.MIN_CONFIDENCE:
            logger.debug(f"Signal confidence {signal.confidence:.2%} below minimum {self.settings.MIN_CONFIDENCE:.2%}")
            return False
        
        # Check market health
        if signal.market_health and signal.market_health.score < 50:
            logger.debug(f"Market health score {signal.market_health.score} below 50 for {signal.pair}")
            return False
        
        # Check cooldown (only applies if same signal direction)
        if self._is_signal_cooldown(signal.pair, signal.timeframe, signal.side):
            logger.debug(f"Signal in cooldown: {signal.pair} {signal.timeframe}")
            return False
        
        logger.info(f"✅ Signal approved for sending: {signal.pair} {signal.timeframe} {signal.side.value} ({signal.confidence:.2%})")
        return True
    
    async def _analyze_pair(self, pair: str, timeframe: str = None):
        """Analyze a single pair and send notification if appropriate"""
        tf = timeframe or PRIMARY_TIMEFRAME
        
        try:
            signal = signal_generator.generate_signal(pair, tf)
            
            if signal is None:
                return
            
            key = f"{pair}_{tf}"
            
            # Check if there's an existing valid signal that was notified
            existing_signal = self.last_signals.get(key)
            existing_still_valid = (
                existing_signal is not None 
                and existing_signal.notified 
                and existing_signal.side not in [SignalSide.NONE, SignalSide.WAIT]
                and existing_signal.valid_until is not None 
                and datetime.now() < existing_signal.valid_until
            )
            
            # Determine if we should update last_signals
            should_update = False
            
            if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
                # New signal is not actionable
                if not existing_still_valid:
                    # No valid existing signal, update with the new non-actionable signal
                    should_update = True
                # else: Keep existing valid signal, don't overwrite
            else:
                # New signal is actionable (LONG or SHORT)
                if existing_still_valid and existing_signal.side == signal.side:
                    # Same direction as existing valid signal - don't overwrite (cooldown)
                    should_update = False
                else:
                    # Different direction OR no valid existing signal
                    should_update = True
            
            if should_update:
                self.last_signals[key] = signal
            
            # Check if we should send notification
            if self._should_send_signal(signal):
                sent = await send_signal_notification(signal)
                
                if sent:
                    signal.notified = True
                    self.last_signals[key] = signal  # Update with notified status
                    self.signals_sent_today += 1
                    logger.info(f"Signal sent: {pair} {signal.side.value} ({signal.confidence:.2%})")
                    
                    # Persist active signals to disk
                    self._save_active_signals()
                    
                    # Execute MT5 auto trade if enabled
                    if self.settings.MT5_AUTO_TRADE:
                        try:
                            trade_result = await mt5_trader.execute_signal(signal)
                            if trade_result.get('success'):
                                logger.info(f"🤖 MT5 Auto trade executed: {signal.pair} {signal.side.value} - Ticket: {trade_result.get('ticket')}")
                            else:
                                logger.warning(f"MT5 trade failed: {trade_result.get('error')}")
                        except Exception as e:
                            logger.error(f"MT5 auto trade error: {e}")
        
        except Exception as e:
            logger.error(f"Error analyzing {pair}: {e}")
    
    async def _monitoring_loop(self):
        """Main monitoring loop - runs periodically"""
        self.last_check = datetime.now()
        logger.info("Running monitoring cycle...")
        
        # Analyze all pairs across all signal timeframes
        tasks = []
        for pair in TRADING_PAIRS:
            for timeframe in SIGNAL_TIMEFRAMES:
                tasks.append(self._analyze_pair(pair, timeframe))
        
        await asyncio.gather(*tasks, return_exceptions=True)
        
        logger.info(f"Monitoring cycle complete. Signals today: {self.signals_sent_today}")
    
    async def _retrain_models(self):
        """Periodic model retraining"""
        logger.info("Starting scheduled model retraining...")
        
        from ..ml.trainer import train_model
        
        retrained_count = 0
        for pair in TRADING_PAIRS:
            for timeframe in SIGNAL_TIMEFRAMES:
                try:
                    df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=self.settings.LOOKBACK_BARS)
                    if not df.empty:
                        result = train_model(df, pair, timeframe)
                        if 'error' not in result:
                            retrained_count += 1
                except Exception as e:
                    logger.error(f"Error retraining {pair} {timeframe}: {e}")
        
        logger.info(f"Model retraining complete. Retrained {retrained_count} models")
    
    async def _check_and_retrain_outdated_models(self):
        """Check for outdated models and retrain them - runs periodically"""
        from ..ml.trainer import get_outdated_models, train_model
        
        logger.info(f"Checking for outdated models (max age: {self.settings.RETRAIN_INTERVAL_HOURS}h)...")
        outdated = get_outdated_models(self.settings.RETRAIN_INTERVAL_HOURS)
        
        if not outdated:
            logger.info("All models are up-to-date")
            return
        
        logger.info(f"Found {len(outdated)} outdated models, retraining...")
        
        for model_info in outdated:
            pair = model_info['pair']
            timeframe = model_info['timeframe']
            age = model_info['age_hours']
            
            if age is not None:
                logger.info(f"Retraining {pair} {timeframe} (age: {age:.1f} hours)")
            else:
                logger.info(f"Training {pair} {timeframe} (no existing model)")
            
            try:
                df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=self.settings.LOOKBACK_BARS)
                if not df.empty:
                    result = train_model(df, pair, timeframe)
                    if 'error' in result:
                        logger.warning(f"Failed to train {pair} {timeframe}: {result['error']}")
                else:
                    logger.warning(f"No data available for {pair} {timeframe}")
            except Exception as e:
                logger.error(f"Error retraining {pair} {timeframe}: {e}")
        
        logger.info("Outdated model retraining complete")
    
    async def start(self):
        """Start the market monitor"""
        if self.is_running:
            logger.warning("Monitor already running")
            return
        
        logger.info("Starting Market Monitor...")
        
        # Initialize Telegram
        await telegram_notifier.connect()
        
        # Send startup message
        if telegram_notifier._connected:
            await telegram_notifier.send_startup_message()
        
        # Initialize MT5 if auto-trading is enabled
        if self.settings.MT5_AUTO_TRADE:
            mt5_connected = await mt5_trader.connect()
            if mt5_connected:
                logger.info("🤖 MT5 Auto Trading enabled and connected")
            else:
                logger.warning("⚠️ MT5 Auto Trading enabled but connection failed")
        
        # Create scheduler
        self.scheduler = AsyncIOScheduler()
        
        # Add monitoring job
        self.scheduler.add_job(
            self._monitoring_loop,
            IntervalTrigger(seconds=self.settings.MONITOR_INTERVAL_SECONDS),
            id='monitor_markets',
            name='Market Monitoring',
            replace_existing=True
        )
        
        # Add retraining job - check every hour for outdated models
        # This ensures models get retrained even after app restart
        self.scheduler.add_job(
            self._check_and_retrain_outdated_models,
            IntervalTrigger(hours=1),  # Check every hour
            id='retrain_models',
            name='Model Retraining Check',
            replace_existing=True
        )
        
        # Schedule retraining check after initial monitoring (30 seconds delay)
        self.scheduler.add_job(
            self._check_and_retrain_outdated_models,
            'date',  # One-time job
            run_date=datetime.now() + timedelta(seconds=30),
            id='retrain_models_startup',
            name='Startup Model Retraining Check',
            replace_existing=True
        )
        
        self.scheduler.start()
        self.is_running = True
        self.started_at = datetime.now()
        
        # Run initial analysis
        await self._monitoring_loop()
        
        logger.info(f"Market Monitor started. Interval: {self.settings.MONITOR_INTERVAL_SECONDS}s")
    
    async def stop(self):
        """Stop the market monitor"""
        if not self.is_running:
            logger.warning("Monitor not running")
            return
        
        logger.info("Stopping Market Monitor...")
        
        if self.scheduler:
            self.scheduler.shutdown(wait=False)
            self.scheduler = None
        
        # Disconnect MT5 if connected
        if self.settings.MT5_AUTO_TRADE:
            mt5_trader.disconnect()
            logger.info("MT5 disconnected")
        
        self.is_running = False
        logger.info("Market Monitor stopped")
    
    def get_status(self) -> MonitorStatus:
        """Get current monitor status"""
        next_check = None
        if self.scheduler and self.is_running:
            job = self.scheduler.get_job('monitor_markets')
            if job:
                next_check = job.next_run_time
        
        # Count currently active (valid & actionable) signals
        now = datetime.now()
        active_count = sum(
            1 for s in self.last_signals.values()
            if s.side not in [SignalSide.NONE, SignalSide.WAIT]
            and s.valid_until and now < s.valid_until
        )
        
        return MonitorStatus(
            is_running=self.is_running,
            started_at=self.started_at,
            last_check=self.last_check,
            signals_sent_today=self.signals_sent_today,
            active_signals_count=active_count,
            next_check=next_check
        )
    
    def get_last_signals(self) -> Dict[str, Signal]:
        """Get last signals for all pairs"""
        return self.last_signals.copy()
    
    async def analyze_now(self, pair: str = None) -> Dict[str, Signal]:
        """Manually trigger analysis"""
        pairs = [pair] if pair else TRADING_PAIRS
        
        for p in pairs:
            await self._analyze_pair(p, PRIMARY_TIMEFRAME)
        
        return {k: v for k, v in self.last_signals.items() if pair is None or k.startswith(pair)}


# Global instance
market_monitor = MarketMonitor()
