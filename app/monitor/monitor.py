"""
Market Monitor Module - Continuous real-time market monitoring
"""
import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone
from collections import Counter
import pandas as pd
from loguru import logger

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.cron import CronTrigger

from ..config import (
    get_settings,
    get_balance_scaled_safety_limits,
    get_dynamic_daily_profit_target,
    get_effective_disabled_trade_universe,
    TRADING_PAIRS,
    TIMEFRAMES,
    PRIMARY_TIMEFRAME,
    SIGNAL_TIMEFRAMES,
    DATA_DIR,
    CORRELATED_PAIRS,
)
from ..schemas import Signal, SignalSide, MonitorStatus
from ..signals.generator import signal_generator
from ..notifications.telegram import telegram_notifier, send_signal_notification
from ..data.fetcher import data_fetcher, broker_frame_matches
from ..trade_evidence import account_scope
from ..trading import mt5_trader
from ..config import HISTORY_DIR
from ..monitor.live_performance import get_blacklisted_pairs, evaluate_pair_blacklist, get_blacklist_info
from ..monitor.pair_timeframe_score import (
    evaluate_pair_timeframe_scores,
    should_block_pair_timeframe,
)
from .decisions import DecisionScan


# File path for persisting active signals
ACTIVE_SIGNALS_FILE = DATA_DIR / "active_signals.json"
TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"
SIGNAL_HISTORY_FILE = HISTORY_DIR / "signal_history.json"


def _is_expired(dt: Optional[datetime]) -> bool:
    if dt is None:
        return False
    if dt.tzinfo is not None:
        from datetime import timezone
        return datetime.now(timezone.utc) >= dt.astimezone(timezone.utc)
    return datetime.now() >= dt


def _is_still_valid(dt: Optional[datetime]) -> bool:
    if dt is None:
        return False
    return not _is_expired(dt)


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
        self._needs_background_retrain = False  # Flag for background retrain
        self._weekend_skipped_retrain = False  # Flag: retrain skipped during weekend
        self._was_market_closed = False  # Track market state for transition detection
        self._cloud_training_in_progress = False
        self._signal_executor: Optional[ThreadPoolExecutor] = None
        self._last_mt5_reconnect_attempt: Optional[datetime] = None
        self._mt5_disconnected_since: Optional[datetime] = None
        self._mt5_last_alert_at: Optional[datetime] = None
        self._mt5_alert_active: bool = False
        self._ai_consecutive_failures: int = 0
        self._ai_last_alert_at: Optional[datetime] = None

        # Consecutive loss tracking
        self._consecutive_losses = 0
        self._last_loss_check_time: Optional[datetime] = None
        self._trading_blocked_until: Optional[datetime] = None

        # Per-pair-TF post-loss cooldown tracking
        # Key: f"{pair}_{tf}" -> {'time': datetime, 'side': SignalSide}
        # Used by _check_post_loss_cooldown() to block same-direction re-entries
        # and gate high-confidence reversal plays.
        self._last_sl_loss: Dict[str, Dict[str, Any]] = {}
        # Per-pair UTC-day SL loss timestamps for MAX_DAILY_SL_PER_PAIR hard cap
        self._daily_pair_sl_losses: Dict[str, List[datetime]] = {}

        # Load persisted signals on init
        self._load_active_signals()

        # Initialize consecutive loss count from trade history
        self._init_consecutive_loss_count()

    def _get_signal_executor(self) -> ThreadPoolExecutor:
        if self._signal_executor is None:
            workers = max(1, int(getattr(self.settings, "SIGNAL_WORKER_THREADS", 2)))
            self._signal_executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="signal-worker")
            logger.info(f"Signal generation executor started with {workers} worker(s)")
        return self._signal_executor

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

                    # Only set cooldown for signals that were actually traded
                    # Signals that were notified but trade failed should be retried
                    pair, tf = key.split('_', 1)
                    if signal.traded:
                        self._set_signal_cooldown(pair, tf)
                    else:
                        logger.info(f"📋 Restored untraded signal: {key} - will retry trade")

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

    def _init_consecutive_loss_count(self):
        """Initialize consecutive loss count from recent trade history"""
        try:
            if not TRADE_HISTORY_FILE.exists():
                self._consecutive_losses = 0
                return

            with open(TRADE_HISTORY_FILE, 'r', encoding='utf-8-sig') as f:
                trades = json.load(f)

            from ..trade_evidence import parse_time, scope_closed_trades
            trades = scope_closed_trades(trades, self.settings)

            if not trades:
                self._consecutive_losses = 0
                return

            # Sort by closed_at descending (most recent first)
            trades_with_dates = []
            for t in trades:
                closed_at = t.get('closed_at')
                if closed_at:
                    try:
                        dt = parse_time(closed_at)
                        trades_with_dates.append((dt, t))
                    except:
                        pass

            trades_with_dates.sort(key=lambda x: x[0], reverse=True)

            # Seed daily per-pair SL loss cap from today's UTC SL losses
            today_utc = datetime.now(timezone.utc).date()
            seeded_daily: Dict[str, List[datetime]] = {}
            for dt, trade in trades_with_dates:
                try:
                    dt_utc = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                    profit = float(trade.get('total_profit', 0))
                    pair = trade.get('pair')
                    close_reason = str(trade.get('close_reason') or '').upper()
                    if dt_utc.date() == today_utc and profit < 0 and close_reason == "SL" and pair:
                        seeded_daily.setdefault(pair, []).append(dt_utc)
                except Exception:
                    continue
            self._daily_pair_sl_losses = seeded_daily

            # Count consecutive losses from most recent trades
            consecutive = 0
            for dt, trade in trades_with_dates:
                profit = float(trade['total_profit'])

                # A locked profitable stop or net breakeven is not a loss.
                if profit < 0:
                    consecutive += 1
                else:
                    break  # First win breaks the streak

            self._consecutive_losses = consecutive
            logger.info(f"📊 Consecutive losses initialized: {consecutive}")

        except Exception as e:
            logger.error(f"Error initializing consecutive loss count: {e}")
            self._consecutive_losses = 0

    def _update_consecutive_loss_count(self, is_loss: bool, trade_info: Optional[Dict] = None):
        """Update consecutive loss counter after a trade closes.

        Also records per-pair-TF SL loss for conditional cooldown logic.
        """
        if is_loss:
            self._consecutive_losses += 1
            logger.warning(f"📉 Consecutive loss count: {self._consecutive_losses}")

            # Record per-pair-TF SL loss for cooldown and daily per-pair cap
            if trade_info:
                pair = trade_info.get('pair')
                tf = trade_info.get('timeframe')
                side_str = trade_info.get('side', '').lower()
                if pair:
                    now_utc = datetime.now(timezone.utc)
                    today_utc = now_utc.date()
                    recent = [
                        t for t in self._daily_pair_sl_losses.get(pair, [])
                        if (t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)).date() == today_utc
                    ]
                    recent.append(now_utc)
                    self._daily_pair_sl_losses[pair] = recent
                if pair and tf:
                    side = SignalSide.LONG if side_str in ('long', 'buy') else SignalSide.SHORT
                    key = f"{pair}_{tf}"
                    self._last_sl_loss[key] = {
                        'time': datetime.now(),
                        'side': side,
                    }
                    logger.info(f"🕒 Post-loss cooldown armed for {key} ({side.value}) - strict re-entry rules apply")

            # Check if we hit the limit
            max_consecutive = getattr(self.settings, 'MAX_CONSECUTIVE_LOSSES', 3)
            if self._consecutive_losses >= max_consecutive:
                cooldown_hours = getattr(self.settings, 'CONSECUTIVE_LOSS_COOLDOWN_HOURS', 4)
                self._trading_blocked_until = datetime.now() + timedelta(hours=cooldown_hours)
                logger.warning(f"🚫 Trading BLOCKED until {self._trading_blocked_until} ({self._consecutive_losses} consecutive losses)")
        else:
            if self._consecutive_losses > 0:
                logger.info(f"📈 Win! Resetting consecutive loss count (was {self._consecutive_losses})")
            self._consecutive_losses = 0
            self._trading_blocked_until = None

    def _is_trading_blocked_by_consecutive_losses(self) -> bool:
        """Check if trading is blocked due to consecutive losses"""
        if self._trading_blocked_until is None:
            return False

        if datetime.now() >= self._trading_blocked_until:
            logger.info(f"✅ Consecutive loss cooldown expired - trading allowed")
            self._trading_blocked_until = None
            return False

        remaining = self._trading_blocked_until - datetime.now()
        logger.warning(f"🚫 Trading blocked for {remaining.seconds // 60} more minutes (consecutive losses)")
        return True

    def get_consecutive_losses_info(self) -> Dict[str, Any]:
        """Get information about consecutive loss status"""
        max_consecutive = getattr(self.settings, 'MAX_CONSECUTIVE_LOSSES', 3)
        cooldown_hours = getattr(self.settings, 'CONSECUTIVE_LOSS_COOLDOWN_HOURS', 4)

        return {
            'consecutive_losses': self._consecutive_losses,
            'max_allowed': max_consecutive,
            'is_blocked': self._is_trading_blocked_by_consecutive_losses(),
            'blocked_until': self._trading_blocked_until.isoformat() if self._trading_blocked_until else None,
            'cooldown_hours': cooldown_hours
        }

    async def _retry_untraded_signals(self):
        """Retry trades for signals that were notified but trade failed

        This handles cases where:
        - Signal was sent to Telegram
        - MT5 trade failed (invalid stops, connection issues, etc.)
        - App was restarted

        Only retries if:
        - Signal is still valid (not expired)
        - Signal was notified but not traded
        - No existing position for the symbol
        """
        if not self.settings.MT5_AUTO_TRADE or not mt5_trader.connected:
            return

        now = datetime.now()
        retry_count = 0
        success_count = 0

        for key, signal in self.last_signals.items():
            # Skip if already traded or not notified
            if signal.traded or not signal.notified:
                continue

            # Skip if expired
            if _is_expired(signal.valid_until):
                continue

            # Skip non-actionable signals
            if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
                continue

            # Skip if signal is too old (created more than max_age ago)
            # Stale signals are dangerous - price has moved since generation
            signal_age_minutes = 0
            if hasattr(signal, 'created_at') and signal.created_at:
                created = signal.created_at if isinstance(signal.created_at, datetime) else datetime.fromisoformat(str(signal.created_at))
                if created.tzinfo is not None:
                    from datetime import timezone
                    signal_age_minutes = (datetime.now(timezone.utc) - created.astimezone(timezone.utc)).total_seconds() / 60
                else:
                    signal_age_minutes = (datetime.now() - created).total_seconds() / 60
                # Max retry age per timeframe
                max_retry_age = {'H1': 30, 'H4': 60, 'D1': 120}.get(
                    getattr(signal, 'timeframe', 'H1'), 45)
                if signal_age_minutes > max_retry_age:
                    logger.warning(f"⏭️ Skip retry {key}: signal too old ({signal_age_minutes:.0f}min > {max_retry_age}min)")
                    continue

            # Skip during early Monday open (first 2 hours) - spreads are wide
            from datetime import timezone
            now_utc = datetime.now(timezone.utc)
            if now_utc.weekday() == 0 and now_utc.hour < 1:  # Monday before 01:00 UTC
                logger.warning(f"⏭️ Skip retry {key}: Monday open - spreads may be wide")
                continue
            if now_utc.weekday() == 6 and now_utc.hour >= 22:  # Sunday after 22:00 UTC (just opened)
                logger.warning(f"⏭️ Skip retry {key}: Market just opened - spreads may be wide")
                continue

            # Check if there's already an open position (anti-hedge)
            existing = mt5_trader.get_existing_position_for_symbol(signal.pair)
            if existing:
                logger.info(f"⏭️ Skip retry {key}: position already exists")
                continue

            if not self._should_send_signal(signal):
                continue

            permitted, gate_reason, review = await self._gate_signal_with_ai(signal)
            if not permitted:
                logger.info(f"⏭️ Skip retry {key}: AI review gate ({gate_reason})")
                self._record_decision(signal.pair, getattr(signal, "timeframe", "H1"), "rejected", gate_reason)
                continue

            retry_count += 1
            logger.info(f"🔄 Retrying trade for {key} (notified but not traded)")

            try:
                trade_result = await mt5_trader.execute_signal(signal)
                if trade_result.get('success'):
                    signal.traded = True
                    signal.trade_ticket = trade_result.get('ticket')
                    self.last_signals[key] = signal
                    self._set_signal_cooldown(signal.pair, signal.timeframe)
                    success_count += 1
                    logger.info(f"✅ Retry successful: {key} - Ticket: {trade_result.get('ticket')}")
                    # Update signal_history.json to reflect trade execution
                    self._update_signal_history_traded(signal, trade_result.get('ticket'))
                else:
                    error_msg = trade_result.get('error', 'Unknown error')
                    # If signal is stale (price moved too much), mark as expired
                    if 'STALE' in error_msg or 'Invalid stops' in error_msg:
                        logger.warning(f"🚫 Signal {key} is STALE - marking as expired")
                        signal.valid_until = now  # Expire immediately
                        self.last_signals[key] = signal
                    else:
                        logger.warning(f"❌ Retry failed: {key} - {error_msg}")
            except Exception as e:
                logger.error(f"Retry error for {key}: {e}")

        # Save updated signals with traded status
        if success_count > 0:
            self._save_active_signals()
            logger.info(f"📊 Retry complete: {success_count}/{retry_count} trades executed")
        elif retry_count > 0:
            logger.warning(f"⚠️ No trades executed from {retry_count} retries")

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

    def _save_signal_history(self, signal: Signal, traded: bool = False, trade_ticket: int = None,
                              skip_reason: Optional[str] = None):
        """Save signal to persistent history file for dashboard display.

        Args:
            signal: The signal generated.
            traded: Whether MT5 actually executed the trade.
            trade_ticket: MT5 ticket if traded.
            skip_reason: Human-readable reason why trade was NOT executed (when traded=False).
                         Examples: 'existing position on GBPJPY (buy)', 'MT5 disabled',
                         'duplicate signal', 'anti-hedge protection'.
        """
        try:
            history = []
            if SIGNAL_HISTORY_FILE.exists():
                try:
                    with open(SIGNAL_HISTORY_FILE, 'r') as f:
                        history = json.load(f)
                except Exception:
                    pass

            entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "pair": signal.pair,
                "timeframe": signal.timeframe,
                "side": signal.side.value,
                "confidence": round(signal.confidence * 100, 2),
                "confidence_level": signal.confidence_level.value if signal.confidence_level else "unknown",
                "entry_price": signal.entry_price,
                "stop_loss": signal.stop_loss,
                "take_profit_1": signal.take_profit_1,
                "risk_reward_ratio": signal.risk_reward_ratio,
                "trade_executed": traded,
                "trade_ticket": trade_ticket,
                "skip_reason": skip_reason if not traded else None,
                "is_probationary": getattr(signal, 'is_probationary', False),
                "live_perf_multiplier": getattr(signal, 'live_perf_multiplier', 1.0),
                "strategy_mode": getattr(signal, 'strategy_mode', None),
                "ai_review": getattr(signal, 'ai_review', None),
                "status": "traded" if traded else ("skipped" if skip_reason else "sent")
            }

            history.append(entry)

            # Keep last 200 signals
            if len(history) > 200:
                history = history[-200:]

            with open(SIGNAL_HISTORY_FILE, 'w') as f:
                json.dump(history, f, indent=2, default=str)

        except Exception as e:
            logger.error(f"Error saving signal history: {e}")

    def _update_signal_history_traded(self, signal: Signal, trade_ticket: int):
        """Update an existing signal in signal_history.json to mark it as traded"""
        try:
            if not SIGNAL_HISTORY_FILE.exists():
                return

            with open(SIGNAL_HISTORY_FILE, 'r') as f:
                history = json.load(f)

            # Find matching signal by pair + timeframe (most recent untraded)
            updated = False
            for entry in reversed(history):
                if (entry.get("pair") == signal.pair and
                    entry.get("timeframe") == signal.timeframe and
                    not entry.get("trade_executed")):
                    entry["trade_executed"] = True
                    entry["trade_ticket"] = trade_ticket
                    entry["status"] = "traded"
                    entry["skip_reason"] = None
                    updated = True
                    break

            if updated:
                with open(SIGNAL_HISTORY_FILE, 'w') as f:
                    json.dump(history, f, indent=2, default=str)
                logger.info(f"📝 Updated signal history: {signal.pair} {signal.timeframe} → traded (ticket: {trade_ticket})")
        except Exception as e:
            logger.error(f"Error updating signal history: {e}")

    def _reset_daily_counter(self):
        """Reset daily signal counter"""
        today = datetime.now().date()
        if self._daily_reset_date != today:
            self.signals_sent_today = 0
            self._daily_reset_date = today

    def _get_strategy_mode(self) -> str:
        """Get current strategy mode based on TP_STRATEGY and account balance

        Returns: 'AGGRESSIVE', 'HYBRID', or 'PRO_TRADER'
        """
        tp_strategy = getattr(self.settings, 'TP_STRATEGY', 'CONSERVATIVE').upper()

        if tp_strategy == 'AUTO':
            account_size = self.settings.ACCOUNT_SIZE
            aggressive_threshold = getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500)
            pro_trader_threshold = getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000)

            if account_size < aggressive_threshold:
                return 'AGGRESSIVE'
            elif account_size >= pro_trader_threshold:
                return 'PRO_TRADER'
            else:
                return 'HYBRID'
        elif tp_strategy == 'HYBRID':
            return 'HYBRID'
        elif tp_strategy == 'AGGRESSIVE':
            return 'AGGRESSIVE'
        else:
            return 'PRO_TRADER'

    def _get_effective_limits(self) -> dict:
        """Get effective risk limits based on strategy mode

        AGGRESSIVE mode (< $500): More trades, faster compounding
        HYBRID mode ($500-$1000): Balanced approach
        PRO_TRADER mode (> $1000): Conservative, protect capital

        Returns dict with effective values for:
        - max_signals_per_day
        - max_open_positions
        - max_daily_risk_percent
        """
        strategy_mode = self._get_strategy_mode()

        # Base values from settings
        base_signals = self.settings.MAX_SIGNALS_PER_DAY
        base_positions = self.settings.MAX_OPEN_POSITIONS
        base_risk = self.settings.MAX_DAILY_RISK_PERCENT

        if strategy_mode == 'AGGRESSIVE':
            # AGGRESSIVE: More trades to compound faster
            # Small account needs volume - tight SL keeps risk per trade low
            limits = {
                'max_signals_per_day': max(base_signals, 20),      # At least 20 signals
                'max_open_positions': max(base_positions, 6),       # At least 6 positions
                'max_daily_risk_percent': max(base_risk, 12.0),     # At least 12% daily risk
                'strategy_mode': 'AGGRESSIVE'
            }
        elif strategy_mode == 'HYBRID':
            # HYBRID: Balanced limits
            limits = {
                'max_signals_per_day': max(base_signals, 12),       # At least 12 signals
                'max_open_positions': max(base_positions, 4),        # At least 4 positions
                'max_daily_risk_percent': max(base_risk, 7.5),      # At least 7.5% daily risk
                'strategy_mode': 'HYBRID'
            }
        else:
            # PRO_TRADER: Conservative limits (use settings as-is or lower)
            limits = {
                'max_signals_per_day': min(base_signals, 10),       # Max 10 signals
                'max_open_positions': min(base_positions, 4),        # Max 4 positions
                'max_daily_risk_percent': min(base_risk, 5.0),      # Max 5% daily risk
                'strategy_mode': 'PRO_TRADER'
            }

        if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
            safety_limits = get_balance_scaled_safety_limits(self.settings.ACCOUNT_SIZE)
            limits['max_signals_per_day'] = min(
                limits['max_signals_per_day'],
                int(safety_limits['max_signals_per_day'])
            )
            limits['max_open_positions'] = min(
                limits['max_open_positions'],
                int(safety_limits['max_open_positions'])
            )
            limits['max_daily_risk_percent'] = min(
                limits['max_daily_risk_percent'],
                float(safety_limits['max_daily_loss_percent'])
            )
            limits['strategy_mode'] = f"{limits['strategy_mode']}_SAFE"
            limits['safety_limits'] = safety_limits

        return limits

    def _is_signal_cooldown(self, pair: str, timeframe: str, new_side: SignalSide) -> bool:
        """Check if signal is in cooldown period based on validity time and strategy

        Cooldown behavior differs by TP_STRATEGY:
        - AGGRESSIVE: Quick re-entry after trade closes
        - PRO TRADER: Wait for signal to expire (new setup required)
        - AUTO: Adapts based on balance

        Cooldown applies only if:
        - There's an existing notified signal that's still valid
        - AND the new signal is the SAME direction as the existing one
        - AND (for AGGRESSIVE) there's still an OPEN POSITION for this pair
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

                # Use helper method for strategy mode
                strategy_mode = self._get_strategy_mode()

                if strategy_mode in ['AGGRESSIVE', 'HYBRID']:
                    # AGGRESSIVE/HYBRID MODE: Quick re-entry after trade closes
                    # Check if there's still an open position for this pair
                    if mt5_trader.connected:
                        existing_position = mt5_trader.get_existing_position_for_symbol(pair)
                        if existing_position is None:
                            # No open position - trade was closed, allow re-entry!
                            logger.info(f"✅ {strategy_mode}: {pair} trade closed - allowing quick re-entry")
                            del self.last_signals[key]
                            self._save_active_signals()
                            return False
                else:
                    # PRO TRADER MODE: Wait for signal to expire (new setup required)
                    # Even if trade closed, must wait for new signal validity period
                    # This prevents over-trading and ensures fresh market analysis
                    logger.debug(f"PRO TRADER: {pair} must wait for signal to expire before re-entry")

                    # Only allow re-entry if trade closed AND direction changed
                    if mt5_trader.connected:
                        existing_position = mt5_trader.get_existing_position_for_symbol(pair)
                        if existing_position is None and existing.side != new_side:
                            # Trade closed + direction changed = new setup
                            logger.info(f"✅ PRO TRADER: {pair} trade closed + direction changed - new setup allowed")
                            del self.last_signals[key]
                            self._save_active_signals()
                            return False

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

    def _check_post_loss_cooldown(self, signal: Signal) -> Tuple[bool, str]:
        """Strict cooldown after SL hit on the same pair-TF plus daily per-pair SL cap.

        Rules (in order):
        1. Daily per-pair SL cap (MAX_DAILY_SL_PER_PAIR, default 2 per UTC day) -> BLOCK
        2. No prior SL recorded -> ALLOW (no cooldown)
        3. Cooldown window expired -> ALLOW + clean record
        4. Same direction -> ALWAYS BLOCK during cooldown window (no confidence bypass)
        5. Opposite direction (reversal) -> ALLOW only when
           confidence >= POST_LOSS_REVERSAL_MIN_CONFIDENCE (default 0.82) AND
           elapsed >= POST_LOSS_REVERSAL_MIN_MINUTES (default 30)
        6. Otherwise -> BLOCK during cooldown window

        Cooldown windows: M15=3h, M30=4h, H1=6h, H4=12h, D1=24h.
        Returns: (allowed, reason_if_blocked)
        """
        # Daily per-pair hard SL cap (UTC day boundary)
        max_daily_sl = int(getattr(self.settings, 'MAX_DAILY_SL_PER_PAIR', 2) or 0)
        if max_daily_sl > 0 and getattr(signal, 'pair', None):
            today_utc = datetime.now(timezone.utc).date()
            daily_map = getattr(self, '_daily_pair_sl_losses', {})
            todays_losses = [
                t for t in daily_map.get(signal.pair, [])
                if (t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)).date() == today_utc
            ]
            if signal.pair in daily_map:
                daily_map[signal.pair] = todays_losses
            if len(todays_losses) >= max_daily_sl:
                return (
                    False,
                    f"daily_pair_sl_cap ({signal.pair}: {len(todays_losses)}/{max_daily_sl} SL today)",
                )

        key = f"{signal.pair}_{signal.timeframe}"
        loss_record = self._last_sl_loss.get(key)
        if not loss_record:
            return True, ""

        # Cooldown windows per timeframe
        cooldown_hours = {'M15': 3, 'M30': 4, 'H1': 6, 'H4': 12, 'D1': 24}.get(signal.timeframe, 6)
        elapsed = datetime.now() - loss_record['time']
        if elapsed >= timedelta(hours=cooldown_hours):
            # Window expired -> cleanup and allow
            del self._last_sl_loss[key]
            return True, ""

        confidence = float(signal.confidence or 0)
        loss_side = loss_record['side']
        same_direction = signal.side == loss_side
        remaining = timedelta(hours=cooldown_hours) - elapsed
        remaining_str = f"{remaining.total_seconds() / 3600:.1f}h"

        # Same direction: strictly block for the full cooldown window (no bypass)
        if same_direction:
            return (
                False,
                f"post-loss cooldown ({signal.timeframe}={cooldown_hours}h, same dir {loss_side.value} blocked): "
                f"{remaining_str} remaining",
            )

        # Opposite direction (reversal): require both high confidence and minimum wait
        rev_min_conf = float(getattr(self.settings, 'POST_LOSS_REVERSAL_MIN_CONFIDENCE', 0.82))
        rev_min_minutes = int(getattr(self.settings, 'POST_LOSS_REVERSAL_MIN_MINUTES', 30))
        if confidence >= rev_min_conf and elapsed >= timedelta(minutes=rev_min_minutes):
            logger.info(
                f"✅ Post-loss reversal override: {key} conf={confidence:.2%} >= {rev_min_conf:.0%} "
                f"after {elapsed.total_seconds() / 60:.0f}m ({loss_side.value}->{signal.side.value})"
            )
            return True, ""

        return (
            False,
            f"post-loss reversal cooldown ({signal.timeframe}={cooldown_hours}h, "
            f"need conf>={rev_min_conf:.0%} & wait>={rev_min_minutes}m, got {confidence:.2%}): "
            f"{remaining_str} remaining",
        )

    def _get_open_positions_count(self) -> int:
        """Get number of currently open positions"""
        try:
            if mt5_trader.connected:
                positions = mt5_trader.get_open_positions()
                return len(positions) if positions else 0
            return 0
        except Exception as e:
            logger.error(f"Error getting open positions count: {e}")
            return 0

    def _get_daily_risk_exposure(self) -> float:
        """Calculate total risk exposure for today's trades as percentage of account

        This calculates POTENTIAL risk from open positions only (not realized losses).
        Daily risk limit prevents opening new trades if total AT-RISK capital exceeds limit.
        """
        try:
            if not mt5_trader.connected:
                return 0.0

            positions = mt5_trader.get_open_positions()
            if not positions:
                return 0.0

            account_size = self.settings.ACCOUNT_SIZE
            total_risk = 0.0

            logger.debug(f"📊 Calculating daily risk for {len(positions)} positions, account size: ${account_size}")

            for pos in positions:
                # Calculate POTENTIAL risk for each position (entry to SL)
                entry_price = pos.get('price_open', 0)
                sl = pos.get('sl', 0)
                volume = pos.get('volume', 0)
                symbol = pos.get('symbol', '').upper()

                if entry_price > 0 and sl > 0 and volume > 0:
                    # Calculate pip distance
                    distance = abs(entry_price - sl)

                    # Determine pip value based on pair
                    if 'XAU' in symbol:
                        pip_value = 0.01
                        pip_usd_per_lot = 1
                    elif 'JPY' in symbol:
                        pip_value = 0.01
                        pip_usd_per_lot = 10
                    else:
                        pip_value = 0.0001
                        pip_usd_per_lot = 10

                    pips = distance / pip_value
                    risk_usd = pips * pip_usd_per_lot * volume

                    logger.debug(f"  {symbol}: Entry={entry_price}, SL={sl}, Vol={volume}, "
                               f"Pips={pips:.1f}, Risk=${abs(risk_usd):.2f}")

                    total_risk += abs(risk_usd)  # Use absolute value

            # Convert to percentage
            risk_percent = (total_risk / account_size * 100) if account_size > 0 else 0
            logger.debug(f"💰 Total risk: ${total_risk:.2f} = {risk_percent:.2f}% of account")

            return risk_percent

        except Exception as e:
            logger.error(f"Error calculating daily risk exposure: {e}")
            return 0.0

    def _check_correlation_conflict(self, pair: str, signal_side: str = None) -> bool:
        """Check if trading this pair would conflict with existing correlated positions

        Only blocks if signal direction is SAME as existing position (double exposure).
        Opposite directions are allowed (natural hedge).
        """
        try:
            if not mt5_trader.connected:
                return False

            positions = mt5_trader.get_open_positions()
            if not positions:
                return False

            # Get correlated pairs for the signal pair
            correlated = CORRELATED_PAIRS.get(pair, [])
            if not correlated:
                return False  # No correlation conflicts

            # Check if any open position is on a correlated pair with SAME direction
            for pos in positions:
                open_pair = pos.get('symbol', '').replace('m', '').replace('.s', '').replace('pro', '').upper()

                if open_pair in correlated:
                    # Get position direction
                    pos_type = pos.get('type', '')
                    pos_direction = 'long' if pos_type in [0, 'buy', 'BUY'] else 'short'

                    # Only conflict if SAME direction (double exposure)
                    if signal_side and signal_side.lower() == pos_direction:
                        logger.info(f"⚠️ Correlation conflict: {pair} {signal_side.upper()} correlates with {open_pair} {pos_direction.upper()} (same direction)")
                        return True
                    else:
                        # Opposite direction = natural hedge, allow it
                        logger.debug(f"✅ No conflict: {pair} {signal_side.upper() if signal_side else '?'} vs {open_pair} {pos_direction.upper()} (opposite = hedge)")

            return False

        except Exception as e:
            logger.error(f"Error checking correlation conflict: {e}")
            return False

    def _is_trading_session(self, timeframe: str | None = None) -> bool:
        """Check if current time is within optimal trading session

        Returns True if:
        - Session filter is disabled, OR
        - Current UTC hour is within the allowed window for the given timeframe

        Window selection (based on 134 live trades analysis):
        - H1/H4 (and unspecified): TRADING_SESSION_START..TRADING_SESSION_END (default 7-21 UTC)
          → Skips losing hours 02-06 UTC; covers London open (07-08) and NY session (16-19)
        - D1: TRADING_SESSION_EARLY_START..TRADING_SESSION_END (default 5-21 UTC)
          → D1 signals are less time-sensitive (daily candle), so allow an earlier start

        Args:
            timeframe: Optional signal timeframe ("H1", "H4", "D1"). If None, uses
                       the standard window (backward compatible with legacy calls).
        """
        if not self.settings.ENABLE_SESSION_FILTER:
            return True

        from datetime import timezone
        now = datetime.now(timezone.utc)
        current_hour = now.hour

        # Pick start hour based on timeframe — D1 gets the early-start window.
        # Fall back to TRADING_SESSION_START for any other/unknown timeframe so
        # callers that don't pass a timeframe keep the existing behavior.
        end = self.settings.TRADING_SESSION_END
        if timeframe and timeframe.upper() == "D1":
            start = getattr(self.settings, 'TRADING_SESSION_EARLY_START',
                            self.settings.TRADING_SESSION_START)
        else:
            start = self.settings.TRADING_SESSION_START

        in_session = start <= current_hour < end

        if not in_session:
            tf_label = f" [{timeframe}]" if timeframe else ""
            logger.debug(f"⏰ Outside trading session{tf_label}: {current_hour} UTC (allowed: {start}-{end})")

        return in_session

    def _is_market_open(self) -> bool:
        """Check if forex market is open

        Forex market hours:
        - Opens: Sunday 10 PM UTC (5 PM EST)
        - Closes: Friday 10 PM UTC (5 PM EST)

        Returns False during weekend closure.
        """
        from datetime import timezone
        now = datetime.now(timezone.utc)
        weekday = now.weekday()  # 0=Monday, 6=Sunday
        hour = now.hour

        # Market is CLOSED:
        # - All day Saturday (weekday=5)
        # - Sunday before 10 PM UTC (weekday=6, hour < 22)
        # - Friday after 10 PM UTC (weekday=4, hour >= 22)

        if weekday == 5:  # Saturday - fully closed
            return False

        if weekday == 6 and hour < 22:  # Sunday before 10 PM UTC
            return False

        if weekday == 4 and hour >= 22:  # Friday after 10 PM UTC
            return False

        return True

    def _check_weekend_entry_allowed(self, timeframe: str) -> bool:
        """Check if new entries are allowed based on weekend proximity

        Blocks H4 and intraday entries on Friday afternoon to avoid weekend gap risk.
        D1 signals are allowed since they have wider SL to absorb gaps.

        Returns True if entry is allowed, False if blocked.
        """
        if not getattr(self.settings, 'ENABLE_WEEKEND_PROTECTION', True):
            return True

        from datetime import timezone
        now = datetime.now(timezone.utc)

        # Only applies on Friday (weekday=4)
        if now.weekday() != 4:
            return True

        hour = now.hour

        # D1 trades are exempt - wider SL can handle weekend gaps
        if timeframe == 'D1':
            return True

        if timeframe == 'H4':
            cutoff = getattr(self.settings, 'WEEKEND_H4_CUTOFF_HOUR', 12)
            if hour >= cutoff:
                logger.info(f"🌅 Friday {hour}:00 UTC >= H4 cutoff ({cutoff}:00) - blocking H4 entry")
                return False

        if timeframe in ('M15', 'M30', 'H1'):
            cutoff = getattr(self.settings, 'WEEKEND_H1_CUTOFF_HOUR', 18)
            if hour >= cutoff:
                logger.info(f"🌅 Friday {hour}:00 UTC >= intraday cutoff ({cutoff}:00) - blocking {timeframe} entry")
                return False

        return True

    def _check_daily_loss_limit(self) -> bool:
        """Check if daily loss limit has been reached

        Returns True if daily loss exceeds MAX_DAILY_LOSS_PERCENT.
        This prevents revenge trading and protects capital during losing streaks.
        """
        try:
            if not mt5_trader.connected:
                return False

            # Get today's closed trades P/L
            today_pnl = mt5_trader.get_today_pnl()
            account_size = self.settings.ACCOUNT_SIZE

            if today_pnl >= 0:
                return False  # No loss today

            loss_percent = abs(today_pnl) / account_size * 100
            max_loss = self.settings.MAX_DAILY_LOSS_PERCENT
            if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
                safety_limits = get_balance_scaled_safety_limits(account_size)
                max_loss = min(max_loss, float(safety_limits['max_daily_loss_percent']))

            if loss_percent >= max_loss:
                logger.warning(f"🛑 Daily loss limit reached: -{loss_percent:.2f}% (max: -{max_loss}%)")
                return True

            logger.debug(f"📉 Today's P/L: ${today_pnl:.2f} ({-loss_percent:.2f}%)")
            return False

        except Exception as e:
            logger.error(f"Error checking daily loss limit: {e}")
            return False

    def _get_daily_profit_target_state(self) -> dict:
        """Return today's realized PnL target state."""
        try:
            if not mt5_trader.connected:
                return {"reached": False, "target": 0.0, "today_pnl": 0.0, "action": "OFF"}

            target = get_dynamic_daily_profit_target(self.settings.ACCOUNT_SIZE)
            if target <= 0:
                return {"reached": False, "target": target, "today_pnl": 0.0, "action": "OFF"}

            today_pnl = mt5_trader.get_today_pnl()
            legacy_stop = bool(getattr(self.settings, 'STOP_TRADING_AFTER_DAILY_TARGET', False))
            action = "STOP" if legacy_stop else str(getattr(self.settings, 'DAILY_TARGET_ACTION', 'PROTECT')).upper()
            return {
                "reached": today_pnl >= target,
                "target": target,
                "today_pnl": today_pnl,
                "action": action,
            }
        except Exception as e:
            logger.error(f"Error checking daily profit target state: {e}")
            return {"reached": False, "target": 0.0, "today_pnl": 0.0, "action": "OFF"}

    def _check_daily_profit_target(self) -> bool:
        """Return True only when target policy requires stopping new entries."""
        state = self._get_daily_profit_target_state()
        if state["reached"] and state["action"] == "STOP":
            logger.warning(
                f"Daily profit target reached: ${state['today_pnl']:.2f} >= "
                f"${state['target']:.2f}; blocking new entries"
            )
            return True
        return False

    def _should_send_signal(self, signal: Signal) -> bool:
        """Determine if signal should be sent to Telegram

        Note: Cooldown check is handled separately in _process_signal
        Risk limits are adaptive based on strategy mode (AGGRESSIVE/HYBRID/PRO_TRADER)
        """
        # Get adaptive limits based on strategy mode
        limits = self._get_effective_limits()

        # === CHECK PAIR BLACKLIST (early filter) ===
        # Skip pairs that are consistently underperforming based on recent trade history.
        # Auto-recovery happens via periodic blacklist evaluation job.
        if getattr(self.settings, 'ENABLE_PAIR_BLACKLIST', True):
            blacklisted = get_blacklisted_pairs()
            if signal.pair.upper() in blacklisted:
                score_record = should_block_pair_timeframe(signal.pair, signal.timeframe)
                allow_override = (
                    bool(getattr(self.settings, 'BLACKLIST_ALLOW_HIGH_SCORE_OVERRIDE', True))
                    and not score_record.get("blocked")
                    and signal.confidence >= float(getattr(self.settings, 'BLACKLIST_OVERRIDE_MIN_CONFIDENCE', 0.85))
                    and float(score_record.get("score") or 0) >= float(getattr(self.settings, 'BLACKLIST_OVERRIDE_MIN_PAIR_TF_SCORE', 80.0))
                )
                if allow_override:
                    logger.warning(
                        f"{signal.pair} is pair-blacklisted but override allowed: "
                        f"confidence={signal.confidence:.2%}, pair-tf score={score_record.get('score')}"
                    )
                    blacklisted = set(blacklisted)
                    blacklisted.discard(signal.pair.upper())
            if signal.pair.upper() in blacklisted:
                logger.info(f"🚫 {signal.pair} blacklisted (underperforming) — skipping signal")
                return self._reject_signal(signal, "pair_blacklist")

        # === CHECK CONSECUTIVE LOSS PROTECTION ===
        if self._is_trading_blocked_by_consecutive_losses():
            logger.warning(f"🚫 Trading blocked due to {self._consecutive_losses} consecutive losses - skipping {signal.pair}")
            return self._reject_signal(signal, "consecutive_losses")

        # === CHECK IF POSITION ALREADY EXISTS (skip entirely if yes) ===
        from ..trading import mt5_trader
        if mt5_trader.connected and mt5_trader.has_open_position(signal.pair, signal.side.value):
            logger.debug(f"⏭️ Skipping {signal.pair} - position already exists")
            return self._reject_signal(signal, "existing_position")

        # === MARKET AND SESSION CHECKS (check first to avoid unnecessary processing) ===

        # Check if timeframe or pair is disabled for trading (explicit or small-account guard)
        disabled_universe = get_effective_disabled_trade_universe(
            getattr(self.settings, 'ACCOUNT_SIZE', None),
            settings=self.settings,
        )
        if signal.timeframe.upper() in disabled_universe["timeframes"]:
            logger.debug(f"⏭️ {signal.pair} {signal.timeframe} skipped - timeframe disabled for trading")
            return self._reject_signal(signal, "timeframe_disabled")
        if signal.pair.upper() in disabled_universe["pairs"]:
            logger.debug(f"⏭️ {signal.pair} {signal.timeframe} skipped - pair disabled for trading")
            return self._reject_signal(signal, "pair_disabled")

        # Check if market is open (not weekend)
        if not self._is_market_open():
            logger.debug(f"🌙 Market closed (weekend) - skipping signal for {signal.pair}")
            return self._reject_signal(signal, "market_closed")

        # Check if within trading session
        if not self._is_trading_session(signal.timeframe):
            logger.debug(f"⏰ Outside trading session - skipping signal for {signal.pair}")
            return self._reject_signal(signal, "outside_session")

        # Check weekend protection (no new H4/H1 entries close to weekend)
        if not self._check_weekend_entry_allowed(signal.timeframe):
            logger.info(f"🌅 Weekend protection: blocking {signal.pair} {signal.timeframe} entry (Friday cutoff)")
            return self._reject_signal(signal, "weekend_protection")

        # Check daily loss limit
        if self._check_daily_loss_limit():
            logger.warning(f"🛑 Daily loss limit reached - no more signals today")
            return self._reject_signal(signal, "daily_loss_limit")

        # Check daily profit target policy.
        target_state = self._get_daily_profit_target_state()
        if target_state["reached"] and target_state["action"] == "STOP":
            logger.warning("Daily profit target reached - no more new signals today")
            return self._reject_signal(signal, "daily_target_stop")

        # Check pair-timeframe operational score
        if getattr(self.settings, 'ENABLE_PAIR_TIMEFRAME_SCORING', True):
            score_record = should_block_pair_timeframe(signal.pair, signal.timeframe)
            if score_record.get("blocked"):
                logger.info(
                    f"Skipping {signal.pair} {signal.timeframe}: pair-timeframe score "
                    f"{score_record.get('score')} blocked ({score_record.get('reason')})"
                )
                return self._reject_signal(signal, "pair_timeframe_score")

        # Check daily limit (adaptive based on strategy mode)
        self._reset_daily_counter()
        max_signals = limits['max_signals_per_day']
        if self.signals_sent_today >= max_signals:
            logger.debug(f"Daily signal limit reached ({self.signals_sent_today}/{max_signals}) [{limits['strategy_mode']}]")
            return self._reject_signal(signal, "daily_signal_limit")

        # Check signal quality
        if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
            return self._reject_signal(signal, "no_direction")

        min_confidence = self.settings.MIN_CONFIDENCE
        if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
            safety_limits = get_balance_scaled_safety_limits(self.settings.ACCOUNT_SIZE)
            min_confidence = max(min_confidence, float(safety_limits['min_confidence']))
        if target_state["reached"] and target_state["action"] == "PROTECT":
            post_target_min = float(getattr(self.settings, 'POST_TARGET_MIN_CONFIDENCE', 0.80))
            min_confidence = max(min_confidence, post_target_min)
            logger.info(
                f"Daily minimum target reached (${target_state['today_pnl']:.2f}/"
                f"${target_state['target']:.2f}); profit protection requires "
                f"{min_confidence:.0%}+ confidence"
            )

        if signal.confidence < min_confidence:
            logger.debug(f"Signal confidence {signal.confidence:.2%} below minimum {min_confidence:.2%}")
            return self._reject_signal(signal, "confidence")

        # Check market health
        if signal.market_health and signal.market_health.score < 50:
            logger.debug(f"Market health score {signal.market_health.score} below 50 for {signal.pair}")
            return self._reject_signal(signal, "market_health")

        # === RISK MANAGEMENT CHECKS (adaptive based on strategy mode) ===

        # Check max open positions
        open_positions = self._get_open_positions_count()
        max_positions = limits['max_open_positions']
        if open_positions >= max_positions:
            logger.info(f"🛑 Max open positions reached ({open_positions}/{max_positions}) [{limits['strategy_mode']}]")
            return self._reject_signal(signal, "position_limit")

        # Check daily risk limit
        daily_risk = self._get_daily_risk_exposure()
        max_risk = limits['max_daily_risk_percent']
        if daily_risk >= max_risk:
            logger.info(f"🛑 Max daily risk reached ({daily_risk:.2f}%/{max_risk}%) [{limits['strategy_mode']}]")
            return self._reject_signal(signal, "portfolio_risk")

        # Check correlation conflicts (only same direction = double exposure)
        if self._check_correlation_conflict(signal.pair, signal.side.value):
            logger.info(f"🛑 Correlation conflict detected for {signal.pair} (same direction as correlated pair)")
            return self._reject_signal(signal, "correlation")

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
                and _is_still_valid(existing_signal.valid_until)
            )

            # Determine if we should update last_signals
            should_update = False
            should_retry_trade = False

            if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
                # New signal is not actionable
                if not existing_still_valid:
                    # No valid existing signal, update with the new non-actionable signal
                    should_update = True
                # else: Keep existing valid signal, don't overwrite
            else:
                # New signal is actionable (LONG or SHORT)
                if existing_still_valid and existing_signal.side == signal.side:
                    # Same direction as existing valid signal
                    if not existing_signal.traded:
                        # Notified but not traded - retry trade execution
                        should_retry_trade = True
                    # else: already traded, cooldown
                    should_update = False
                else:
                    # Different direction OR no valid existing signal
                    should_update = True

            if should_update:
                self.last_signals[key] = signal

            # Retry trade for notified-but-untraded signals
            if should_retry_trade and self.settings.MT5_AUTO_TRADE and mt5_trader.connected:
                if not self._should_send_signal(signal):
                    return
                existing_pos = mt5_trader.get_existing_position_for_symbol(signal.pair)
                if not existing_pos:
                    permitted, gate_reason, review = await self._gate_signal_with_ai(signal)
                    if not permitted:
                        logger.info(f"🛑 AI Review rejected manual retry for {signal.pair}: {gate_reason}")
                        self._record_decision(signal.pair, tf, "rejected", gate_reason)
                        return
                    logger.info(f"🔄 Retrying untraded signal: {signal.pair} {tf} {existing_signal.side.value}")
                    try:
                        signal.notified = True
                        signal.id = existing_signal.id
                        signal.valid_until = existing_signal.valid_until
                        trade_result = await mt5_trader.execute_signal(signal)
                        if trade_result.get('success'):
                            signal.traded = True
                            signal.trade_ticket = trade_result.get('ticket')
                            self.last_signals[key] = signal
                            self._save_active_signals()
                            self._update_signal_history_traded(signal, trade_result.get('ticket'))
                            logger.info(f"🤖 Retry trade executed: {signal.pair} {existing_signal.side.value} - Ticket: {trade_result.get('ticket')}")
                        else:
                            error = trade_result.get('error', 'Unknown')
                            reason = trade_result.get('reason', '')
                            logger.warning(f"Retry trade failed for {signal.pair}: {error}")
                            if 'STALE' in str(error) or 'entry_deviation' in str(reason):
                                existing_signal.valid_until = datetime.now()
                                self.last_signals[key] = existing_signal
                                self._save_active_signals()
                    except Exception as e:
                        logger.error(f"Retry trade error for {signal.pair}: {e}")
                return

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

                    # Track if trade was executed for signal history
                    traded = False
                    trade_ticket = None

                    # Execute MT5 auto trade if enabled
                    if self.settings.MT5_AUTO_TRADE:
                        permitted, gate_reason, review = await self._gate_signal_with_ai(signal)
                        if not permitted:
                            logger.info(f"🛑 AI Review rejected manual trade for {signal.pair}: {gate_reason}")
                            self._record_decision(signal.pair, tf, "rejected", gate_reason)
                        else:
                            try:
                                trade_result = await mt5_trader.execute_signal(signal)
                                if trade_result.get('success'):
                                    signal.traded = True
                                    signal.trade_ticket = trade_result.get('ticket')
                                    traded = True
                                    trade_ticket = trade_result.get('ticket')
                                    self.last_signals[key] = signal  # Update with traded status
                                    self._save_active_signals()  # Persist traded status
                                    logger.info(f"🤖 MT5 Auto trade executed: {signal.pair} {signal.side.value} - Ticket: {trade_result.get('ticket')}")
                                else:
                                    logger.warning(f"MT5 trade failed: {trade_result.get('error')}")
                            except Exception as e:
                                logger.error(f"MT5 auto trade error: {e}")

                    # Save signal to history file
                    self._save_signal_history(signal, traded=traded, trade_ticket=trade_ticket)

        except Exception as e:
            logger.error(f"Error analyzing {pair}: {e}")

    async def _notify_mt5_disconnect(
        self,
        now: datetime,
        alert_after_seconds: int,
        alert_repeat_seconds: int,
    ) -> None:
        disconnected_since = getattr(self, "_mt5_disconnected_since", None)
        if disconnected_since is None:
            self._mt5_disconnected_since = now
            return
        if (now - disconnected_since).total_seconds() < alert_after_seconds:
            return
        last_alert = getattr(self, "_mt5_last_alert_at", None)
        if last_alert is not None and (now - last_alert).total_seconds() < alert_repeat_seconds:
            return
        self._mt5_alert_active = True
        self._mt5_last_alert_at = now
        try:
            if getattr(telegram_notifier, "_connected", False):
                mins = int((now - disconnected_since).total_seconds() // 60)
                await telegram_notifier.send_system_error(
                    "MT5 Connection",
                    f"Disconnected for {mins}m; auto-reconnect failing. Check terminal64.exe on ASUS.",
                    critical=True,
                )
        except Exception as exc:
            logger.warning(f"[mt5] Telegram disconnect alert failed: {exc}")

    async def _notify_mt5_recovered(self) -> None:
        was_alert = getattr(self, "_mt5_alert_active", False)
        self._mt5_disconnected_since = None
        self._mt5_last_alert_at = None
        self._mt5_alert_active = False
        if not was_alert:
            return
        try:
            if getattr(telegram_notifier, "_connected", False):
                await telegram_notifier.send_message(
                    "✅ *MT5 Connection Recovered*\nAuto-reconnect berhasil menyambungkan kembali ke terminal MT5."
                )
        except Exception as exc:
            logger.warning(f"[mt5] Telegram recovery alert failed: {exc}")

    async def _ensure_mt5_connected(
        self,
        min_interval_seconds: int = 60,
        alert_after_seconds: int = 300,
        alert_repeat_seconds: int = 14400,
    ) -> bool:
        """Attempt throttled MT5 reconnect when auto-trading is enabled."""
        if not getattr(self.settings, "MT5_AUTO_TRADE", False):
            return False

        if mt5_trader.connected:
            if mt5_trader._account_identity():
                await self._notify_mt5_recovered()
                return True
            logger.warning("MT5 session lost or account identity unavailable; resetting connection state")
            mt5_trader.connected = False

        now = datetime.now()
        if getattr(self, "_mt5_disconnected_since", None) is None:
            self._mt5_disconnected_since = now

        last_attempt = getattr(self, "_last_mt5_reconnect_attempt", None)
        if last_attempt is not None and (now - last_attempt).total_seconds() < min_interval_seconds:
            await self._notify_mt5_disconnect(now, alert_after_seconds, alert_repeat_seconds)
            return False

        self._last_mt5_reconnect_attempt = now
        connected = await mt5_trader.connect()
        if connected:
            mt5_trader.set_trade_close_callback(
                lambda is_loss, trade_info: self._update_consecutive_loss_count(is_loss, trade_info)
            )
            logger.info("🔄 MT5 reconnected automatically")
            await self._notify_mt5_recovered()
            return True

        await self._notify_mt5_disconnect(now, alert_after_seconds, alert_repeat_seconds)
        return False

    async def _position_monitoring_loop(self):
        """Position monitoring loop - runs frequently for trailing stop, breakeven, partial close"""
        try:
            # Skip if auto trade disabled; auto-reconnect if terminal came up after API startup
            if not self.settings.MT5_AUTO_TRADE:
                return
            if not mt5_trader.connected and not await self._ensure_mt5_connected():
                return

            # Skip during weekend - market is closed, save resources
            if not self._is_market_open():
                return

            # Manage open positions (trailing stop, breakeven, partial close, trade age)
            await mt5_trader.check_and_manage_positions()

            from ..trade_evidence import account_scope
            mt5_trader._positions_snapshot = {
                "positions": mt5_trader.get_positions(),
                "timestamp": datetime.now().isoformat(),
                "scope": account_scope(self.settings),
            }

            logger.debug("Position monitoring cycle complete")

        except Exception as e:
            logger.error(f"Position monitoring error: {e}")

    async def _signal_monitoring_loop(self):
        """Signal generation loop - runs less frequently to generate new signals"""
        self._decision_scan = DecisionScan(TRADING_PAIRS, SIGNAL_TIMEFRAMES)
        try:
            self.last_check = datetime.now()
            logger.info("Running signal generation cycle...")

            # Check if market is open (skip analysis during weekend)
            if not self._is_market_open():
                from datetime import timezone
                now = datetime.now(timezone.utc)
                logger.info(f"🌙 Market closed (weekend) - {now.strftime('%A %H:%M UTC')} - skipping analysis")
                self._was_market_closed = True
                self._decision_scan.pause("market_closed")
                return

            # Check if market just opened (transition from weekend)
            if self._was_market_closed and self._weekend_skipped_retrain:
                logger.info("🌅 Market just opened after weekend! Triggering immediate model retrain check...")
                self._was_market_closed = False
                self._weekend_skipped_retrain = False
                # Run retrain in background
                asyncio.create_task(self._check_and_retrain_outdated_models())
            elif self._was_market_closed:
                self._was_market_closed = False
                logger.info("🌅 Market just opened after weekend")

            # Ensure MT5 is connected (handles boot race / LiveUpdate restarts), then sync balance
            await self._ensure_mt5_connected()
            from app.config import sync_account_size_from_mt5
            sync_account_size_from_mt5()

            # Cloud candidates are isolated until promotion. A new attempt does
            # not invalidate an active incumbent; per-model freshness, evaluation
            # and entry gates below remain authoritative during cloud training.
            if self._cloud_training_in_progress:
                logger.info("Cloud candidates training; evaluating active incumbents under unchanged gates")

            # Update drawdown / compounding tracker with latest balance
            try:
                from .drawdown_recovery import drawdown_tracker
                current_balance = float(getattr(self.settings, "ACCOUNT_SIZE", 0) or 0)
                if current_balance > 0:
                    dd_snap = drawdown_tracker.update(current_balance)
                    self._risk_multiplier = float(dd_snap.get("risk_multiplier", 1.0))
                    self._risk_bonus = float(dd_snap.get("risk_bonus", 0.0))
                else:
                    self._risk_multiplier = 1.0
                    self._risk_bonus = 0.0
            except Exception as e:
                logger.debug(f"[monitor] Drawdown tracker update skipped: {e}")
                self._risk_multiplier = 1.0
                self._risk_bonus = 0.0

            # Check model status before generating signals
            from ..ml.trainer import get_outdated_models, is_any_training_in_progress, get_training_models
            outdated = await asyncio.to_thread(get_outdated_models, self.settings.RETRAIN_INTERVAL_HOURS)

            # Get list of models currently being trained
            training_models = get_training_models()
            training_keys = {m['key'] for m in training_models}

            # Create mapping of outdated model keys -> freshness rejection reason
            outdated_reasons = {
                f"{m['pair']}_{m['timeframe']}": m.get('reason', 'model_outdated')
                for m in outdated
            }
            outdated_keys = set(outdated_reasons)

            # Check if we should block signals until retrained
            block_signals = getattr(self.settings, 'BLOCK_SIGNALS_IF_OUTDATED', True)
            retrain_check_hours = getattr(self.settings, 'RETRAIN_CHECK_INTERVAL_HOURS', 4)

            if outdated and block_signals:
                outdated_count = len(outdated)
                training_count = len(training_models)
                total_required = len(TRADING_PAIRS) * len(SIGNAL_TIMEFRAMES)
                from workflow_runtime import recent_cloud_release, rejected_cloud_cohort
                recovery_deferred = recent_cloud_release(DATA_DIR) or rejected_cloud_cohort(DATA_DIR)
                if (
                    outdated_count >= total_required
                    and getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True)
                    and not self._cloud_training_in_progress
                    and not recovery_deferred
                ):
                    logger.warning(
                        f"All {outdated_count} required models are outdated; "
                        "triggering cloud training recovery now"
                    )
                    asyncio.create_task(self._cloud_training_task())
                # Log status but continue - we'll skip outdated/training models during signal collection
                if training_count > 0:
                    logger.info(f"⏳ {training_count} models training, {outdated_count} outdated - generating signals for valid models only")
                elif outdated_count > 0:
                    recovery = ("processed/recent release; duplicate recovery deferred to schedule" if recovery_deferred else
                                "cloud recovery triggered" if outdated_count >= total_required else
                                f"retrain check runs every {retrain_check_hours}h")
                    logger.warning(f"⚠️ {outdated_count} models outdated - generating signals for valid models only ({recovery})")

            # Collect signals for valid models only (skip disabled, outdated and training models)
            all_signals = []
            tasks = []
            skipped_count = 0
            disabled_universe = get_effective_disabled_trade_universe(
                getattr(self.settings, 'ACCOUNT_SIZE', None),
                settings=self.settings,
            )

            for pair in TRADING_PAIRS:
                for timeframe in SIGNAL_TIMEFRAMES:
                    model_key = f"{pair}_{timeframe}"

                    # Skip if model is currently training
                    if model_key in training_keys:
                        self._record_decision(pair, timeframe, "rejected", "model_training")
                        logger.debug(f"⏳ Skipping {pair} {timeframe} - currently training")
                        skipped_count += 1
                        continue

                    if timeframe.upper() in disabled_universe["timeframes"]:
                        self._record_decision(pair, timeframe, "rejected", "timeframe_disabled")
                        logger.debug(f"⏭️ Skipping {pair} {timeframe} - timeframe disabled")
                        skipped_count += 1
                        continue

                    if pair.upper() in disabled_universe["pairs"]:
                        self._record_decision(pair, timeframe, "rejected", "pair_disabled")
                        logger.debug(f"⏭️ Skipping {pair} {timeframe} - pair disabled")
                        skipped_count += 1
                        continue

                    # Skip if model is outdated / unverified (and blocking is enabled)
                    if block_signals and model_key in outdated_keys:
                        skip_reason = outdated_reasons.get(model_key, "model_outdated")
                        self._record_decision(pair, timeframe, "rejected", skip_reason)
                        logger.debug(f"⏳ Skipping {pair} {timeframe} - {skip_reason}")
                        skipped_count += 1
                        continue

                    tasks.append(self._collect_signal(pair, timeframe))

            if skipped_count > 0:
                logger.info(f"ℹ️ Skipped {skipped_count} models (outdated/training), processing {len(tasks)} valid models")

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Filter out exceptions and None values
            for result in results:
                if result is not None and not isinstance(result, Exception):
                    all_signals.append(result)

            for candidate in all_signals:
                if candidate.side in [SignalSide.NONE, SignalSide.WAIT] or candidate.confidence < self.settings.MIN_CONFIDENCE:
                    detail = signal_generator.get_generation_diagnostic(candidate.pair, candidate.timeframe)
                    reason = detail.get('reason', 'no_actionable_signal')
                    if candidate.side not in [SignalSide.NONE, SignalSide.WAIT]:
                        reason = 'confidence_below_global_floor'
                    self._record_decision(candidate.pair, candidate.timeframe, "rejected", reason,
                                          confidence=candidate.confidence, rationale=candidate.rationale[:4])

            # Sort by confidence (highest first) for priority trading
            actionable_signals = [
                s for s in all_signals
                if s.side not in [SignalSide.NONE, SignalSide.WAIT]
                and s.confidence >= self.settings.MIN_CONFIDENCE
            ]
            actionable_signals.sort(key=lambda x: x.confidence, reverse=True)

            # ==================== PREVENT CONFLICTING SIGNALS ====================
            # Take only the HIGHEST confidence signal per PAIR to avoid hedging
            # If H1 says BUY and H4 says SELL, only take the one with higher confidence
            best_per_pair = {}
            for s in actionable_signals:
                self._last_gate_reason = None
                if not self._should_send_signal(s):
                    self._record_decision(s.pair, s.timeframe, "rejected", self._last_gate_reason or "entry_policy")
                    continue
                # Normalize pair name (remove suffix)
                pair_base = s.pair.replace('m', '').replace('M', '').upper()

                if pair_base not in best_per_pair:
                    best_per_pair[pair_base] = s
                    logger.debug(f"📊 Best signal for {pair_base}: {s.timeframe} {s.side.value} ({s.confidence:.2%})")
                else:
                    self._record_decision(s.pair, s.timeframe, "suppressed", "lower_rank_same_pair",
                                          shadow=self._record_rejected_shadow(s, 'lower_rank_same_pair'))
                    existing = best_per_pair[pair_base]
                    # Log skipped conflicting signal
                    if existing.side != s.side:
                        logger.warning(f"⚠️ Conflicting signal skipped: {s.pair} {s.timeframe} {s.side.value} ({s.confidence:.2%}) "
                                      f"- keeping {existing.timeframe} {existing.side.value} ({existing.confidence:.2%})")
                    else:
                        logger.debug(f"⏭️ Lower confidence signal skipped: {s.pair} {s.timeframe} ({s.confidence:.2%})")

            # Replace actionable_signals with best per pair only
            actionable_signals = list(best_per_pair.values())
            # ======================================================================

            if actionable_signals:
                logger.info(f"📊 Found {len(actionable_signals)} actionable signals (best per pair), processing...")
                for s in actionable_signals:
                    logger.info(f"   {s.pair} {s.timeframe} {s.side.value}: {s.confidence:.2%}")

            # Process signals by confidence priority
            for signal in actionable_signals:
                await self._process_signal(signal)

            # Also update last_signals for non-actionable signals (for display)
            for signal in all_signals:
                if signal not in actionable_signals:
                    key = f"{signal.pair}_{signal.timeframe}"
                    existing = self.last_signals.get(key)
                    # Don't overwrite valid actionable signals with non-actionable ones
                    if not (existing and existing.notified and existing.side not in [SignalSide.NONE, SignalSide.WAIT]
                            and existing.valid_until and datetime.now() < existing.valid_until):
                        self.last_signals[key] = signal

            # ==================== CYCLE SUMMARY ====================
            # Aggregate per-side & per-timeframe counts so operator can quickly
            # see if filters are too tight (lots of NONE/WAIT) or healthy mix.
            try:
                tf_breakdown: Dict[str, Dict[str, int]] = {}
                long_count = short_count = wait_count = none_count = 0
                for s in all_signals:
                    side_val = s.side.value if hasattr(s.side, 'value') else str(s.side)
                    tf_bucket = tf_breakdown.setdefault(s.timeframe, {'LONG': 0, 'SHORT': 0, 'WAIT': 0, 'NONE': 0})
                    if s.side == SignalSide.LONG:
                        long_count += 1; tf_bucket['LONG'] += 1
                    elif s.side == SignalSide.SHORT:
                        short_count += 1; tf_bucket['SHORT'] += 1
                    elif s.side == SignalSide.WAIT:
                        wait_count += 1; tf_bucket['WAIT'] += 1
                    else:
                        none_count += 1; tf_bucket['NONE'] += 1
                tf_str = " | ".join(
                    f"{tf}: L{b['LONG']}/S{b['SHORT']}/W{b['WAIT']}/N{b['NONE']}"
                    for tf, b in sorted(tf_breakdown.items())
                )
                logger.info(
                    f"📋 Signal cycle summary: collected={len(all_signals)} "
                    f"(LONG={long_count}, SHORT={short_count}, WAIT={wait_count}, NONE={none_count}), "
                    f"actionable={len(actionable_signals)}, processed={len(actionable_signals)} | {tf_str}"
                )
            except Exception as _e:
                logger.debug(f"Cycle summary log failed: {_e}")

            logger.info(f"Signal generation cycle complete. Signals today: {self.signals_sent_today}")

        except Exception as e:
            logger.error(f"Signal monitoring error: {e}")
            import traceback
            logger.debug(f"Signal monitoring traceback: {traceback.format_exc()}")
        finally:
            try:
                self.last_decision_scan = self._decision_scan.finish(DATA_DIR / "decision_scan.json")
            except Exception as exc:
                logger.warning(f"Decision scan persistence failed: {exc}")
            self._decision_scan = None

    def _record_decision(self, pair, timeframe, status, reason, **evidence):
        scan = getattr(self, "_decision_scan", None)
        if scan is not None:
            previous = {k: v for k, v in scan.rows.get((pair, timeframe), {}).items()
                        if k not in {'pair', 'timeframe', 'status', 'reason'}}
            scan.record(pair, timeframe, status, reason, **{**previous, **evidence})

    def _get_shadow_engine(self):
        from ..trade_evidence import account_scope
        from .shadow import ShadowOutcomeEngine
        scope = account_scope(self.settings)
        if scope is None:
            return None
        engine = getattr(self, '_shadow_engine', None)
        if engine is None or engine.scope != scope:
            engine = ShadowOutcomeEngine(DATA_DIR / 'shadow.json', scope)
            self._shadow_engine = engine
        return engine

    def get_shadow_status(self):
        """Snapshot only: no market query, settlement, order, or learning mutation."""
        result = {'mode': 'hypothetical_only', 'learning_use': 'advisory_no_auto_apply',
                  'collector_running': bool(getattr(self, 'is_running', False)),
                  'records': [], 'counts': {}}
        try:
            engine = self._get_shadow_engine()
            if engine is None:
                return {**result, 'status': 'unavailable', 'reason': 'account_scope_missing'}
            rows = engine.snapshot()['records']
            result.update(status='evidence_snapshot', counts=dict(Counter(row['status'] for row in rows)),
                          records=[{k: v for k, v in row.items() if k != 'account_scope'} for row in rows])
            return result
        except (ValueError, OSError, TypeError):
            return {**result, 'status': 'unavailable', 'reason': 'invalid_or_unreadable_evidence'}

    def _record_rejected_shadow(self, signal, reason):
        if getattr(self, '_decision_scan', None) is None:
            return None
        try:
            from ..auto_tuner import _pair_pip_size
            engine = self._get_shadow_engine()
            if engine is None:
                return None
            detail = signal_generator.get_generation_diagnostic(signal.pair, signal.timeframe)
            closed = detail.get('data_bar_close')
            metadata = {'trained_at': detail.get('model_trained_at'),
                        'quality': detail.get('model_quality'), 'cost_source': 'configured_assumptions'}
            side = signal.side.value
            for row in engine.snapshot()['records']:
                if (row['pair'], row['timeframe'], row.get('closed_bar_at'), row.get('side'), row['model_metadata']) == (
                        signal.pair, signal.timeframe, closed, side, metadata):
                    return {'record_id': row['id'], 'status': row['status']}
            created = signal.created_at.astimezone(timezone.utc)
            max_hold = signal_generator._get_timeframe_params(signal.timeframe)['max_hold_candles']
            expiry = created + pd.Timedelta(TIMEFRAMES[signal.timeframe]) * max_hold
            pip_size = _pair_pip_size(signal.pair)
            spread_key = ('BACKTEST_SPREAD_PIPS_GOLD' if 'XAU' in signal.pair else
                          'BACKTEST_SPREAD_PIPS_JPY' if 'JPY' in signal.pair else 'BACKTEST_SPREAD_PIPS_DEFAULT')
            spread = float(getattr(self.settings, spread_key, 3.5 if 'XAU' in signal.pair else 1.8 if 'JPY' in signal.pair else 1.5))
            slippage = float(getattr(self.settings, 'BACKTEST_SLIPPAGE_PIPS', .5))
            row = engine.record({'id': signal.id, 'pair': signal.pair, 'timeframe': signal.timeframe,
                                 'side': side, 'entry_price': signal.entry_price, 'stop_loss': signal.stop_loss,
                                 'take_profit': signal.take_profit_1, 'confidence': signal.confidence,
                                 'created_at': created.isoformat()}, scan_id=self._decision_scan.scan_id,
                                pair=signal.pair, timeframe=signal.timeframe, block_reason=reason,
                                closed_bar_at=closed, expires_at=expiry,
                                spread_price=spread * pip_size, slippage_price=slippage * pip_size,
                                model_metadata=metadata)
            return {'record_id': row['id'], 'status': row['status']}
        except (ValueError, OSError, TypeError, AttributeError, KeyError, BufferError) as exc:
            logger.warning(f'Shadow observation unavailable ({type(exc).__name__}); live policy unchanged')
            return {'status': 'unavailable'}

    async def _settle_shadow_outcomes(self):
        """Observe future broker candles only; never feeds an order or auto-tuner."""
        try:
            engine = self._get_shadow_engine()
            if engine is None:
                return
            pending = {(r['pair'], r['timeframe']) for r in engine.snapshot()['records'] if r['status'] == 'pending'}
            for pair, timeframe in sorted(pending):
                try:
                    candles = await asyncio.to_thread(data_fetcher.fetch_ohlcv, pair, timeframe, 2000)
                    if account_scope(self.settings) != engine.scope:
                        return
                    if not broker_frame_matches(candles, self.settings):
                        candles = pd.DataFrame()
                    engine.settle(pair, timeframe, candles, as_of=datetime.now(timezone.utc))
                except (ValueError, OSError, TypeError) as exc:
                    logger.warning(f'Shadow settlement unavailable for {pair}/{timeframe}: {type(exc).__name__}')
        except (ValueError, OSError, TypeError) as exc:
            logger.warning(f'Shadow evidence unavailable: {type(exc).__name__}; no history reset')

    def _reject_signal(self, signal, reason):
        self._last_gate_reason = reason
        shadow = self._record_rejected_shadow(signal, reason)
        self._record_decision(signal.pair, signal.timeframe, "rejected", reason, shadow=shadow)
        return False

    async def _monitoring_loop(self):
        """Legacy monitoring loop - calls both position and signal loops"""
        await self._position_monitoring_loop()
        await self._signal_monitoring_loop()

    async def _collect_signal(self, pair: str, timeframe: str) -> Optional[Signal]:
        """Collect signal for a pair/timeframe without processing"""
        try:
            loop = asyncio.get_running_loop()
            signal = await loop.run_in_executor(
                self._get_signal_executor(),
                signal_generator.generate_signal,
                pair,
                timeframe,
            )
            getter = getattr(signal_generator, "get_generation_diagnostic", None)
            diagnostic = getter(pair, timeframe) if callable(getter) else {}
            if signal is None:
                self._record_decision(pair, timeframe, "rejected", diagnostic.get("reason", "generation_no_signal"),
                                      generation=diagnostic)
            else:
                self._record_decision(pair, timeframe, 'pending', 'candidate_generated', generation=diagnostic)
            return signal
        except Exception as e:
            self._record_decision(pair, timeframe, "error", "generation_exception")
            logger.error(f"Error collecting signal for {pair} {timeframe}: {e}")
            return None

    async def _gate_signal_with_ai(self, signal: Signal) -> Tuple[bool, str, Optional[Any]]:
        """Gate order execution with bounded per-signal AI review.

        Modes:
          OFF: Passthrough, no AI review calls.
          SHADOW: Calls reviewer, records advice/verdict, but never blocks execution.
          REQUIRED: Fail-closed gate. Permits execution ONLY IF fresh valid APPROVE verdict
                    is received; rejects on VETO, timeout, malformed payload, extra keys, or error.

        Immediately after awaiting review, validates snapshot integrity, signal age,
        and broker portfolio risk limits at the execution boundary.

        Candidate Setup Advisory Contract:
        Approval is an advisory gate on candidate signal setup, not an invented exact-order
        guarantee. Downstream MT5 execution (execute_signal) retains authoritative broker
        protections (margin adjustment, volume normalization, entry deviation filter,
        and broker stop validation).
        """
        raw_mode = getattr(self.settings, "SIGNAL_AI_REVIEW_MODE", "OFF")
        if not isinstance(raw_mode, str):
            logger.error(f"[ai_review] Invalid SIGNAL_AI_REVIEW_MODE type: {type(raw_mode)}")
            return False, "invalid_configured_mode", None
        mode = raw_mode.upper().strip()
        if mode not in ("OFF", "SHADOW", "REQUIRED"):
            logger.error(f"[ai_review] Unknown review mode '{raw_mode}'; failing closed")
            return False, "invalid_configured_mode", None
        if mode == "OFF":
            return True, "review_disabled", None

        # Check real broker identity from live terminal if connected
        initial_broker_info = None
        if mt5_trader.connected:
            try:
                initial_broker_info = mt5_trader.get_account_info()
            except Exception as e:
                logger.error(f"[ai_review] Failed to get live broker account info: {e}")
                initial_broker_info = None

            if mode == "REQUIRED" and initial_broker_info is None:
                logger.error("🚫 Live broker account info unavailable before AI review")
                return False, "broker_identity_unavailable", None

        from ..trade_evidence import account_scope
        initial_scope = account_scope(self.settings)
        if mode == "REQUIRED" and initial_scope is None:
            logger.error("🚫 Configured account scope invalid in settings")
            return False, "invalid_account_scope", None

        # Verify live broker matches configured settings scope if both available
        if initial_broker_info and initial_scope:
            b_login = str(initial_broker_info.get("login", ""))
            b_server = str(initial_broker_info.get("server", ""))
            s_login = str(initial_scope.get("account_login", ""))
            s_server = str(initial_scope.get("account_server", ""))
            if b_login != s_login or b_server != s_server:
                logger.error(
                    f"🚫 Broker identity mismatch with configured settings: "
                    f"broker={b_login}:{b_server}, settings={s_login}:{s_server}"
                )
                if mode == "REQUIRED":
                    return False, "account_switched", None

        if initial_broker_info:
            scope_str = f"{initial_broker_info.get('login')}:{initial_broker_info.get('server')}"
        elif initial_scope:
            scope_str = f"{initial_scope.get('account_login')}:{initial_scope.get('account_server')}"
        else:
            scope_str = ""

        from ..signals.ai_review import build_candidate_snapshot, hash_candidate_snapshot, get_signal_ai_reviewer
        try:
            pre_snapshot = build_candidate_snapshot(signal, scope_str)
            pre_hash = hash_candidate_snapshot(pre_snapshot)
        except Exception as e:
            logger.error(f"[ai_review] Failed to build candidate snapshot: {e}")
            if mode == "REQUIRED":
                return False, "invalid_signal_payload", None
            return True, "invalid_signal_payload", None

        # Capture immutable copies of order fields & TP tiers before await
        pre_tp = signal.take_profit
        pre_tp1 = signal.take_profit_1
        pre_tp2 = signal.take_profit_2
        pre_tp3 = signal.take_profit_3
        pre_tp_levels = [dict(lvl) for lvl in signal.take_profit_levels] if signal.take_profit_levels else []

        reviewer = get_signal_ai_reviewer(self.settings)
        review = await reviewer.review_signal(signal, self.settings, scope_str)

        # Attach review evidence to signal for audit and transparency
        signal.ai_review = {
            "mode": review.mode,
            "decision": review.decision,
            "reason": review.reason,
            "risk_flags": review.risk_flags,
            "confidence": review.confidence,
            "cached": review.cached,
            "latency_ms": review.latency_ms,
        }

        if mode == "REQUIRED" and not review.is_executed_permitted:
            logger.info(
                f"🛑 AI Review rejected signal {signal.pair} {signal.timeframe}: "
                f"decision={review.decision}, reason={review.reason}"
            )
            return False, review.reason or "ai_veto", review

        # ===== POST-AWAIT RECHECKS AT THE AUTHORITATIVE BROKER BOUNDARY =====
        # 1. Real broker identity & settings switch check
        if mt5_trader.connected:
            try:
                current_broker_info = mt5_trader.get_account_info()
            except Exception as e:
                logger.error(f"[ai_review] Failed to re-query MT5 account info post-await: {e}")
                current_broker_info = None

            if mode == "REQUIRED" and current_broker_info is None:
                logger.error("🚫 Live broker account info unavailable post-await")
                return False, "broker_identity_unavailable", review

            if initial_broker_info and current_broker_info:
                if (
                    str(current_broker_info.get("login", "")) != str(initial_broker_info.get("login", ""))
                    or str(current_broker_info.get("server", "")) != str(initial_broker_info.get("server", ""))
                ):
                    logger.error(
                        f"🚫 Live broker account switched during AI review wait: "
                        f"was {initial_broker_info.get('login')}:{initial_broker_info.get('server')}, "
                        f"now {current_broker_info.get('login')}:{current_broker_info.get('server')}"
                    )
                    return False, "account_switched", review

        current_scope = account_scope(self.settings)
        if mode == "REQUIRED" and current_scope is None:
            return False, "invalid_account_scope", review

        if initial_scope and current_scope:
            if (
                str(current_scope.get("account_login", "")) != str(initial_scope.get("account_login", ""))
                or str(current_scope.get("account_server", "")) != str(initial_scope.get("account_server", ""))
            ):
                logger.error("🚫 Configured account scope switched during AI review wait")
                return False, "account_switched", review

        if mt5_trader.connected and current_broker_info and current_scope:
            if (
                str(current_broker_info.get("login", "")) != str(current_scope.get("account_login", ""))
                or str(current_broker_info.get("server", "")) != str(current_scope.get("account_server", ""))
            ):
                logger.error("🚫 Broker identity does not match configured scope post-await")
                return False, "account_switched", review

        # 2. Timezone-aware/naive robust expiry check sharing project clock contract
        if signal.valid_until is not None and _is_expired(signal.valid_until):
            logger.warning(f"🚫 Signal expired during AI review wait: {signal.pair} {signal.timeframe}")
            return False, "signal_expired", review

        # 3. Payload & TP tiers mutation check
        try:
            post_snapshot = build_candidate_snapshot(signal, scope_str)
            post_hash = hash_candidate_snapshot(post_snapshot)
            if post_hash != pre_hash:
                logger.error(f"🚫 Signal payload mutated during AI review wait: {signal.pair} {signal.timeframe}")
                return False, "signal_mutated", review
        except Exception:
            return False, "signal_mutated", review

        post_tp_levels = [dict(lvl) for lvl in signal.take_profit_levels] if signal.take_profit_levels else []
        if (
            signal.take_profit != pre_tp
            or signal.take_profit_1 != pre_tp1
            or signal.take_profit_2 != pre_tp2
            or signal.take_profit_3 != pre_tp3
            or post_tp_levels != pre_tp_levels
        ):
            logger.error(f"🚫 Take profit tiers mutated during AI review wait: {signal.pair} {signal.timeframe}")
            return False, "signal_mutated", review

        # 4. Read-only authoritative quote freshness & positions race checks
        if mt5_trader.connected:
            is_buy = (signal.side == SignalSide.LONG)
            current_price = mt5_trader.get_current_price(signal.pair, is_buy=is_buy)
            if (
                current_price is None
                or not isinstance(current_price, (int, float))
                or not math.isfinite(current_price)
                or current_price <= 0
            ):
                if mode == "REQUIRED":
                    logger.warning(f"🚫 Quote unavailable or invalid for {signal.pair}")
                    return False, "unknown_quote", review
            else:
                initial_tp = signal.take_profit_3 or signal.take_profit
                if is_buy:
                    if signal.stop_loss is not None and current_price <= signal.stop_loss:
                        logger.warning(f"🚫 Stale quote: current price {current_price} breached SL {signal.stop_loss} for {signal.pair}")
                        return False, "stale_quote", review
                    if initial_tp is not None and current_price >= initial_tp:
                        logger.warning(f"🚫 Stale quote: current price {current_price} breached TP {initial_tp} for {signal.pair}")
                        return False, "stale_quote", review
                else:
                    if signal.stop_loss is not None and current_price >= signal.stop_loss:
                        logger.warning(f"🚫 Stale quote: current price {current_price} breached SL {signal.stop_loss} for {signal.pair}")
                        return False, "stale_quote", review
                    if initial_tp is not None and current_price <= initial_tp:
                        logger.warning(f"🚫 Stale quote: current price {current_price} breached TP {initial_tp} for {signal.pair}")
                        return False, "stale_quote", review

            try:
                existing = mt5_trader.get_existing_position_for_symbol(signal.pair)
                if existing:
                    logger.info(f"⏭️ Position opened during AI review wait for {signal.pair}")
                    return False, "existing_position", review
            except Exception as e:
                logger.error(f"🚫 Failed to query existing positions for {signal.pair}: {e}")
                if mode == "REQUIRED":
                    return False, "unknown_positions", review

        limits = self._get_effective_limits()
        if self._get_open_positions_count() >= limits["max_open_positions"]:
            logger.info("🛑 Max open positions reached after AI review wait")
            return False, "position_limit", review

        if self._get_daily_risk_exposure() >= limits["max_daily_risk_percent"]:
            logger.info("🛑 Max daily risk reached after AI review wait")
            return False, "portfolio_risk", review

        if not self._check_daily_loss_limit():
            logger.info("🛑 Daily loss limit reached after AI review wait")
            return False, "daily_loss_limit", review

        return True, "approved" if mode == "REQUIRED" else "shadow_advisory", review

    async def _process_signal(self, signal: Signal):
        """Process a single signal - send notification and execute trade"""
        key = f"{signal.pair}_{signal.timeframe}"

        # ===== POST-LOSS CONDITIONAL COOLDOWN =====
        # Block low-confidence re-entry after recent SL hit on same pair-TF.
        # High-confidence (≥78%) reversal/conviction signals are allowed.
        if signal.side not in (SignalSide.NONE, SignalSide.WAIT):
            allowed, block_reason = self._check_post_loss_cooldown(signal)
            if not allowed:
                logger.info(
                    f"⏸️ {signal.pair} {signal.timeframe} {signal.side.value} skipped — {block_reason}"
                )
                self._record_decision(signal.pair, signal.timeframe, "rejected", "post_loss_cooldown")
                return

        # Check if there's an existing valid signal that was notified
        existing_signal = self.last_signals.get(key)
        existing_still_valid = (
            existing_signal is not None
            and existing_signal.notified
            and existing_signal.side not in [SignalSide.NONE, SignalSide.WAIT]
            and _is_still_valid(existing_signal.valid_until)
        )

        # If existing signal is notified but NOT traded, retry with FRESH signal data
        # The new signal has updated entry/SL/TP from current price, solving stale-entry issues
        if existing_still_valid and not existing_signal.traded and existing_signal.side == signal.side:
            if self.settings.MT5_AUTO_TRADE and mt5_trader.connected:
                if not self._should_send_signal(signal):
                    return
                # Check if position already exists (manual or other timeframe)
                existing_pos = mt5_trader.get_existing_position_for_symbol(signal.pair)
                if existing_pos:
                    # Visible at INFO so user understands why entry didn't happen.
                    # Common case: signal on D1 but H4 already open for same pair.
                    pos_ticket = existing_pos.get('ticket', '?')
                    pos_symbol = existing_pos.get('symbol', signal.pair)
                    pos_type = existing_pos.get('type_str', existing_pos.get('type', '?'))
                    logger.info(
                        f"⏭️ {signal.pair} {signal.timeframe} {signal.side.value} skipped - "
                        f"existing position on {pos_symbol} ({pos_type}, ticket {pos_ticket}). "
                        f"One position per symbol enforced."
                    )
                    self._record_decision(signal.pair, signal.timeframe, "rejected", "existing_position")
                    return

                permitted, gate_reason, review = await self._gate_signal_with_ai(signal)
                if not permitted:
                    logger.info(f"🛑 AI Review rejected retry for {signal.pair} {signal.timeframe}: {gate_reason}")
                    self._record_decision(signal.pair, signal.timeframe, "rejected", gate_reason)
                    return

                logger.info(f"🔄 Retrying untraded signal: {signal.pair} {signal.timeframe} {signal.side.value} "
                           f"(using fresh entry={signal.entry_price:.5f})")
                try:
                    # Use the NEW signal (fresh entry/SL/TP) but preserve notification state
                    signal.notified = True
                    signal.id = existing_signal.id
                    signal.valid_until = existing_signal.valid_until

                    trade_result = await mt5_trader.execute_signal(signal)
                    if trade_result.get('success'):
                        signal.traded = True
                        signal.trade_ticket = trade_result.get('ticket')
                        self.last_signals[key] = signal
                        self._save_active_signals()
                        # Update signal history to reflect successful trade
                        self._update_signal_history_traded(signal, trade_result.get('ticket'))
                        logger.info(f"🤖 MT5 Retry trade executed: {signal.pair} {signal.side.value} - Ticket: {trade_result.get('ticket')}")
                        self._record_decision(signal.pair, signal.timeframe, "executed", "broker_accepted", ticket=signal.trade_ticket)
                    else:
                        error = trade_result.get('error', 'Unknown')
                        reason = trade_result.get('reason', '')
                        logger.warning(f"MT5 retry failed for {signal.pair}: {error}")
                        self._record_decision(signal.pair, signal.timeframe, "execution_failed", str(reason or "broker_rejected"))
                        # If signal is stale (SL/TP on wrong side), expire it
                        if 'STALE' in str(error):
                            logger.info(f"📛 Signal {key} expired due to: {error}")
                            existing_signal.valid_until = datetime.now()
                            self.last_signals[key] = existing_signal
                            self._save_active_signals()
                        # For entry_deviation, DON'T expire - next cycle will have fresh price
                except Exception as e:
                    logger.error(f"MT5 retry error for {signal.pair}: {e}")
                    self._record_decision(signal.pair, signal.timeframe, "error", "execution_exception")
            else:
                logger.info(f"Signal in cooldown (notified, not traded): {signal.pair} {signal.timeframe}")
                self._record_decision(signal.pair, signal.timeframe, "rejected", "execution_unavailable")
            return

        # Check cooldown (same direction as existing valid signal that IS traded)
        if existing_still_valid and existing_signal.side == signal.side:
            logger.info(f"Signal in cooldown (already traded): {signal.pair} {signal.timeframe}")
            self._record_decision(signal.pair, signal.timeframe, "suppressed", "already_traded_cooldown")
            return

        # Update last_signals
        self.last_signals[key] = signal

        # Check if we should send notification
        if self._should_send_signal(signal):
            # Track if trade was executed for signal history
            traded = False
            trade_ticket = None
            skip_reason: Optional[str] = None
            executed_entry = None
            trade_result = {}

            # Apply drawdown/compounding adjustments to lot size before MT5 execution
            # Never scale UP past RISK_PER_TRADE / safety cap; floor drawdown reduction
            # cleanly and keep 0.01 broker min lot when already at minimum risk.
            risk_mult = float(getattr(self, "_risk_multiplier", 1.0))
            risk_bonus = float(getattr(self, "_risk_bonus", 0.0))
            if signal.position_size and (risk_mult != 1.0 or risk_bonus > 0):
                base_risk = float(self.settings.RISK_PER_TRADE)
                max_allowed_risk = base_risk
                if getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True):
                    safety_cap = float(
                        get_balance_scaled_safety_limits(
                            getattr(self.settings, 'ACCOUNT_SIZE', None)
                        )['max_risk_per_trade']
                    )
                    max_allowed_risk = min(max_allowed_risk, safety_cap)
                effective_risk = min((base_risk + risk_bonus) * risk_mult, max_allowed_risk)
                if base_risk > 0:
                    scale = min(1.0, max(0.0, effective_risk / base_risk))
                    original_lot = float(signal.position_size)
                    if abs(scale - 1.0) > 1e-6:
                        adjusted_lot = math.floor(original_lot * scale * 100.0 + 1e-9) / 100.0
                        if adjusted_lot < 0.01 and original_lot >= 0.01 and risk_mult > 0:
                            adjusted_lot = 0.01
                        if adjusted_lot != original_lot:
                            signal.position_size = adjusted_lot
                            if signal.potential_loss and original_lot > 0:
                                signal.potential_loss = signal.potential_loss * (adjusted_lot / original_lot)
                            logger.info(
                                f"📊 Risk adjustment {signal.pair} {signal.timeframe}: "
                                f"lot {original_lot:.2f} → {signal.position_size:.2f} "
                                f"(dd_mult={risk_mult:.2f}, bonus={risk_bonus:.3f})"
                            )

            # Execute MT5 FIRST, then notify Telegram with actual values
            if self.settings.MT5_AUTO_TRADE:
                permitted, gate_reason, review = await self._gate_signal_with_ai(signal)
                if not permitted:
                    skip_reason = f"AI Review: {gate_reason}"
                    self._record_decision(signal.pair, signal.timeframe, "rejected", gate_reason)
                    self._save_signal_history(signal, traded=False, skip_reason=skip_reason)
                    return

                try:
                    trade_result = await mt5_trader.execute_signal(signal)
                    if trade_result.get('success'):
                        signal.traded = True
                        signal.trade_ticket = trade_result.get('ticket')
                        traded = True
                        trade_ticket = trade_result.get('ticket')
                        executed_entry = trade_result.get('price')  # MT5 returns 'price', not 'price_executed'
                        # Update signal with actual MT5 values if available
                        if executed_entry and executed_entry > 0:
                            signal.mt5_executed_price = executed_entry
                        logger.info(f"🤖 MT5 Auto trade executed: {signal.pair} {signal.side.value} - Ticket: {trade_result.get('ticket')}")
                    else:
                        err = str(trade_result.get('error', 'Unknown'))
                        reason_code = str(trade_result.get('reason', '') or '')
                        if reason_code == 'duplicate':
                            skip_reason = f"Position already open ({err})"
                        elif reason_code == 'anti_hedge':
                            skip_reason = f"Anti-hedge protection ({err})"
                        elif 'STALE' in err.upper():
                            skip_reason = f"Signal stale: {err}"
                        elif 'DEVIATION' in err.upper():
                            skip_reason = f"Price moved away (deviation): {err}"
                        else:
                            skip_reason = err
                        logger.warning(f"MT5 trade failed: {err}")
                except Exception as e:
                    skip_reason = f"MT5 error: {e}"
                    logger.error(f"MT5 auto trade error: {e}")
            else:
                skip_reason = "MT5 auto-trade disabled"

            self._record_decision(signal.pair, signal.timeframe,
                                  "executed" if traded else "execution_failed",
                                  "broker_accepted" if traded else str(trade_result.get('reason') or "execution_unavailable"),
                                  ticket=trade_ticket,
                                  shadow=None if traded else self._record_rejected_shadow(signal, str(trade_result.get('reason') or 'execution_unavailable')))

            # Now send Telegram AFTER MT5 execution (with actual trade data)
            sent = await send_signal_notification(signal, traded=traded, skip_reason=skip_reason)

            signal.notified = True
            self.last_signals[key] = signal
            self._save_active_signals()

            if sent:
                self.signals_sent_today += 1
                logger.info(f"Signal sent: {signal.pair} {signal.side.value} ({signal.confidence:.2%})")
            else:
                logger.warning(f"Telegram notification failed for {signal.pair} {signal.timeframe}")

            # Save signal to history file (with skip reason if not traded)
            self._save_signal_history(signal, traded=traded, trade_ticket=trade_ticket,
                                      skip_reason=skip_reason)

    async def _retrain_models(self):
        """Periodic model retraining"""
        logger.info("Starting scheduled model retraining...")

        from ..ml.trainer import train_model
        from ..config import get_lookback_bars

        retrained_count = 0
        for pair in TRADING_PAIRS:
            for timeframe in SIGNAL_TIMEFRAMES:
                try:
                    lookback = get_lookback_bars(timeframe)
                    df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=lookback)
                    if not df.empty:
                        result = train_model(df, pair, timeframe)
                        if 'error' not in result:
                            retrained_count += 1
                except Exception as e:
                    logger.error(f"Error retraining {pair} {timeframe}: {e}")

        logger.info(f"Model retraining complete. Retrained {retrained_count} models")

    async def _background_retrain(self):
        """Run retrain in background, doesn't block monitoring"""
        try:
            logger.info("🔄 Background retrain started...")
            await self._check_and_retrain_outdated_models()
            self._needs_background_retrain = False
            logger.info("✅ Background retrain completed")
        except Exception as e:
            logger.error(f"❌ Background retrain failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    async def _refresh_news_task(self):
        """Update economic calendar from FMP API safely"""
        if not getattr(self.settings, 'ENABLE_NEWS_FILTER', False):
            return

        logger.info("📰 Fetching latest economic calendar...")
        try:
            from .news_filter import get_news_filter
            nf = get_news_filter()
            await nf.refresh_schedule()
        except Exception as e:
            logger.error(f"❌ Failed to refresh news schedule: {e}")

    async def _download_cloud_models_task(self):
        """Download trained models from the configured GitHub release."""
        logger.info("Checking for cloud-trained model updates...")
        try:
            from download_cloud_models import download_latest_models
            downloaded = await asyncio.to_thread(download_latest_models, detailed=True)
            if downloaded.get('promoted', 0) > 0:
                from ..ml.trainer import _trainers
                _trainers.clear()
                logger.info("Cloud models updated; in-memory model cache cleared")
        except Exception as e:
            logger.error(f"Failed to download cloud models: {e}")

    async def _startup_cloud_model_recovery(self):
        """Refresh expired models in the background without blocking dashboard startup."""
        try:
            from ..ml.trainer import get_outdated_models

            await self._download_cloud_models_task()
            outdated = await asyncio.to_thread(get_outdated_models, self.settings.RETRAIN_INTERVAL_HOURS)
            if outdated and not self._cloud_training_in_progress:
                from workflow_runtime import rejected_cloud_cohort
                if rejected_cloud_cohort(DATA_DIR):
                    logger.warning("Processed cloud candidates were rejected; stale incumbents remain blocked. "
                                   "Waiting for scheduled training, not repeating age-triggered recovery.")
                    return
                version_file = DATA_DIR / 'cloud_model_version.txt'
                if version_file.exists():
                    try:
                        from ..trade_evidence import parse_time
                        published = parse_time(version_file.read_text().strip().split(':', 1)[1])
                        age = parse_time(datetime.now().isoformat()) - published
                        if timedelta(0) <= age < timedelta(hours=6):
                            logger.warning(
                                f"{len(outdated)} models remain outdated after a recent processed cloud release; "
                                "keeping quality/freshness gates and deferring duplicate recovery training"
                            )
                            return
                    except (OSError, ValueError, IndexError, TypeError):
                        pass
                logger.warning(
                    f"⚠️ {len(outdated)} models are still outdated after cloud download; "
                    "starting cloud training recovery in background"
                )
                await self._cloud_training_task()
        except Exception as e:
            logger.error(f"Startup cloud model recovery failed: {e}")

    async def _evaluate_pair_timeframe_scores_task(self):
        """Refresh pair/timeframe scores used by the signal gate."""
        if not getattr(self.settings, 'ENABLE_PAIR_TIMEFRAME_SCORING', True):
            return
        try:
            result = await asyncio.to_thread(evaluate_pair_timeframe_scores)
            logger.info(f"Pair-timeframe scoring refreshed; blocked={len(result.get('blocked', []))}")
        except Exception as e:
            logger.error(f"Failed to evaluate pair-timeframe scores: {e}")

    def get_cloud_training_status(self) -> Dict[str, Any]:
        """Return cloud training status for dashboard/API monitoring."""
        status_file = DATA_DIR / "cloud_training_status.json"
        status: Dict[str, Any] = {}
        if status_file.exists():
            try:
                status = json.loads(status_file.read_text(encoding="utf-8"))
            except Exception:
                status = {}

        next_run = None
        if self.scheduler:
            job = self.scheduler.get_job('cloud_training')
            next_run_time = getattr(job, 'next_run_time', None) if job else None
            if next_run_time:
                next_run = next_run_time.isoformat()

        version_file = DATA_DIR / "cloud_model_version.txt"
        model_version = version_file.read_text(encoding="utf-8").strip() if version_file.exists() else None

        from .model_lifecycle import lifecycle_snapshot
        return {
            "lifecycle": lifecycle_snapshot(DATA_DIR, status, self.settings.RETRAIN_INTERVAL_HOURS),
            "enabled": bool(getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True)),
            "in_progress": self._cloud_training_in_progress,
            "interval_hours": int(getattr(self.settings, 'CLOUD_TRAINING_INTERVAL_HOURS', 24)),
            "schedule_utc": f"{int(getattr(self.settings, 'CLOUD_TRAINING_UTC_HOUR', 22)):02d}:{int(getattr(self.settings, 'CLOUD_TRAINING_UTC_MINUTE', 30)):02d}",
            "schedule_days_of_week": str(getattr(self.settings, 'CLOUD_TRAINING_DAYS_OF_WEEK', '*') or '*').strip() or '*',
            "next_run": next_run,
            "status": status,
            "model_version": model_version,
            "daily_target_usd": get_dynamic_daily_profit_target(self.settings.ACCOUNT_SIZE),
            "daily_target_mode": str(getattr(self.settings, 'DAILY_PROFIT_TARGET_MODE', 'AUTO')).upper(),
            "daily_target_percent": float(getattr(self.settings, 'DAILY_PROFIT_TARGET_PERCENT', 0.5)),
            "daily_target_action": str(getattr(self.settings, 'DAILY_TARGET_ACTION', 'PROTECT')).upper(),
            "post_target_min_confidence": float(getattr(self.settings, 'POST_TARGET_MIN_CONFIDENCE', 0.80)),
            "post_target_risk_multiplier": float(getattr(self.settings, 'POST_TARGET_RISK_MULTIPLIER', 0.5)),
            "safety_mode": bool(getattr(self.settings, 'REAL_TRADING_SAFETY_MODE', True)),
            "safety_auto_scale": bool(getattr(self.settings, 'SAFETY_MODE_AUTO_SCALE', True)),
            "safety_limits": get_balance_scaled_safety_limits(self.settings.ACCOUNT_SIZE),
        }

    async def trigger_cloud_training(self) -> Dict[str, Any]:
        """Trigger cloud training in the background."""
        if self._cloud_training_in_progress:
            return {"started": False, "message": "Cloud training already in progress"}
        from workflow_runtime import recent_cloud_release
        if recent_cloud_release(DATA_DIR):
            return {"started": False, "message": "Recent cloud release; six-hour duplicate-training cooldown"}
        asyncio.create_task(self._cloud_training_task())
        return {"started": True, "message": "Cloud training started"}

    async def _cloud_training_task(self):
        """Export MT5 data, train models in GitHub Actions, then download models."""
        if not getattr(self.settings, 'ENABLE_CLOUD_TRAINING', False):
            return
        if self._cloud_training_in_progress:
            logger.info("Cloud training already in progress; skipping duplicate run")
            return
        from workflow_runtime import recent_cloud_release
        if recent_cloud_release(DATA_DIR):
            logger.info("Recent completed cloud release; deferring duplicate training for six hours, "
                        "including rejected models. Existing quality/freshness gates stay enforced.")
            return
        self._cloud_training_in_progress = True
        logger.info("Starting scheduled cloud training pipeline...")
        if telegram_notifier._connected:
            try:
                await telegram_notifier.send_message(
                    "*Cloud Training Started*\n\n"
                    "MT5 data export and GitHub Actions training pipeline is running."
                )
            except Exception:
                pass
        try:
            import sys
            import json
            from collections import deque
            timeout_minutes = int(getattr(self.settings, 'CLOUD_TRAINING_TIMEOUT_MINUTES', 185))
            cmd = [
                sys.executable,
                "upload_mt5_training_data.py",
                "--wait",
                "--download-models",
                "--timeout-minutes",
                str(timeout_minutes),
            ]
            from datetime import timezone
            attempt_started_at = datetime.now(timezone.utc)
            process = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(Path(__file__).resolve().parents[2]),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )

            output_tail = deque(maxlen=25)
            if process.stdout:
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        break
                    text = line.decode(errors="replace").strip()
                    if text:
                        output_tail.append(text)
                        logger.info(f"[cloud-training] {text}")

            return_code = await process.wait()
            if return_code != 75:
                # Publication can fail after installing a qualified subset.
                # Reload disk on next use; this does not bypass eligibility.
                from ..ml.trainer import _trainers
                _trainers.clear()
            if return_code == 0:
                from workflow_runtime import cloud_completion_message
                completion_message = cloud_completion_message(DATA_DIR, attempt_started_at)
                logger.info(completion_message)
                if telegram_notifier._connected:
                    try:
                        await telegram_notifier.send_message(completion_message)
                    except Exception:
                        pass
            elif return_code == 75:
                logger.info("Cloud training already owned by another process; duplicate skipped")
            else:
                logger.error(f"Scheduled cloud training failed with exit code {return_code}")
                if telegram_notifier._connected:
                    try:
                        status_path = Path(__file__).resolve().parents[2] / "data" / "cloud_training_status.json"
                        status = {}
                        if status_path.exists():
                            try:
                                status = json.loads(status_path.read_text(encoding="utf-8"))
                            except Exception:
                                status = {}
                        message = status.get("message") or "Cloud training process exited with an error"
                        workflow_url = status.get("workflow_url")
                        tail_lines = list(output_tail)[-8:]
                        tail_text = "\n".join(tail_lines)
                        detail = f"*Reason:* `{message[:500]}`"
                        if workflow_url:
                            detail += f"\n*Workflow:* {workflow_url}"
                        if tail_text:
                            detail += f"\n\n*Last log lines:*\n```text\n{tail_text[:1200]}\n```"
                        await telegram_notifier.send_message(
                            f"*Cloud Training Failed*\n\nExit code: `{return_code}`\n{detail}"
                        )
                    except Exception:
                        pass
        except Exception as e:
            logger.error(f"Scheduled cloud training error: {e}")
            if telegram_notifier._connected:
                try:
                    await telegram_notifier.send_message(
                        f"*Cloud Training Error*\n\n`{str(e)[:300]}`"
                    )
                except Exception:
                    pass
        finally:
            self._cloud_training_in_progress = False

    def _train_single_model_sync(self, pair: str, timeframe: str) -> dict:
        """Train a single model synchronously (to be run in thread pool)"""
        from ..ml.trainer import train_model
        from ..data.fetcher import data_fetcher
        from ..config import get_lookback_bars

        try:
            lookback = get_lookback_bars(timeframe)
            df = data_fetcher.fetch_ohlcv(pair, timeframe, limit=lookback)
            if df.empty:
                return {'pair': pair, 'timeframe': timeframe, 'error': 'No data available', 'status': 'failed'}

            result = train_model(df, pair, timeframe)
            result['pair'] = pair
            result['timeframe'] = timeframe
            return result
        except Exception as e:
            return {'pair': pair, 'timeframe': timeframe, 'error': str(e), 'status': 'failed'}

    async def _check_and_retrain_outdated_models(self):
        """Check for outdated models and retrain them - runs in background thread"""
        from ..ml.trainer import get_outdated_models, is_training_allowed

        # Check if local auto-retrain is enabled in settings. In the current
        # unattended setup, cloud training is the primary model refresh path.
        if not getattr(self.settings, 'ENABLE_AUTO_RETRAIN', True):
            logger.info("⏸️ Local auto-retrain is disabled; model refresh is handled by cloud training/download.")
            return

        # Check if shutdown is in progress
        if not is_training_allowed():
            logger.warning("🛑 Skipping retrain check - shutdown in progress")
            return

        # Skip during weekend - no new candle data, save resources
        # Will auto-retrain when market opens
        if not self._is_market_open():
            from datetime import timezone
            now = datetime.now(timezone.utc)
            logger.info(f"🌙 Market closed (weekend) - {now.strftime('%A %H:%M UTC')} - skipping retrain (no new data)")
            self._weekend_skipped_retrain = True  # Flag to retrain when market opens
            return

        logger.info(f"🔍 Checking for outdated models (max age: {self.settings.RETRAIN_INTERVAL_HOURS}h)...")
        outdated = await asyncio.to_thread(get_outdated_models, self.settings.RETRAIN_INTERVAL_HOURS)

        if not outdated:
            logger.info("✅ All models are up-to-date")
            return

        logger.warning(f"⚠️ Found {len(outdated)} outdated models, starting retrain in background...")

        success_count = 0
        fail_count = 0
        skip_count = 0

        for model_info in outdated:
            # Check shutdown on each iteration
            if not is_training_allowed():
                logger.warning("🛑 Stopping retrain - shutdown in progress")
                break

            pair = model_info['pair']
            timeframe = model_info['timeframe']
            age = model_info['age_hours']

            if age is not None:
                logger.info(f"🔄 Retraining {pair} {timeframe} (age: {age:.1f}h / max: {self.settings.RETRAIN_INTERVAL_HOURS}h)")
            else:
                logger.info(f"🆕 Training {pair} {timeframe} (no existing model)")

            try:
                # Run training in thread pool so it doesn't block event loop
                result = await asyncio.to_thread(self._train_single_model_sync, pair, timeframe)

                # Handle blocked/skipped status (concurrent training or shutdown)
                if result.get('status') in ['blocked', 'skipped']:
                    logger.info(f"⏳ {pair} {timeframe}: {result.get('error', 'Skipped')}")
                    skip_count += 1
                    continue

                # Check for ANY error (not just status='failed')
                if 'error' in result:
                    logger.error(f"❌ Training failed for {pair} {timeframe}: {result['error']}")
                    fail_count += 1
                elif 'backtest_results' in result:
                    # Check if backtest has actual trades
                    trading_sim = result.get('backtest_results', {}).get('trading_simulation', {})
                    total_trades = trading_sim.get('tp_hits', 0) + trading_sim.get('sl_hits', 0) + trading_sim.get('expired_trades', 0)
                    total_signals = trading_sim.get('total_signals', 0)
                    # Use realistic_win_rate (actual TP/SL hit rate)
                    win_rate = trading_sim.get('realistic_win_rate', 0)
                    win_rate_str = f"{win_rate:.1%}" if total_trades > 0 else "N/A"

                    logger.info(f"✅ {pair} {timeframe} trained & backtested - "
                               f"Signals: {total_signals}, Trades: {total_trades}, Win Rate: {win_rate_str}")
                    success_count += 1
                else:
                    logger.warning(f"⚠️ {pair} {timeframe} trained but backtest missing")
                    success_count += 1

                # Yield to event loop after each model to keep web responsive
                await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(f"❌ Error retraining {pair} {timeframe}: {e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                fail_count += 1

        logger.info(f"📊 Retrain complete: ✅ {success_count} success, ❌ {fail_count} failed, ⏳ {skip_count} skipped")

        # Send notification if there were failures
        if fail_count > 0 and telegram_notifier._connected:
            try:
                await telegram_notifier.send_message(
                    f"⚠️ Model Retraining Report\n"
                    f"✅ Success: {success_count}\n"
                    f"❌ Failed: {fail_count}\n"
                    f"Check logs for details."
                )
            except:
                pass

    async def _run_auto_tuner(self):
        """Run the auto-tuner: adjust settings based on MT5 balance + trade history.

        Runs every 6 hours. All changes are runtime-only (in-memory) and logged
        to history/auto_tune_log.json for audit. Does not modify .env.
        """
        try:
            from ..auto_tuner import run_auto_tune

            # Run sync function in thread to avoid blocking the event loop
            loop = asyncio.get_event_loop()
            snapshot = await loop.run_in_executor(None, run_auto_tune)

            applied = snapshot.get("applied_changes", {})
            if applied:
                logger.info(f"🎛️  Auto-tuner cycle complete: {len(applied)} setting(s) updated")
            else:
                logger.debug("[auto_tuner] Cycle complete: no changes")
        except Exception as e:
            logger.error(f"Auto-tuner cycle failed: {e}", exc_info=True)

    async def _run_postmortem(self):
        from .signal_postmortem import run_postmortem
        result = await asyncio.to_thread(run_postmortem, lookback_days=30)
        self.last_postmortem_at = datetime.now().isoformat()
        return result

    def _schedule_cloud_training_job(self):
        """Register scheduled cloud training job when ENABLE_CLOUD_TRAINING is enabled."""
        if not getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True):
            return
        cloud_training_hour = int(getattr(self.settings, 'CLOUD_TRAINING_UTC_HOUR', 22))
        cloud_training_minute = int(getattr(self.settings, 'CLOUD_TRAINING_UTC_MINUTE', 30))
        cloud_training_days = str(getattr(self.settings, 'CLOUD_TRAINING_DAYS_OF_WEEK', '*') or '*').strip() or '*'
        cron_kwargs: Dict[str, Any] = {
            'hour': cloud_training_hour,
            'minute': cloud_training_minute,
            'timezone': 'UTC',
        }
        if cloud_training_days != '*':
            cron_kwargs['day_of_week'] = cloud_training_days
        self.scheduler.add_job(
            self._cloud_training_task,
            CronTrigger(**cron_kwargs),
            id='cloud_training',
            name='Cloud Model Training',
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=1800,
        )
        schedule_label = 'daily' if cloud_training_days == '*' else f"on ({cloud_training_days})"
        logger.info(
            f"📅 Cloud training scheduled {schedule_label} at {cloud_training_hour:02d}:{cloud_training_minute:02d} UTC"
        )

        if getattr(self.settings, 'CLOUD_TRAINING_RUN_ON_STARTUP', False):
            self.scheduler.add_job(
                self._cloud_training_task,
                id='cloud_training_startup',
                name='Cloud Model Training Startup',
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=1800,
            )

    def _schedule_learning_jobs(self):
        self.scheduler.add_job(
            self._settle_shadow_outcomes,
            IntervalTrigger(minutes=5, start_date=datetime.now() + timedelta(minutes=1)),
            id='shadow_outcomes', name='Hypothetical Rejected-Signal Outcomes',
            replace_existing=True, max_instances=1, coalesce=True, misfire_grace_time=600,
        )
        self.scheduler.add_job(
            self._run_postmortem,
            IntervalTrigger(minutes=30, start_date=datetime.now() + timedelta(minutes=2)),
            id="signal_postmortem", name="Account-scoped Trade Postmortem",
            replace_existing=True, max_instances=1, coalesce=True, misfire_grace_time=600,
        )
        if getattr(self.settings, "ENABLE_AI_SUPERVISOR", False):
            self.scheduler.add_job(
                self._run_ai_supervisor,
                IntervalTrigger(
                    hours=max(1, int(getattr(self.settings, "AI_SUPERVISOR_INTERVAL_HOURS", 6))),
                    start_date=datetime.now() + timedelta(minutes=max(3, int(getattr(self.settings, "AI_SUPERVISOR_INITIAL_DELAY_MINUTES", 30)))),
                ),
                id="ai_supervisor", name="AI Supervisor Review",
                replace_existing=True, max_instances=1, coalesce=True, misfire_grace_time=600,
            )

    async def _record_ai_supervisor_outcome(self, verdict: Optional[str], reason: str) -> None:
        if verdict in ("OK", "WARN", "OVERRIDE"):
            self._ai_consecutive_failures = 0
            self._ai_last_alert_at = None
            return

        failures = int(getattr(self, "_ai_consecutive_failures", 0)) + 1
        self._ai_consecutive_failures = failures
        if failures < 2:
            return

        now = datetime.now()
        last_alert = getattr(self, "_ai_last_alert_at", None)
        if last_alert is not None and (now - last_alert).total_seconds() < 43200:
            return

        self._ai_last_alert_at = now
        try:
            if getattr(telegram_notifier, "_connected", False):
                model = getattr(self.settings, "AI_SUPERVISOR_MODEL", "unknown")
                await telegram_notifier.send_system_error(
                    "AI Supervisor",
                    f"Failed {failures} consecutive cycles (model={model}, reason={reason})",
                    critical=False,
                )
        except Exception as exc:
            logger.warning(f"[ai_supervisor] Telegram failure alert failed: {exc}")

    async def _run_ai_supervisor(self):
        """Run one fail-safe AI Supervisor review cycle."""
        try:
            from ..ai_supervisor import run_ai_supervisor

            await self._run_postmortem()
            result = await run_ai_supervisor()
            verdict = result.get("verdict") if isinstance(result, dict) else None
            reason = str(result.get("reasoning", "no result")) if isinstance(result, dict) else "empty result"
            logger.info(
                f"[ai_supervisor] Scheduled review complete: "
                f"verdict={verdict or 'NONE'}"
            )
            await self._record_ai_supervisor_outcome(verdict, reason)
        except Exception as exc:
            logger.error(
                f"[ai_supervisor] Scheduled review failed: {exc}",
                exc_info=True,
            )
            await self._record_ai_supervisor_outcome(None, str(exc))

    async def _evaluate_pair_blacklist(self):
        """Periodically evaluate pair performance and update blacklist.

        Runs every 6 hours. Adds underperforming pairs to blacklist and
        removes recovered pairs. Sends Telegram notifications on changes.
        """
        try:
            if not getattr(self.settings, 'ENABLE_PAIR_BLACKLIST', True):
                return

            logger.info("📊 Evaluating pair performance blacklist...")

            # Run evaluation (reads trade_history.json)
            result = evaluate_pair_blacklist()

            blacklisted = result.get('blacklisted_pairs', [])
            added = result.get('added_pairs', [])
            removed = result.get('removed_pairs', [])
            reasons = result.get('reasons', {})

            # Log summary
            if blacklisted:
                logger.warning(f"🚫 Blacklisted pairs ({len(blacklisted)}): {', '.join(blacklisted)}")
            else:
                logger.info("✅ No pairs blacklisted — all performing within thresholds")

            # Send Telegram notification if there were changes
            if (added or removed) and telegram_notifier._connected:
                msg_parts = ["📊 *Pair Blacklist Update*\n"]

                if added:
                    msg_parts.append("🚫 *Newly Blacklisted:*")
                    for pair in added:
                        reason = reasons.get(pair, 'underperforming')
                        msg_parts.append(f"  • {pair}: {reason}")
                    msg_parts.append("")

                if removed:
                    msg_parts.append("✅ *Recovered (removed from blacklist):*")
                    for pair in removed:
                        msg_parts.append(f"  • {pair}")
                    msg_parts.append("")

                if blacklisted:
                    msg_parts.append(f"📋 *Currently blacklisted:* {', '.join(blacklisted)}")
                else:
                    msg_parts.append("📋 *Currently blacklisted:* None")

                try:
                    await telegram_notifier.send_message('\n'.join(msg_parts))
                except Exception as e:
                    logger.warning(f"Failed to send blacklist notification: {e}")

            logger.info(f"📊 Blacklist evaluation complete: {len(blacklisted)} blacklisted, "
                       f"+{len(added)} added, -{len(removed)} removed")

        except Exception as e:
            logger.error(f"Error in pair blacklist evaluation: {e}")
            import traceback
            logger.error(traceback.format_exc())

    async def _evaluate_timeframe_performance(self):
        """Periodically evaluate disabled timeframes and auto-enable them if criteria are met.

        Criteria for re-enabling a disabled timeframe (e.g. H4):
        1. At least 14 days since it was disabled
        2. Active timeframes (H1+D1) have ≥30 trades in the evaluation window
        3. Active timeframes win rate ≥ 55%
        4. Active timeframes expectancy > 0 (positive avg profit per trade)
        5. H4 models exist and were recently retrained

        Also sends periodic performance reports via Telegram.
        """
        try:
            disabled_tfs_str = getattr(self.settings, 'DISABLED_TRADE_TIMEFRAMES', '')
            if not disabled_tfs_str or not disabled_tfs_str.strip():
                return  # Nothing disabled, nothing to evaluate

            locked_raw = getattr(self.settings, 'AUTO_TUNER_LOCKED_SETTINGS', '') or ''
            locked_settings = {s.strip().upper() for s in locked_raw.split(',') if s.strip()}
            if "DISABLED_TRADE_TIMEFRAMES" in locked_settings:
                logger.info("🔒 Skipping timeframe auto-reenable evaluation (DISABLED_TRADE_TIMEFRAMES is locked)")
                return

            disabled_tfs = [tf.strip() for tf in disabled_tfs_str.split(',') if tf.strip()]
            if not disabled_tfs:
                return

            # Load trade history
            if not TRADE_HISTORY_FILE.exists():
                return

            try:
                with open(TRADE_HISTORY_FILE, 'r', encoding='utf-8-sig') as f:
                    trades = json.load(f)
            except Exception as e:
                logger.error(f"Error loading trade history for evaluation: {e}")
                return

            from ..trade_evidence import parse_time, scope_closed_trades
            trades = scope_closed_trades(trades, self.settings)
            if not trades:
                return

            now = parse_time(datetime.now().isoformat())
            eval_window_days = 14  # Evaluate last 2 weeks
            eval_start = now - timedelta(days=eval_window_days)

            # Filter trades within evaluation window
            recent_trades = []
            for t in trades:
                try:
                    closed_at = parse_time(t.get('closed_at', ''))
                    if closed_at >= eval_start:
                        recent_trades.append(t)
                except (ValueError, TypeError):
                    continue

            if not recent_trades:
                logger.debug("📊 TF Evaluation: No recent trades in evaluation window")
                return

            # Split trades by active vs disabled timeframes
            active_trades = [t for t in recent_trades if t.get('timeframe') not in disabled_tfs]
            disabled_trades = [t for t in recent_trades if t.get('timeframe') in disabled_tfs]

            # Calculate active TF metrics
            active_count = len(active_trades)
            if active_count == 0:
                logger.info(f"📊 TF Evaluation: No active TF trades yet in last {eval_window_days} days")
                return

            active_wins = sum(1 for t in active_trades if t.get('total_profit', 0) > 0)
            active_win_rate = (active_wins / active_count * 100) if active_count > 0 else 0
            active_total_profit = sum(t.get('total_profit', 0) for t in active_trades)
            active_expectancy = active_total_profit / active_count if active_count > 0 else 0

            # Get active TF names for logging
            active_tf_set = set(t.get('timeframe', '?') for t in active_trades)
            active_tf_str = '+'.join(sorted(active_tf_set))

            logger.info(
                f"📊 TF Evaluation ({active_tf_str}): "
                f"{active_count} trades, WR={active_win_rate:.1f}%, "
                f"Exp=${active_expectancy:.2f}, Total=${active_total_profit:.2f}"
            )

            # Check re-enable criteria for each disabled TF
            for tf in disabled_tfs:
                should_enable = True
                reasons = []

                # Criterion 1: Minimum sample size
                min_trades = 30
                if active_count < min_trades:
                    should_enable = False
                    reasons.append(f"Need {min_trades} trades (have {active_count})")

                # Criterion 2: Win rate ≥ 55%
                min_wr = 55.0
                if active_win_rate < min_wr:
                    should_enable = False
                    reasons.append(f"Win rate {active_win_rate:.1f}% < {min_wr}%")

                # Criterion 3: Positive expectancy
                if active_expectancy <= 0:
                    should_enable = False
                    reasons.append(f"Expectancy ${active_expectancy:.2f} not positive")

                # Criterion 4: Models exist for this TF
                from pathlib import Path
                models_dir = Path("models")
                tf_models = list(models_dir.glob(f"*_{tf}.joblib")) if models_dir.exists() else []
                min_models = 5  # At least 5 pair models for the TF
                if len(tf_models) < min_models:
                    should_enable = False
                    reasons.append(f"Only {len(tf_models)} {tf} models (need {min_models})")

                if should_enable:
                    # Re-enable the timeframe!
                    new_disabled = [t for t in disabled_tfs if t != tf]
                    new_disabled_str = ','.join(new_disabled)
                    self.settings.DISABLED_TRADE_TIMEFRAMES = new_disabled_str

                    msg = (
                        f"✅ Auto-enabled {tf} timeframe!\n\n"
                        f"📊 {active_tf_str} Performance (last {eval_window_days}d):\n"
                        f"• Trades: {active_count}\n"
                        f"• Win Rate: {active_win_rate:.1f}%\n"
                        f"• Expectancy: ${active_expectancy:.2f}/trade\n"
                        f"• Total P/L: ${active_total_profit:.2f}\n"
                        f"• {tf} Models: {len(tf_models)} ready\n\n"
                        f"⚠️ {tf} will now generate trade signals.\n"
                        f"Update .env DISABLED_TRADE_TIMEFRAMES= to persist."
                    )
                    logger.info(f"✅ Auto-enabled {tf}: all criteria met!")

                    if telegram_notifier._connected:
                        try:
                            await telegram_notifier.send_message(msg)
                        except:
                            pass
                else:
                    reason_str = ' | '.join(reasons)
                    logger.info(f"⏳ {tf} stays disabled: {reason_str}")

                    # Send weekly Telegram update (every ~168 hours, check via day-of-week)
                    if now.weekday() == 0 and now.hour < 6:  # Monday early morning
                        report = (
                            f"📊 Weekly {tf} Evaluation Report\n\n"
                            f"{active_tf_str} Performance (last {eval_window_days}d):\n"
                            f"• Trades: {active_count}\n"
                            f"• Win Rate: {active_win_rate:.1f}%\n"
                            f"• Expectancy: ${active_expectancy:.2f}/trade\n"
                            f"• Total P/L: ${active_total_profit:.2f}\n\n"
                            f"❌ {tf} NOT re-enabled:\n{reason_str}\n\n"
                            f"Will check again in next cycle."
                        )
                        if telegram_notifier._connected:
                            try:
                                await telegram_notifier.send_message(report)
                            except:
                                pass

        except Exception as e:
            logger.error(f"Error in timeframe evaluation: {e}")
            import traceback
            logger.error(traceback.format_exc())

    async def start(self):
        """Start the market monitor"""
        if self.is_running:
            logger.warning("Monitor already running")
            return

        logger.info("Starting Market Monitor...")

        # Initialize Telegram (non-blocking - don't fail startup if Telegram fails)
        try:
            await asyncio.wait_for(telegram_notifier.connect(), timeout=15)
        except asyncio.TimeoutError:
            logger.warning("Telegram connection timed out - continuing without Telegram")
        except asyncio.CancelledError:
            logger.warning("Telegram connection cancelled - continuing without Telegram")
        except Exception as e:
            logger.warning(f"Telegram connection failed: {e} - continuing without Telegram")

        # Send startup message
        if telegram_notifier._connected:
            await telegram_notifier.send_startup_message()

        # Initialize MT5 if auto-trading is enabled
        if self.settings.MT5_AUTO_TRADE:
            mt5_connected = await mt5_trader.connect()
            if mt5_connected:
                logger.info("🤖 MT5 Auto Trading enabled and connected")

                # Register callback for consecutive loss tracking
                mt5_trader.set_trade_close_callback(
                    lambda is_loss, trade_info: self._update_consecutive_loss_count(is_loss, trade_info)
                )
                logger.info("📊 Consecutive loss tracking enabled")

                # Retry untraded signals from previous session
                await self._retry_untraded_signals()
            else:
                logger.warning("⚠️ MT5 Auto Trading enabled but connection failed")

        # Check for outdated models BEFORE first monitoring cycle
        from ..ml.trainer import get_outdated_models
        outdated = await asyncio.to_thread(get_outdated_models, self.settings.RETRAIN_INTERVAL_HOURS)
        startup_cloud_recovery_scheduled = False
        if outdated and getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True):
            logger.warning(
                f"⚠️ Found {len(outdated)} outdated models at startup; "
                "refreshing from GitHub in the background"
            )
            asyncio.create_task(self._startup_cloud_model_recovery())
            startup_cloud_recovery_scheduled = True

        # Check for CRITICALLY outdated models (e.g., app was off for a week)
        critically_outdated = await asyncio.to_thread(get_outdated_models, self.settings.FORCE_RETRAIN_AFTER_HOURS)

        if critically_outdated:
            # Models are too old - MUST retrain before any trading
            logger.error(f"🚨 CRITICAL: {len(critically_outdated)} models are > {self.settings.FORCE_RETRAIN_AFTER_HOURS}h old!")
            if getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True):
                logger.warning("⛔ Trading BLOCKED until cloud training/download refreshes expired models")
                if not startup_cloud_recovery_scheduled and not self._cloud_training_in_progress:
                    asyncio.create_task(self._cloud_training_task())
            else:
                logger.warning("⛔ Trading BLOCKED until models are retrained (market may have changed significantly)")
                logger.info("🔄 Starting mandatory retrain...")
                await self._check_and_retrain_outdated_models()
                logger.info("✅ Mandatory retrain complete, trading unlocked")
            self._needs_background_retrain = False

        elif outdated:
            logger.warning(f"⚠️ Found {len(outdated)} outdated models at startup (> {self.settings.RETRAIN_INTERVAL_HOURS}h)")
            if getattr(self.settings, 'ENABLE_CLOUD_TRAINING', True):
                logger.info("Cloud training/download recovery is responsible for refreshing outdated models")
                self._needs_background_retrain = False
            elif self.settings.RETRAIN_ON_STARTUP:
                logger.info("🔄 RETRAIN_ON_STARTUP=True, retraining before first signal...")
                await self._check_and_retrain_outdated_models()
                logger.info("✅ Retrain complete, proceeding with monitoring")
                self._needs_background_retrain = False
            else:
                logger.info("💡 Using existing models for first cycle (RETRAIN_ON_STARTUP=False)")
                logger.info("💡 Models will be retrained after first monitoring cycle")
                self._needs_background_retrain = True
        else:
            logger.info("✅ All models are up-to-date")
            self._needs_background_retrain = False

        # Create scheduler with job defaults
        self.scheduler = AsyncIOScheduler(
            job_defaults={
                'coalesce': True,  # Combine multiple pending runs into one
                'max_instances': 1,  # Only one instance of each job at a time
                'misfire_grace_time': 60  # Allow 60 seconds grace for misfired jobs
            }
        )

        # Add News Schedule Refresh - Check every 4 hours (consumes 6 calls/day out of 250 limit)
        self.scheduler.add_job(
            self._refresh_news_task,
            IntervalTrigger(hours=4),
            id='refresh_news',
            name='Refresh News Schedule',
            replace_existing=True,
            max_instances=1,
            coalesce=True
        )

        # Add position monitoring job (frequent - for trailing stop, breakeven, partial close)
        position_interval = getattr(self.settings, 'POSITION_CHECK_INTERVAL', 30)
        self.scheduler.add_job(
            self._position_monitoring_loop,
            IntervalTrigger(seconds=position_interval),
            id='monitor_positions',
            name='Position Monitoring',
            replace_existing=True,
            max_instances=1,
            coalesce=True
        )

        # Add signal generation job (less frequent - for new signals)
        signal_interval = getattr(self.settings, 'SIGNAL_CHECK_INTERVAL', 60)
        self.scheduler.add_job(
            self._signal_monitoring_loop,
            IntervalTrigger(seconds=signal_interval),
            id='monitor_signals',
            name='Signal Generation',
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=120  # Allow 2 minutes grace for signal job
        )

        # Add local retraining job only when explicitly enabled. In normal
        # unattended mode the PC stays light and GitHub Actions trains models.
        retrain_check_hours = getattr(self.settings, 'RETRAIN_CHECK_INTERVAL_HOURS', 4)
        if getattr(self.settings, 'ENABLE_AUTO_RETRAIN', False):
            self.scheduler.add_job(
                self._check_and_retrain_outdated_models,
                IntervalTrigger(hours=retrain_check_hours),
                id='retrain_models',
                name='Local Model Retraining Check',
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=300
            )
        else:
            logger.info("Local auto-retrain scheduler disabled; using cloud model refresh.")

        # Check cloud model release periodically. The downloader skips unchanged assets.
        self.scheduler.add_job(
            self._download_cloud_models_task,
            IntervalTrigger(hours=6, start_date=datetime.now() + timedelta(minutes=5)),
            id='download_cloud_models',
            name='Download Cloud Models',
            replace_existing=True,
            max_instances=1,
            coalesce=True
        )

        # Add cloud training job. This exports MT5 broker data locally, trains in
        # GitHub Actions, downloads the resulting models, then clears model cache.
        self._schedule_cloud_training_job()

        # Add pair-timeframe scoring job - keeps signal gate aligned with live/model performance
        if getattr(self.settings, 'ENABLE_PAIR_TIMEFRAME_SCORING', True):
            self.scheduler.add_job(
                self._evaluate_pair_timeframe_scores_task,
                IntervalTrigger(hours=6, start_date=datetime.now() + timedelta(minutes=10)),
                id='pair_timeframe_scoring',
                name='Pair-Timeframe Scoring',
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=600
            )

        # Add timeframe performance evaluation job - check every 6 hours
        self.scheduler.add_job(
            self._evaluate_timeframe_performance,
            IntervalTrigger(hours=6, start_date=datetime.now() + timedelta(minutes=15)),
            id='tf_evaluation',
            name='Timeframe Performance Evaluation',
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=600
        )

        # Add auto-tuner job - adjust settings based on balance + history every 6 hours
        self.scheduler.add_job(
            self._run_auto_tuner,
            IntervalTrigger(hours=6, start_date=datetime.now() + timedelta(minutes=20)),
            id='auto_tuner',
            name='Auto-Tuner (adaptive settings)',
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=600
        )

        self._schedule_learning_jobs()

        # Add pair blacklist evaluation job - re-evaluate every 6 hours
        # Auto-disable consistently losing pairs and auto-recover when they improve
        if getattr(self.settings, 'ENABLE_PAIR_BLACKLIST', True):
            blacklist_hours = getattr(self.settings, 'BLACKLIST_COOLDOWN_HOURS', 24)
            # Re-evaluate at most every BLACKLIST_COOLDOWN_HOURS, but no less often than 6 hours
            blacklist_eval_interval = max(6, min(blacklist_hours, 24))
            self.scheduler.add_job(
                self._evaluate_pair_blacklist,
                IntervalTrigger(hours=blacklist_eval_interval),
                id='pair_blacklist_eval',
                name='Pair Performance Blacklist Evaluation',
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=600
            )
            logger.info(f"📅 Pair blacklist evaluation scheduled every {blacklist_eval_interval}h")

        if getattr(self.settings, 'ENABLE_AUTO_RETRAIN', False):
            logger.info(f"📅 Local retrain check scheduled every {retrain_check_hours}h (retrain if model > {self.settings.RETRAIN_INTERVAL_HOURS}h old)")
        else:
            logger.info(f"📅 Cloud model freshness window: {self.settings.RETRAIN_INTERVAL_HOURS}h; local retrain disabled")

        self.scheduler.start()
        self.is_running = True
        self.started_at = datetime.now()

        # Run initial auto-tune so settings reflect balance + history before first trade
        try:
            await self._run_auto_tuner()
        except Exception as e:
            logger.warning(f"Initial auto-tuner run failed (non-fatal): {e}")

        # Run initial blacklist evaluation so bad pairs are filtered before first signal
        if getattr(self.settings, 'ENABLE_PAIR_BLACKLIST', True):
            try:
                await self._evaluate_pair_blacklist()
            except Exception as e:
                logger.warning(f"Initial blacklist evaluation failed (non-fatal): {e}")

        # Run initial pair-timeframe scoring before first signal gate decisions
        if getattr(self.settings, 'ENABLE_PAIR_TIMEFRAME_SCORING', True):
            try:
                await self._evaluate_pair_timeframe_scores_task()
            except Exception as e:
                logger.warning(f"Initial pair-timeframe scoring failed (non-fatal): {e}")

        # Run initial analysis (positions first, then signals)
        await self._position_monitoring_loop()
        await self._signal_monitoring_loop()

        logger.info(f"Market Monitor started. Position check: {position_interval}s, Signal check: {signal_interval}s")

        # Run background retrain AFTER first monitoring cycle completes
        if self._needs_background_retrain:
            logger.info("🔄 Starting background model retrain...")
            # Run retrain in background task (asyncio already imported at module level)
            asyncio.create_task(self._background_retrain())

    async def stop(self):
        """Stop the market monitor"""
        if not self.is_running:
            logger.warning("Monitor not running")
            return

        logger.info("Stopping Market Monitor...")

        if self.scheduler:
            self.scheduler.shutdown(wait=False)
            self.scheduler = None
        if self._signal_executor:
            self._signal_executor.shutdown(wait=False, cancel_futures=True)
            self._signal_executor = None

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
            job = self.scheduler.get_job('monitor_signals')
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

    def get_risk_management_status(self):
        """Get current risk management metrics"""
        from ..schemas import RiskManagementStatus

        open_positions = self._get_open_positions_count()
        daily_risk = self._get_daily_risk_exposure()

        # Get correlation warnings with direction info
        warnings = []
        if mt5_trader.connected:
            positions = mt5_trader.get_open_positions()
            if positions:
                # Build pair -> direction map
                pair_directions = {}
                for pos in positions:
                    pair_name = pos.get('symbol', '').replace('m', '').replace('.s', '').replace('pro', '').upper()
                    pos_type = pos.get('type', '')
                    direction = '📈' if pos_type in [0, 'buy', 'BUY'] else '📉'  # 📈=LONG, 📉=SHORT
                    pair_directions[pair_name] = direction

                open_pairs = set(pair_directions.keys())
                seen = set()
                for pair in open_pairs:
                    correlated = CORRELATED_PAIRS.get(pair, [])
                    for other_pair in open_pairs:
                        if other_pair != pair and other_pair in correlated:
                            # Create unique key to avoid duplicates
                            key = tuple(sorted([pair, other_pair]))
                            if key not in seen:
                                seen.add(key)
                                dir1 = pair_directions.get(pair, '?')
                                dir2 = pair_directions.get(other_pair, '?')
                                # Same direction = ⚠️ conflict, opposite = ✅ hedge
                                if dir1 == dir2:
                                    warnings.append(f"{pair} {dir1} ⚠️ {other_pair} {dir2}")
                                else:
                                    warnings.append(f"{pair} {dir1} ✅ {other_pair} {dir2}")

        # warnings already deduplicated via 'seen' set

        # Get adaptive limits based on strategy mode
        limits = self._get_effective_limits()
        max_positions = limits['max_open_positions']
        max_risk = limits['max_daily_risk_percent']

        return RiskManagementStatus(
            open_positions=open_positions,
            max_positions=max_positions,
            daily_risk_percent=round(daily_risk, 2),
            max_daily_risk_percent=max_risk,
            positions_available=max(0, max_positions - open_positions),
            risk_available_percent=round(max(0, max_risk - daily_risk), 2),
            correlation_warnings=warnings,
            strategy_mode=limits['strategy_mode']  # Add strategy mode to response
        )

    async def analyze_now(self, pair: str = None) -> Dict[str, Signal]:
        """Manually trigger analysis"""
        pairs = [pair] if pair else TRADING_PAIRS

        for p in pairs:
            await self._analyze_pair(p, PRIMARY_TIMEFRAME)

        return {k: v for k, v in self.last_signals.items() if pair is None or k.startswith(pair)}


# Global instance
market_monitor = MarketMonitor()
