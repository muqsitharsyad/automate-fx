"""
Telegram Notifier Module - Send trading signals to Telegram
"""
import asyncio
import ssl
import aiohttp
from typing import Optional
from datetime import datetime
from loguru import logger

try:
    from telegram import Bot
    from telegram.error import TelegramError
    HAS_TELEGRAM = True
except ImportError:
    HAS_TELEGRAM = False
    logger.warning("python-telegram-bot not installed")

from ..config import (
    get_settings,
    get_balance_scaled_safety_limits,
    get_dynamic_daily_profit_target,
    PAIR_NAMES,
    TRADING_PAIRS,
    SIGNAL_TIMEFRAMES,
)
from ..schemas import Signal, SignalSide, ConfidenceLevel


class TelegramNotifier:
    """Send notifications to Telegram"""
    
    def __init__(self):
        self.settings = get_settings()
        self._bot: Optional[Bot] = None
        self._connected = False
        self._http_fallback = False
    
    @property
    def is_configured(self) -> bool:
        """Check if Telegram is configured"""
        token = self.settings.TELEGRAM_BOT_TOKEN
        chat_id = self.settings.TELEGRAM_CHAT_ID
        # Validate token format (should be like "123456789:ABCdefGHIjklMNOpqrsTUVwxyz")
        if not token or not chat_id:
            return False
        if token == "your_bot_token_here" or chat_id == "your_chat_id_here":
            return False
        return True
    
    async def connect(self) -> bool:
        """Initialize Telegram bot connection"""
        if not self.is_configured:
            logger.warning("Telegram not configured. Please set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")
            return False
        
        # Always use HTTP API for stability (no pool timeout issues)
        # ssl=False bypasses certificate verification for proxies/firewalls that intercept TLS
        _ssl_ctx = ssl.create_default_context()
        _ssl_ctx.check_hostname = False
        _ssl_ctx.verify_mode = ssl.CERT_NONE
        try:
            url = f"https://api.telegram.org/bot{self.settings.TELEGRAM_BOT_TOKEN}/getMe"
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10), ssl=_ssl_ctx) as resp:
                    data = await resp.json()
                    if data.get("ok"):
                        username = data.get("result", {}).get("username", "unknown")
                        logger.info(f"Connected to Telegram bot: @{username}")
                        self._connected = True
                        self._http_fallback = True  # Always use HTTP
                        return True
                    else:
                        error_msg = data.get("description", "Unknown error")
                        logger.error(f"Telegram API error: {error_msg}")
                        return False
        except asyncio.CancelledError:
            logger.warning("Telegram connection was cancelled")
            self._connected = False
            return False
        except aiohttp.ClientConnectorError as e:
            logger.error(f"Failed to connect to Telegram (network issue): {type(e).__name__}: {e}")
            self._connected = False
            return False
        except asyncio.TimeoutError:
            logger.error("Failed to connect to Telegram: Connection timeout")
            self._connected = False
            return False
        except Exception as e:
            error_msg = str(e) if str(e) else type(e).__name__
            logger.error(f"Failed to connect to Telegram: {error_msg}")
            self._connected = False
            return False
    
    def _format_signal_message(self, signal: Signal, traded: bool = False, skip_reason: Optional[str] = None) -> str:
        """Format signal as clean, mobile-friendly Telegram message

        Args:
            signal: The signal to format
            traded: Whether MT5 executed the trade successfully
            skip_reason: If not traded, the reason why
        """
        pair_name = PAIR_NAMES.get(signal.pair, signal.pair)

        # Execution status header
        if traded:
            exec_status = "✅ EXECUTED"
        elif skip_reason:
            exec_status = f"⚠️ SKIPPED: {skip_reason}"
        else:
            exec_status = "📡 SIGNAL ONLY"

        # Direction
        if signal.side == SignalSide.LONG:
            direction = "🟢 BUY"
        elif signal.side == SignalSide.SHORT:
            direction = "🔴 SELL"
        else:
            direction = "⚪ WAIT"
        
        # Confidence stars (recalibrated for MIN_CONFIDENCE=0.70)
        if signal.confidence >= 0.85:
            stars = "⭐⭐⭐⭐⭐"
        elif signal.confidence >= 0.80:
            stars = "⭐⭐⭐⭐"
        elif signal.confidence >= 0.75:
            stars = "⭐⭐⭐"
        elif signal.confidence >= 0.70:
            stars = "⭐⭐"
        else:
            stars = "⭐"
        
        # Format prices
        decimals = 3 if 'JPY' in signal.pair else 5
        if signal.pair in ['XAUUSD', 'XAGUSD']:
            decimals = 2

        # Use MT5 executed price if available (otherwise signal entry)
        executed_price = getattr(signal, 'mt5_executed_price', None)
        entry = f"{signal.entry_price:.{decimals}f}"
        if traded and executed_price:
            entry_actual = f"{executed_price:.{decimals}f}"
            entry_display = f"{entry_actual} _(signal: {entry})_" if abs(executed_price - signal.entry_price) > (10 ** -decimals) else entry_actual
        else:
            entry_display = entry
        entry_min = f"{signal.entry_zone_min:.{decimals}f}" if signal.entry_zone_min else entry
        entry_max = f"{signal.entry_zone_max:.{decimals}f}" if signal.entry_zone_max else entry
        sl = f"{signal.stop_loss:.{decimals}f}" if signal.stop_loss else "-"
        tp1 = f"{signal.take_profit_1:.{decimals}f}" if signal.take_profit_1 else "-"
        tp2 = f"{signal.take_profit_2:.{decimals}f}" if signal.take_profit_2 else "-"
        tp3 = f"{signal.take_profit_3:.{decimals}f}" if signal.take_profit_3 else "-"
        
        # Pip calculations
        pip_val = signal.pip_value if signal.pip_value else 0.0001
        tp1_pips = abs(signal.take_profit_1 - signal.entry_price) / pip_val if signal.take_profit_1 else 0
        tp2_pips = abs(signal.take_profit_2 - signal.entry_price) / pip_val if signal.take_profit_2 else 0
        tp3_pips = abs(signal.take_profit_3 - signal.entry_price) / pip_val if signal.take_profit_3 else 0
        
        # Dynamic TP partial-close percentages (from generator's tp_levels[*].size)
        # Falls back to 33/33/34 only if data missing.
        def _pct(idx: int, default: int) -> str:
            try:
                if signal.take_profit_levels and idx < len(signal.take_profit_levels):
                    sz = signal.take_profit_levels[idx].get('size')
                    if sz is not None:
                        return f"{int(round(float(sz) * 100))}%"
            except (TypeError, ValueError, AttributeError):
                pass
            return f"{default}%"
        tp1_pct = _pct(0, 40)
        tp2_pct = _pct(1, 35)
        tp3_pct = _pct(2, 25)
        
        # Timeframe type
        tf_type = {'H1': 'Intraday', 'H4': 'Swing', 'D1': 'Position'}.get(signal.timeframe, 'Trade')
        
        # Valid until - show actual time with AM/PM format
        validity = ""
        if signal.valid_until:
            validity = signal.valid_until.strftime("%I:%M %p")
        
        # SL pips with fallback
        sl_pips = signal.sl_pips if signal.sl_pips else 0
        risk_reward = signal.risk_reward_ratio if signal.risk_reward_ratio else 0
        position_size = signal.position_size if signal.position_size else 0
        potential_loss = signal.potential_loss if signal.potential_loss else 0
        
        # ===== Reliability / lot-sizing badges =====
        # Show probationary + live throttle so user understands lot reduction
        badges = []
        is_prob = getattr(signal, 'is_probationary', False)
        live_mult = float(getattr(signal, 'live_perf_multiplier', 1.0) or 1.0)
        live_ratio = getattr(signal, 'live_perf_ratio', None)
        strat = getattr(signal, 'strategy_mode', None)
        if strat:
            mode_emoji = {'AGGRESSIVE': '⚡', 'HYBRID': '⚖️', 'PRO_TRADER': '🛡️'}.get(strat, '🎯')
            badges.append(f"{mode_emoji} {strat}")
        if is_prob:
            badges.append("⚗️ PROBATION (lot 50%)")
        if live_mult < 1.0 and live_ratio is not None:
            badges.append(f"📉 LIVE THROTTLE {int(live_mult*100)}% (ratio {live_ratio:.0%})")
        elif live_ratio is not None and live_mult >= 1.0:
            badges.append(f"✅ LIVE OK ({live_ratio:.0%} of backtest)")
        badges_line = " | ".join(badges) if badges else ""
        
        # Build clean message
        message = f"""
{direction} *{pair_name}* | {signal.timeframe} | {tf_type}
{exec_status}
━━━━━━━━━━━━━━━━━━━━

📍 *Entry:* `{entry_display}`
   └ Zone: `{entry_min}` - `{entry_max}`
🛑 *SL:* `{sl}` ({sl_pips:.0f} pips)

🎯 *TP1:* `{tp1}` (+{tp1_pips:.0f} pips) → {tp1_pct}
🎯 *TP2:* `{tp2}` (+{tp2_pips:.0f} pips) → {tp2_pct}
🎯 *TP3:* `{tp3}` (+{tp3_pips:.0f} pips) → {tp3_pct}

━━━━━━━━━━━━━━━━━━━━
📊 *R:R* 1:{risk_reward:.1f} | *Conf:* {signal.confidence:.0%} {stars}
💰 *Lot:* {position_size:.2f} | *Risk:* ${potential_loss:.2f}
"""
        if badges_line:
            message += f"{badges_line}\n"

        # Add trend info if available
        if signal.technical_analysis:
            ta = signal.technical_analysis
            trend_icon = "📈" if ta.trend_direction == "bullish" else ("📉" if ta.trend_direction == "bearish" else "➡️")
            message += f"{trend_icon} *Trend:* {ta.trend_direction.title()} ({ta.trend_strength})\n"
        
        # Add key patterns if any
        if signal.candlestick_patterns:
            patterns = [p.name for p in signal.candlestick_patterns[:2]]
            if patterns:
                message += f"🕯 *Pattern:* {', '.join(patterns)}\n"
        
        # Add top reasons (max 3, clean prefixes) — bug fix: was [2:5] which dropped first 2 items
        if signal.rationale:
            cleaned: list[str] = []
            for r in signal.rationale:
                if not r:
                    continue
                # Strip common emoji/check prefixes for compact display
                txt = r
                for pref in ('✓ ', '✅ ', '📈 ', '📉 ', '⚠️ ', '⚡ '):
                    if txt.startswith(pref):
                        txt = txt[len(pref):]
                        break
                cleaned.append(txt.strip())
                if len(cleaned) >= 3:
                    break
            if cleaned:
                message += "\n💡 *Reasons:*\n"
                for r in cleaned:
                    message += f"• {r}\n"
        
        # Footer
        message += f"""
━━━━━━━━━━━━━━━━━━━━
⏱ Valid: {validity} | ID: `{signal.id}`

_Move SL → BE after TP1_
_⚠️ Not financial advice_
"""
        
        return message
    
    async def _send_via_http(self, message: str, parse_mode: str = 'Markdown') -> bool:
        """Send message via HTTP API fallback"""
        _ssl_ctx = ssl.create_default_context()
        _ssl_ctx.check_hostname = False
        _ssl_ctx.verify_mode = ssl.CERT_NONE
        try:
            url = f"https://api.telegram.org/bot{self.settings.TELEGRAM_BOT_TOKEN}/sendMessage"
            data = {
                'chat_id': self.settings.TELEGRAM_CHAT_ID,
                'text': message,
                'parse_mode': parse_mode
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=data, ssl=_ssl_ctx) as resp:
                    result = await resp.json()
                    if result.get("ok"):
                        return True
                    else:
                        logger.error(f"HTTP send failed: {result.get('description')}")
                        return False
        except Exception as e:
            logger.error(f"HTTP fallback send error: {e}")
            return False
    
    async def send_signal(self, signal: Signal, traded: bool = False, skip_reason: Optional[str] = None) -> bool:
        """Send signal notification to Telegram

        Args:
            signal: The signal to send
            traded: Whether MT5 executed the trade successfully
            skip_reason: If not traded, the reason why
        """
        if not self._connected:
            await self.connect()

        if not self._connected:
            logger.warning("Telegram not connected, skipping notification")
            return False

        # Only send for actionable signals with good confidence
        if signal.side in [SignalSide.NONE, SignalSide.WAIT]:
            logger.debug(f"Skipping notification for {signal.side.value} signal")
            return False

        if signal.confidence < self.settings.MIN_CONFIDENCE:
            logger.debug(f"Skipping notification, confidence {signal.confidence:.2%} below threshold")
            return False

        message = self._format_signal_message(signal, traded=traded, skip_reason=skip_reason)

        # Use HTTP fallback if needed
        if self._http_fallback:
            success = await self._send_via_http(message)
        else:
            try:
                await self._bot.send_message(
                    chat_id=self.settings.TELEGRAM_CHAT_ID,
                    text=message,
                    parse_mode='Markdown'
                )
                success = True
            except TelegramError as e:
                logger.error(f"Failed to send Telegram message: {e}")
                success = False
            except Exception as e:
                logger.error(f"Unexpected error sending Telegram message: {e}")
                success = False

        if success:
            logger.info(f"Telegram notification sent for {signal.pair} {signal.side.value}")
        return success
    
    async def send_message(self, message: str) -> bool:
        """Send a custom message to Telegram"""
        if not self._connected:
            await self.connect()
        
        if not self._connected:
            return False
        
        # Use HTTP fallback if needed
        if self._http_fallback:
            return await self._send_via_http(message)
        
        try:
            await self._bot.send_message(
                chat_id=self.settings.TELEGRAM_CHAT_ID,
                text=message,
                parse_mode='Markdown'
            )
            return True
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            return False
    
    async def send_startup_message(self) -> bool:
        """Send startup notification with current automation settings."""
        interval = getattr(self.settings, 'SIGNAL_CHECK_INTERVAL', None) \
            or getattr(self.settings, 'MONITOR_INTERVAL_SECONDS', 60)
        pair_list = ", ".join(PAIR_NAMES.get(pair, pair) for pair in TRADING_PAIRS)
        timeframe_list = ", ".join(SIGNAL_TIMEFRAMES)
        cloud_state = "ON" if getattr(self.settings, "ENABLE_CLOUD_TRAINING", True) else "OFF"
        cloud_hours = getattr(self.settings, "CLOUD_TRAINING_INTERVAL_HOURS", 24)
        target = get_dynamic_daily_profit_target(self.settings.ACCOUNT_SIZE)
        safety_limits = get_balance_scaled_safety_limits(self.settings.ACCOUNT_SIZE)
        target_mode = str(getattr(self.settings, "DAILY_PROFIT_TARGET_MODE", "AUTO")).upper()
        target_action = str(getattr(self.settings, "DAILY_TARGET_ACTION", "PROTECT")).upper()
        safety_state = "ON" if getattr(self.settings, "REAL_TRADING_SAFETY_MODE", True) else "OFF"

        message = """
*Automate Analysis Forex Started*

*Monitoring:* {pairs}
*Timeframes:* {timeframes}
*Cloud training:* {cloud_state} / every {cloud_hours}h
*Daily minimum target:* ${target:.2f} ({target_mode}/{target_action})
*Safety mode:* {safety_state} / max risk {risk:.2%}, max positions {positions}

Real-time analysis active.
Telegram notifications enabled.

_Signal check interval: {interval}s_
_Min confidence: {confidence:.0%}_
""".format(
            pairs=pair_list,
            timeframes=timeframe_list,
            cloud_state=cloud_state,
            cloud_hours=cloud_hours,
            target=target,
            target_mode=target_mode,
            target_action=target_action,
            safety_state=safety_state,
            risk=safety_limits["max_risk_per_trade"],
            positions=safety_limits["max_open_positions"],
            interval=interval,
            confidence=self.settings.MIN_CONFIDENCE
        )

        return await self.send_message(message)

    async def send_daily_summary(self, signals_today: list) -> bool:
        """Send daily summary of signals"""
        if not signals_today:
            message = "📊 *Daily Summary*\n\nNo trading signals today."
        else:
            message = f"📊 *Daily Summary*\n\n"
            message += f"Total signals: {len(signals_today)}\n\n"
            
            for signal in signals_today[:10]:
                try:
                    side = getattr(signal, 'side', None)
                    side_val = side.value if side is not None else '?'
                    emoji = "🟢" if side == SignalSide.LONG else ("🔴" if side == SignalSide.SHORT else "⚪")
                    conf = float(getattr(signal, 'confidence', 0) or 0)
                    pair = getattr(signal, 'pair', '?')
                    message += f"{emoji} {pair} {side_val} ({conf:.0%})\n"
                except Exception as e:
                    logger.warning(f"Failed to format signal in daily summary: {e}")
                    continue
        
        return await self.send_message(message)
    
    async def test_connection(self) -> dict:
        """Test Telegram connection and return status"""
        result = {
            'configured': self.is_configured,
            'connected': False,
            'bot_username': None,
            'error': None
        }
        
        if not self.is_configured:
            result['error'] = "Telegram not configured"
            return result
        
        try:
            connected = await self.connect()
            result['connected'] = connected
            
            if connected and self._bot:
                me = await self._bot.get_me()
                result['bot_username'] = me.username
                
                # Send test message
                await self.send_message("✅ *Test Message*\n\nTelegram connection successful!")
        except Exception as e:
            result['error'] = str(e)
        
        return result
    
    async def send_tp_hit_notification(self, trade_info: dict, tp_level: int, profit: float, close_price: float, partial_closed: bool = True) -> bool:
        """Send notification when Take Profit is hit
        
        Args:
            partial_closed: If True (default), TP triggered an actual position close (partial or full)
                            and `profit` is REAL realized P/L. If False, TP price was only TOUCHED
                            (small-lot scenario where no close happened) and `profit` is the
                            UNREALIZED floating P/L at the moment of touch — not money in the bank.
        """
        pair = trade_info.get('pair', 'Unknown')
        pair_name = PAIR_NAMES.get(pair.replace('m', '').upper(), pair)
        side = trade_info.get('side', 'unknown')
        entry_price = trade_info.get('entry_price', 0)
        timeframe = trade_info.get('timeframe', '?')
        
        # Get TP values
        tp1 = trade_info.get('tp1', 0)
        tp2 = trade_info.get('tp2', 0)
        tp3 = trade_info.get('tp3', 0)
        
        # Direction emoji
        direction = "🟢 BUY" if side in ['buy', 'long'] else "🔴 SELL"
        
        # Format prices
        decimals = 3 if 'JPY' in pair.upper() else 5
        if 'XAU' in pair.upper() or 'XAG' in pair.upper():
            decimals = 2
        
        # TP status indicators
        tp1_status = "✅" if trade_info.get('tp1_hit', False) or tp_level >= 1 else "⏳"
        tp2_status = "✅" if trade_info.get('tp2_hit', False) or tp_level >= 2 else "⏳"
        tp3_status = "✅" if trade_info.get('tp3_hit', False) or tp_level >= 3 else "⏳"
        
        # Pre-format TP values
        tp1_str = f"{tp1:.{decimals}f}" if tp1 else "-"
        tp2_str = f"{tp2:.{decimals}f}" if tp2 else "-"
        tp3_str = f"{tp3:.{decimals}f}" if tp3 else "-"
        
        if not partial_closed:
            # TP level only TOUCHED — no actual close, profit is floating/unrealized.
            # This avoids misleading the user into thinking $X is locked when it isn't.
            message = f"""
👀 *TP{tp_level} TOUCHED* | {pair_name} {timeframe}
━━━━━━━━━━━━━━━━━━━━

{direction} @ `{entry_price:.{decimals}f}`
📍 *Touched at:* `{close_price:.{decimals}f}`
📈 *Floating P/L:* {'+' if profit >= 0 else ''}${profit:.2f} _(not yet realized)_

⚠️ Lot terlalu kecil untuk partial close.
🛡️ SL akan dipindah ke breakeven, trailing stop aktif.
Final profit ditentukan saat posisi benar-benar tertutup.

*TP Levels:*
{tp1_status} TP1: `{tp1_str}`
{tp2_status} TP2: `{tp2_str}`
{tp3_status} TP3: `{tp3_str}`
━━━━━━━━━━━━━━━━━━━━
"""
            return await self.send_message(message)
        
        # Calculate total realized profit
        # `realized_profit` in trade_info is updated by _record_partial_close BEFORE this notifier
        # is called, so it ALREADY includes the current `profit` for partial-close paths.
        stored_realized = trade_info.get('realized_profit', 0) or 0
        if tp_level == 3:
            total_realized = profit  # Full close: profit is NET final from MT5
        elif stored_realized > 0:
            total_realized = stored_realized  # Already accumulated by _record_partial_close
        else:
            total_realized = profit  # Fallback
        
        message = f"""
🎯 *TP{tp_level} HIT!* | {pair_name} {timeframe}
━━━━━━━━━━━━━━━━━━━━

{direction} @ `{entry_price:.{decimals}f}`
📍 *Closed at:* `{close_price:.{decimals}f}`
💰 *Profit:* +${profit:.2f}

*TP Levels:*
{tp1_status} TP1: `{tp1_str}`
{tp2_status} TP2: `{tp2_str}`
{tp3_status} TP3: `{tp3_str}`

💵 *Total Realized:* +${total_realized:.2f}
━━━━━━━━━━━━━━━━━━━━
"""
        
        return await self.send_message(message)
    
    async def send_sl_hit_notification(self, trade_info: dict, loss: float, close_price: float) -> bool:
        """Send notification when Stop Loss is hit"""
        pair = trade_info.get('pair', 'Unknown')
        pair_name = PAIR_NAMES.get(pair.replace('m', '').upper(), pair)
        side = trade_info.get('side', 'unknown')
        entry_price = trade_info.get('entry_price', 0)
        stop_loss = trade_info.get('stop_loss', 0)
        timeframe = trade_info.get('timeframe', '?')
        
        # Direction emoji
        direction = "🟢 BUY" if side in ['buy', 'long'] else "🔴 SELL"
        
        # Format prices
        decimals = 3 if 'JPY' in pair.upper() else 5
        if 'XAU' in pair.upper() or 'XAG' in pair.upper():
            decimals = 2
        
        # Check if any TP was hit before SL
        tp_hits = []
        if trade_info.get('tp1_hit', False):
            tp_hits.append("TP1")
        if trade_info.get('tp2_hit', False):
            tp_hits.append("TP2")
        
        # loss parameter is now the NET profit from MT5 (already includes partial closes)
        # So we just use it directly, no need to add realized_profit
        realized = trade_info.get('realized_profit', 0)
        # net_result = loss directly (already NET from MT5 deals)
        net_result = loss  # Already includes realized profit from partials
        
        result_emoji = "🔴" if net_result < 0 else "🟢"
        result_text = f"-${abs(net_result):.2f}" if net_result < 0 else f"+${net_result:.2f}"
        
        message = f"""
🛑 *STOP LOSS HIT* | {pair_name} {timeframe}
━━━━━━━━━━━━━━━━━━━━

{direction} @ `{entry_price:.{decimals}f}`
🛑 *SL:* `{stop_loss:.{decimals}f}`
📍 *Closed at:* `{close_price:.{decimals}f}`

"""
        
        if tp_hits:
            message += f"✅ *TP Hit Before SL:* {', '.join(tp_hits)}\n"
            if realized > 0:
                message += f"💰 *Partial Profits:* +${realized:.2f}\n"
            else:
                message += f"🛡️ *BE Protection:* SL moved to entry after TP hit\n"
        
        message += f"""
{result_emoji} *Net Result:* {result_text}
━━━━━━━━━━━━━━━━━━━━
"""
        
        return await self.send_message(message)
    
    async def send_trade_closed_notification(self, trade_info: dict, close_reason: str, profit: float, close_price: float) -> bool:
        """Send notification when trade is fully closed (manual or time exit)"""
        pair = trade_info.get('pair', 'Unknown')
        pair_name = PAIR_NAMES.get(pair.replace('m', '').upper(), pair)
        side = trade_info.get('side', 'unknown')
        entry_price = trade_info.get('entry_price', 0)
        timeframe = trade_info.get('timeframe', '?')
        
        # Direction emoji
        direction = "🟢 BUY" if side in ['buy', 'long'] else "🔴 SELL"
        
        # Format prices
        decimals = 3 if 'JPY' in pair.upper() else 5
        if 'XAU' in pair.upper() or 'XAG' in pair.upper():
            decimals = 2
        
        # profit is now NET from MT5 (already includes partial closes)
        # Just use it directly, no need to add realized_profit
        realized = trade_info.get('realized_profit', 0)
        net_result = profit  # Already NET from MT5 deals
        
        result_emoji = "🔴" if net_result < 0 else "🟢"
        result_text = f"-${abs(net_result):.2f}" if net_result < 0 else f"+${net_result:.2f}"
        
        # TP status
        tp_status = []
        if trade_info.get('tp1_hit', False):
            tp_status.append("TP1 ✓")
        if trade_info.get('tp2_hit', False):
            tp_status.append("TP2 ✓")
        if trade_info.get('tp3_hit', False):
            tp_status.append("TP3 ✓")
        
        message = f"""
📊 *TRADE CLOSED* | {pair_name} {timeframe}
━━━━━━━━━━━━━━━━━━━━

{direction} @ `{entry_price:.{decimals}f}`
📍 *Closed at:* `{close_price:.{decimals}f}`
📝 *Reason:* {close_reason}

"""
        
        if tp_status:
            message += f"🎯 *TP Hits:* {', '.join(tp_status)}\n"
        
        message += f"""
{result_emoji} *Net Result:* {result_text}
━━━━━━━━━━━━━━━━━━━━
"""
        
        return await self.send_message(message)

    async def send_breakeven_notification(self, trade_info: dict, trigger: str = "TP1") -> bool:
        """Send notification when SL moved to breakeven"""
        pair = trade_info.get('pair', 'Unknown')
        pair_name = PAIR_NAMES.get(pair.replace('m', '').upper(), pair)
        side = trade_info.get('side', 'unknown')
        entry_price = trade_info.get('entry_price', 0)
        timeframe = trade_info.get('timeframe', '?')

        direction = "🟢 BUY" if side in ['buy', 'long'] else "🔴 SELL"
        decimals = 3 if 'JPY' in pair.upper() else 5
        if 'XAU' in pair.upper() or 'XAG' in pair.upper():
            decimals = 2

        message = f"""
🛡️ *BREAKEVEN SET* | {pair_name} {timeframe}
━━━━━━━━━━━━━━━━━━━━

{direction} @ `{entry_price:.{decimals}f}`
📍 SL moved to entry after {trigger}

Profit locked — risk removed.
━━━━━━━━━━━━━━━━━━━━
"""
        return await self.send_message(message)

    async def send_drawdown_alert(self, balance: float, peak: float, drawdown_pct: float, in_recovery: bool) -> bool:
        """Send notification when drawdown mode activates/recover"""
        if in_recovery:
            message = f"""
⚠️ *DRAWDOWN MODE ACTIVE*
━━━━━━━━━━━━━━━━━━━━

📉 *Peak:* ${peak:.2f}
💰 *Current:* ${balance:.2f}
📊 *Drawdown:* {drawdown_pct:.1f}%

Risk reduced to 50% until recovery.
━━━━━━━━━━━━━━━━━━━━
"""
        else:
            message = f"""
✅ *DRAWDOWN RECOVERED*
━━━━━━━━━━━━━━━━━━━━

💰 *Balance:* ${balance:.2f}
📈 Back to normal risk.

━━━━━━━━━━━━━━━━━━━━
"""
        return await self.send_message(message)

    async def send_compounding_tier_change(self, tier: int, growth_pct: float, old_balance: float, new_balance: float) -> bool:
        """Send notification when compounding tier changes"""
        if tier > 0:
            message = f"""
🚀 *COMPOUNDING TIER {tier}*
━━━━━━━━━━━━━━━━━━━━

📈 *Growth:* {growth_pct:+.1f}%
💰 *Balance:* ${new_balance:.2f}
📊 *Baseline:* ${old_balance:.2f}

Risk bonus applied — position sizes increased.
━━━━━━━━━━━━━━━━━━━━
"""
        else:
            message = f"""
🏆 *PROFIT LOCKED*
━━━━━━━━━━━━━━━━━━━━

📈 New baseline: ${new_balance:.2f}
Compounding reset — protecting gains.

━━━━━━━━━━━━━━━━━━━━
"""
        return await self.send_message(message)

    async def send_system_error(self, component: str, error: str, critical: bool = False) -> bool:
        """Send system error notification"""
        icon = "🚨" if critical else "⚠️"
        timestamp = datetime.now().strftime('%H:%M:%S')
        severity = "ERROR" if critical else "WARNING"
        footer = "_Immediate attention required_" if critical else "_Logged for review_"
        message = f"""
{icon} *SYSTEM {severity}*
━━━━━━━━━━━━━━━━━━━━

🔧 *Component:* {component}
❌ *Error:* `{error[:200]}`
⏰ {timestamp}

{footer}
━━━━━━━━━━━━━━━━━━━━
"""
        return await self.send_message(message)


# Global instance
telegram_notifier = TelegramNotifier()


async def send_signal_notification(signal: Signal, traded: bool = False, skip_reason: Optional[str] = None) -> bool:
    """Send signal notification with execution status"""
    return await telegram_notifier.send_signal(signal, traded=traded, skip_reason=skip_reason)
