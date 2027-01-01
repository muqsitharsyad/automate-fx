"""
MT5 Auto Trading Module

Features:
- Auto connect to MT5
- Auto entry when signal generated
- Set SL & TP from signal
- Move SL to breakeven after TP1 hit
- Partial close at each TP level
- Trailing stop after breakeven
- Close all positions
"""

import asyncio
import json
import math
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from loguru import logger

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    logger.warning("MetaTrader5 library not installed. Run: pip install MetaTrader5")

from ..config import (
    Settings,
    DATA_DIR,
    HISTORY_DIR,
    get_balance_scaled_safety_limits,
)
from ..schemas import Signal, SignalSide
from ..notifications.telegram import telegram_notifier

# File to persist trade info
TRADES_FILE = DATA_DIR / "mt5_trades.json"
PARTIAL_CLOSES_FILE = HISTORY_DIR / "partial_closes.json"
TRADE_HISTORY_FILE = HISTORY_DIR / "trade_history.json"


class MT5Trader:
    """MT5 Auto Trading Handler"""

    def __init__(self):
        self.settings = Settings()
        self.connected = False
        self.account_info = None
        self.magic_number = 202601  # Unique ID for our trades
        self._position_monitor_task = None
        self._running = False
        self._aged_trade_log_times: Dict[int, datetime] = {}  # Track last log time per ticket

        # TP distribution (25%, 35%, 40%) - smaller TP1 close to let more volume run to TP2/TP3
        self.tp_distribution = [0.25, 0.35, 0.40]

        # Callback for trade close events (used by monitor for consecutive loss tracking)
        self._on_trade_close_callback = None

    def _account_identity(self) -> Optional[Dict]:
        """Fail closed unless the terminal still matches configured login AND server."""
        if not self.connected or not MT5_AVAILABLE:
            return None
        try:
            account = mt5.account_info()
            login = int(getattr(account, "login", 0) or 0)
            server = str(getattr(account, "server", "") or "")
            expected = int(getattr(self.settings, "MT5_ACCOUNT", 0) or 0)
            expected_server = str(getattr(self.settings, "MT5_SERVER", "") or "")
            if not expected or not expected_server or login != expected or server != expected_server:
                logger.error("MT5 account identity unavailable or changed; refusing mutation")
                return None
            return {"account_login": login, "account_server": server}
        except Exception:
            return None

    def _get_strategy_mode(self) -> str:
        """Determine strategy mode from account balance.

        Returns: 'AGGRESSIVE', 'HYBRID', or 'PRO_TRADER'
        """
        balance = self.settings.ACCOUNT_SIZE
        aggressive_threshold = getattr(self.settings, 'AGGRESSIVE_THRESHOLD', 500)
        pro_trader_threshold = getattr(self.settings, 'PRO_TRADER_THRESHOLD', 1000)

        if balance < aggressive_threshold:
            return 'AGGRESSIVE'
        elif balance >= pro_trader_threshold:
            return 'PRO_TRADER'
        else:
            return 'HYBRID'
    
    def set_trade_close_callback(self, callback):
        """Set callback to be called when a trade closes
        
        The callback will receive (is_loss: bool, trade_info: dict)
        """
        self._on_trade_close_callback = callback
        
    def is_available(self) -> bool:
        """Check if MT5 library is available"""
        return MT5_AVAILABLE

    def _initialize_kwargs(self) -> Dict:
        """Build mt5.initialize kwargs with explicit MT5_TERMINAL_PATH when configured."""
        terminal_path = getattr(self.settings, "MT5_TERMINAL_PATH", "") or None
        return {"path": terminal_path} if terminal_path else {}

    async def connect(self) -> bool:
        """Connect to MT5 terminal"""
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 library not available")
            return False
        
        # Check if MT5 settings are configured
        if not self.settings.MT5_ACCOUNT:
            logger.warning("MT5 account not configured. Set MT5_ACCOUNT in .env")
            return False
        
        # Initialize MT5.  Pass the explicit terminal path when configured so
        # non-standard installs (e.g. "MetaTrader 5 EXNESS") can attach; without
        # it initialize() returns -6 'Authorization failed'.
        if not mt5.initialize(**self._initialize_kwargs()):
            logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False
        
        # Login to account.  mt5.login() can return False with -6
        # 'Authorization failed' even when the account actually switched
        # (e.g. the terminal was already authenticated to the same account).
        # Trust the terminal's account_info() over the boolean return so a
        # spurious -6 does not abort a valid connection.
        login_result = mt5.login(
            login=self.settings.MT5_ACCOUNT,
            password=self.settings.MT5_PASSWORD,
            server=self.settings.MT5_SERVER
        )
        current = mt5.account_info()
        expected_login = int(self.settings.MT5_ACCOUNT)
        actual_login = int(getattr(current, "login", 0) or 0)
        expected_server = str(getattr(self.settings, "MT5_SERVER", "") or "")
        actual_server = str(getattr(current, "server", "") or "")
        if actual_login != expected_login or (expected_server and actual_server != expected_server):
            logger.error(
                f"MT5 login failed: requested={expected_login}@{expected_server or '*'} "
                f"actual={actual_login}@{actual_server} err={mt5.last_error()}"
            )
            mt5.shutdown()
            return False

        self.account_info = current
        self.connected = True
        
        # Load persisted trades
        self._load_trades()
        
        # Display balance (convert from cents if cent account)
        is_cent = getattr(self.settings, 'MT5_CENT_ACCOUNT', False)
        display_balance = self.account_info.balance / 100.0 if is_cent else self.account_info.balance
        logger.info(f"✅ Connected to MT5: {self.account_info.name} "
                    f"(Balance: ${display_balance:.2f}{' [Cent]' if is_cent else ''})")
        
        # Start position monitor
        await self.start_position_monitor()
        
        return True
    
    def disconnect(self):
        """Disconnect from MT5"""
        # Stop position monitor
        if self._running:
            self._running = False
            if self._position_monitor_task:
                self._position_monitor_task.cancel()
        
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")
    
    def get_account_info(self) -> Optional[Dict]:
        """Get current account information"""
        if not self.connected:
            return None
        
        info = mt5.account_info()
        if info is None:
            return None
        
        return {
            "login": info.login,
            "name": info.name,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "leverage": info.leverage,
            "profit": info.profit,
            "server": info.server
        }
    
    def get_account_balance(self) -> Optional[float]:
        """Get current account balance"""
        if not self.connected or not MT5_AVAILABLE:
            return None
        
        info = mt5.account_info()
        if info is None:
            return None
        
        return info.balance
    
    def _get_symbol_info(self, pair: str) -> Optional[object]:
        """Get symbol info, handling broker-specific symbol names"""
        suffixes = ['', 'm', '.s', 'pro', '.m', '_m', 'c', '.c', '_c']
        
        for suffix in suffixes:
            symbol_name = f"{pair}{suffix}"
            symbol_info = mt5.symbol_info(symbol_name)
            if symbol_info is not None:
                return symbol_info
        
        # If all failed, try reconnecting MT5 with explicit path + identity guard
        if mt5.initialize(**self._initialize_kwargs()):
            if not self._account_identity():
                logger.error("MT5 symbol re-initialize failed account identity check; refusing attach")
                return None
            for suffix in suffixes:
                symbol_name = f"{pair}{suffix}"
                symbol_info = mt5.symbol_info(symbol_name)
                if symbol_info is not None:
                    logger.info(f"Symbol {symbol_name} found after MT5 reconnect")
                    return symbol_info
        
        return None
    
    def get_current_price(self, pair: str, is_buy: bool = True) -> Optional[float]:
        """Get real-time price from MT5
        
        Args:
            pair: Trading pair (e.g., XAUUSD)
            is_buy: If True return ask price, else return bid price
            
        Returns:
            Current price or None if not available
        """
        if not self.connected or not MT5_AVAILABLE:
            return None
        
        symbol_info = self._get_symbol_info(pair)
        if symbol_info is None:
            return None
        
        symbol = symbol_info.name
        tick = mt5.symbol_info_tick(symbol)
        
        if tick is None:
            return None
        
        price = tick.ask if is_buy else tick.bid
        
        # Validate price
        if price is None or price <= 0:
            return None
        
        return price
    
    def _normalize_volume(self, symbol: str, volume: float) -> float:
        """Normalize volume to broker's requirements, failing closed on invalid grid."""
        if volume is None or volume <= 0 or not math.isfinite(volume):
            return 0.0
        symbol_info = self._get_symbol_info(symbol)
        if symbol_info is None:
            logger.warning(f"[{symbol}] Symbol info unavailable for volume normalization — failing closed")
            return 0.0

        min_lot = getattr(symbol_info, "volume_min", None)
        max_lot = getattr(symbol_info, "volume_max", None)
        lot_step = getattr(symbol_info, "volume_step", None)

        try:
            min_lot = float(min_lot)
            max_lot = float(max_lot)
            lot_step = float(lot_step)
        except (ValueError, TypeError):
            logger.warning(f"[{symbol}] Non-numeric volume grid — failing closed")
            return 0.0

        if (not math.isfinite(min_lot) or not math.isfinite(max_lot) or not math.isfinite(lot_step) or
            min_lot <= 0 or lot_step <= 0 or max_lot < min_lot):
            logger.warning(f"[{symbol}] Invalid broker volume grid ({min_lot=}, {lot_step=}, {max_lot=}) — failing closed")
            return 0.0

        if volume < min_lot:
            return 0.0

        target = min(volume, max_lot)
        step_str = f"{lot_step:.8f}".rstrip("0")
        step_digits = len(step_str.split(".")[1]) if "." in step_str else 0
        steps = math.floor((target - min_lot) / lot_step)
        if steps < 0:
            return 0.0
        candidate = round(min_lot + steps * lot_step, step_digits)
        while steps >= 0 and (candidate > target or candidate > max_lot):
            steps -= 1
            if steps < 0:
                return 0.0
            candidate = round(min_lot + steps * lot_step, step_digits)
        if candidate < min_lot:
            return 0.0
        return round(candidate, step_digits)

    def _adjust_volume_for_margin(self, symbol: str, order_type: int, price: float, volume: float) -> float:
        """Reduce volume if insufficient margin, return 0 if no margin available
        
        This prevents "No money" (10019) errors by checking margin before order
        """
        if not MT5_AVAILABLE:
            return volume
        
        symbol_info = self._get_symbol_info(symbol)
        if symbol_info is None:
            logger.warning(f"[{symbol}] No symbol info — failing closed")
            return 0.0

        min_lot = getattr(symbol_info, "volume_min", None)
        lot_step = getattr(symbol_info, "volume_step", None)
        if min_lot is None or lot_step is None or min_lot <= 0 or lot_step <= 0:
            logger.warning(f"[{symbol}] Invalid symbol info grid — failing closed")
            return 0.0

        account = mt5.account_info()
        if account is None:
            logger.warning(f"[{symbol}] No account info — failing closed")
            return 0.0
        
        free_margin = account.margin_free
        balance = account.balance
        
        # For cent accounts, balance is in cents (e.g., 10,000 = $100)
        # The margin check uses raw MT5 values which are internally consistent
        is_cent = getattr(self.settings, 'MT5_CENT_ACCOUNT', False)
        balance_display = balance / 100.0 if is_cent else balance
        
        logger.info(f"[{symbol}] Margin check: balance=${balance_display:.2f}"
                    f"{' (cent)' if is_cent else ''}, free_margin={free_margin:.2f}, requested={volume} lots")
        
        # NOTE: Do NOT force min_lot here. The generator already computed a
        # risk-appropriate lot (AGGRESSIVE mode uses ≥3% for accounts < $500).
        # Forcing min_lot (0.01) was causing ALL trades to skip partial close
        # (needs ≥ 0.03 lot) and destroying the TP1/TP2/TP3 laddering system.
        # The margin loop below will reduce volume further if margin is insufficient.
        real_balance = balance / 100.0 if is_cent else balance
        logger.debug(f"[{symbol}] Account ${real_balance:.2f} - passing calculated volume={volume} lots to margin check")
        
        # Keep reducing volume until we have enough margin or hit minimum
        original_volume = volume
        max_attempts = 50  # More attempts for fine-grained reduction
        
        for attempt in range(max_attempts):
            # Check margin requirement for this volume
            margin_required = mt5.order_calc_margin(order_type, symbol, volume, price)
            
            if margin_required is None:
                logger.warning(f"[{symbol}] Could not calculate margin (attempt {attempt+1}), trying min lot")
                volume = min_lot
                margin_required = mt5.order_calc_margin(order_type, symbol, volume, price)
                if margin_required is None:
                    logger.error(f"[{symbol}] Cannot calculate margin even for min lot")
                    return 0.0
            
            # Need at least 20% extra margin for safety (increased from 10%)
            if margin_required * 1.2 <= free_margin:
                if volume != original_volume:
                    logger.info(f"[{symbol}] ✓ Volume adjusted: {original_volume} -> {volume} lots (need ${margin_required:.2f}, have ${free_margin:.2f})")
                else:
                    logger.info(f"[{symbol}] ✓ Volume OK: {volume} lots (need ${margin_required:.2f}, have ${free_margin:.2f})")
                return volume
            
            # Reduce volume
            volume -= lot_step
            volume = round(volume / lot_step) * lot_step
            
            if volume < min_lot:
                logger.error(f"[{symbol}] ❌ Cannot afford min lot ({min_lot}): need ${margin_required:.2f}, have ${free_margin:.2f}")
                return 0.0
        
        logger.error(f"[{symbol}] Max margin-check attempts reached; refusing order")
        return 0.0

    def get_max_trade_risk(self) -> Optional[float]:
        """Return the effective per-trade risk budget in account currency."""
        if not MT5_AVAILABLE:
            return None

        try:
            account = mt5.account_info()
        except Exception:
            return None

        if account is None:
            return None
        raw_balance = getattr(account, "balance", None)
        if raw_balance is None or not math.isfinite(raw_balance) or raw_balance <= 0:
            return None

        is_cent = bool(getattr(self.settings, "MT5_CENT_ACCOUNT", False))
        balance = float(raw_balance) / 100.0 if is_cent else float(raw_balance)
        configured_risk = max(float(getattr(self.settings, "RISK_PER_TRADE", 0) or 0), 0.0)
        effective_risk = configured_risk
        if bool(getattr(self.settings, "REAL_TRADING_SAFETY_MODE", True)):
            safety = get_balance_scaled_safety_limits(balance)
            effective_risk = min(
                effective_risk,
                float(safety.get("max_risk_per_trade", 0) or 0),
            )
        budget = balance * effective_risk
        return budget if math.isfinite(budget) and budget > 0 else None

    def _get_max_trade_risk_usd(self) -> Optional[float]:
        return self.get_max_trade_risk()

    def estimate_stop_loss_risk(
        self,
        symbol: str,
        order_type: int,
        volume: float,
        entry_price: float,
        stop_loss: float,
    ) -> Optional[float]:
        """Estimate loss at SL using MT5's contract calculation.
        
        Validates order direction, positive prices, and expected signed broker loss.
        Does NOT use abs() to hide wrong-side SL.
        """
        if not MT5_AVAILABLE:
            return None
        if not (math.isfinite(volume) and math.isfinite(entry_price) and math.isfinite(stop_loss)):
            return None
        if volume <= 0 or entry_price <= 0 or stop_loss <= 0:
            return None
        if order_type not in (0, 1):
            return None

        # Validate stop_loss direction vs order_type
        # 0 = BUY: stop_loss must be below entry_price
        # 1 = SELL: stop_loss must be above entry_price
        if order_type == 0 and stop_loss >= entry_price:
            logger.warning(f"[{symbol}] BUY stop loss {stop_loss} >= entry {entry_price} (wrong side)")
            return None
        if order_type == 1 and stop_loss <= entry_price:
            logger.warning(f"[{symbol}] SELL stop loss {stop_loss} <= entry {entry_price} (wrong side)")
            return None

        info = self._get_symbol_info(symbol)
        actual_symbol = info.name if info is not None else symbol

        try:
            estimated = mt5.order_calc_profit(
                order_type, actual_symbol, volume, entry_price, stop_loss
            )
        except Exception as exc:
            logger.warning(f"[{symbol}] order_calc_profit exception: {exc}")
            return None

        if estimated is None or not math.isfinite(estimated):
            return None

        # Broker returns negative profit for a stop loss
        if estimated >= 0:
            logger.warning(f"[{symbol}] SL calculation returned non-negative profit ({estimated}); expected loss")
            return None

        loss = -float(estimated)
        if getattr(self.settings, "MT5_CENT_ACCOUNT", False):
            loss /= 100.0

        return loss if loss > 0 and math.isfinite(loss) else None

    def _estimate_stop_loss_risk(
        self,
        symbol: str,
        order_type: int,
        volume: float,
        entry_price: float,
        stop_loss: float,
    ) -> Optional[float]:
        return self.estimate_stop_loss_risk(symbol, order_type, volume, entry_price, stop_loss)

    def estimate_profit(
        self,
        symbol: str,
        order_type: int,
        volume: float,
        entry_price: float,
        target_price: float,
    ) -> Optional[float]:
        """Estimate profit at TP using MT5's contract calculation.
        
        Validates order direction, positive prices, and expected positive broker profit.
        """
        if not MT5_AVAILABLE:
            return None
        if not (math.isfinite(volume) and math.isfinite(entry_price) and math.isfinite(target_price)):
            return None
        if volume <= 0 or entry_price <= 0 or target_price <= 0:
            return None
        if order_type not in (0, 1):
            return None

        # Validate target direction
        # 0 = BUY: target_price must be above entry_price
        # 1 = SELL: target_price must be below entry_price
        if order_type == 0 and target_price <= entry_price:
            logger.warning(f"[{symbol}] BUY target price {target_price} <= entry {entry_price} (wrong side)")
            return None
        if order_type == 1 and target_price >= entry_price:
            logger.warning(f"[{symbol}] SELL target price {target_price} >= entry {entry_price} (wrong side)")
            return None

        info = self._get_symbol_info(symbol)
        actual_symbol = info.name if info is not None else symbol

        try:
            estimated = mt5.order_calc_profit(
                order_type, actual_symbol, volume, entry_price, target_price
            )
        except Exception as exc:
            logger.warning(f"[{symbol}] order_calc_profit exception: {exc}")
            return None

        if estimated is None or not math.isfinite(estimated):
            return None

        # Broker must return positive profit for a profit target
        if estimated <= 0:
            logger.warning(f"[{symbol}] TP calculation returned non-positive profit ({estimated})")
            return None

        profit = float(estimated)
        if getattr(self.settings, "MT5_CENT_ACCOUNT", False):
            profit /= 100.0

        return profit if profit > 0 and math.isfinite(profit) else None
    
    def _validate_stops(self, symbol: str, price: float, sl: float, tp: float, is_buy: bool) -> tuple:
        """Validate and adjust SL/TP to meet broker's minimum stop distance
        
        Returns: (valid_sl, valid_tp, adjusted)
        If stops are fundamentally invalid (wrong side), returns (None, None, False)
        """
        symbol_info = self._get_symbol_info(symbol)
        if symbol_info is None:
            return sl, tp, False
        
        # Validate price is valid
        if price is None or price <= 0:
            logger.error(f"Invalid price {price} for {symbol} - skipping stop validation")
            return sl, tp, False
        
        # Skip validation if SL/TP are None
        if sl is None or tp is None:
            logger.warning(f"SL or TP is None for {symbol} - skipping validation")
            return sl, tp, False
        
        # ========== CRITICAL: Check if SL/TP are on correct side ==========
        # If price moved significantly, the original signal may be invalid
        if is_buy:
            if sl >= price:
                # SL is above price for BUY - signal is STALE (price dropped)
                sl_gap = sl - price
                logger.error(f"[{symbol}] BUY signal STALE: SL ({sl:.5f}) is {sl_gap:.2f} ABOVE current price ({price:.5f}). Skipping trade.")
                return None, None, False
            if tp <= price:
                # TP is below price for BUY - already reached?
                logger.warning(f"[{symbol}] BUY signal: TP ({tp:.5f}) is below current price ({price:.5f}). Price may have already hit TP.")
                return None, None, False
        else:
            if sl <= price:
                # SL is below price for SELL - signal is STALE (price rose)
                sl_gap = price - sl
                logger.error(f"[{symbol}] SELL signal STALE: SL ({sl:.5f}) is {sl_gap:.2f} BELOW current price ({price:.5f}). Skipping trade.")
                return None, None, False
            if tp >= price:
                # TP is above price for SELL - already reached?
                logger.warning(f"[{symbol}] SELL signal: TP ({tp:.5f}) is above current price ({price:.5f}). Price may have already hit TP.")
                return None, None, False
        
        # Get minimum stop level (in points)
        # stops_level is minimum distance in points from current price
        min_stop_level = symbol_info.trade_stops_level
        point = symbol_info.point
        
        # Log broker parameters for debugging
        logger.debug(f"[{symbol}] Broker params: min_stop_level={min_stop_level}, point={point}, price={price}")
        
        # Some brokers return 0, use a safe default (10 points)
        if min_stop_level == 0:
            min_stop_level = 10
        
        # Add buffer for spread and slippage (double the minimum)
        min_distance = min_stop_level * point * 2
        raw_spread = getattr(symbol_info, "spread", 0)
        try:
            spread_points = float(raw_spread) if raw_spread is not None else 0.0
        except (TypeError, ValueError):
            spread_points = 0.0
        if math.isfinite(spread_points) and spread_points > 0:
            min_distance = max(min_distance, spread_points * point * 2)

        # SANITY CHECK: For expensive precious metals (XAU/XAG), ensure minimum
        # distance is at least 0.1% of price. Do NOT apply this percentage floor to
        # regular/JPY Forex pairs, because 0.1% inflates tight M15 SLs (e.g. 8p -> 15p).
        symbol_upper = str(symbol or "").upper()
        is_metal = any(tag in symbol_upper for tag in ("XAU", "XAG", "GOLD", "SILVER"))
        if is_metal:
            min_safe_distance = price * 0.001  # 0.1% of price
            if min_distance < min_safe_distance:
                logger.debug(f"[{symbol}] min_distance ({min_distance:.5f}) < 0.1% of price, using {min_safe_distance:.5f}")
                min_distance = min_safe_distance
        
        # SANITY CHECK: min_distance should never be more than 5% of price
        # This prevents absurd adjustments from bad broker data
        max_reasonable_distance = price * 0.05
        if min_distance > max_reasonable_distance:
            logger.warning(f"[{symbol}] min_distance ({min_distance:.5f}) > 5% of price, capping to {max_reasonable_distance:.5f}")
            min_distance = max_reasonable_distance
        
        logger.debug(f"[{symbol}] min_distance={min_distance:.5f}")
        
        adjusted = False
        valid_sl = sl
        valid_tp = tp
        
        if is_buy:
            # For BUY: SL must be below price, TP must be above price
            # Check if SL is too close to current price
            if price - sl < min_distance:
                valid_sl = price - min_distance
                adjusted = True
                logger.warning(f"BUY SL too close: {sl:.5f} -> {valid_sl:.5f} (min gap: {min_distance:.5f})")
            
            # Check if TP is too close to current price  
            if tp - price < min_distance:
                valid_tp = price + min_distance
                adjusted = True
                logger.warning(f"BUY TP too close: {tp:.5f} -> {valid_tp:.5f} (min gap: {min_distance:.5f})")
        else:
            # For SELL: SL must be above price, TP must be below price
            # Check if SL is too close to current price
            if sl - price < min_distance:
                valid_sl = price + min_distance
                adjusted = True
                logger.warning(f"SELL SL too close: {sl:.5f} -> {valid_sl:.5f} (min gap: {min_distance:.5f})")
            
            # Check if TP is too close to current price
            if price - tp < min_distance:
                valid_tp = price - min_distance
                adjusted = True
                logger.warning(f"SELL TP too close: {tp:.5f} -> {valid_tp:.5f} (min gap: {min_distance:.5f})")
        
        # CRITICAL: SL and TP must never be negative or zero
        if valid_sl <= 0:
            logger.error(f"[{symbol}] Adjusted SL is invalid ({valid_sl:.5f}), using original ({sl:.5f})")
            valid_sl = sl
        if valid_tp <= 0:
            logger.error(f"[{symbol}] Adjusted TP is invalid ({valid_tp:.5f}), using original ({tp:.5f})")
            valid_tp = tp
        
        return valid_sl, valid_tp, adjusted
    
    async def execute_signal(self, signal: Signal) -> Dict:
        """Execute a trade based on signal"""
        if not self.connected:
            logger.warning("MT5 not connected, cannot execute trade")
            return {"success": False, "error": "MT5 not connected"}
        if not self._account_identity():
            return {"success": False, "error": "MT5 account identity mismatch"}
        
        if signal.side not in [SignalSide.LONG, SignalSide.SHORT]:
            return {"success": False, "error": "Invalid signal side"}
        
        # Check if auto-trading is enabled
        if not self.settings.MT5_AUTO_TRADE:
            logger.info(f"Auto-trade disabled. Signal: {signal.pair} {signal.side.value}")
            return {"success": False, "error": "Auto-trading is disabled"}
        
        # Get symbol info
        symbol_info = self._get_symbol_info(signal.pair)
        if symbol_info is None:
            logger.error(f"Symbol {signal.pair} not found in MT5")
            return {"success": False, "error": f"Symbol {signal.pair} not found"}
        
        symbol = symbol_info.name
        
        # ==================== ANTI-HEDGING PROTECTION ====================
        # Check if there's already an open position for this symbol
        try:
            existing_position = self.get_existing_position_for_symbol(symbol)
        except RuntimeError:
            return {"success": False, "error": "Broker position snapshot unavailable", "reason": "positions_unavailable"}
        if existing_position:
            existing_side = existing_position['type']  # 'buy' or 'sell'
            new_side = 'buy' if signal.side == SignalSide.LONG else 'sell'
            
            if existing_side == new_side:
                # Same direction - don't add to position (avoid overexposure)
                logger.warning(f"⚠️ Position already exists for {symbol} ({existing_side.upper()}) - skipping duplicate signal")
                return {"success": False, "error": f"Position already open for {symbol}", "reason": "duplicate"}
            else:
                # Opposite direction - this would create a hedge (BAD!)
                logger.warning(f"🚫 HEDGING BLOCKED: {symbol} has {existing_side.upper()} position, "
                             f"refusing to open {new_side.upper()} - close existing position first")
                return {"success": False, "error": f"Cannot hedge {symbol}", "reason": "anti_hedge"}
        # ==================================================================
        
        # Ensure symbol is enabled for trading
        if not mt5.symbol_select(symbol, True):
            logger.error(f"Failed to select symbol {symbol}")
            return {"success": False, "error": f"Failed to select symbol {symbol}"}
        
        # Get current price with retry (sometimes tick data needs a moment after symbol_select)
        tick = None
        price = 0.0
        for attempt in range(3):
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.warning(f"Attempt {attempt+1}/3: No tick data for {symbol}, retrying...")
                time.sleep(0.5)
                continue
            
            if signal.side == SignalSide.LONG:
                price = tick.ask
            else:
                price = tick.bid
            
            if price and price > 0:
                break
            
            logger.warning(f"Attempt {attempt+1}/3: Price is {price} for {symbol}, retrying...")
            time.sleep(0.5)
        
        if tick is None:
            logger.error(f"Failed to get tick data for {symbol} after 3 attempts")
            return {"success": False, "error": f"No tick data for {symbol}"}
        
        if signal.side == SignalSide.LONG:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
            is_buy = True
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
            is_buy = False
        
        # Validate price
        if price is None or price <= 0:
            # Log more diagnostic info
            logger.error(f"Invalid price {price} for {symbol} - tick: bid={tick.bid}, ask={tick.ask}, time={tick.time}")
            return {"success": False, "error": f"Invalid price for {symbol} (market may be closed)"}
        
        # ========== SPREAD PROTECTION ==========
        # Block trades when spread is abnormally wide (Monday open, news events, low liquidity)
        # Wide spread eats into SL distance, causing premature stop outs
        if tick.ask > 0 and tick.bid > 0:
            spread = tick.ask - tick.bid
            sl_distance_raw = abs(signal.entry_price - signal.stop_loss) if signal.entry_price and signal.stop_loss else 0
            
            if sl_distance_raw > 0:
                spread_pct_of_sl = (spread / sl_distance_raw) * 100
                # Block if spread > 30% of SL distance — means 30% of risk is just spread cost
                max_spread_pct = 30.0
                if spread_pct_of_sl > max_spread_pct:
                    pip_mult = 100 if 'JPY' in signal.pair.upper() else 10000
                    if 'XAU' in signal.pair.upper() or 'GOLD' in signal.pair.upper():
                        pip_mult = 10  # Gold: $0.1 = 1 pip
                    logger.warning(f"🚫 [{symbol}] Spread too wide: {spread*pip_mult:.1f} pips "
                                 f"({spread_pct_of_sl:.1f}% of SL {sl_distance_raw*pip_mult:.1f} pips). "
                                 f"Max allowed: {max_spread_pct:.0f}%")
                    return {"success": False, "error": f"Spread too wide ({spread_pct_of_sl:.0f}% of SL)", "reason": "spread_too_wide"}
        
        # ========== ENTRY DEVIATION FILTER ==========
        # Reject trade if current price has deviated too far from signal entry.
        # When price moves away from signal entry, the SL distance (risk) increases
        # while TP distance stays the same, degrading the RR ratio significantly.
        #
        # Uses dynamic tolerance based on direction:
        # - Towards TP (worse RR): stricter (60% of SL distance)
        # - Towards SL (closer to stop): stricter (50% of SL distance)
        #
        # Also recalculates SL/TP when within tolerance so the actual trade
        # uses fresh MT5 price with proper risk/reward ratios.
        signal_entry = signal.entry_price
        sl = signal.stop_loss
        if signal_entry and signal_entry > 0 and sl and sl > 0:
            sl_distance = abs(signal_entry - sl)
            entry_deviation = abs(price - signal_entry)
            
            # Direction-aware check
            is_buy = signal.side == SignalSide.LONG
            moved_towards_tp = (is_buy and price > signal_entry) or (not is_buy and price < signal_entry)
            
            # Dynamic tolerance: towards TP = 60% (RR degrades), towards SL = 50% (risk of stop)
            if moved_towards_tp:
                max_deviation = sl_distance * 0.60
                direction_label = "towards TP"
            else:
                max_deviation = sl_distance * 0.50
                direction_label = "towards SL"
            
            if entry_deviation > max_deviation:
                pip_mult = 100 if 'JPY' in signal.pair.upper() else 10000
                if 'XAU' in signal.pair.upper() or 'GOLD' in signal.pair.upper():
                    pip_mult = 10
                deviation_pct = (entry_deviation / signal_entry) * 100
                sl_pips = sl_distance * pip_mult
                dev_pips = entry_deviation * pip_mult
                max_pips = max_deviation * pip_mult
                
                logger.warning(f"🚫 [{symbol}] Entry deviation too large ({direction_label}): "
                             f"signal={signal_entry:.5f}, current={price:.5f}, "
                             f"deviation={dev_pips:.1f}pips > max={max_pips:.1f}pips "
                             f"({'60' if moved_towards_tp else '50'}% of SL {sl_pips:.0f}pips). Skipping.")
                return {"success": False, "error": f"Price deviated {deviation_pct:.2f}% from signal ({direction_label})", "reason": "entry_deviation"}
            
            # If within tolerance but price moved, recalculate SL/TP to maintain RR
            if entry_deviation > sl_distance * 0.05:  # >5% of SL = worth recalculating
                price_shift = price - signal_entry
                signal.stop_loss = sl + price_shift
                if signal.take_profit_1:
                    signal.take_profit_1 += price_shift
                if signal.take_profit_2:
                    signal.take_profit_2 += price_shift
                if signal.take_profit_3:
                    signal.take_profit_3 += price_shift
                signal.entry_price = price
                pip_mult = 100 if 'JPY' in signal.pair.upper() else 10000
                logger.info(f"📐 [{symbol}] SL/TP recalculated for {entry_deviation*pip_mult:.1f}pip entry shift: "
                           f"SL={signal.stop_loss:.5f}, TP1={signal.take_profit_1:.5f}")
        
        # Calculate volume first (needed to determine TP strategy). Never
        # invent a minimum lot when sizing rejected the trade for risk.
        requested_volume = float(signal.position_size or 0.0)
        if requested_volume <= 0:
            logger.warning(f"[{symbol}] Signal has no risk-valid position size; skipping")
            return {
                "success": False,
                "error": "Position size below risk-safe minimum",
                "reason": "minimum_lot_exceeds_risk_budget",
            }
        volume = self._normalize_volume(symbol, requested_volume)
        
        # Apply per-pair lot size cap (e.g., XAUUSD has separate limit due to high volatility)
        pair_upper = signal.pair.upper() if signal.pair else ""
        if "XAU" in pair_upper or "XAG" in pair_upper:
            max_lot_xau = getattr(self.settings, 'MT5_LOT_SIZE_XAUUSD', self.settings.MT5_LOT_SIZE)
            if volume > max_lot_xau:
                logger.info(f"[{symbol}] Gold/Silver lot capped: {volume} -> {max_lot_xau}")
                volume = max_lot_xau
        
        # Check if we have enough margin for this trade
        volume = self._adjust_volume_for_margin(symbol, order_type, price, volume)
        if volume <= 0:
            logger.error(f"[{symbol}] Insufficient margin for any lot size")
            return {"success": False, "error": "Insufficient margin"}
        
        # Validate and adjust stops to meet broker's minimum distance
        # Always validate against TP3 since broker TP is set to TP3 for all cases
        initial_tp = signal.take_profit_3
        valid_sl, valid_tp, stops_adjusted = self._validate_stops(
            symbol, price, signal.stop_loss, initial_tp, is_buy
        )
        
        # Check if signal is stale (SL/TP on wrong side of price)
        if valid_sl is None or valid_tp is None:
            error_msg = f"Signal STALE - price moved significantly since signal generation"
            logger.error(f"[{symbol}] {error_msg}: entry was {signal.entry_price:.5f}, now {price:.5f}")
            return {"success": False, "error": error_msg}
        
        if stops_adjusted:
            logger.info(f"⚠️ Stops adjusted for {symbol}: SL={valid_sl:.5f}, TP={valid_tp:.5f}")

        # Hard broker-aware risk gate. A normalized minimum lot must not
        # silently exceed the effective account risk budget.
        max_risk = self._get_max_trade_risk_usd()
        estimated_risk = self._estimate_stop_loss_risk(
            symbol,
            order_type,
            volume,
            price,
            valid_sl,
        )
        if max_risk is None or estimated_risk is None:
            logger.error(f"[{symbol}] Cannot verify stop-loss risk; refusing order")
            return {
                "success": False,
                "error": "Unable to verify broker risk budget",
                "reason": "risk_check_unavailable",
            }

        account = mt5.account_info()
        currency = getattr(account, "currency", "USD") if account else "USD"

        if estimated_risk > max_risk:
            min_lot = float(getattr(symbol_info, "volume_min", 0.01) or 0.01)
            prefix = (
                "Minimum lot"
                if volume <= min_lot + 1e-9
                else f"Position size {volume:.2f} lots"
            )
            logger.warning(
                f"🚫 [{symbol}] Risk budget exceeded: estimated SL loss "
                f"{estimated_risk:.2f} {currency} > allowed {max_risk:.2f} {currency}; skipping"
            )
            return {
                "success": False,
                "error": (
                    f"{prefix} risks {estimated_risk:.2f} {currency}, "
                    f"budget {max_risk:.2f} {currency}"
                ),
                "reason": "minimum_lot_exceeds_risk_budget",
                "estimated_risk": round(estimated_risk, 2),
                "max_risk": round(max_risk, 2),
            }
        
        logger.info(f"[{symbol}] Trading {volume} lots @ {price:.5f} (SL={valid_sl:.5f}, TP={valid_tp:.5f})")
        
        # Prepare order request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": valid_sl,
            "tp": valid_tp,
            "magic": self.magic_number,
            "comment": f"Signal {signal.id}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send order
        result = mt5.order_send(request)
        
        if result is None:
            logger.error(f"Order send failed: {mt5.last_error()}")
            return {"success": False, "error": str(mt5.last_error())}
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.retcode} - {result.comment}")
            return {"success": False, "error": result.comment, "retcode": result.retcode}
        
        actual_entry = result.price
        # Preserve original SL before overwriting so TP R-multiples are derived
        # from the signal's intended risk distance, never from a broker-widened SL.
        original_stop_loss = signal.stop_loss
        # Use the exact accepted SL for management, modifications and persistence.
        signal.stop_loss = valid_sl
        logger.info(f"✅ Trade executed: {signal.pair} {signal.side.value} {volume} lots @ {actual_entry}")
        
        # Recalculate TP levels based on actual entry price to maintain proper RR
        recalculated_tps = self._recalculate_tp_levels(
            actual_entry=actual_entry,
            stop_loss=signal.stop_loss,
            is_buy=is_buy,
            original_entry=signal.entry_price,
            original_tp1=signal.take_profit_1,
            original_tp2=signal.take_profit_2,
            original_tp3=signal.take_profit_3,
            original_stop_loss=original_stop_loss,
        )
        
        tp1_actual = recalculated_tps['tp1']
        tp2_actual = recalculated_tps['tp2']
        tp3_actual = recalculated_tps['tp3']
        
        logger.info(f"   SL: {signal.stop_loss:.5f}")
        logger.info(f"   TP1: {tp1_actual:.5f}, TP2: {tp2_actual:.5f}, TP3: {tp3_actual:.5f}")
        logger.info(f"   Ticket: {result.order}")
        
        # Determine if partial close is possible (need >= 0.03 lot for 33% = 0.01)
        can_partial_close = volume >= 0.03
        
        if can_partial_close:
            # Set broker TP to TP3 - code handles partial close at TP1/TP2
            # Remaining ~34% runs to TP3 (broker-managed) or trailing stop
            target_tp = tp3_actual
        else:
            # Small lot - can't partial close, let trailing stop manage exit
            # Broker TP set to TP3 as safety net, trailing stop locks profit after TP1
            target_tp = tp3_actual
            logger.info(f"   📌 Small lot ({volume}) - broker TP=TP3, trailing manages exit after TP1")
        
        # Update MT5 position with appropriate TP
        if abs(target_tp - valid_tp) > symbol_info.point * 5:
            await self._modify_position_sl_tp(result.order, signal.stop_loss, target_tp)
        
        # Store trade info with recalculated TPs for management
        await self._store_trade_info_with_actual_tps(
            ticket=result.order,
            signal=signal,
            actual_entry=actual_entry,
            tp1=tp1_actual,
            tp2=tp2_actual,
            tp3=tp3_actual
        )
        
        return {
            "success": True,
            "ticket": result.order,
            "symbol": symbol,
            "side": signal.side.value,
            "volume": volume,
            "price": actual_entry,
            "sl": signal.stop_loss,
            "tp": tp1_actual,
            "tp1": tp1_actual,
            "tp2": tp2_actual,
            "tp3": tp3_actual
        }
    
    def _save_trades(self):
        """Save trades to file for persistence across restarts"""
        try:
            with open(TRADES_FILE, 'w') as f:
                json.dump(self._trades, f, indent=2, default=str)
            logger.debug(f"Saved {len(self._trades)} trades to {TRADES_FILE}")
        except Exception as e:
            logger.error(f"Failed to save trades: {e}")
    
    def _load_trades(self):
        """Load trades from file on startup"""
        self._trades = {}
        try:
            if TRADES_FILE.exists():
                with open(TRADES_FILE, 'r') as f:
                    loaded = json.load(f)
                    # Convert string keys back to int (JSON only supports string keys)
                    self._trades = {int(k): v for k, v in loaded.items()}
                logger.info(f"Loaded {len(self._trades)} trades from {TRADES_FILE}")
        except Exception as e:
            logger.error(f"Failed to load trades: {e}")
            self._trades = {}
    
    async def _store_trade_info(self, ticket: int, signal: Signal):
        """Store trade info for position management"""
        # Store in a simple dict for now (could be persisted to file/db)
        if not hasattr(self, '_trades'):
            self._trades = {}
        
        self._trades[ticket] = {
            **self._account_identity(),
            "signal_id": signal.id,
            "pair": signal.pair,
            "timeframe": signal.timeframe,  # Store timeframe for age-based closing
            "side": signal.side.value,
            "entry_price": signal.entry_price,
            "stop_loss": signal.stop_loss,
            "tp1": signal.take_profit_1,
            "tp2": signal.take_profit_2,
            "tp3": signal.take_profit_3,
            "tp1_hit": False,
            "tp2_hit": False,
            "tp3_hit": False,
            "breakeven_set": False,
            "tp1_profit_locked": False,
            "max_favorable_price": signal.entry_price,
            "opened_at": datetime.now().isoformat()
        }
        
        # Persist to file
        self._save_trades()
    
    def _recalculate_tp_levels(self, actual_entry: float, stop_loss: float, is_buy: bool,
                                original_entry: float,
                                original_tp1: float, original_tp2: float, original_tp3: float,
                                original_stop_loss: Optional[float] = None) -> dict:
        """Recalculate TP levels based on actual entry price to maintain consistent RR ratios
        
        Derives R ratios from original signal TPs and original SL (preserves
        strategy-adaptive ratios even when broker stop validation widens SL).
        If entry deviation causes TPs to widen too much, caps them based on
        original TP distances without ever undercutting actual_risk * r_k.
        
        Args:
            actual_entry: The actual execution price
            stop_loss: The actual stop loss level (post-validation)
            is_buy: True for BUY, False for SELL
            original_tp1/2/3: Original TP levels from signal (for fallback)
            original_stop_loss: Pre-validation signal stop loss (optional)
            
        Returns:
            dict with recalculated tp1, tp2, tp3
        """
        # Calculate actual risk distance
        actual_risk = abs(actual_entry - stop_loss)
        
        if actual_risk <= 0:
            # Fallback to original if something is wrong
            logger.warning(f"Cannot calculate risk (entry={actual_entry}, sl={stop_loss}), using original TPs")
            return {
                'tp1': original_tp1,
                'tp2': original_tp2,
                'tp3': original_tp3
            }
        
        # Derive R ratios from original signal TPs and original pre-validation SL
        base_sl = original_stop_loss if original_stop_loss is not None else stop_loss
        original_risk = abs(original_entry - base_sl) if abs(original_entry - base_sl) > 0 else actual_risk
        r1 = abs(original_tp1 - original_entry) / original_risk if original_risk > 0 else 0.7
        r2 = abs(original_tp2 - original_entry) / original_risk if original_risk > 0 else 1.2
        r3 = abs(original_tp3 - original_entry) / original_risk if original_risk > 0 else 2.0
        
        # Calculate TP levels using derived R ratios with actual entry
        if is_buy:
            tp1 = actual_entry + (actual_risk * r1)
            tp2 = actual_entry + (actual_risk * r2)
            tp3 = actual_entry + (actual_risk * r3)
        else:
            tp1 = actual_entry - (actual_risk * r1)
            tp2 = actual_entry - (actual_risk * r2)
            tp3 = actual_entry - (actual_risk * r3)
        
        # ========== CAP TP DISTANCE ==========
        # If recalculated TPs are >30% wider than original TPs, cap them —
        # but NEVER undercut actual_risk * r_k when SL was widened.
        orig_tp1_dist = abs(original_tp1 - original_entry)
        orig_tp2_dist = abs(original_tp2 - original_entry)
        orig_tp3_dist = abs(original_tp3 - original_entry)
        max_multiplier = 1.3  # Allow up to 30% wider than original
        
        recalc_tp1_dist = abs(tp1 - actual_entry)
        recalc_tp2_dist = abs(tp2 - actual_entry)
        recalc_tp3_dist = abs(tp3 - actual_entry)

        max_tp1_dist = max(orig_tp1_dist * max_multiplier, actual_risk * r1)
        max_tp2_dist = max(orig_tp2_dist * max_multiplier, actual_risk * r2)
        max_tp3_dist = max(orig_tp3_dist * max_multiplier, actual_risk * r3)
        
        if orig_tp1_dist > 0 and recalc_tp1_dist > max_tp1_dist:
            capped_dist = max_tp1_dist
            tp1 = (actual_entry + capped_dist) if is_buy else (actual_entry - capped_dist)
            logger.info(f"⚠️ TP1 capped: {recalc_tp1_dist:.5f} -> {capped_dist:.5f}")
        
        if orig_tp2_dist > 0 and recalc_tp2_dist > max_tp2_dist:
            capped_dist = max_tp2_dist
            tp2 = (actual_entry + capped_dist) if is_buy else (actual_entry - capped_dist)
            logger.info(f"⚠️ TP2 capped: {recalc_tp2_dist:.5f} -> {capped_dist:.5f}")
        
        if orig_tp3_dist > 0 and recalc_tp3_dist > max_tp3_dist:
            capped_dist = max_tp3_dist
            tp3 = (actual_entry + capped_dist) if is_buy else (actual_entry - capped_dist)
            logger.info(f"⚠️ TP3 capped: {recalc_tp3_dist:.5f} -> {capped_dist:.5f}")
        
        # Log the recalculation
        logger.debug(f"TP recalculated: risk={actual_risk:.5f}")
        logger.debug(f"  Original: TP1={original_tp1}, TP2={original_tp2}, TP3={original_tp3}")
        logger.debug(f"  Actual: TP1={tp1:.5f}, TP2={tp2:.5f}, TP3={tp3:.5f}")
        
        return {
            'tp1': round(tp1, 5),
            'tp2': round(tp2, 5),
            'tp3': round(tp3, 5)
        }
    
    async def _modify_position_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        """Modify an existing position's SL and TP
        
        Args:
            ticket: Position ticket number
            sl: New stop loss level
            tp: New take profit level
            
        Returns:
            True if modification succeeded
        """
        if not self._account_identity():
            return False
        if not self.connected:
            return False
        
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": sl,
            "tp": tp,
        }
        
        result = mt5.order_send(request)
        
        if result is None:
            logger.error(f"Failed to modify position {ticket}: {mt5.last_error()}")
            return False
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(f"Position {ticket} modification failed: {result.retcode} - {result.comment}")
            return False
        
        logger.debug(f"Position {ticket} modified: SL={sl:.5f}, TP={tp:.5f}")
        return True
    
    async def _store_trade_info_with_actual_tps(self, ticket: int, signal: Signal, 
                                                  actual_entry: float, tp1: float, tp2: float, tp3: float):
        """Store trade info with recalculated TP levels based on actual entry
        
        This overwrites the signal's original TPs with ones calculated from actual execution price.
        """
        if not hasattr(self, '_trades'):
            self._trades = {}
        
        self._trades[ticket] = {
            **self._account_identity(),
            "signal_id": signal.id,
            "pair": signal.pair,
            "timeframe": signal.timeframe,
            "side": signal.side.value,
            "entry_price": actual_entry,  # Use actual entry, not signal entry
            "signal_entry": signal.entry_price,  # Keep original for reference
            "stop_loss": signal.stop_loss,
            "tp1": tp1,  # Recalculated TP1 (1.0R)
            "tp2": tp2,  # Recalculated TP2 (2.0R)
            "tp3": tp3,  # Recalculated TP3 (3.0R)
            "original_tp1": signal.take_profit_1,  # Original for reference
            "original_tp2": signal.take_profit_2,
            "original_tp3": signal.take_profit_3,
            "tp1_hit": False,
            "tp2_hit": False,
            "tp3_hit": False,
            "breakeven_set": False,
            "tp1_profit_locked": False,
            "max_favorable_price": actual_entry,
            "opened_at": datetime.now().isoformat()
        }
        
        # Persist to file
        self._save_trades()
        
        logger.info(f"📊 Trade {ticket} stored with actual entry={actual_entry:.5f}")
        logger.info(f"   Recalculated TPs: TP1={tp1:.5f}, TP2={tp2:.5f}, TP3={tp3:.5f}")

    def get_open_positions(self) -> List[Dict]:
        """Get all open positions for our magic number"""
        if not self.connected:
            return []
        
        positions = mt5.positions_get()
        if positions is None:
            raise RuntimeError("Broker position snapshot unavailable")
        
        # Load stored trade info
        if not hasattr(self, '_trades'):
            self._load_trades()
        
        our_positions = []
        for pos in positions:
            if pos.magic == self.magic_number:
                # Get stored trade info for timeframe and TP levels
                trade_info = self._trades.get(pos.ticket, {})
                
                our_positions.append({
                    "ticket": pos.ticket,
                    "symbol": pos.symbol,
                    "type": "buy" if pos.type == 0 else "sell",
                    "volume": pos.volume,
                    "price_open": pos.price_open,
                    "price_current": pos.price_current,
                    "sl": pos.sl,
                    "tp": pos.tp,
                    "profit": pos.profit,
                    "comment": pos.comment,
                    # Add timeframe and TP levels from stored trade info
                    "timeframe": trade_info.get("timeframe", "?"),
                    "tp1": trade_info.get("tp1"),
                    "tp2": trade_info.get("tp2"),
                    "tp3": trade_info.get("tp3"),
                    "tp1_hit": trade_info.get("tp1_hit", False),
                    "tp2_hit": trade_info.get("tp2_hit", False),
                    "breakeven_set": trade_info.get("breakeven_set", False),
                    "opened_at": trade_info.get("opened_at")
                })
        
        return our_positions
    
    def get_existing_position_for_symbol(self, symbol: str) -> Optional[Dict]:
        """Check if there's already an open position for this symbol
        
        Matches by symbol identity, ignoring broker suffix (e.g. 'm' for cent
        accounts, '.r' for raw spreads). Only the SUFFIX is stripped — never
        characters in the middle of the symbol — so 'GBPJPY' won't false-match
        unrelated symbols.

        Returns:
            Position dict if exists, None if no position
        """
        def _normalize(sym: str) -> str:
            """Strip common broker suffix (single trailing 'm'/'M' or '.<x>')."""
            s = (sym or '').upper()
            # Strip trailing single 'M' suffix (cent account)
            if len(s) > 6 and s.endswith('M'):
                s = s[:-1]
            # Strip dotted suffix like '.R', '.PRO', '.RAW', '#', etc.
            for sep in ('.', '#', '-', '_'):
                if sep in s:
                    s = s.split(sep, 1)[0]
                    break
            return s

        positions = self.get_open_positions()
        symbol_base = _normalize(symbol)
        for pos in positions:
            if _normalize(pos.get('symbol', '')) == symbol_base:
                return pos
        return None
    
    def get_positions(self) -> List[Dict]:
        """Alias for get_open_positions"""
        return self.get_open_positions()
    
    def has_open_position(self, pair: str, side: str = None) -> bool:
        """Check if there's an open position for a pair
        
        Args:
            pair: Currency pair (e.g., 'EURUSD', 'XAUUSD')
            side: Optional - 'long'/'buy' or 'short'/'sell' to check specific direction
            
        Returns:
            True if position exists, False otherwise
        """
        if not self.connected:
            return False
        
        positions = self.get_open_positions()
        
        # Normalize pair name (remove 'm' suffix if present)
        pair_normalized = pair.upper().replace("M", "")
        
        for pos in positions:
            pos_symbol = pos.get("symbol", "").upper().replace("M", "")
            
            if pair_normalized in pos_symbol or pos_symbol in pair_normalized:
                # If no side specified, just check if position exists
                if side is None:
                    return True
                    
                # Normalize side
                pos_side = pos.get("side", "").lower()
                check_side = side.lower()
                
                # Match buy/long and sell/short
                if check_side in ("long", "buy") and pos_side in ("long", "buy"):
                    return True
                if check_side in ("short", "sell") and pos_side in ("short", "sell"):
                    return True
        
        return False
    
    def get_status(self) -> Dict:
        """Get MT5 connection status and account info"""
        if not MT5_AVAILABLE:
            return {
                "enabled": True,
                "connected": False,
                "error": "MetaTrader5 library not installed"
            }
        
        if not self.connected:
            return {
                "enabled": True,
                "connected": False,
                "message": "Not connected to MT5"
            }
        
        account = self.get_account_info()
        positions = self.get_open_positions()
        
        return {
            "enabled": True,
            "connected": True,
            "account": account,
            "open_positions": len(positions),
            "positions": positions,
            "auto_breakeven": self.settings.MT5_AUTO_BREAKEVEN,
            "partial_close": self.settings.MT5_PARTIAL_CLOSE,
            "trailing_stop": self.settings.MT5_TRAILING_STOP,
            "trailing_stop_pips": self.settings.MT5_TRAILING_STOP_PIPS
        }
    
    def get_today_pnl(self) -> float:
        """Get today's realized P/L from closed trades
        
        Returns total profit/loss from all trades closed today in USD.
        This is used for daily loss limit checking.
        """
        if not self.connected:
            return 0.0
        
        try:
            from datetime import timezone
            
            # Get start of today in UTC
            now = datetime.now(timezone.utc)
            today_start = datetime(now.year, now.month, now.day, 0, 0, 0, tzinfo=timezone.utc)
            
            # Get history deals from today
            deals = mt5.history_deals_get(today_start, now)
            
            if deals is None or len(deals) == 0:
                return 0.0
            
            total_pnl = 0.0
            
            for deal in deals:
                # Only count closed trades (not deposits/withdrawals)
                # Deal type: 0=BUY, 1=SELL - entry
                # Entry type: 0=IN, 1=OUT, 2=INOUT, 3=OUT_BY
                if deal.entry in [1, 2, 3]:  # OUT trades (closures)
                    total_pnl += deal.profit + deal.swap + deal.commission
            
            logger.debug(f"📈 Today's closed P/L: ${total_pnl:.2f}")
            return total_pnl
            
        except Exception as e:
            logger.error(f"Error getting today's P/L: {e}")
            return 0.0
    
    async def move_to_breakeven(self, ticket: int) -> Dict:
        """Manually move SL to breakeven for a position"""
        if not self._account_identity():
            return {"success": False, "error": "MT5 account identity mismatch"}
        if not self.connected:
            return {"success": False, "error": "Not connected to MT5"}
        
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return {"success": False, "error": f"Position {ticket} not found"}
        
        pos = position[0]
        is_buy = pos.type == 0
        entry_price = pos.price_open
        
        # Get symbol info for point calculation
        symbol_info = self._get_symbol_info(pos.symbol)
        if symbol_info is None:
            return {"success": False, "error": f"Symbol {pos.symbol} not found"}
        
        point = symbol_info.point
        buffer_pips = 5  # 5 pips buffer
        
        if is_buy:
            new_sl = entry_price + (buffer_pips * point * 10)
        else:
            new_sl = entry_price - (buffer_pips * point * 10)
        
        success = await self._modify_sl(ticket, new_sl)
        
        if success:
            return {"success": True, "ticket": ticket, "new_sl": new_sl}
        else:
            return {"success": False, "error": "Failed to modify SL"}
    
    async def check_and_manage_positions(self):
        """Check positions and manage TP/Breakeven/Age"""
        if not self._account_identity():
            return
        if not self.connected:
            return
        
        # Always check for closed positions, even during weekend
        # Positions may have closed at Friday market close or via gap
        await self._check_closed_positions()
        
        # Skip active management during weekend - market is closed
        if not self._is_market_open():
            return
        
        positions = mt5.positions_get()
        if positions is None or len(positions) == 0:
            return
        
        for pos in positions:
            if pos.magic != self.magic_number:
                continue
            
            ticket = pos.ticket
            
            # Get stored trade info
            if not hasattr(self, '_trades'):
                self._trades = {}
            
            if ticket not in self._trades:
                # Try to recover trade info from position
                recovered = self._recover_trade_info(pos)
                if recovered:
                    self._trades[ticket] = recovered
                    self._save_trades()
                    logger.info(f"📋 Recovered trade info for {pos.symbol} ticket {ticket}")
                else:
                    continue
            
            trade_info = self._trades[ticket]
            current_price = pos.price_current
            is_buy = pos.type == 0
            
            # Check trade age and auto-close if too old
            if await self._check_trade_age(pos, trade_info):
                continue  # Trade was closed, skip other checks
            
            # Check pre-weekend close for H4 positions
            if await self._check_pre_weekend_close(pos, trade_info):
                continue  # Trade was closed before weekend
            
            # Check TP levels
            await self._check_tp_levels(pos, trade_info, is_buy)
            
            # Check and set breakeven
            await self._check_breakeven(pos, trade_info, is_buy)
            
            # Apply trailing stop (after breakeven is set)
            await self._apply_trailing_stop(pos, trade_info, is_buy)
    
    async def _check_closed_positions(self):
        """Check if any tracked positions were closed (SL/TP3 hit by broker)"""
        if not hasattr(self, '_trades') or not self._trades:
            return
        
        # Get current open positions
        positions = mt5.positions_get()
        if positions is None:
            return  # Unavailable is not an authoritative empty snapshot.
        open_tickets = set()
        if positions:
            for pos in positions:
                if pos.magic == self.magic_number:
                    open_tickets.add(pos.ticket)
        
        # Find tickets that are in our trades but no longer open
        closed_tickets = []
        for ticket in list(self._trades.keys()):
            if ticket not in open_tickets:
                closed_tickets.append(ticket)
        
        # Process closed positions
        for ticket in closed_tickets:
            trade_info = self._trades.get(ticket)
            if not trade_info:
                continue
            
            # Try to get deal info from history to determine close reason
            close_reason, final_profit, close_price = await self._get_close_info(ticket, trade_info)
            if close_reason == "PENDING":
                continue
            
            # Record to trade history
            recorded = self._record_trade_history(
                ticket=ticket,
                trade_info=trade_info,
                close_reason=close_reason,
                final_profit=final_profit,
                close_price=close_price
            )
            if not recorded:
                continue
            
            # Send notification based on close reason
            try:
                if close_reason == "SL":
                    # For SL hit, use the SL price if close_price looks invalid
                    sl_price = trade_info.get('stop_loss', 0)
                    entry_price = trade_info.get('entry_price', 0)
                    # Validate close_price - should be within 10% of entry price
                    if close_price and entry_price and abs(close_price - entry_price) / entry_price > 0.10:
                        # close_price is way off, use SL price instead
                        logger.warning(f"Invalid close_price {close_price}, using SL price {sl_price}")
                        close_price = sl_price if sl_price else entry_price
                    
                    # Pass actual final_profit (can be POSITIVE if SL was moved to BE/TP1 lock)
                    # Notification will format sign correctly based on value
                    await telegram_notifier.send_sl_hit_notification(
                        trade_info,
                        loss=final_profit,  # actual NET, may be positive (BE protection)
                        close_price=close_price if close_price else sl_price
                    )
                elif close_reason in ("TP1", "TP2", "TP3"):
                    tp_level = int(close_reason[-1])  # Extract 1, 2, or 3
                    # Skip if already notified by intra-bar TP detector (avoid duplicate)
                    if trade_info.get(f'tp{tp_level}_notified'):
                        logger.debug(f"Skipping duplicate TP{tp_level} notification for {ticket}")
                    else:
                        await telegram_notifier.send_tp_hit_notification(
                            trade_info,
                            tp_level=tp_level,
                            profit=final_profit,
                            close_price=close_price
                        )
                else:
                    await telegram_notifier.send_trade_closed_notification(
                        trade_info,
                        close_reason=close_reason,
                        close_price=close_price,
                        profit=final_profit
                    )
            except Exception as e:
                logger.error(f"Failed to send close notification: {e}")
            
            logger.info(f"💫 Trade closed: {trade_info.get('pair')} - Reason: {close_reason}, Profit: ${final_profit:.2f}")
            
            # Clean up - safely remove from tracked trades
            try:
                if ticket in self._trades:
                    del self._trades[ticket]
                    self._save_trades()
                # Clean up aged trade log tracking
                if ticket in self._aged_trade_log_times:
                    del self._aged_trade_log_times[ticket]
            except Exception as e:
                logger.error(f"Error removing ticket {ticket} from trades: {e}")
    
    async def _get_close_info(self, ticket: int, trade_info: Dict) -> Tuple[str, float, float]:
        """Get close reason and final profit from MT5 deal history
        
        Uses deal.reason (most reliable) to determine SL/TP, and only
        sums profits from closing deals (entry==1) for this position.
        """
        try:
            from datetime import timedelta
            
            # MT5 deal reason constants
            DEAL_REASON_SL = 4
            DEAL_REASON_TP = 5
            DEAL_REASON_SO = 6  # Stop Out
            DEAL_REASON_CLIENT = 3  # Closed by client (app partial close)
            
            # Use wide date range to avoid timezone/timing issues
            # Try opened_at first, fallback to open_time, then wide default
            open_time_str = trade_info.get("opened_at") or trade_info.get("open_time")
            if open_time_str:
                if isinstance(open_time_str, str):
                    try:
                        from_date = datetime.fromisoformat(open_time_str) - timedelta(days=2)
                    except (ValueError, TypeError):
                        from_date = datetime.now() - timedelta(days=60)
                elif isinstance(open_time_str, datetime):
                    from_date = open_time_str - timedelta(days=2)
                else:
                    from_date = datetime.now() - timedelta(days=60)
            else:
                from_date = datetime.now() - timedelta(days=60)
            to_date = datetime.now() + timedelta(days=1)
            
            # Try to get deals for this position with multiple attempts
            deals = mt5.history_deals_get(from_date, to_date, position=ticket)
            
            # If no deals found, retry with maximum range
            if not deals or len(deals) == 0:
                from_date_wide = datetime(2024, 1, 1)
                to_date_wide = datetime.now() + timedelta(days=2)
                deals = mt5.history_deals_get(from_date_wide, to_date_wide, position=ticket)
                if deals and len(deals) > 0:
                    logger.info(f"📋 Position {ticket}: Found {len(deals)} deals with wide date range")
            
            if not deals or not any(d.position_id == ticket and d.entry in (1, 2, 3) for d in deals):
                return ("PENDING", 0.0, 0.0)
            position_deals = [d for d in deals if d.position_id == ticket]
            entry_volume = sum(d.volume for d in position_deals if d.entry == 0)
            exit_volume = sum(d.volume for d in position_deals if d.entry in (1, 2, 3))
            if entry_volume <= 0 or exit_volume + 1e-8 < entry_volume:
                return ("PENDING", 0.0, 0.0)

            entry_price = trade_info.get("entry_price", 0)
            close_price = entry_price  # default
            net_profit = 0.0
            close_reason_from_deal = None
            is_buy = trade_info.get("side") in ("buy", "long")
            
            if deals and len(deals) > 0:
                logger.info(f"📋 Position {ticket}: Found {len(deals)} deals")
                
                closing_profit = 0.0
                has_closing_deal = False
                
                for deal in deals:
                    logger.info(f"  Deal #{deal.ticket}: type={deal.type}, entry={deal.entry}, "
                               f"price={deal.price}, profit={deal.profit:.4f}, "
                               f"commission={deal.commission:.4f}, swap={deal.swap:.4f}, "
                               f"volume={deal.volume}, reason={deal.reason}, "
                               f"position_id={deal.position_id}")
                    
                    # CRITICAL: Only process deals that belong to THIS position
                    # MT5 history_deals_get(position=ticket) can return deals from
                    # other positions that were executed at the same time
                    if deal.position_id != ticket:
                        continue
                    
                    # Count CLOSING deals (entry=1 means "out") and also
                    # "in/out" deals (entry=2, for partial close that creates new position)
                    closing_profit += deal.profit + deal.swap + deal.commission + getattr(deal, "fee", 0.0)
                    if deal.entry in (1, 2, 3):  # OUT, INOUT, OUT_BY
                        close_price = deal.price
                        has_closing_deal = True
                        
                        # Use deal.reason for close reason (most reliable!)
                        if deal.reason == DEAL_REASON_SL:
                            close_reason_from_deal = "SL"
                        elif deal.reason == DEAL_REASON_TP:
                            close_reason_from_deal = "TP"
                        elif deal.reason == DEAL_REASON_SO:
                            close_reason_from_deal = "SO"
                        # CLIENT reason (3) = closed by our app (partial close / TP-FULL)
                        # Don't override SL/TP reason if already set
                        elif deal.reason == DEAL_REASON_CLIENT and close_reason_from_deal is None:
                            close_reason_from_deal = "CLIENT"
                
                if has_closing_deal:
                    net_profit = closing_profit
                    logger.info(f"📋 Position {ticket}: Closing deals profit=${net_profit:.4f}, "
                               f"close_price={close_price}, deal_reason={close_reason_from_deal}")
                else:
                    logger.warning(f"⚠️ Position {ticket}: No closing deal found in {len(deals)} deals")
            else:
                logger.warning(f"⚠️ Position {ticket}: No deals returned from MT5 history "
                             f"(range: {from_date} to {to_date})")
            
            # ======== DETERMINE CLOSE PRICE (if not found from deals) ========
            if close_price == entry_price and not has_closing_deal if deals and len(deals) > 0 else True:
                # Try history orders as fallback for close price
                orders = mt5.history_orders_get(from_date, to_date, position=ticket)
                if orders and len(orders) > 0:
                    for order in reversed(orders):
                        if order.price_current and order.price_current > 0 and order.price_current != entry_price:
                            close_price = order.price_current
                            logger.info(f"📋 Got close_price from orders: {close_price}")
                            break
            
            # ======== DETERMINE CLOSE REASON ========
            # Priority 1: Use deal.reason from MT5 (most reliable)
            if close_reason_from_deal == "SL":
                return ("SL", net_profit, close_price)
            elif close_reason_from_deal == "TP":
                tp_level = self._determine_tp_level(trade_info, close_price, is_buy)
                return (tp_level, net_profit, close_price)
            elif close_reason_from_deal == "SO":
                return ("STOP_OUT", net_profit, close_price)
            elif close_reason_from_deal == "CLIENT":
                # Preserve explicit app-initiated close reason (e.g. TIME_EXIT_H1, PRE_WEEKEND_H4)
                requested = trade_info.get("requested_close_reason")
                if requested:
                    return (requested, net_profit, close_price)
                # Closed by our app - determine if it was TP or manual
                tp_level = self._determine_tp_level(trade_info, close_price, is_buy)
                if tp_level != "CLOSED":
                    return (tp_level, net_profit, close_price)
                # If close price is profitable, it's likely a TP close
                if (is_buy and close_price > entry_price) or (not is_buy and close_price < entry_price):
                    return ("TP1", net_profit, close_price)
                return ("CLOSED", net_profit, close_price)
            
            # Priority 2: Cross-validate using close price vs SL/TP levels
            # Use pip-based tolerance instead of percentage (more reliable across all pairs)
            sl = trade_info.get("stop_loss", 0)
            tp1 = trade_info.get("tp1", 0)
            
            if sl and close_price and close_price != entry_price:
                # Calculate SL distance and close-to-SL distance
                sl_distance = abs(entry_price - sl)
                close_to_sl = abs(close_price - sl)
                # Match if close price is within 5% of the SL distance from the SL level
                tolerance = sl_distance * 0.05 if sl_distance > 0 else 0
                if close_to_sl <= tolerance:
                    logger.info(f"Close price {close_price} matches SL {sl} "
                               f"(distance={close_to_sl:.5f}, tolerance={tolerance:.5f})")
                    return ("SL", net_profit, close_price)
            
            # Check TP levels
            tp_level = self._determine_tp_level(trade_info, close_price, is_buy)
            if tp_level != "CLOSED":
                return (tp_level, net_profit, close_price)
            
            # Priority 3: Use profit direction from net_profit (from actual deals)
            if net_profit != 0.0:
                # We have deal data - trust the profit sign
                if net_profit < 0:
                    return ("SL", net_profit, close_price)
                else:
                    return ("TP1", net_profit, close_price)
            
            # Priority 4: Use price direction as absolute last resort
            if close_price != entry_price:
                if is_buy and close_price < entry_price:
                    return ("SL", net_profit, close_price)
                elif not is_buy and close_price > entry_price:
                    return ("SL", net_profit, close_price)
                elif is_buy and close_price > entry_price:
                    return ("TP1", net_profit, close_price)
                elif not is_buy and close_price < entry_price:
                    return ("TP1", net_profit, close_price)
            
            # A complete broker ledger may legitimately net to zero after costs.
            # Missing/incomplete deals already returned PENDING above.
            return ("CLOSED", net_profit, close_price)
                
        except Exception as e:
            logger.error(f"Error getting close info for ticket {ticket}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return ("PENDING", 0.0, 0.0)
    
    def _determine_tp_level(self, trade_info: Dict, close_price: float, is_buy: bool) -> str:
        """Determine which TP level was hit based on close price
        
        Uses pip-based tolerance (5% of entry-to-TP distance) instead of 
        percentage-of-price to work correctly for all pair types including XAUUSD.
        """
        tp3 = trade_info.get("tp3", 0)
        tp2 = trade_info.get("tp2", 0)
        tp1 = trade_info.get("tp1", 0)
        entry_price = trade_info.get("entry_price", 0)
        
        if tp3 and close_price and entry_price:
            tp3_distance = abs(tp3 - entry_price)
            tolerance = tp3_distance * 0.05 if tp3_distance > 0 else 0
            if (is_buy and close_price >= tp3 - tolerance) or (not is_buy and close_price <= tp3 + tolerance):
                return "TP3"
        if tp2 and close_price and entry_price:
            tp2_distance = abs(tp2 - entry_price)
            tolerance = tp2_distance * 0.05 if tp2_distance > 0 else 0
            if (is_buy and close_price >= tp2 - tolerance) or (not is_buy and close_price <= tp2 + tolerance):
                return "TP2"
        if tp1 and close_price and entry_price:
            tp1_distance = abs(tp1 - entry_price)
            tolerance = tp1_distance * 0.05 if tp1_distance > 0 else 0
            if (is_buy and close_price >= tp1 - tolerance) or (not is_buy and close_price <= tp1 + tolerance):
                return "TP1"
        
        # Check tracked TP hits
        tp1_hit = trade_info.get("tp1_hit", False)
        tp2_hit = trade_info.get("tp2_hit", False)
        if tp1_hit and tp2_hit:
            return "TP3"
        
        return "CLOSED"
    
    def _estimate_profit_from_price(self, pair: str, is_buy: bool, entry: float, close: float, volume: float) -> float:
        """Estimate profit from price difference when MT5 deals data is unreliable
        
        This is a LAST RESORT fallback. Always prefer actual MT5 deal data.
        """
        try:
            # Use _get_symbol_info which handles broker suffixes correctly
            info = self._get_symbol_info(pair)
            
            if info:
                price_diff = (close - entry) if is_buy else (entry - close)
                profit = price_diff * volume * info.trade_contract_size
                
                # For pairs where profit currency != account currency,
                # we need conversion. MT5's symbol_info has the profit calculation mode.
                # mode 0: Forex (profit = diff * volume * contract / exchange_rate)
                # mode 1: CFD (profit = diff * volume * contract)
                # mode 2: Futures
                if info.trade_calc_mode == 0:  # Forex
                    # profit is in quote currency, need to convert to account currency
                    # For pairs like EURUSD, GBPUSD: quote is USD (account currency) - no conversion
                    # For pairs like EURAUD, AUDNZD: quote is AUD/NZD - need conversion
                    # For JPY pairs: quote is JPY - need conversion
                    account_currency = "USD"  # Assume USD account
                    quote_currency = pair[-3:].upper() if len(pair) >= 6 else ""
                    
                    if quote_currency != account_currency:
                        # Try to get exchange rate for conversion
                        # For XXX/USD pairs: already in USD
                        # For XXX/YYY pairs: need YYY/USD rate
                        conversion_pair = f"{quote_currency}{account_currency}"
                        conv_info = self._get_symbol_info(conversion_pair)
                        if conv_info:
                            tick = mt5.symbol_info_tick(conv_info.name)
                            if tick and tick.bid > 0:
                                profit = profit * tick.bid
                        else:
                            # Try inverse: USD/YYY
                            inv_pair = f"{account_currency}{quote_currency}"
                            conv_info = self._get_symbol_info(inv_pair)
                            if conv_info:
                                tick = mt5.symbol_info_tick(conv_info.name)
                                if tick and tick.bid > 0:
                                    profit = profit / tick.bid
                            else:
                                logger.warning(f"Cannot convert {quote_currency} to {account_currency}")
                
                return round(profit, 2)
            else:
                logger.warning(f"Cannot get symbol info for {pair}")
                return 0.0
        except Exception as e:
            logger.error(f"Error estimating profit: {e}")
            return 0.0
    
    def _record_trade_history(self, ticket: int, trade_info: Dict, close_reason: str, 
                              final_profit: float, close_price: float):
        """Record completed trade to history file"""
        identity = self._account_identity()
        if not identity:
            return False
        try:
            # final_profit from _get_close_info already contains NET profit from MT5 deals
            # which includes partial closes + final close
            # So we just use final_profit directly - NO double-counting
            tp1_profit = trade_info.get("tp1_profit", 0)
            tp2_profit = trade_info.get("tp2_profit", 0)
            
            # total_profit = final_profit from MT5 (already net)
            total_profit = final_profit
            
            entry = {
                "ticket": ticket,
                "signal_id": trade_info.get("signal_id"),
                **identity,
                "pair": trade_info.get("pair"),
                "timeframe": trade_info.get("timeframe"),
                "side": trade_info.get("side"),
                "entry_price": trade_info.get("entry_price"),
                "stop_loss": trade_info.get("stop_loss"),
                "tp1": trade_info.get("tp1"),
                "tp2": trade_info.get("tp2"),
                "tp3": trade_info.get("tp3"),
                "tp1_hit": trade_info.get("tp1_hit", False) or close_reason in ("TP1", "TP2", "TP3"),
                "tp2_hit": trade_info.get("tp2_hit", False) or close_reason in ("TP2", "TP3"),
                "tp3_hit": close_reason == "TP3",
                "sl_hit": close_reason == "SL",
                "tp1_profit": tp1_profit,
                "tp2_profit": tp2_profit,
                "final_profit": final_profit,
                "total_profit": total_profit,
                "close_reason": close_reason,
                "close_price": close_price,
                "opened_at": trade_info.get("opened_at"),
                "closed_at": datetime.now().isoformat(),
            }
            
            # Load existing history
            history = []
            if TRADE_HISTORY_FILE.exists():
                try:
                    with open(TRADE_HISTORY_FILE, 'r', encoding='utf-8-sig') as f:
                        history = json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    logger.warning(f"Failed to read trade history (will overwrite): {e}")
            
            # Dedup: skip if same ticket already recorded
            if any(h.get("ticket") == ticket for h in history):
                logger.warning(f"⚠️ Trade {ticket} already in history, skipping duplicate")
                return True
            
            history.append(entry)
            
            # Keep only last 500 trades
            if len(history) > 500:
                history = history[-500:]
            
            # Save
            with open(TRADE_HISTORY_FILE, 'w') as f:
                json.dump(history, f, indent=2)
            
            logger.info(f"📝 Recorded trade history: {entry['pair']} {close_reason} profit=${total_profit:.2f}")
            
            # Call trade close callback for consecutive loss tracking
            if self._on_trade_close_callback:
                is_loss = total_profit < 0
                try:
                    self._on_trade_close_callback(is_loss, entry)
                except Exception as cb_e:
                    logger.error(f"Trade close callback error: {cb_e}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to record trade history: {e}")
            return False

    async def rebuild_trade_history_from_mt5(self) -> Dict:
        """Rebuild trade history by re-reading actual deal data from MT5.
        
        This re-processes each trade in trade_history.json by querying MT5 
        deal history for the correct profit and close reason.
        
        Returns summary of what was fixed.
        """
        if not self._account_identity():
            return {"error": "MT5 account identity mismatch"}
        if not self.connected or not MT5_AVAILABLE:
            return {"error": "MT5 not connected"}
        
        if not TRADE_HISTORY_FILE.exists():
            return {"error": "No trade history file found"}
        
        try:
            with open(TRADE_HISTORY_FILE, 'r') as f:
                history = json.load(f)
        except Exception as e:
            return {"error": f"Failed to load trade history: {e}"}
        
        from datetime import timedelta
        
        fixed_count = 0
        errors = []
        changes = []
        
        for trade in history:
            ticket = trade.get("ticket")
            if not ticket:
                continue
            
            # Query MT5 for actual deal data
            from_date = datetime(2024, 1, 1)
            to_date = datetime.now() + timedelta(days=2)
            deals = mt5.history_deals_get(from_date, to_date, position=ticket)
            
            if not deals or len(deals) == 0:
                errors.append(f"Ticket {ticket} ({trade.get('pair')}): No deals found in MT5")
                continue
            
            # Find closing deals
            closing_profit = 0.0
            close_price = trade.get("entry_price", 0)
            close_reason = None
            has_closing = False
            
            DEAL_REASON_SL = 4
            DEAL_REASON_TP = 5
            
            for deal in deals:
                # Only process deals belonging to THIS position
                if deal.position_id != ticket:
                    continue
                closing_profit += deal.profit + deal.swap + deal.commission + getattr(deal, "fee", 0.0)
                if deal.entry in (1, 2, 3):  # OUT, INOUT, OUT_BY
                    close_price = deal.price
                    has_closing = True
                    
                    if deal.reason == DEAL_REASON_SL:
                        close_reason = "SL"
                    elif deal.reason == DEAL_REASON_TP:
                        close_reason = "TP"
            
            if not has_closing:
                errors.append(f"Ticket {ticket} ({trade.get('pair')}): No closing deals found")
                continue
            
            # Determine TP level if TP
            is_buy = trade.get("side") in ("buy", "long")
            if close_reason == "TP":
                close_reason = self._determine_tp_level(trade, close_price, is_buy)
                if close_reason == "CLOSED":
                    close_reason = "TP1"
            elif close_reason is None:
                existing_reason = str(trade.get("close_reason") or "")
                if existing_reason.startswith(("TIME_EXIT_", "PRE_WEEKEND_")):
                    close_reason = existing_reason
                elif is_buy:
                    close_reason = "SL" if close_price < trade.get("entry_price", 0) else "TP1"
                else:
                    close_reason = "SL" if close_price > trade.get("entry_price", 0) else "TP1"
            
            # Compare and update
            old_profit = trade.get("total_profit", 0)
            old_reason = trade.get("close_reason", "")
            old_close_price = trade.get("close_price", 0)
            
            profit_changed = abs(closing_profit - old_profit) > 0.01
            reason_changed = close_reason != old_reason
            price_changed = abs(close_price - old_close_price) > 0.001
            
            if profit_changed or reason_changed or price_changed:
                change_detail = (
                    f"Ticket {ticket} ({trade.get('pair')} {trade.get('timeframe')}): "
                )
                if profit_changed:
                    change_detail += f"profit ${old_profit:.2f} → ${closing_profit:.2f}, "
                if reason_changed:
                    change_detail += f"reason {old_reason} → {close_reason}, "
                if price_changed:
                    change_detail += f"close_price {old_close_price} → {close_price}, "
                
                changes.append(change_detail.rstrip(", "))
                
                trade["total_profit"] = closing_profit
                trade["final_profit"] = closing_profit
                trade["close_reason"] = close_reason
                trade["close_price"] = close_price
                trade["sl_hit"] = close_reason == "SL"
                trade["tp1_hit"] = close_reason in ("TP1", "TP2", "TP3")
                trade["tp2_hit"] = close_reason in ("TP2", "TP3")
                trade["tp3_hit"] = close_reason == "TP3"
                fixed_count += 1
        
        # Save updated history
        if fixed_count > 0:
            # Backup original
            backup_file = TRADE_HISTORY_FILE.with_suffix('.json.bak')
            import shutil
            shutil.copy2(TRADE_HISTORY_FILE, backup_file)
            logger.info(f"📦 Backed up original trade history to {backup_file}")
            
            with open(TRADE_HISTORY_FILE, 'w') as f:
                json.dump(history, f, indent=2)
            
            logger.info(f"✅ Rebuilt trade history: {fixed_count} trades fixed")
        
        result = {
            "total_trades": len(history),
            "fixed": fixed_count,
            "changes": changes,
            "errors": errors
        }
        
        # Log summary
        for change in changes:
            logger.info(f"🔧 {change}")
        for error in errors:
            logger.warning(f"⚠️ {error}")
        
        return result

    def _is_market_open(self) -> bool:
        """Check if forex market is open
        
        Forex market hours (UTC):
        - Opens: Sunday 10 PM UTC
        - Closes: Friday 10 PM UTC
        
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

    async def _check_trade_age(self, position, trade_info: Dict) -> bool:
        """Check if trade is too old and should be closed based on timeframe
        
        Pro Trader Style:
        - H1 signals: max 24 hours (intraday)
        - H4 signals: max 72 hours (3 days)
        - D1 signals: max 120 hours (5 days)
        
        Strategy: Close ONLY if in profit when max age reached.
        If in loss, let SL do its job (it's there for a reason).
        
        Returns True if trade was closed, False otherwise
        """
        # Skip during weekend - market is closed
        if not self._is_market_open():
            return False
        
        # Get timeframe from signal_id or trade info
        signal_id = trade_info.get('signal_id', '')
        timeframe = trade_info.get('timeframe', '')
        
        # Determine max age based on timeframe
        if timeframe == 'H1' or '_H1' in str(signal_id):
            max_age_hours = self.settings.MT5_MAX_TRADE_AGE_H1
            tf_label = 'H1'
        elif timeframe == 'H4' or '_H4' in str(signal_id):
            max_age_hours = self.settings.MT5_MAX_TRADE_AGE_H4
            tf_label = 'H4'
        elif timeframe == 'D1' or '_D1' in str(signal_id):
            max_age_hours = self.settings.MT5_MAX_TRADE_AGE_D1
            tf_label = 'D1'
        else:
            max_age_hours = self.settings.MT5_MAX_TRADE_AGE_DEFAULT
            tf_label = 'DEFAULT'
        
        # Skip if disabled (0 or negative)
        if max_age_hours <= 0:
            return False
        
        # Get trade open time
        opened_at_str = trade_info.get('opened_at')
        if not opened_at_str:
            return False
        
        try:
            opened_at = datetime.fromisoformat(opened_at_str)
        except (ValueError, TypeError):
            return False
        
        age_hours = (datetime.now() - opened_at).total_seconds() / 3600
        
        if age_hours > max_age_hours:
            symbol = position.symbol
            profit = position.profit
            ticket = position.ticket
            
            # Pro Trader Strategy: Only close if in profit
            # Let SL handle losses - it's there for a reason
            if profit <= 0:
                # Only log once per hour to avoid spam (position check runs every 5 sec)
                now = datetime.now()
                last_log = self._aged_trade_log_times.get(ticket)
                if last_log is None or (now - last_log).total_seconds() >= 3600:
                    self._aged_trade_log_times[ticket] = now
                    logger.info(f"⏰ Trade {symbol} ({tf_label}) aged {age_hours:.1f}h but in loss (${profit:.2f}). "
                               f"Keeping open - let SL do its job.")
                return False

            # Avoid cutting aged trades for negligible profit (e.g. +$0.04 / +0.03R)
            min_profit_r = float(getattr(self.settings, 'MT5_MAX_TRADE_AGE_MIN_PROFIT_R', 0.5) or 0.0)
            entry_price = float(trade_info.get('entry_price') or 0.0)
            original_sl = float(trade_info.get('stop_loss') or trade_info.get('sl') or 0.0)
            initial_risk = abs(entry_price - original_sl) if entry_price > 0 and original_sl > 0 else 0.0
            raw_current = getattr(position, 'price_current', None)
            try:
                price_current = float(raw_current) if raw_current is not None else 0.0
            except (TypeError, ValueError):
                price_current = 0.0
            if min_profit_r > 0 and initial_risk > 0 and math.isfinite(price_current) and price_current > 0:
                side_val = str(trade_info.get('side') or '').lower()
                is_buy = side_val in ('buy', 'long') if side_val else getattr(position, 'type', 0) == 0
                unrealized_r = ((price_current - entry_price) if is_buy else (entry_price - price_current)) / initial_risk
                if unrealized_r < min_profit_r:
                    now = datetime.now()
                    last_log = self._aged_trade_log_times.get(ticket)
                    if last_log is None or (now - last_log).total_seconds() >= 3600:
                        self._aged_trade_log_times[ticket] = now
                        logger.info(
                            f"⏰ Trade {symbol} ({tf_label}) aged {age_hours:.1f}h with tiny profit "
                            f"${profit:.2f} (+{unrealized_r:.2f}R < +{min_profit_r:.2f}R). Keeping open."
                        )
                    return False
            
            logger.info(f"⏰ Trade {symbol} ({tf_label}) aged {age_hours:.1f}h with profit ${profit:.2f}. "
                       f"Taking profit on schedule!")
            
            # Close the position with profit
            result = await self.close_position(position.ticket)
            
            if result.get('success'):
                close_reason = f"TIME_EXIT_{tf_label}"
                trade_info["requested_close_reason"] = close_reason
                await self._check_closed_positions()
                return True
            else:
                logger.error(f"Failed to close profitable aged trade: {result.get('error')}")
        
        return False
    
    async def _check_pre_weekend_close(self, position, trade_info: Dict) -> bool:
        """Close H4 positions before weekend if in profit to avoid gap risk
        
        Runs on Friday after WEEKEND_H4_CUTOFF_HOUR (default 12:00 UTC).
        Only closes if position is currently in profit.
        H1 positions are handled by time exit (max 24h).
        D1 positions have wider SL, so they survive gaps better.
        
        Returns True if trade was closed, False otherwise.
        """
        if not getattr(self.settings, 'PRE_WEEKEND_CLOSE_H4', True):
            return False
        
        from datetime import timezone
        now = datetime.now(timezone.utc)
        
        # Only on Friday
        if now.weekday() != 4:
            return False
        
        # Only after cutoff hour (default: 20:00 UTC = 2h before market close)
        cutoff_hour = 20
        if now.hour < cutoff_hour:
            return False
        
        timeframe = trade_info.get('timeframe', '')
        if timeframe != 'H4':
            return False
        
        profit = position.profit
        symbol = position.symbol
        ticket = position.ticket
        
        # Only close if in profit
        if profit <= 0:
            logger.info(f"🌅 Pre-weekend: {symbol} H4 in loss (${profit:.2f}), keeping open - SL will protect")
            return False
        
        logger.info(f"🌅 Pre-weekend close: {symbol} H4 with profit ${profit:.2f} (Friday {now.hour}:00 UTC)")
        
        result = await self.close_position(ticket)
        
        if result.get('success'):
            close_reason = "PRE_WEEKEND_H4"
            trade_info["requested_close_reason"] = close_reason
            await self._check_closed_positions()
            return True
        else:
            logger.error(f"Failed to pre-weekend close {symbol}: {result.get('error')}")
        
        return False
    
    def _recover_trade_info(self, position) -> Optional[Dict]:
        """Try to recover trade info from an existing position"""
        try:
            symbol = position.symbol
            is_buy = position.type == 0
            entry_price = position.price_open
            
            # Get symbol info for pip calculation
            symbol_info = self._get_symbol_info(symbol)
            if symbol_info is None:
                return None
            
            point = symbol_info.point
            pip_multiplier = 10 if "JPY" not in symbol else 1
            pip_value = point * pip_multiplier
            
            # Estimate TP levels based on typical pip distances
            # Use 30, 60, 90 pips as default targets
            if is_buy:
                tp1 = entry_price + (30 * pip_value)
                tp2 = entry_price + (60 * pip_value)
                tp3 = entry_price + (90 * pip_value)
            else:
                tp1 = entry_price - (30 * pip_value)
                tp2 = entry_price - (60 * pip_value)
                tp3 = entry_price - (90 * pip_value)
            
            # Check if TPs are already hit based on current profit
            current_price = position.price_current
            if is_buy:
                tp1_hit = current_price >= tp1
                tp2_hit = current_price >= tp2
            else:
                tp1_hit = current_price <= tp1
                tp2_hit = current_price <= tp2
            
            # Check if breakeven might be already set (SL >= entry for buy, SL <= entry for sell)
            sl = position.sl
            if is_buy:
                breakeven_set = sl >= entry_price if sl > 0 else False
            else:
                breakeven_set = sl <= entry_price if sl > 0 else False
            
            # Try to determine timeframe from position comment or estimate from SL distance
            # Larger SL distance usually means higher timeframe
            sl_pips = abs(entry_price - sl) / pip_value if sl > 0 else 50
            if sl_pips < 30:
                estimated_tf = "H1"  # Tight SL = H1
            elif sl_pips < 60:
                estimated_tf = "H4"  # Medium SL = H4
            else:
                estimated_tf = "D1"  # Wide SL = D1
            
            recovered = {
                "signal_id": f"recovered_{position.ticket}",
                "pair": symbol,
                "timeframe": estimated_tf,  # Estimated timeframe for age-based closing
                "side": "buy" if is_buy else "sell",
                "entry_price": entry_price,
                "stop_loss": sl,
                "tp1": tp1,
                "tp2": tp2,
                "tp3": tp3,
                "tp1_hit": tp1_hit,
                "tp2_hit": tp2_hit,
                "tp3_hit": False,
                "breakeven_set": breakeven_set,
                "tp1_profit_locked": breakeven_set and tp1_hit,
                "max_favorable_price": position.price_current,
                "opened_at": datetime.now().isoformat(),
                "recovered": True
            }
            
            logger.info(f"📋 Recovered trade: {symbol} {'BUY' if is_buy else 'SELL'} @ {entry_price}, "
                       f"TF: {estimated_tf}, TP1: {tp1:.5f}, TP2: {tp2:.5f}, TP3: {tp3:.5f}")
            
            return recovered
            
        except Exception as e:
            logger.error(f"Failed to recover trade info: {e}")
            return None
    
    async def _check_tp_levels(self, position, trade_info: Dict, is_buy: bool):
        """Check if TP levels are hit and do partial close (or SL trail for small lots)"""
        strategy_mode = self._get_strategy_mode()
        current_price = position.price_current
        entry_price = trade_info["entry_price"]
        can_partial = position.volume >= 0.03  # Need >= 0.03 for 33% = 0.01
        
        # TP1 check
        if not trade_info["tp1_hit"] and trade_info["tp1"]:
            tp1_hit = (is_buy and current_price >= trade_info["tp1"]) or \
                      (not is_buy and current_price <= trade_info["tp1"])
            
            if tp1_hit:
                if can_partial:
                    # Close 33% of position
                    close_volume = round(position.volume * self.tp_distribution[0], 2)
                    if close_volume >= 0.01:
                        success, profit = await self._partial_close(position.ticket, close_volume, "TP1")
                        if success:
                            trade_info["tp1_hit"] = True
                            trade_info["tp1_profit"] = profit
                            trade_info["tp1_notified"] = True
                            self._save_trades()
                            logger.info(f"🎯 TP1 hit for {position.symbol}, closed {close_volume} lots, profit=${profit:.2f}")
                            
                            try:
                                await telegram_notifier.send_tp_hit_notification(
                                    trade_info, tp_level=1, profit=profit, close_price=current_price)
                            except Exception as e:
                                logger.error(f"Failed to send TP1 notification: {e}")
                else:
                    # Small lot: cannot do 25/35/40 partial split (needs >= 0.03 lot).
                    # Strategy now ADAPTS based on account mode:
                    #   AGGRESSIVE (small account): FULL CLOSE at TP1 for ALL pairs.
                    #     Rationale: With TP1 at 1.0R and small lot, letting runner
                    #     try for TP2/TP3 often ends in BE escape for $0. Better to
                    #     lock +1R profit immediately. This fixes the R:R ratio problem.
                    #   HYBRID/PRO_TRADER (larger accounts): Use pair-based tiers:
                    #     1. Wide-spread pairs (XAU, XAG, JPY): FULL CLOSE at TP1.
                    #     2. Tight-spread pairs: Keep BE + trailing, let runner work.
                    sym_upper = position.symbol.upper()
                    is_wide_spread = (
                        'XAU' in sym_upper
                        or 'XAG' in sym_upper
                        or 'JPY' in sym_upper
                    )

                    full_close_small_lot_tp1 = getattr(self.settings, 'MT5_SMALL_LOT_FULL_CLOSE_TP1', True)
                    small_lot_target_tp = int(getattr(self.settings, 'MT5_SMALL_LOT_TARGET_TP', 1) or 1)

                    if small_lot_target_tp >= 2:
                        # Lock tiered profit at TP1 and let the single lot run toward TP2
                        trade_info["tp1_hit"] = True
                        trade_info["tp1_notified"] = True
                        self._save_trades()
                        await self._check_breakeven(position, trade_info, is_buy)
                        logger.info(
                            f"🎯 TP1 hit for {position.symbol} (small lot target=TP{small_lot_target_tp}) "
                            f"→ profit lock applied, running to TP2"
                        )
                        try:
                            await telegram_notifier.send_tp_hit_notification(
                                trade_info, tp_level=1, profit=position.profit,
                                close_price=current_price, partial_closed=False,
                            )
                        except Exception as e:
                            logger.error(f"Failed to send TP1 notification: {e}")
                    elif full_close_small_lot_tp1 or strategy_mode == 'AGGRESSIVE' or is_wide_spread:
                        result = await self.close_position(position.ticket)
                        if result.get('success'):
                            await self._check_closed_positions()
                            return
                        else:
                            trade_info["tp1_hit"] = True
                            trade_info["tp1_notified"] = True
                            self._save_trades()
                            logger.warning(
                                f"⚠️ TP1 small-lot full-close failed for {position.symbol}: "
                                f"{result.get('error')}. Falling back to BE+trailing."
                            )
                            try:
                                await telegram_notifier.send_tp_hit_notification(
                                    trade_info, tp_level=1, profit=position.profit,
                                    close_price=current_price, partial_closed=False,
                                )
                            except Exception as e:
                                logger.error(f"Failed to send TP1 notification: {e}")


                    else:
                        # HYBRID/PRO_TRADER + tight-spread small lot — keep BE + trailing.
                        # Profit reported is FLOATING (not realized), notification
                        # makes that explicit so the user is not misled.
                        trade_info["tp1_hit"] = True
                        trade_info["tp1_notified"] = True
                        self._save_trades()
                        logger.info(
                            f"🎯 TP1 level touched for {position.symbol} "
                            f"(small lot, tight-spread) → BE + trailing activated, "
                            f"letting profit run"
                        )
                        try:
                            await telegram_notifier.send_tp_hit_notification(
                                trade_info, tp_level=1, profit=position.profit,
                                close_price=current_price, partial_closed=False,
                            )
                        except Exception as e:
                            logger.error(f"Failed to send TP1 notification: {e}")
        
        # TP2 check
        if trade_info["tp1_hit"] and not trade_info["tp2_hit"] and trade_info["tp2"]:
            tp2_hit = (is_buy and current_price >= trade_info["tp2"]) or \
                      (not is_buy and current_price <= trade_info["tp2"])
            
            if tp2_hit:
                # Check if partial close is possible based on CURRENT volume
                remaining = mt5.positions_get(ticket=position.ticket)
                if remaining and len(remaining) > 0:
                    remaining_vol = remaining[0].volume
                    close_volume = round(remaining_vol * 0.5, 2)
                    
                    if close_volume >= 0.01 and remaining_vol >= 0.02:
                        # Can do partial close at TP2 (50% of remaining)
                        success, profit = await self._partial_close(position.ticket, close_volume, "TP2")
                        if success:
                            trade_info["tp2_hit"] = True
                            trade_info["tp2_profit"] = profit
                            trade_info["tp2_notified"] = True
                            self._save_trades()
                            logger.info(f"🎯 TP2 hit for {position.symbol}, closed {close_volume} lots, profit=${profit:.2f}")
                            
                            try:
                                await telegram_notifier.send_tp_hit_notification(
                                    trade_info, tp_level=2, profit=profit, close_price=current_price)
                            except Exception as e:
                                logger.error(f"Failed to send TP2 notification: {e}")
                    else:
                        # FIX A: Can't partial close (small lot) → MARKET CLOSE entire position at TP2
                        # Rationale: with lot < 0.03 we cannot do 50% partial. Trailing stop on small
                        # lots (especially XAU/JPY with wide spreads) frequently fails to advance and
                        # the position drifts back to BE for ~$0 profit. Better to lock TP2 profit now.
                        result = await self.close_position(position.ticket)
                        if result.get('success'):
                            await self._check_closed_positions()
                            return
                        else:
                            # Close failed (e.g. broker rejected) → at least mark TP2 so trailing tightens
                            trade_info["tp2_hit"] = True
                            self._save_trades()
                            logger.warning(
                                f"⚠️ TP2 full-close failed for {position.symbol}: {result.get('error')}. "
                                f"Falling back to tightened trailing."
                            )
                else:
                    # Position gone (closed by broker or trailing)
                    trade_info["tp2_hit"] = True
                    self._save_trades()
        
        # TP3 - let it hit the TP set on position (remaining will close automatically)
    
    async def _check_breakeven(self, position, trade_info: Dict, is_buy: bool):
        """Tiered profit-lock system to avoid noise stop-outs.

        EARLY BREAKEVEN (before TP1):
            Triggers when unrealized profit >= MT5_EARLY_BREAKEVEN_R (0.7) x initial risk.
            Moves SL to entry + small buffer (true breakeven). Enables Phase-1 trailing.

        AFTER TP1 HIT (tiered lock):
            Instead of moving SL to TP1 price (which caused 29% of trades to get
            stopped out by spread/noise for $0.19-$0.30 profit), we use a TIERED
            approach based on timeframe:
              H1: entry + 0.3R (locks 30% of risk as profit, gives room to breathe)
              H4: entry + 0.4R (slightly more room for swing)
              D1: entry + 0.5R (most room for daily noise)
            Minimum lock is entry + 5 pips (never less than that).
        """
        if trade_info.get("tp1_profit_locked"):
            return  # Fully done: tiered TP1 lock already applied

        entry_price = trade_info["entry_price"]
        tp1_price = trade_info.get("tp1", entry_price)
        original_sl = trade_info.get("stop_loss", trade_info.get("sl"))
        current_price = position.price_current
        current_sl = position.sl

        symbol_info = self._get_symbol_info(position.symbol)
        if symbol_info is None:
            return

        point = symbol_info.point
        digits = symbol_info.digits
        pip_value = point * 10  # 1 pip in price terms

        # ====== EARLY BREAKEVEN (before TP1 hit) ======
        # Triggers when unrealized profit >= MT5_EARLY_BREAKEVEN_R x initial risk.
        # Uses a separate flag (early_be_set) so the post-TP1 lock can still run later.
        # Adaptive per strategy mode: AGGRESSIVE waits longer (1.0R) so trades
        # have room to breathe and reach TP1 (1.0R) before SL is locked. Otherwise
        # too many trades get stopped at BE for $0.
        strategy_mode = self._get_strategy_mode()
        early_be_r_default = getattr(self.settings, 'MT5_EARLY_BREAKEVEN_R', 0.7) or 0.7
        if strategy_mode == 'AGGRESSIVE':
            early_be_r = max(early_be_r_default, 1.0)  # Wait until +1R for small accounts
        elif strategy_mode == 'HYBRID':
            early_be_r = max(early_be_r_default, 0.85)
        else:  # PRO_TRADER
            early_be_r = early_be_r_default
        if (
            not trade_info.get("tp1_hit")
            and not trade_info.get("early_be_set")
            and early_be_r > 0
            and original_sl
            and original_sl > 0
        ):
            initial_risk = abs(entry_price - original_sl)
            if initial_risk > 0:
                if is_buy:
                    unrealized_r = (current_price - entry_price) / initial_risk
                else:
                    unrealized_r = (entry_price - current_price) / initial_risk

                if unrealized_r >= early_be_r:
                    buffer_pips = getattr(self.settings, 'MT5_EARLY_BREAKEVEN_BUFFER_PIPS', 2)
                    buffer_price = buffer_pips * pip_value
                    spread_price = symbol_info.spread * point
                    min_distance = max(spread_price * 2, 5 * point)

                    if is_buy:
                        new_sl = round(entry_price + buffer_price, digits)
                        max_allowed_sl = round(current_price - min_distance, digits)
                        if new_sl > max_allowed_sl:
                            new_sl = round(entry_price, digits)
                            if new_sl > max_allowed_sl:
                                new_sl = None
                        if new_sl is not None and current_sl < new_sl:
                            success = await self._modify_sl(position.ticket, new_sl)
                            if success:
                                trade_info["early_be_set"] = True
                                trade_info["breakeven_set"] = True  # enables trailing Phase 1
                                self._save_trades()
                                logger.info(
                                    f"🔒 EARLY BE @ +{unrealized_r:.2f}R for {position.symbol} "
                                    f"SL→{new_sl} (entry: {entry_price})"
                                )
                    else:
                        new_sl = round(entry_price - buffer_price, digits)
                        min_allowed_sl = round(current_price + min_distance, digits)
                        if new_sl < min_allowed_sl:
                            new_sl = round(entry_price, digits)
                            if new_sl < min_allowed_sl:
                                new_sl = None
                        if new_sl is not None and (current_sl > new_sl or current_sl == 0):
                            success = await self._modify_sl(position.ticket, new_sl)
                            if success:
                                trade_info["early_be_set"] = True
                                trade_info["breakeven_set"] = True  # enables trailing Phase 1
                                self._save_trades()
                                logger.info(
                                    f"🔒 EARLY BE @ +{unrealized_r:.2f}R for {position.symbol} "
                                    f"SL→{new_sl} (entry: {entry_price})"
                                )

        # ====== TIERED TP1 PROFIT LOCK (after TP1 hit) ======
        # Instead of locking SL at TP1 price (causes noise stop-outs), lock at
        # entry + (timeframe-specific R fraction) of initial risk.
        if not trade_info.get("tp1_hit"):
            return
        # Already locked?
        if trade_info.get("tp1_profit_locked"):
            return

        if not original_sl or original_sl <= 0:
            return
        initial_risk = abs(entry_price - original_sl)
        if initial_risk <= 0:
            return

        # Get timeframe-specific lock R fraction
        timeframe = trade_info.get("timeframe", "H1")
        if timeframe == "D1":
            lock_r = getattr(self.settings, 'MT5_TP1_LOCK_R_D1', 0.5)
        elif timeframe == "H4":
            lock_r = getattr(self.settings, 'MT5_TP1_LOCK_R_H4', 0.4)
        else:
            lock_r = getattr(self.settings, 'MT5_TP1_LOCK_R_H1', 0.3)

        # Minimum lock: entry + 5 pips (never risk getting stopped at $0.19)
        min_lock_pips = 5
        min_lock_price = min_lock_pips * pip_value

        # Minimum distance SL must be from current price (spread + safety)
        spread_price = symbol_info.spread * point
        min_distance = max(spread_price * 2, 5 * point)

        if is_buy:
            # Tiered lock: entry + lock_r * initial_risk
            tiered_sl = round(entry_price + (lock_r * initial_risk), digits)
            # Ensure at least entry + 5 pips
            min_sl = round(entry_price + min_lock_price, digits)
            new_sl = max(tiered_sl, min_sl)
            new_sl = round(new_sl, digits)

            # Broker constraint: SL must be below current price by min_distance
            max_allowed_sl = round(current_price - min_distance, digits)
            if new_sl > max_allowed_sl:
                # Fallback: use entry + 5 pips as minimum viable lock
                new_sl = min_sl
                if new_sl > max_allowed_sl:
                    # Can't even place minimum lock, retry next poll
                    return

            if current_sl < new_sl:
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    trade_info["breakeven_set"] = True
                    trade_info["tp1_profit_locked"] = True
                    trade_info["tp1_lock_set"] = True
                    self._save_trades()
                    locked_r = (new_sl - entry_price) / initial_risk
                    logger.info(
                        f"🔒 TP1 tiered lock ({timeframe} +{locked_r:.2f}R) for {position.symbol} "
                        f"SL→{new_sl} (entry: {entry_price}, TP1: {tp1_price})"
                    )
        else:
            # Tiered lock: entry - lock_r * initial_risk
            tiered_sl = round(entry_price - (lock_r * initial_risk), digits)
            # Ensure at least entry - 5 pips
            min_sl = round(entry_price - min_lock_price, digits)
            new_sl = min(tiered_sl, min_sl)
            new_sl = round(new_sl, digits)

            # Broker constraint: SL must be above current price by min_distance
            min_allowed_sl = round(current_price + min_distance, digits)
            if new_sl < min_allowed_sl:
                # Fallback: use entry - 5 pips as minimum viable lock
                new_sl = min_sl
                if new_sl < min_allowed_sl:
                    # Can't even place minimum lock, retry next poll
                    return

            if current_sl > new_sl or current_sl == 0:
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    trade_info["breakeven_set"] = True
                    trade_info["tp1_profit_locked"] = True
                    trade_info["tp1_lock_set"] = True
                    self._save_trades()
                    locked_r = (entry_price - new_sl) / initial_risk
                    logger.info(
                        f"🔒 TP1 tiered lock ({timeframe} +{locked_r:.2f}R) for {position.symbol} "
                        f"SL→{new_sl} (entry: {entry_price}, TP1: {tp1_price})"
                    )
    
    async def _apply_trailing_stop(self, position, trade_info: Dict, is_buy: bool):
        """R-based 3-phase trailing stop that adapts to how far price has moved.

        Instead of fixed pip-based trailing (which was too tight for noise), this
        uses the initial risk (1R) as the unit of measurement:

        Phase 1 (after early BE, before TP1):
            Trail at entry + 0.2R — just protect capital, give room to reach TP1.

        Phase 2 (after TP1 hit):
            Trail at max_favorable_price - 0.5R — lock half of the max favorable
            excursion (MFE). Gives the trade room to breathe while securing gains.

        Phase 3 (after TP2 hit):
            Trail at max_favorable_price - 0.3R — tighter trail, lock more profit
            as the trade approaches TP3.

        The trailing NEVER moves SL backwards (always uses max of computed trail
        vs current SL).
        """
        # Only trail after breakeven is set
        if not trade_info.get("breakeven_set"):
            return

        # Check if trailing stop is enabled
        if not self.settings.MT5_TRAILING_STOP:
            return

        current_price = position.price_current
        current_sl = position.sl
        entry_price = trade_info["entry_price"]
        original_sl = trade_info.get("stop_loss", trade_info.get("sl"))

        if not original_sl or original_sl <= 0:
            return
        initial_risk = abs(entry_price - original_sl)
        if initial_risk <= 0:
            return

        # Get symbol info for pip calculation
        symbol_info = self._get_symbol_info(position.symbol)
        if symbol_info is None:
            return

        point = symbol_info.point
        digits = symbol_info.digits
        pip_value = point * 10

        # ====== Update max favorable price (MFE tracking) ======
        mfp = trade_info.get("max_favorable_price", entry_price)
        if is_buy:
            if current_price > mfp:
                trade_info["max_favorable_price"] = current_price
                mfp = current_price
        else:
            if current_price < mfp or mfp == entry_price:
                # For sell, MFE is the lowest price reached
                if current_price < mfp:
                    trade_info["max_favorable_price"] = current_price
                    mfp = current_price

        # ====== Determine trailing phase ======
        tp1_hit = trade_info.get("tp1_hit", False)
        tp2_hit = trade_info.get("tp2_hit", False)

        if tp2_hit:
            # Phase 3: tight trail after TP2
            trail_r = getattr(self.settings, 'MT5_TRAIL_PHASE3_R', 0.3)
            phase_label = "P3-TP2"
        elif tp1_hit:
            # Phase 2: moderate trail after TP1
            trail_r = getattr(self.settings, 'MT5_TRAIL_PHASE2_R', 0.5)
            phase_label = "P2-TP1"
        else:
            # Phase 1: loose trail after early BE (before TP1)
            trail_r = getattr(self.settings, 'MT5_TRAIL_PHASE1_R', 0.2)
            phase_label = "P1-BE"

        trailing_distance = trail_r * initial_risk

        # Step distance: minimum SL improvement to avoid excessive broker requests
        step_pips = max(getattr(self.settings, 'MT5_TRAILING_STEP_PIPS', 5), 3)
        step_distance = step_pips * pip_value

        # Minimum distance SL must be from current price (broker constraint)
        spread_price = symbol_info.spread * point
        min_distance = max(spread_price * 2, 5 * point)

        if is_buy:
            # Phase 1: trail from entry
            # Phase 2/3: trail from MFE (highest price since entry)
            if tp1_hit:
                # Trail based on MFE: lock (MFE - trail_distance)
                new_sl = round(mfp - trailing_distance, digits)
            else:
                # Phase 1: just protect at entry + 0.2R
                new_sl = round(entry_price + (trail_r * initial_risk), digits)

            # Broker constraint: SL must be below current price
            max_allowed_sl = round(current_price - min_distance, digits)
            if new_sl > max_allowed_sl:
                new_sl = max_allowed_sl

            # NEVER move SL backwards
            if new_sl <= current_sl:
                return

            # Must improve by at least step_distance
            if new_sl - current_sl < step_distance:
                return

            success = await self._modify_sl(position.ticket, new_sl)
            if success:
                self._save_trades()
                trail_r_actual = (new_sl - entry_price) / initial_risk
                logger.info(
                    f"📈 R-trail [{phase_label}] {position.symbol}: "
                    f"SL {current_sl:.{digits}f} → {new_sl:.{digits}f} "
                    f"(locked +{trail_r_actual:.2f}R, MFE={mfp:.{digits}f})"
                )
        else:
            # Phase 1: trail from entry
            # Phase 2/3: trail from MFE (lowest price since entry)
            if tp1_hit:
                # Trail based on MFE: lock (MFE + trail_distance)
                new_sl = round(mfp + trailing_distance, digits)
            else:
                # Phase 1: just protect at entry - 0.2R
                new_sl = round(entry_price - (trail_r * initial_risk), digits)

            # Broker constraint: SL must be above current price
            min_allowed_sl = round(current_price + min_distance, digits)
            if new_sl < min_allowed_sl:
                new_sl = min_allowed_sl

            # NEVER move SL backwards (for sell, "backwards" means higher)
            if current_sl != 0 and new_sl >= current_sl:
                return

            # Must improve by at least step_distance
            if current_sl != 0 and current_sl - new_sl < step_distance:
                return

            success = await self._modify_sl(position.ticket, new_sl)
            if success:
                self._save_trades()
                trail_r_actual = (entry_price - new_sl) / initial_risk
                logger.info(
                    f"📈 R-trail [{phase_label}] {position.symbol}: "
                    f"SL {current_sl:.{digits}f} → {new_sl:.{digits}f} "
                    f"(locked +{trail_r_actual:.2f}R, MFE={mfp:.{digits}f})"
                )
    
    async def _partial_close(self, ticket: int, volume: float, reason: str = "") -> Tuple[bool, float]:
        """Partially close a position. Returns (success, actual_profit)"""
        if not self._account_identity():
            return False, 0.0
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return False, 0.0
        
        pos = position[0]
        
        # Determine close order type (opposite of position)
        if pos.type == 0:  # Buy position
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(pos.symbol).bid
        else:  # Sell position
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(pos.symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "magic": self.magic_number,
            "comment": f"Partial close {reason}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Partial close failed: {result.comment if result else 'Unknown error'}")
            return False, 0.0
        
        # Try to get actual profit from the deal (more accurate than estimate)
        actual_profit = 0.0
        deal_ticket = result.deal if result else 0
        
        if deal_ticket:
            try:
                from datetime import timedelta
                # Query the specific deal to get actual profit
                from_dt = datetime.now() - timedelta(minutes=5)
                to_dt = datetime.now() + timedelta(minutes=5)
                deal_info = mt5.history_deals_get(from_dt, to_dt, ticket=deal_ticket)
                
                if deal_info and len(deal_info) > 0:
                    deal = deal_info[0]
                    actual_profit = deal.profit + deal.swap + deal.commission
                    logger.info(f"📊 Partial close deal #{deal_ticket}: profit=${actual_profit:.4f} "
                               f"(deal.profit={deal.profit:.4f}, swap={deal.swap:.4f}, comm={deal.commission:.4f})")
                else:
                    # Deal not yet in history, use proportional estimate
                    total_volume = pos.volume
                    actual_profit = (volume / total_volume) * pos.profit if total_volume > 0 else 0
                    logger.warning(f"Deal #{deal_ticket} not found in history, using estimate: ${actual_profit:.4f}")
            except Exception as e:
                logger.error(f"Failed to get deal profit: {e}")
                total_volume = pos.volume
                actual_profit = (volume / total_volume) * pos.profit if total_volume > 0 else 0
        else:
            # No deal ticket, use proportional estimate
            total_volume = pos.volume
            actual_profit = (volume / total_volume) * pos.profit if total_volume > 0 else 0
        
        # Record this partial close
        self._record_partial_close(ticket, pos.symbol, reason, volume, price, actual_profit)
        
        return True, actual_profit
    
    def _record_partial_close(self, ticket: int, symbol: str, reason: str, volume: float, price: float, profit: float):
        """Record partial close to history file"""
        identity = self._account_identity()
        if not identity:
            return False
        try:
            # Get trade info
            trade_info = self._trades.get(ticket, {})
            
            entry = {
                "ticket": ticket,
                "symbol": symbol,
                "pair": trade_info.get("pair", symbol.replace("m", "")),
                "side": trade_info.get("side", "unknown"),
                "reason": reason,
                "volume": volume,
                "close_price": price,
                "entry_price": trade_info.get("entry_price", 0),
                "profit": profit,
                "closed_at": datetime.now().isoformat(),
                "type": "partial"
                , **identity
            }
            
            # Load existing partial closes - handle both list and dict formats
            partial_closes = []
            if PARTIAL_CLOSES_FILE.exists():
                try:
                    with open(PARTIAL_CLOSES_FILE, 'r') as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        partial_closes = data
                    elif isinstance(data, dict):
                        # Convert dict to list (old format migration)
                        partial_closes = list(data.values()) if data else []
                        logger.info(f"Migrated partial_closes.json from dict to list format")
                except Exception:
                    partial_closes = []
            
            partial_closes.append(entry)
            
            # Save as list format
            with open(PARTIAL_CLOSES_FILE, 'w') as f:
                json.dump(partial_closes, f, indent=2)
            
            logger.info(f"💰 Recorded partial close: {symbol} {reason} profit=${profit:.2f}")
            
            # Also update trade info with realized profit
            if ticket in self._trades:
                if "realized_profit" not in self._trades[ticket]:
                    self._trades[ticket]["realized_profit"] = 0
                self._trades[ticket]["realized_profit"] += profit
                self._save_trades()
                
        except Exception as e:
            logger.error(f"Failed to record partial close: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    async def _modify_sl(self, ticket: int, new_sl: float) -> bool:
        """Modify stop loss of a position"""
        if not self._account_identity():
            return False
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return False
        
        pos = position[0]
        
        # Round SL to symbol's digit precision
        symbol_info = mt5.symbol_info(pos.symbol)
        if symbol_info:
            new_sl = round(new_sl, symbol_info.digits)
            
            # Validate SL is on correct side of current price
            tick = mt5.symbol_info_tick(pos.symbol)
            if tick:
                min_distance = max(symbol_info.spread * symbol_info.point * 2, 5 * symbol_info.point)
                if pos.type == 0:  # BUY - SL must be below bid
                    if new_sl >= tick.bid - min_distance:
                        logger.debug(f"SL {new_sl} too close to bid {tick.bid} for BUY (min_dist={min_distance})")
                        return False
                else:  # SELL - SL must be above ask
                    if new_sl <= tick.ask + min_distance:
                        logger.debug(f"SL {new_sl} too close to ask {tick.ask} for SELL (min_dist={min_distance})")
                        return False
        
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": pos.symbol,
            "position": ticket,
            "sl": new_sl,
            "tp": pos.tp,
            "magic": self.magic_number,
        }
        
        result = mt5.order_send(request)
        
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Modify SL failed for {pos.symbol}: {result.comment if result else 'Unknown'} "
                        f"(SL={new_sl}, price={pos.price_current})")
            return False
        
        return True
    
    async def close_position(self, ticket: int) -> Dict:
        """Close a specific position"""
        if not self._account_identity():
            return {"success": False, "error": "MT5 account identity mismatch"}
        if not self.connected:
            return {"success": False, "error": "Not connected to MT5"}
        
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return {"success": False, "error": f"Position {ticket} not found"}
        
        pos = position[0]
        
        if pos.type == 0:  # Buy
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(pos.symbol).bid
        else:  # Sell
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(pos.symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "magic": self.magic_number,
            "comment": "Manual close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Close position failed: {result.comment if result else 'Unknown error'}")
            return {"success": False, "error": result.comment if result else "Unknown error"}
        
        remaining = mt5.positions_get(ticket=ticket)
        if remaining is None or remaining:
            return {"success": False, "executed": True, "pending": True,
                    "error": "Close execution awaiting position reconciliation"}
        reason, profit, close_price = await self._get_close_info(
            ticket, getattr(self, "_trades", {}).get(ticket, {}))
        if reason == "PENDING":
            return {"success": False, "executed": True, "pending": True,
                    "error": "Close execution awaiting deal history"}
        logger.info(f"✅ Position {ticket} close confirmed")
        return {"success": True, "ticket": ticket, "profit": profit,
                "close_price": close_price, "close_reason": reason}
    
    async def close_all_positions(self) -> List[Dict]:
        """Close all positions opened by this bot"""
        positions = self.get_open_positions()
        results = []
        
        for pos in positions:
            result = await self.close_position(pos["ticket"])
            results.append(result)
        
        closed = sum(1 for r in results if r.get("success"))
        logger.info(f"Closed {closed}/{len(positions)} positions")
        return results
    
    async def start_position_monitor(self):
        """Start background task to monitor positions"""
        if self._running:
            return
        
        self._running = True
        self._position_monitor_task = asyncio.create_task(self._position_monitor_loop())
        logger.info("Position monitor started")
    
    async def stop_position_monitor(self):
        """Stop position monitor"""
        self._running = False
        if self._position_monitor_task:
            self._position_monitor_task.cancel()
            try:
                await self._position_monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Position monitor stopped")
    
    async def _position_monitor_loop(self):
        """Background loop to check and manage positions"""
        while self._running:
            try:
                await self.check_and_manage_positions()
            except Exception as e:
                logger.error(f"Position monitor error: {e}")
                logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Sleep longer during weekend to save resources
            if self._is_market_open():
                await asyncio.sleep(5)  # Check every 5 seconds during market hours
            else:
                await asyncio.sleep(300)  # Check every 5 minutes during weekend


# Global instance
mt5_trader = MT5Trader()
