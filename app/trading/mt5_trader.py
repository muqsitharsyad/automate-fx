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

from ..config import Settings, DATA_DIR, HISTORY_DIR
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
        
        # TP distribution (33%, 33%, 34%)
        self.tp_distribution = [0.33, 0.33, 0.34]
        
    def is_available(self) -> bool:
        """Check if MT5 library is available"""
        return MT5_AVAILABLE
    
    async def connect(self) -> bool:
        """Connect to MT5 terminal"""
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 library not available")
            return False
        
        # Check if MT5 settings are configured
        if not self.settings.MT5_ACCOUNT:
            logger.warning("MT5 account not configured. Set MT5_ACCOUNT in .env")
            return False
        
        # Initialize MT5
        if not mt5.initialize():
            logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False
        
        # Login to account
        authorized = mt5.login(
            login=self.settings.MT5_ACCOUNT,
            password=self.settings.MT5_PASSWORD,
            server=self.settings.MT5_SERVER
        )
        
        if not authorized:
            logger.error(f"MT5 login failed: {mt5.last_error()}")
            mt5.shutdown()
            return False
        
        self.account_info = mt5.account_info()
        self.connected = True
        
        # Load persisted trades
        self._load_trades()
        
        logger.info(f"✅ Connected to MT5: {self.account_info.name} (Balance: ${self.account_info.balance:.2f})")
        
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
    
    def _get_symbol_info(self, pair: str) -> Optional[object]:
        """Get symbol info, handling broker-specific symbol names"""
        # Try original symbol first
        symbol_info = mt5.symbol_info(pair)
        if symbol_info is not None:
            return symbol_info
        
        # Try with 'm' suffix (micro lots - common for Exness)
        symbol_info = mt5.symbol_info(f"{pair}m")
        if symbol_info is not None:
            return symbol_info
        
        # Try with '.s' suffix (some brokers)
        symbol_info = mt5.symbol_info(f"{pair}.s")
        if symbol_info is not None:
            return symbol_info
        
        # Try with 'pro' suffix
        symbol_info = mt5.symbol_info(f"{pair}pro")
        if symbol_info is not None:
            return symbol_info
        
        return None
    
    def _normalize_volume(self, symbol: str, volume: float) -> float:
        """Normalize volume to broker's requirements"""
        symbol_info = self._get_symbol_info(symbol)
        if symbol_info is None:
            return volume
        
        min_lot = symbol_info.volume_min
        max_lot = symbol_info.volume_max
        lot_step = symbol_info.volume_step
        
        # Round to lot step
        volume = round(volume / lot_step) * lot_step
        
        # Clamp to min/max
        volume = max(min_lot, min(max_lot, volume))
        
        return round(volume, 2)
    
    def _validate_stops(self, symbol: str, price: float, sl: float, tp: float, is_buy: bool) -> tuple:
        """Validate and adjust SL/TP to meet broker's minimum stop distance
        
        Returns: (valid_sl, valid_tp, adjusted)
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
            # Pre-check: ensure SL and TP are on correct sides
            if sl <= price:
                logger.warning(f"[{symbol}] SELL SL ({sl:.5f}) is below price ({price:.5f}), this is invalid")
            if tp >= price:
                logger.warning(f"[{symbol}] SELL TP ({tp:.5f}) is above price ({price:.5f}), this is invalid")
            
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
        
        # Final sanity check - SL/TP must make sense
        if is_buy:
            if valid_sl >= price or valid_tp <= price:
                logger.error(f"Invalid stops for BUY: SL={valid_sl}, TP={valid_tp}, Price={price}")
                return sl, tp, False  # Return original, don't use invalid adjusted values
        else:
            if valid_sl <= price or valid_tp >= price:
                logger.error(f"Invalid stops for SELL: SL={valid_sl}, TP={valid_tp}, Price={price}")
                return sl, tp, False  # Return original, don't use invalid adjusted values
        
        return valid_sl, valid_tp, adjusted
    
    async def execute_signal(self, signal: Signal) -> Dict:
        """Execute a trade based on signal"""
        if not self.connected:
            logger.warning("MT5 not connected, cannot execute trade")
            return {"success": False, "error": "MT5 not connected"}
        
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
        existing_position = self.get_existing_position_for_symbol(symbol)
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
        
        # Validate and adjust stops to meet broker's minimum distance
        valid_sl, valid_tp, stops_adjusted = self._validate_stops(
            symbol, price, signal.stop_loss, signal.take_profit_1, is_buy
        )
        
        if stops_adjusted:
            logger.info(f"⚠️ Stops adjusted for {symbol}: SL={valid_sl:.5f}, TP={valid_tp:.5f}")
        
        # Calculate volume
        volume = self._normalize_volume(symbol, signal.position_size)
        if volume <= 0:
            volume = self._normalize_volume(symbol, 0.01)  # Minimum lot
        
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
        logger.info(f"✅ Trade executed: {signal.pair} {signal.side.value} {volume} lots @ {actual_entry}")
        
        # Recalculate TP levels based on actual entry price to maintain proper RR
        recalculated_tps = self._recalculate_tp_levels(
            actual_entry=actual_entry,
            stop_loss=signal.stop_loss,
            is_buy=is_buy,
            original_tp1=signal.take_profit_1,
            original_tp2=signal.take_profit_2,
            original_tp3=signal.take_profit_3
        )
        
        tp1_actual = recalculated_tps['tp1']
        tp2_actual = recalculated_tps['tp2']
        tp3_actual = recalculated_tps['tp3']
        
        logger.info(f"   SL: {signal.stop_loss:.5f}")
        logger.info(f"   TP1: {tp1_actual:.5f} (1.0R), TP2: {tp2_actual:.5f} (2.0R), TP3: {tp3_actual:.5f} (3.0R)")
        logger.info(f"   Ticket: {result.order}")
        
        # Update MT5 position with recalculated TP1 (initial TP)
        if abs(tp1_actual - valid_tp) > symbol_info.point * 5:
            # TP changed significantly, update the position
            await self._modify_position_sl_tp(result.order, signal.stop_loss, tp1_actual)
        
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
            "opened_at": datetime.now().isoformat()
        }
        
        # Persist to file
        self._save_trades()
    
    def _recalculate_tp_levels(self, actual_entry: float, stop_loss: float, is_buy: bool,
                                original_tp1: float, original_tp2: float, original_tp3: float) -> dict:
        """Recalculate TP levels based on actual entry price to maintain consistent RR ratios
        
        This ensures:
        - TP1 = 1.0R from actual entry (not signal entry)
        - TP2 = 2.0R from actual entry
        - TP3 = 3.0R from actual entry
        
        Args:
            actual_entry: The actual execution price
            stop_loss: The stop loss level (unchanged)
            is_buy: True for BUY, False for SELL
            original_tp1/2/3: Original TP levels from signal (for fallback)
            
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
        
        # Calculate TP levels based on RR ratios
        if is_buy:
            # BUY: TP is above entry
            tp1 = actual_entry + (actual_risk * 1.0)
            tp2 = actual_entry + (actual_risk * 2.0)
            tp3 = actual_entry + (actual_risk * 3.0)
        else:
            # SELL: TP is below entry
            tp1 = actual_entry - (actual_risk * 1.0)
            tp2 = actual_entry - (actual_risk * 2.0)
            tp3 = actual_entry - (actual_risk * 3.0)
        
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
            return []
        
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
        
        Returns:
            Position dict if exists, None if no position
        """
        positions = self.get_open_positions()
        # Normalize symbol (remove suffixes like 'm')
        symbol_base = symbol.replace('m', '').replace('M', '').upper()
        
        for pos in positions:
            pos_symbol_base = pos['symbol'].replace('m', '').replace('M', '').upper()
            if pos_symbol_base == symbol_base or pos['symbol'].upper() == symbol.upper():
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
        if not self.connected:
            return
        
        # Skip during weekend - market is closed, no trading operations needed
        if not self._is_market_open():
            return
        
        # First, check for closed positions (SL/TP3 hit by broker)
        await self._check_closed_positions()
        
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
            
            # Record to trade history
            self._record_trade_history(
                ticket=ticket,
                trade_info=trade_info,
                close_reason=close_reason,
                final_profit=final_profit,
                close_price=close_price
            )
            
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
                    
                    await telegram_notifier.send_sl_hit_notification(
                        trade_info,
                        loss=-abs(final_profit),  # Pass as negative
                        close_price=close_price if close_price else sl_price
                    )
                elif close_reason == "TP3":
                    await telegram_notifier.send_tp_hit_notification(
                        trade_info,
                        tp_level=3,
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
        """Get close reason and final profit from MT5 deal history"""
        try:
            from datetime import timedelta
            
            # Get history for this ticket - look back 7 days for safety
            from_date = datetime.now() - timedelta(days=7)
            to_date = datetime.now() + timedelta(hours=1)
            
            # Try to get deals for this position
            deals = mt5.history_deals_get(from_date, to_date, position=ticket)
            
            # Calculate profit from deals
            deals_profit = 0.0
            close_price = trade_info.get("entry_price", 0)
            
            if deals and len(deals) > 0:
                entry_type = 0 if trade_info.get("side") == "buy" else 1
                for deal in deals:
                    deals_profit += deal.profit
                    # Get close price from closing deal (opposite type)
                    if deal.type != entry_type and deal.entry == 1:  # entry=1 means out (close)
                        close_price = deal.price
            
            # Also get profit from partial closes that were tracked (for logging only)
            realized_profit = trade_info.get("realized_profit", 0)
            tp1_profit = trade_info.get("tp1_profit", 0)
            tp2_profit = trade_info.get("tp2_profit", 0)
            
            # IMPORTANT: deals_profit already includes ALL deals for this position
            # (including partial closes), so it's already the NET TOTAL
            # We use deals_profit directly, NOT add realized_profit again
            if deals_profit == 0 and (realized_profit > 0 or tp1_profit > 0 or tp2_profit > 0):
                # MT5 didn't return deals, use tracked partial profits as fallback
                # This is ONLY for fallback when MT5 history is unavailable
                net_profit = realized_profit if realized_profit else (tp1_profit + tp2_profit)
                logger.warning(f"MT5 deals returned 0 profit, using tracked partials: ${net_profit:.2f}")
            else:
                # Use MT5 deals profit directly (already net of all deals)
                net_profit = deals_profit
            
            # Try to get close price from the last known position data if still 0
            if close_price == trade_info.get("entry_price", 0):
                # Try getting from orders history
                orders = mt5.history_orders_get(from_date, to_date, position=ticket)
                if orders and len(orders) > 0:
                    for order in reversed(orders):
                        if order.price_current and order.price_current > 0:
                            close_price = order.price_current
                            break
            
            # Determine close reason based on TP levels and profit
            tp1_hit = trade_info.get("tp1_hit", False)
            tp2_hit = trade_info.get("tp2_hit", False)
            tp3 = trade_info.get("tp3", 0)
            is_buy = trade_info.get("side") == "buy"
            
            if net_profit < 0:
                return ("SL", net_profit, close_price)
            
            # Check if TP3 was hit based on price
            if tp3 and close_price:
                if (is_buy and close_price >= tp3 * 0.999) or (not is_buy and close_price <= tp3 * 1.001):
                    return ("TP3", net_profit, close_price)
            
            # If TP1 and TP2 were both hit, likely TP3 or full exit
            if tp1_hit and tp2_hit:
                return ("TP3", net_profit, close_price)
            
            if net_profit > 0:
                return ("PROFIT", net_profit, close_price)
            
            return ("CLOSED", net_profit, close_price)
                
        except Exception as e:
            logger.error(f"Error getting close info for ticket {ticket}: {e}")
            # Fallback to tracked profits
            realized = trade_info.get("realized_profit", 0)
            return ("CLOSED", realized, trade_info.get("entry_price", 0))
    
    def _record_trade_history(self, ticket: int, trade_info: Dict, close_reason: str, 
                              final_profit: float, close_price: float):
        """Record completed trade to history file"""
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
                "pair": trade_info.get("pair"),
                "timeframe": trade_info.get("timeframe"),
                "side": trade_info.get("side"),
                "entry_price": trade_info.get("entry_price"),
                "stop_loss": trade_info.get("stop_loss"),
                "tp1": trade_info.get("tp1"),
                "tp2": trade_info.get("tp2"),
                "tp3": trade_info.get("tp3"),
                "tp1_hit": trade_info.get("tp1_hit", False),
                "tp2_hit": trade_info.get("tp2_hit", False),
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
                    with open(TRADE_HISTORY_FILE, 'r') as f:
                        history = json.load(f)
                except:
                    pass
            
            history.append(entry)
            
            # Keep only last 500 trades
            if len(history) > 500:
                history = history[-500:]
            
            # Save
            with open(TRADE_HISTORY_FILE, 'w') as f:
                json.dump(history, f, indent=2)
            
            logger.info(f"📝 Recorded trade history: {entry['pair']} {close_reason} profit=${total_profit:.2f}")
            
        except Exception as e:
            logger.error(f"Failed to record trade history: {e}")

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
        except:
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
            
            logger.info(f"⏰ Trade {symbol} ({tf_label}) aged {age_hours:.1f}h with profit ${profit:.2f}. "
                       f"Taking profit on schedule!")
            
            # Close the position with profit
            result = await self.close_position(position.ticket)
            
            if result.get('success'):
                # Record to history
                self._record_partial_close(
                    position.ticket,
                    symbol,
                    f"TIME_EXIT_{tf_label} ({age_hours:.0f}h) +${profit:.2f}",
                    position.volume,
                    position.price_current,
                    profit
                )
                
                logger.info(f"💰 Closed {symbol} ({tf_label}) on time exit. Profit: ${profit:.2f}")
                
                # Remove from trades
                if position.ticket in self._trades:
                    del self._trades[position.ticket]
                    self._save_trades()
                # Clean up aged trade log tracking
                if position.ticket in self._aged_trade_log_times:
                    del self._aged_trade_log_times[position.ticket]
                
                return True
            else:
                logger.error(f"Failed to close profitable aged trade: {result.get('error')}")
        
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
        """Check if TP levels are hit and do partial close"""
        current_price = position.price_current
        entry_price = trade_info["entry_price"]
        
        # TP1 check
        if not trade_info["tp1_hit"] and trade_info["tp1"]:
            tp1_hit = (is_buy and current_price >= trade_info["tp1"]) or \
                      (not is_buy and current_price <= trade_info["tp1"])
            
            if tp1_hit:
                # Close 33% of position
                close_volume = round(position.volume * self.tp_distribution[0], 2)
                if close_volume >= 0.01:
                    success, profit = await self._partial_close(position.ticket, close_volume, "TP1")
                    if success:
                        trade_info["tp1_hit"] = True
                        trade_info["tp1_profit"] = profit
                        self._save_trades()  # Persist change
                        logger.info(f"🎯 TP1 hit for {position.symbol}, closed {close_volume} lots, profit=${profit:.2f}")
                        
                        # Send Telegram notification
                        try:
                            await telegram_notifier.send_tp_hit_notification(
                                trade_info, 
                                tp_level=1, 
                                profit=profit,
                                close_price=current_price
                            )
                        except Exception as e:
                            logger.error(f"Failed to send TP1 notification: {e}")
        
        # TP2 check
        if trade_info["tp1_hit"] and not trade_info["tp2_hit"] and trade_info["tp2"]:
            tp2_hit = (is_buy and current_price >= trade_info["tp2"]) or \
                      (not is_buy and current_price <= trade_info["tp2"])
            
            if tp2_hit:
                # Close another 33%
                remaining = mt5.positions_get(ticket=position.ticket)
                if remaining and len(remaining) > 0:
                    close_volume = round(remaining[0].volume * 0.5, 2)  # Half of remaining
                    if close_volume >= 0.01:
                        success, profit = await self._partial_close(position.ticket, close_volume, "TP2")
                        if success:
                            trade_info["tp2_hit"] = True
                            trade_info["tp2_profit"] = profit
                            self._save_trades()  # Persist change
                            logger.info(f"🎯 TP2 hit for {position.symbol}, closed {close_volume} lots, profit=${profit:.2f}")
                            
                            # Send Telegram notification
                            try:
                                await telegram_notifier.send_tp_hit_notification(
                                    trade_info, 
                                    tp_level=2, 
                                    profit=profit,
                                    close_price=current_price
                                )
                            except Exception as e:
                                logger.error(f"Failed to send TP2 notification: {e}")
        
        # TP3 - let it hit the TP set on position (remaining will close automatically)
    
    async def _check_breakeven(self, position, trade_info: Dict, is_buy: bool):
        """Move SL to breakeven after TP1 is hit"""
        if not trade_info["tp1_hit"] or trade_info["breakeven_set"]:
            return
        
        entry_price = trade_info["entry_price"]
        current_sl = position.sl
        
        # Add a few pips buffer for breakeven
        symbol_info = self._get_symbol_info(position.symbol)
        if symbol_info is None:
            return
        
        point = symbol_info.point
        buffer_pips = 5  # 5 pips buffer
        
        if is_buy:
            new_sl = entry_price + (buffer_pips * point * 10)
            if current_sl < new_sl:
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    trade_info["breakeven_set"] = True
                    self._save_trades()  # Persist change
                    logger.info(f"🔒 Breakeven set for {position.symbol} @ {new_sl}")
        else:
            new_sl = entry_price - (buffer_pips * point * 10)
            if current_sl > new_sl or current_sl == 0:
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    trade_info["breakeven_set"] = True
                    self._save_trades()  # Persist change
                    logger.info(f"🔒 Breakeven set for {position.symbol} @ {new_sl}")
    
    async def _apply_trailing_stop(self, position, trade_info: Dict, is_buy: bool):
        """Apply trailing stop after breakeven is set"""
        # Only trail after breakeven is set
        if not trade_info["breakeven_set"]:
            return
        
        # Check if trailing stop is enabled
        if not self.settings.MT5_TRAILING_STOP:
            return
        
        current_price = position.price_current
        current_sl = position.sl
        entry_price = trade_info["entry_price"]
        
        # Get symbol info for pip calculation
        symbol_info = self._get_symbol_info(position.symbol)
        if symbol_info is None:
            return
        
        point = symbol_info.point
        trailing_pips = self.settings.MT5_TRAILING_STOP_PIPS
        
        # Calculate trailing distance in price
        # For JPY pairs and XAUUSD/XAGUSD, pip calculation is different
        symbol_name = position.symbol.upper()
        if "JPY" in symbol_name:
            pip_value = point * 100  # JPY pairs: 1 pip = 0.01
        elif "XAU" in symbol_name or "XAG" in symbol_name:
            pip_value = point * 10  # Gold/Silver: 1 pip = 0.1
        else:
            pip_value = point * 10  # Standard pairs: 1 pip = 0.0001
        
        trailing_distance = trailing_pips * pip_value
        
        if is_buy:
            # For buy: trail SL up as price goes up
            # New SL = current_price - trailing_distance
            new_sl = current_price - trailing_distance
            
            # Only move SL if:
            # 1. New SL is higher than current SL (tightening the stop)
            # 2. Price has moved enough in profit
            profit_distance = current_price - entry_price
            
            if profit_distance > trailing_distance and new_sl > current_sl:
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    logger.info(f"📈 Trailing stop updated for {position.symbol}: SL {current_sl:.5f} → {new_sl:.5f}")
        else:
            # For sell: trail SL down as price goes down
            # New SL = current_price + trailing_distance
            new_sl = current_price + trailing_distance
            
            # Only move SL if:
            # 1. New SL is lower than current SL (tightening the stop)
            # 2. Price has moved enough in profit
            profit_distance = entry_price - current_price
            
            if profit_distance > trailing_distance and (new_sl < current_sl or current_sl == 0):
                success = await self._modify_sl(position.ticket, new_sl)
                if success:
                    logger.info(f"📈 Trailing stop updated for {position.symbol}: SL {current_sl:.5f} → {new_sl:.5f}")
    
    async def _partial_close(self, ticket: int, volume: float, reason: str = "") -> Tuple[bool, float]:
        """Partially close a position. Returns (success, profit)"""
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return False, 0.0
        
        pos = position[0]
        
        # Calculate profit for this partial close (proportional)
        total_volume = pos.volume
        total_profit = pos.profit
        partial_profit = (volume / total_volume) * total_profit if total_volume > 0 else 0
        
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
        
        # Record this partial close
        self._record_partial_close(ticket, pos.symbol, reason, volume, price, partial_profit)
        
        return True, partial_profit
    
    def _record_partial_close(self, ticket: int, symbol: str, reason: str, volume: float, price: float, profit: float):
        """Record partial close to history file"""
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
            }
            
            # Load existing partial closes
            partial_closes = []
            if PARTIAL_CLOSES_FILE.exists():
                try:
                    with open(PARTIAL_CLOSES_FILE, 'r') as f:
                        partial_closes = json.load(f)
                except:
                    pass
            
            partial_closes.append(entry)
            
            # Save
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
    
    async def _modify_sl(self, ticket: int, new_sl: float) -> bool:
        """Modify stop loss of a position"""
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return False
        
        pos = position[0]
        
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
            logger.error(f"Modify SL failed: {result.comment if result else 'Unknown error'}")
            return False
        
        return True
    
    async def close_position(self, ticket: int) -> Dict:
        """Close a specific position"""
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
        
        logger.info(f"✅ Position {ticket} closed")
        return {"success": True, "ticket": ticket, "profit": pos.profit}
    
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
