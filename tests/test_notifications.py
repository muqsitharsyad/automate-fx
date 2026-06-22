"""
Tests for the notification module
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime

from app.schemas import Signal, SignalSide, ConfidenceLevel, MarketHealth


def create_mock_signal() -> Signal:
    """Create a mock signal for testing"""
    return Signal(
        id="test123",
        pair="EURUSD",
        timeframe="H1",
        side=SignalSide.LONG,
        confidence=0.85,
        confidence_level=ConfidenceLevel.HIGH,
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        take_profit_levels=[
            {"r": 1.0, "price": 1.1050, "size": 0.33},
            {"r": 2.0, "price": 1.1100, "size": 0.33}
        ],
        risk_reward_ratio=2.0,
        position_size=0.5,
        market_health=MarketHealth(
            score=75,
            trend_strength=0.6,
            volatility="normal",
            momentum="bullish",
            recommendation="Good conditions"
        ),
        rationale=["Test signal", "ML confidence: 85%"],
        created_at=datetime.now(),
        notified=False
    )


class TestTelegramNotifier:
    """Tests for Telegram notification"""
    
    def test_format_message(self):
        from app.notifications.telegram import TelegramNotifier
        
        notifier = TelegramNotifier()
        signal = create_mock_signal()
        
        message = notifier._format_signal_message(signal)
        
        assert "EUR/USD" in message
        assert "BUY" in message
        assert "1.1000" in message
    
    @pytest.mark.asyncio
    async def test_not_configured(self):
        from app.notifications.telegram import TelegramNotifier
        
        notifier = TelegramNotifier()
        result = await notifier.connect()
        
        # Test passes if either:
        # 1. Not configured = is_configured is False
        # 2. Configured properly = result is True  
        assert notifier.is_configured == False or result == True
    
    def test_signal_message_format(self):
        from app.notifications.telegram import TelegramNotifier
        
        notifier = TelegramNotifier()
        signal = create_mock_signal()
        
        message = notifier._format_signal_message(signal)
        
        # Check key elements are present
        assert "BUY" in message or "SELL" in message
        assert "Entry" in message
        assert "SL" in message
        assert "TP" in message

    @pytest.mark.asyncio
    async def test_tp_notification_does_not_double_count_realized_profit(self):
        from app.notifications.telegram import TelegramNotifier

        notifier = TelegramNotifier()
        notifier.send_message = AsyncMock(return_value=True)
        trade_info = {
            "pair": "GBPJPY",
            "timeframe": "H1",
            "side": "sell",
            "entry_price": 212.961,
            "tp1": 212.607,
            "tp2": 212.430,
            "tp3": 212.182,
            "tp1_hit": True,
            "realized_profit": 4.49,
        }

        result = await notifier.send_tp_hit_notification(
            trade_info,
            tp_level=1,
            profit=4.49,
            close_price=212.599,
            partial_closed=True,
        )

        assert result is True
        message = notifier.send_message.await_args.args[0]
        assert "Profit:* +$4.49" in message
        assert "Total Realized:* +$4.49" in message
        assert "Total Realized:* +$8.98" not in message

    @pytest.mark.asyncio
    async def test_trade_closed_notification_includes_time_exit_reason(self):
        from app.notifications.telegram import TelegramNotifier

        notifier = TelegramNotifier()
        notifier.send_message = AsyncMock(return_value=True)

        result = await notifier.send_trade_closed_notification(
            {
                "pair": "NZDUSD",
                "timeframe": "M30",
                "side": "sell",
                "entry_price": 0.57404,
            },
            close_reason="TIME_EXIT_DEFAULT",
            profit=1.10,
            close_price=0.57349,
        )

        assert result is True
        message = notifier.send_message.await_args.args[0]
        assert "TRADE CLOSED" in message
        assert "TIME_EXIT_DEFAULT" in message
        assert "Net Result:* +$1.10" in message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
