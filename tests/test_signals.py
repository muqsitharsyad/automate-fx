"""
Tests for the signal generator
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from app.monitor.monitor import MarketMonitor

# Mock data
def create_mock_ohlcv(n_bars: int = 200) -> pd.DataFrame:
    """Create mock OHLCV data for testing"""
    dates = pd.date_range(end=datetime.now(), periods=n_bars, freq='1h')
    
    np.random.seed(42)
    close = 1.1000 + np.cumsum(np.random.randn(n_bars) * 0.0010)
    high = close + np.abs(np.random.randn(n_bars) * 0.0005)
    low = close - np.abs(np.random.randn(n_bars) * 0.0005)
    open_price = close + np.random.randn(n_bars) * 0.0003
    volume = np.random.randint(1000, 10000, n_bars)
    
    return pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    }, index=dates)


class TestIndicators:
    """Tests for technical indicators"""
    
    def test_ema(self):
        from app.indicators.technical import TechnicalIndicators
        
        df = create_mock_ohlcv()
        ema = TechnicalIndicators.ema(df['close'], 20)
        
        assert len(ema) == len(df)
        assert not ema.isna().all()
    
    def test_rsi(self):
        from app.indicators.technical import TechnicalIndicators
        
        df = create_mock_ohlcv()
        rsi = TechnicalIndicators.rsi(df['close'], 14)
        
        assert len(rsi) == len(df)
        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all() and (valid_rsi <= 100).all()
    
    def test_macd(self):
        from app.indicators.technical import TechnicalIndicators
        
        df = create_mock_ohlcv()
        macd_data = TechnicalIndicators.macd(df['close'])
        
        assert 'macd' in macd_data
        assert 'macd_signal' in macd_data
        assert 'macd_hist' in macd_data
    
    def test_bollinger_bands(self):
        from app.indicators.technical import TechnicalIndicators
        
        df = create_mock_ohlcv()
        bb = TechnicalIndicators.bollinger_bands(df['close'])
        
        assert 'bb_upper' in bb
        assert 'bb_middle' in bb
        assert 'bb_lower' in bb
        
        # Upper should be > middle > lower
        valid_idx = bb['bb_upper'].dropna().index
        assert (bb['bb_upper'][valid_idx] >= bb['bb_middle'][valid_idx]).all()
        assert (bb['bb_middle'][valid_idx] >= bb['bb_lower'][valid_idx]).all()
    
    def test_compute_all_indicators(self):
        from app.indicators.technical import compute_all_indicators
        
        df = create_mock_ohlcv()
        indicators = compute_all_indicators(df)
        
        assert len(indicators) > 0
        assert 'ema21' in indicators
        assert 'rsi14' in indicators
        assert 'macd' in indicators


class TestFeatures:
    """Tests for feature engineering"""
    
    def test_create_features(self):
        from app.ml.features import create_features
        
        df = create_mock_ohlcv(300)
        features = create_features(df)
        
        assert not features.empty
        assert 'return_1' in features.columns
        assert 'rsi14' in features.columns
    
    def test_create_labels(self):
        from app.ml.features import create_labels
        
        df = create_mock_ohlcv()
        labels = create_labels(df, n_bars=4)
        
        assert len(labels) == len(df)
        # Labels should be -1, 0, or 1
        assert set(labels.unique()).issubset({-1, 0, 1})
    
    def test_prepare_training_data(self):
        from app.ml.features import prepare_training_data
        
        df = create_mock_ohlcv(300)
        X, y = prepare_training_data(df, n_bars=4)
        
        assert len(X) == len(y)
        assert len(X) > 0
        assert not X.isna().any().any()


class TestTrainer:
    """Tests for ML training"""
    
    def test_ensemble_trainer(self):
        from app.ml.trainer import EnsembleTrainer
        
        df = create_mock_ohlcv(500)
        trainer = EnsembleTrainer()
        
        result = trainer.train(df, "TEST", "H1")
        
        assert 'metrics' in result
        assert 'samples' in result
    
    def test_prediction(self):
        from app.ml.trainer import EnsembleTrainer
        
        df = create_mock_ohlcv(500)
        trainer = EnsembleTrainer()
        trainer.train(df, "TEST", "H1")
        
        pred, conf, probs = trainer.predict(df)
        
        assert pred in [-1, 0, 1]
        assert 0 <= conf <= 1
        assert 'long' in probs
        assert 'short' in probs


class TestSignalGenerator:
    """Tests for signal generation"""
    
    def test_market_health(self):
        from app.signals.generator import SignalGenerator
        
        df = create_mock_ohlcv(200)
        gen = SignalGenerator()
        
        health = gen._compute_market_health(df)
        
        assert 0 <= health.score <= 100
        assert health.volatility in ['low', 'normal', 'high', 'unknown']
        assert health.momentum in ['bullish', 'bearish', 'neutral']
    
    def test_sl_tp_calculation(self):
        from app.signals.generator import SignalGenerator
        from app.schemas import SignalSide
        
        df = create_mock_ohlcv(200)
        gen = SignalGenerator()
        
        result = gen._calculate_sl_tp(df, SignalSide.LONG, "H1")
        
        assert 'stop_loss' in result
        assert 'take_profit' in result
        assert 'tp_levels' in result
        
        # For long, SL should be below entry
        if result['stop_loss']:
            assert result['stop_loss'] < df['close'].iloc[-1]


@pytest.mark.asyncio
async def test_signal_loop_skips_while_cloud_training_is_running(monkeypatch):
    monitor = MarketMonitor()
    monitor.settings.ENABLE_CLOUD_TRAINING = True  # override .env which has false
    monitor._cloud_training_in_progress = True
    monkeypatch.setattr(monitor, "_is_market_open", lambda: True)

    called = False

    async def fake_collect_signal(*args, **kwargs):
        nonlocal called
        called = True
        return None

    monkeypatch.setattr(monitor, "_collect_signal", fake_collect_signal)

    await monitor._signal_monitoring_loop()

    assert called is False


def test_weekend_protection_blocks_intraday_friday_cutoff(monkeypatch):
    import app.monitor.monitor as monitor_module

    class FridayAfterCutoff(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 19, 18, 0, 0, tzinfo=tz)

    monitor = MarketMonitor()
    monkeypatch.setattr(monitor_module, "datetime", FridayAfterCutoff)

    assert monitor._check_weekend_entry_allowed("M30") is False
    assert monitor._check_weekend_entry_allowed("D1") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
