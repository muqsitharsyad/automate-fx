from app.config import get_balance_scaled_safety_limits, get_settings


def test_small_balance_auto_scale_allows_two_positions(monkeypatch):
    monkeypatch.setenv("SAFETY_MODE_AUTO_SCALE", "true")
    get_settings.cache_clear()
    try:
        limits = get_balance_scaled_safety_limits(117.0)
    finally:
        get_settings.cache_clear()

    assert limits["max_open_positions"] == 2
    assert limits["max_signals_per_day"] == 4
    assert limits["max_risk_per_trade"] == 0.003
    assert limits["max_daily_loss_percent"] == 1.0

def test_aggressive_daily_target_defaults(monkeypatch):
    monkeypatch.delenv("DAILY_PROFIT_TARGET_PERCENT", raising=False)
    monkeypatch.delenv("DAILY_PROFIT_TARGET_MIN_USD", raising=False)
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.DAILY_PROFIT_TARGET_PERCENT == 5.0
        assert settings.DAILY_PROFIT_TARGET_MIN_USD == 5.0
        assert settings.POST_TARGET_MIN_CONFIDENCE == 0.80
    finally:
        get_settings.cache_clear()
