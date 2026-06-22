from app.config import get_balance_scaled_safety_limits


def test_small_balance_safety_allows_two_positions():
    limits = get_balance_scaled_safety_limits(117.0)

    assert limits["max_open_positions"] == 2
    assert limits["max_signals_per_day"] == 4
    assert limits["max_risk_per_trade"] == 0.003
    assert limits["max_daily_loss_percent"] == 1.0
