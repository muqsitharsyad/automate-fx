from app.config import get_settings


def test_cloud_training_uses_fixed_utc_schedule_defaults():
    settings = get_settings()

    assert settings.CLOUD_TRAINING_UTC_HOUR == 22
    assert settings.CLOUD_TRAINING_UTC_MINUTE == 30
    assert settings.CLOUD_TRAINING_INTERVAL_HOURS == 24
