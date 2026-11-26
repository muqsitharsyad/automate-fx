"""Fail-closed artifact age and per-timeframe freshness TTL."""
from datetime import datetime, timezone
import math


def model_age_hours(trained_at):
    if not isinstance(trained_at, datetime) or trained_at.tzinfo is None:
        return float('inf')
    try:
        if trained_at.utcoffset() is None:
            return float('inf')
        age = (datetime.now(timezone.utc) - trained_at).total_seconds() / 3600
        return age if age >= 0 else float('inf')
    except (TypeError, ValueError, OverflowError):
        return float('inf')


def is_evaluation_verified(artifact_or_trainer) -> bool:
    """Return True only for models backed by untouched holdout evaluation."""
    if artifact_or_trainer is None:
        return False
    if isinstance(artifact_or_trainer, dict):
        bt = artifact_or_trainer.get('backtest_results')
    else:
        bt = getattr(artifact_or_trainer, 'backtest_results', None)
    if not isinstance(bt, dict) or not bt or bt.get('error'):
        return False
    return (
        bt.get('evaluation_verified') is True
        and bt.get('evaluation_scope') == 'untouched_holdout'
    )


def _resolve_fallback_hours(fallback_hours: float | None, settings: object | None) -> float:
    if fallback_hours is not None:
        return float(fallback_hours)
    if settings is None:
        from ..config import get_settings
        settings = get_settings()
    return float(getattr(settings, 'RETRAIN_INTERVAL_HOURS', 30))


def effective_freshness_ttl_hours(
    timeframe: str,
    *,
    evaluation_verified: bool = False,
    fallback_hours: float | None = None,
    settings: object | None = None,
) -> float:
    """Return per-timeframe TTL only for verified holdout models; unverified stays at fallback."""
    resolved_fallback = _resolve_fallback_hours(fallback_hours, settings)
    if not evaluation_verified:
        return resolved_fallback
    from ..config import get_model_freshness_hours
    return float(get_model_freshness_hours(timeframe, settings=settings, fallback_hours=resolved_fallback))


def model_freshness_status(
    trainer,
    timeframe: str,
    *,
    fallback_hours: float | None = None,
    settings: object | None = None,
) -> tuple[bool, str, float]:
    """Fail-closed freshness check with per-TF TTL restricted to verified aware models."""
    fallback_ttl = _resolve_fallback_hours(fallback_hours, settings)
    if trainer is None or not getattr(trainer, 'models', None):
        return False, 'model_outdated', fallback_ttl

    age = model_age_hours(getattr(trainer, 'trained_at', None))
    if not math.isfinite(age) or age < 0:
        return False, 'model_outdated', fallback_ttl

    if is_evaluation_verified(trainer):
        ttl = effective_freshness_ttl_hours(
            timeframe,
            evaluation_verified=True,
            fallback_hours=fallback_ttl,
            settings=settings,
        )
        if age <= ttl:
            return True, 'fresh', ttl
        return False, 'model_outdated', ttl

    # Real trainers and explicit artifact doubles always define backtest_results;
    # unverified evidence must fail closed regardless of artifact age.
    if hasattr(trainer, 'backtest_results'):
        return False, 'unverified_model_evidence', fallback_ttl

    if age <= fallback_ttl:
        return True, 'fresh', fallback_ttl
    return False, 'model_outdated', fallback_ttl


def is_model_fresh(
    trainer,
    timeframe: str,
    *,
    fallback_hours: float | None = None,
    settings: object | None = None,
) -> bool:
    fresh, _, _ = model_freshness_status(
        trainer,
        timeframe,
        fallback_hours=fallback_hours,
        settings=settings,
    )
    return fresh
