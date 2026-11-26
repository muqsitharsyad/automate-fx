"""Read-only lifecycle projection; never loads models or authorizes an entry."""
import math
from app.ml.freshness import effective_freshness_ttl_hours, is_evaluation_verified, model_age_hours

from workflow_runtime import cloud_release_receipt, rejected_cloud_cohort


def lifecycle_snapshot(data_dir, status, max_age_hours):
    from app.config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    from app.ml.trainer import MODELS_DIR, _trainers

    rows = []
    # Inspect only already loaded objects: status polling must not evict models,
    # perform inference, refresh timestamps, or train missing artifacts.
    cached = dict(_trainers)
    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            key = f'{pair}_{timeframe}'
            trainer = cached.get(key)
            row = {'pair': pair, 'timeframe': timeframe,
                   'installed': (MODELS_DIR / f'{key}.joblib').exists(),
                   'active_cache': bool(trainer and trainer.models),
                   'trained_at': None, 'age_hours': None,
                   'freshness': 'unknown', 'quality': 'unknown'}
            if trainer is not None:
                trained_at = trainer.trained_at
                row['trained_at'] = str(trained_at) if trained_at is not None else None
                age = model_age_hours(trained_at)
                if math.isfinite(age):
                    row['age_hours'] = age
                    if age >= 0:
                        verified = is_evaluation_verified(trainer)
                        if hasattr(trainer, 'backtest_results') and not verified:
                            row['freshness'] = 'unverified'
                        else:
                            ttl = effective_freshness_ttl_hours(
                                timeframe,
                                evaluation_verified=verified,
                                fallback_hours=max_age_hours,
                            )
                            row['freshness'] = 'expired' if age > ttl else 'fresh'
                try:
                    row['quality'] = trainer.get_reliability_status().get('status', 'unknown')
                except Exception:
                    row['quality'] = 'unknown'
            rows.append(row)
    completed = status.get('training_completed')
    return {'training_completed': completed if type(completed) is bool else None,
            'publication': cloud_release_receipt(data_dir),
            'age_recovery_deferred': rejected_cloud_cohort(data_dir),
            'max_age_hours': max_age_hours, 'models': rows,
            'readiness': 'not_assessed',
            'scope': 'installed paths and current process cache; uncached metadata unknown'}
