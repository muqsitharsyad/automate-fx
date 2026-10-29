"""
Model Training Module - Train ensemble ML models
"""
import math
import hashlib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from datetime import datetime, timezone
from pathlib import Path
import joblib
import threading
import atexit
import warnings
from loguru import logger


def replay_confidence_bounds(settings, timeframe: str) -> tuple[float, float]:
    """Static generator + monitor admission; excludes history-dependent overlays."""
    base = float(getattr(settings, 'MIN_CONFIDENCE', 0.70))
    minimum = max(base + 0.05, 0.65) if timeframe == 'M5' else max(base, 0.60) if timeframe == 'D1' else base
    if getattr(settings, 'REAL_TRADING_SAFETY_MODE', True):
        # Do not call the global settings resolver here: promotion supplies the
        # receiving account's policy, which can differ from this process's cache.
        if getattr(settings, 'SAFETY_MODE_AUTO_SCALE', True):
            balance = float(getattr(settings, 'ACCOUNT_SIZE', 100))
            safety_minimum = (0.70 if balance < 500 else 0.68 if balance < 1000
                              else 0.67 if balance < 5000 else 0.68)
        else:
            safety_minimum = float(getattr(settings, 'SAFETY_MIN_CONFIDENCE', 0.70))
        minimum = max(minimum, safety_minimum)
    maximum = float(getattr(settings, 'MAX_CONFIDENCE', 1.0))
    if not (np.isfinite(minimum) and np.isfinite(maximum) and 0 <= minimum <= maximum <= 1):
        raise ValueError('Invalid replay confidence bounds')
    return minimum, maximum


def _sanitize_float(value, default=None):
    """Sanitize float values for JSON serialization (NaN/Inf not allowed)"""
    if value is None:
        return default
    try:
        if isinstance(value, (float, np.floating)):
            if math.isnan(value) or math.isinf(value):
                return default
    except (TypeError, ValueError):
        return default
    return value


def _wilson_lower_bound(wins: float, total: float, z: float = 1.96) -> float:
    """Wilson score 95% lower bound of a binomial proportion.

    Used to obtain a *conservative* win-rate estimate when the number of
    completed trades is small (e.g. backtest produced only 2 trades hitting
    100%). With n=2 wins=2, lower bound is ~34% — much more honest than 100%.
    """
    if total <= 0:
        return 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return max(0.0, (centre - margin) / denom)


# Suppress joblib/loky worker warnings (common on Windows with parallel processing)
warnings.filterwarnings('ignore', message='A worker stopped while some jobs were given to the executor')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectFromModel, mutual_info_classif
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    logger.warning("LightGBM not available")

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    logger.warning("CatBoost not available")

# Import settings for adaptive strategy
from app.config import get_settings

from .features import create_features, create_labels, prepare_training_data
from ..config import MODELS_DIR

# Global training lock to prevent concurrent training
_training_lock = threading.RLock()
_model_locks: Dict[str, threading.Lock] = {}
_is_shutting_down = False

# Epoch counter - increments each time a model finishes training (for UI refresh detection)
_retrain_epoch: int = 0

def _on_shutdown():
    """Mark shutdown to prevent new training tasks"""
    global _is_shutting_down
    _is_shutting_down = True
    # Avoid logging at interpreter shutdown; test runners may already have
    # closed stderr, which causes Loguru sink errors.
    return
    logger.info("🛑 Trainer shutdown initiated - no new training will be started")

atexit.register(_on_shutdown)

def get_model_lock(pair: str, timeframe: str) -> threading.Lock:
    """Get or create a lock for a specific model"""
    key = f"{pair}_{timeframe}"
    with _training_lock:
        if key not in _model_locks:
            _model_locks[key] = threading.Lock()
        return _model_locks[key]

def is_training_allowed() -> bool:
    """Check if training is allowed (not shutting down)"""
    return not _is_shutting_down

def is_any_training_in_progress() -> bool:
    """Check if any model training is currently in progress"""
    with _training_lock:
        for key, lock in _model_locks.items():
            if lock.locked():
                return True
    return False

def get_training_status() -> Dict[str, bool]:
    """Get status of all model training locks"""
    status = {}
    with _training_lock:
        for key, lock in _model_locks.items():
            status[key] = lock.locked()
    return status


# Track training start times for progress display
_training_start_times: Dict[str, datetime] = {}

def get_training_models() -> list:
    """Get list of models currently being trained with timestamps"""
    training = []
    with _training_lock:
        for key, lock in _model_locks.items():
            if lock.locked():
                parts = key.split("_")
                pair = parts[0] if len(parts) > 0 else key
                timeframe = parts[1] if len(parts) > 1 else "?"
                start_time = _training_start_times.get(key)
                elapsed = (datetime.now() - start_time).total_seconds() if start_time else 0
                training.append({
                    "pair": pair,
                    "timeframe": timeframe,
                    "key": key,
                    "started_at": start_time.isoformat() if start_time else None,
                    "elapsed_seconds": elapsed
                })
    return training

def mark_training_started(pair: str, timeframe: str):
    """Mark when training started for a model"""
    key = f"{pair}_{timeframe}"
    _training_start_times[key] = datetime.now()

def mark_training_finished(pair: str, timeframe: str):
    """Remove training start time when finished"""
    global _retrain_epoch
    key = f"{pair}_{timeframe}"
    if key in _training_start_times:
        del _training_start_times[key]
    _retrain_epoch += 1


def get_retrain_epoch() -> int:
    """Get current retrain epoch counter (increments each time a model finishes training)"""
    return _retrain_epoch


class EnsembleTrainer:
    """Train and manage ensemble ML models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_columns = []
        self.trained_at = None
        self.metrics = {}  # Store training metrics
        self.backtest_results = {}  # Store backtest results
        self.training_provenance = {}
    
    def _get_training_config(self) -> dict:
        """Get training configuration from settings"""
        from ..config import get_settings
        settings = get_settings()
        
        # Base configuration
        n_jobs = getattr(settings, 'TRAINING_N_JOBS', 1)
        n_estimators = getattr(settings, 'TRAINING_N_ESTIMATORS', 100)
        max_depth = getattr(settings, 'TRAINING_MAX_DEPTH', 6)
        high_perf = getattr(settings, 'TRAINING_HIGH_PERFORMANCE', False)
        
        # If high performance mode, override with aggressive settings
        if high_perf:
            import os
            cpu_count = os.cpu_count() or 4
            n_jobs = -1  # Use all cores
            # Scale estimators based on CPU count (more cores = can handle more)
            if n_estimators < 150:
                n_estimators = min(200, n_estimators * 2)
            logger.info(f"🚀 High Performance Mode: {cpu_count} cores, {n_estimators} estimators, depth={max_depth}")
        else:
            logger.debug(f"Training config: n_jobs={n_jobs}, n_estimators={n_estimators}, max_depth={max_depth}")
        
        return {
            'n_jobs': n_jobs,
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'high_performance': high_perf
        }
    
    def _create_base_models(self) -> Dict[str, Any]:
        """Create base models for ensemble with optimized hyperparameters
        
        Key optimizations for better accuracy:
        - Lower learning rate with more estimators = better generalization
        - Moderate max_depth to prevent overfitting
        - L1/L2 regularization to reduce noise
        - Balanced class weights for imbalanced data
        """
        config = self._get_training_config()
        n_jobs = config['n_jobs']
        base_estimators = config['n_estimators']
        max_depth = config['max_depth']
        
        # For better accuracy: more trees with lower learning rate
        n_estimators = max(base_estimators, 150)
        learning_rate = 0.05  # Slower learning = better generalization
        
        # XGBoost uses nthread, others use n_jobs
        xgb_threads = n_jobs if n_jobs > 0 else None  # None = auto for XGB
        
        models = {
            'xgb': XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                objective='multi:softprob',
                eval_metric='mlogloss',
                use_label_encoder=False,
                random_state=42,
                n_jobs=xgb_threads,
                # Stronger regularization to prevent overfitting
                reg_alpha=0.3,  # L1 regularization (was 0.1)
                reg_lambda=2.0,  # L2 regularization (was 1.0)
                min_child_weight=5,  # Minimum sum of instance weight (was 3)
                subsample=0.75,  # Use 75% of data per tree (was 0.8)
                colsample_bytree=0.75,  # Use 75% of features per tree (was 0.8)
                gamma=0.1,  # Min loss reduction for split
            ),
            'rf': RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth + 2,  # RF benefits from deeper trees
                class_weight='balanced',
                random_state=42,
                n_jobs=n_jobs,
                min_samples_split=8,  # Require more samples to split (was 5)
                min_samples_leaf=5,   # Require more samples per leaf (was 3)
                max_features='sqrt',  # Use sqrt of features
            )
        }
        
        if HAS_LGBM:
            models['lgbm'] = LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                class_weight='balanced',
                random_state=42,
                n_jobs=n_jobs,
                verbose=-1,
                # Stronger regularization to prevent overfitting
                reg_alpha=0.3,  # Was 0.1
                reg_lambda=2.0,  # Was 1.0
                min_child_samples=15,  # Was 10
                subsample=0.75,  # Was 0.8
                colsample_bytree=0.75,  # Was 0.8
            )
        
        if HAS_CATBOOST:
            # CatBoost uses thread_count, -1 means auto
            cat_threads = None if n_jobs == -1 else max(1, n_jobs)
            models['catboost'] = CatBoostClassifier(
                iterations=n_estimators,
                depth=min(max_depth, 8),  # CatBoost works well with shallower trees
                learning_rate=learning_rate,
                loss_function='MultiClass',
                random_state=42,
                logging_level='Silent',
                allow_writing_files=False,
                thread_count=cat_threads,
                # Stronger regularization
                l2_leaf_reg=5.0,  # Was 3.0
                bootstrap_type='Bernoulli',
                subsample=0.75,  # Was 0.8
            )
        
        return models
    
    def _select_features(self, X: pd.DataFrame, y: np.ndarray, max_features: int = 50) -> List[str]:
        """Select most important features using mutual information + RF importance
        
        Feature selection reduces noise and improves model generalization.
        Uses a combination of:
        1. Mutual information for non-linear relationships
        2. Random Forest importance for tree-based prediction
        
        Args:
            X: Feature DataFrame
            y: Labels array
            max_features: Maximum number of features to keep
            
        Returns:
            List of selected feature names
        """
        if len(X.columns) <= max_features:
            return X.columns.tolist()
        
        logger.info(f"Selecting top {max_features} features from {len(X.columns)}...")
        
        # Scale for MI calculation
        X_scaled = StandardScaler().fit_transform(X)
        
        try:
            # 1. Mutual Information scores
            mi_scores = mutual_info_classif(X_scaled, y, random_state=42, n_neighbors=5)
            mi_ranking = dict(zip(X.columns, mi_scores))
            
            # 2. Random Forest importance
            rf_temp = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=1)
            rf_temp.fit(X_scaled, y)
            rf_importance = dict(zip(X.columns, rf_temp.feature_importances_))
            
            # 3. Combine scores (normalized)
            mi_max = max(mi_scores) if max(mi_scores) > 0 else 1
            rf_max = max(rf_temp.feature_importances_) if max(rf_temp.feature_importances_) > 0 else 1
            
            combined_scores = {}
            for col in X.columns:
                # Normalize and combine (50% MI, 50% RF)
                mi_norm = mi_ranking[col] / mi_max
                rf_norm = rf_importance[col] / rf_max
                combined_scores[col] = 0.5 * mi_norm + 0.5 * rf_norm
            
            # Sort by combined score and select top features
            sorted_features = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
            selected = [f[0] for f in sorted_features[:max_features]]
            
            logger.info(f"Selected {len(selected)} features. Top 5: {selected[:5]}")
            return selected
            
        except Exception as e:
            logger.warning(f"Feature selection failed: {e}. Using all features.")
            return X.columns.tolist()
    
    def _get_timeframe_params(self, timeframe: str) -> tuple:
        """Get optimal n_bars and threshold based on timeframe
        
        Pro Trader Logic:
        - Shorter timeframes: faster signals, smaller moves
        - Longer timeframes: slower signals, larger moves needed
        
        n_bars increased for D1 (was 3, now 5) to capture full swing moves.
        Threshold optimized to reduce neutral labels while maintaining accuracy:
        - Using ATR-relative approach in labels now
        - These thresholds are fallback for simple threshold method
        
        Returns: (n_bars, threshold)
        """
        params = {
            'M5':  (8, 0.00025),  # 8 candles = 40 minutes, tighter scalping threshold
            'M15': (6, 0.0004),   # 6 candles = 1.5 hours, 0.04% threshold
            'M30': (5, 0.0005),   # 5 candles = 2.5 hours, 0.05% threshold
            'H1':  (5, 0.0008),   # 5 candles = 5 hours, 0.08% threshold (reduced neutral)
            'H4':  (5, 0.0012),   # 5 candles = 20 hours, 0.12% threshold (was 4)
            'D1':  (5, 0.002),    # 5 candles = 5 days, 0.2% threshold (was 3, gives swing trades more room)
        }
        return params.get(timeframe, (5, 0.0008))
    
    def _get_adaptive_n_bars(self, df: pd.DataFrame, timeframe: str, base_n_bars: int) -> int:
        """Adapt n_bars based on recent volatility regime.
        
        In high volatility, price reaches TP/SL faster → fewer bars needed.
        In low volatility, price needs more time → more bars to capture the move.
        
        Args:
            df: DataFrame with OHLCV data
            timeframe: Timeframe string
            base_n_bars: Default n_bars for this timeframe
            
        Returns:
            Adapted n_bars (clamped to reasonable range)
        """
        try:
            from ..indicators.technical import TechnicalIndicators
            ti = TechnicalIndicators()
            atr = ti.atr(df, 14)
            
            if atr is None or atr.empty:
                return base_n_bars
            
            # Compare recent ATR (last 20 bars) to longer-term ATR (last 100 bars)
            recent_atr = atr.tail(20).mean()
            longterm_atr = atr.tail(100).mean()
            
            if longterm_atr <= 0 or pd.isna(longterm_atr) or pd.isna(recent_atr):
                return base_n_bars
            
            vol_ratio = recent_atr / longterm_atr
            
            # High vol (ratio > 1.3): reduce n_bars (price moves fast)
            # Low vol (ratio < 0.7): increase n_bars (price needs more time)
            # Normal: keep base
            if vol_ratio > 1.3:
                adapted = max(base_n_bars - 1, 2)
            elif vol_ratio < 0.7:
                adapted = base_n_bars + 2
            else:
                adapted = base_n_bars
            
            # Clamp to reasonable range per timeframe
            max_n_bars = {'M5': 12, 'M15': 10, 'M30': 8, 'H1': 8, 'H4': 7, 'D1': 8}.get(timeframe, 8)
            adapted = min(adapted, max_n_bars)
            
            if adapted != base_n_bars:
                logger.info(f"📊 Adaptive n_bars: {base_n_bars} → {adapted} (vol_ratio={vol_ratio:.2f})")
            
            return adapted
        except Exception as e:
            logger.debug(f"Adaptive n_bars failed: {e}, using base={base_n_bars}")
            return base_n_bars
    
    def train(self, df: pd.DataFrame, pair: str, timeframe: str, n_bars: int = None) -> Dict[str, Any]:
        """
        Train ensemble models
        
        Args:
            df: DataFrame with OHLCV data
            pair: Trading pair symbol
            timeframe: Timeframe string
            n_bars: Bars to look ahead for labels (auto-calculated if None)
            
        Returns:
            Training results with metrics
        """
        logger.info(f"Training models for {pair} {timeframe}")
        
        # Get optimal parameters for timeframe
        optimal_n_bars, optimal_threshold = self._get_timeframe_params(timeframe)
        if n_bars is None:
            n_bars = optimal_n_bars
            # Adapt n_bars based on recent volatility regime
            n_bars = self._get_adaptive_n_bars(df, timeframe, n_bars)
        
        logger.info(f"Using n_bars={n_bars}, threshold={optimal_threshold} for {timeframe}")
        self.training_provenance = {
            'data_source': df.attrs.get('data_source', 'unknown'),
            'data_first_bar': df.index[0].isoformat() if len(df) and hasattr(df.index[0], 'isoformat') else None,
            'data_last_bar': df.index[-1].isoformat() if len(df) and hasattr(df.index[-1], 'isoformat') else None,
            'raw_rows': len(df),
            'label_horizon_bars': int(n_bars),
        }
        
        # Prepare data with timeframe-appropriate threshold + pair/timeframe for label alignment
        X, y = prepare_training_data(df, n_bars=n_bars, threshold=optimal_threshold,
                                     pair=pair, timeframe=timeframe)
        
        # Minimum samples varies by timeframe (D1 has much less data than H1)
        min_samples = {
            'M5': 500,
            'M15': 300,
            'M30': 250,
            'H1': 200,
            'H4': 150,
            'D1': 100,
        }.get(timeframe, 200)
        
        if len(X) < min_samples:
            logger.warning(f"Insufficient data for training: {len(X)} samples (need {min_samples} for {timeframe})")
            return {'error': 'Insufficient data'}
        
        # Convert labels to int for sklearn BEFORE feature selection
        y_mapped = y.map({1: 2, 0: 1, -1: 0}).values  # -1->0, 0->1, 1->2
        
        from sklearn.base import clone
        from app.config import get_settings as _get_settings
        _settings = _get_settings()
        self.models, self.metrics, self.backtest_results = {}, {}, {}
        if len(np.unique(y_mapped)) < 2:
            return {'error': 'Insufficient class diversity for training'}
        # Reserve calibration BEFORE selection, scaling, weights, CV or fitting.
        # Purging n_bars prepared rows is conservative when features have gaps.
        calibration_split, fit_end = None, len(X)
        calibration_enabled = getattr(_settings, 'ENABLE_PROBABILITY_CALIBRATION', True)
        if calibration_enabled:
            fraction = min(max(float(getattr(_settings, 'CALIBRATION_HOLDOUT_FRACTION', 0.15)), 0.05), 0.30)
            split = int(len(X) * (1.0 - fraction))
            end = split - int(n_bars)
            if (end > 0 and len(X) - split >= 30
                    and len(np.unique(y_mapped[:end])) >= 2
                    and len(np.unique(y_mapped[split:])) >= 2
                    and set(np.unique(y_mapped[split:])) <= set(np.unique(y_mapped[:end]))):
                calibration_split, fit_end = split, end
        X_fit, y_fit = X.iloc[:fit_end], y_mapped[:fit_end]
        balance_weights = getattr(_settings, 'BALANCE_CLASS_SAMPLE_WEIGHT', True)

        def weights(labels):
            classes, counts = np.unique(labels, return_counts=True)
            by_class = dict(zip(classes, len(labels) / (len(classes) * counts)))
            return np.asarray([by_class[c] for c in labels])

        def fit_model(model, name, features, labels):
            kwargs = {}
            if name in ('xgb', 'rf', 'lgbm', 'catboost') and balance_weights:
                kwargs['sample_weight'] = weights(labels)
            return model.fit(features, labels, **kwargs)

        def usable(name, labels):
            classes = np.unique(labels)
            if len(classes) < 2 or (name == 'lgbm' and len(classes) < 3):
                return False
            # Standalone XGB requires contiguous class IDs starting at zero.
            return name != 'xgb' or np.array_equal(classes, np.arange(len(classes)))

        cv_gap = {'H1': 24, 'H4': 6, 'D1': 3, 'M15': 48, 'M30': 24}.get(timeframe, 12)
        cv_gap = max(int(n_bars), min(cv_gap, max(1, len(X_fit) // 15)))
        tscv = TimeSeriesSplit(n_splits=5, gap=cv_gap)
        base_models = self._create_base_models()
        scores = {name: {'accuracy': [], 'precision': [], 'f1': []} for name in base_models}
        max_features = min(50, len(X.columns))
        try:
            folds = list(tscv.split(X_fit))
        except ValueError as exc:
            logger.warning(f"CV unavailable: {exc}")
            folds = []
        for train_idx, val_idx in folds:
            fold_X, fold_y = X_fit.iloc[train_idx], y_fit[train_idx]
            if len(np.unique(fold_y)) < 2:
                continue
            columns = self._select_features(fold_X, fold_y, max_features=max_features)
            fold_scaler = StandardScaler()
            train_scaled = fold_scaler.fit_transform(fold_X[columns])
            val_scaled = fold_scaler.transform(X_fit.iloc[val_idx][columns])
            for name, template in base_models.items():
                if not usable(name, fold_y):
                    continue
                try:
                    fold_model = fit_model(clone(template), name, train_scaled, fold_y)
                    predictions = fold_model.predict(val_scaled)
                    scores[name]['accuracy'].append(accuracy_score(y_fit[val_idx], predictions))
                    scores[name]['precision'].append(precision_score(y_fit[val_idx], predictions, average='weighted', zero_division=0))
                    scores[name]['f1'].append(f1_score(y_fit[val_idx], predictions, average='weighted', zero_division=0))
                except Exception as exc:
                    logger.warning(f"CV fold skipped for {name}: {exc}")

        # Final preprocessing and all saved estimators use the same prefix.
        self.feature_columns = self._select_features(X_fit, y_fit, max_features=max_features)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_fit[self.feature_columns])
        all_metrics = {}
        for name, template in base_models.items():
            if not usable(name, y_fit):
                logger.warning(f"Skipping {name}: unsupported fitting classes {np.unique(y_fit)}")
                continue
            try:
                model = fit_model(clone(template), name, X_scaled, y_fit)
            except Exception as exc:
                logger.warning(f"Final fitting failed for {name}: {exc}")
                continue
            self.models[name] = model
            predictions = model.predict(X_scaled)
            cv = scores[name]
            all_metrics[name] = {
                'cv_accuracy': float(np.mean(cv['accuracy'])) if cv['accuracy'] else 0.0,
                'cv_std': float(np.std(cv['accuracy'])) if cv['accuracy'] else 0.0,
                'cv_precision': float(np.mean(cv['precision'])) if cv['precision'] else 0.0,
                'cv_f1': float(np.mean(cv['f1'])) if cv['f1'] else 0.0,
                'cv_folds_completed': len(cv['accuracy']),
                'cv_folds_requested': 5,
                'cv_scope': 'purged_expanding_window_fold_local_preprocessing',
                'training_metrics_scope': 'in_sample_fitting_prefix',
                'train_accuracy': accuracy_score(y_fit, predictions),
                'precision': precision_score(y_fit, predictions, average='weighted', zero_division=0),
                'recall': recall_score(y_fit, predictions, average='weighted', zero_division=0),
                'f1': f1_score(y_fit, predictions, average='weighted', zero_division=0),
            }
        if not self.models:
            return {'error': 'No models could fit the training classes'}
        ensemble_raw = VotingClassifier(estimators=list(self.models.items()), voting='soft', n_jobs=1)
        # VotingClassifier clones/refits members, using only prefix weights.
        ensemble_raw.fit(X_scaled, y_fit, **({'sample_weight': weights(y_fit)} if balance_weights else {}))
        self.models['ensemble'] = ensemble_raw
        calibration_status = 'insufficient_samples_or_classes' if calibration_enabled else 'disabled'
        if calibration_split is not None:
            try:
                from sklearn.calibration import CalibratedClassifierCV
                X_cal = self.scaler.transform(X.iloc[calibration_split:][self.feature_columns])
                y_cal = y_mapped[calibration_split:]
                method = 'isotonic' if len(X_cal) >= 100 else 'sigmoid'
                try:
                    from sklearn.frozen import FrozenEstimator
                    calibrated = CalibratedClassifierCV(FrozenEstimator(ensemble_raw), method=method)
                except ImportError:
                    calibrated = CalibratedClassifierCV(ensemble_raw, method=method, cv='prefit')
                calibrated.fit(X_cal, y_cal)
                self.models['ensemble'] = calibrated
                calibration_status = 'applied'
            except Exception as exc:
                calibration_status = 'failed_raw_prefix_retained'
                logger.warning(f"Calibration failed, keeping disjoint raw prefix model: {exc}")
        self.training_provenance.update({
            'fit_samples': len(X_fit),
            'fit_last_feature_bar': str(X_fit.index[-1]),
            'calibration_status': calibration_status,
            'calibration_samples': len(X) - calibration_split if calibration_split is not None else 0,
            'calibration_first_feature_bar': str(X.index[calibration_split]) if calibration_split is not None else None,
            'calibration_purge_bars': int(n_bars) if calibration_split is not None else 0,
            'cv_preprocessing': 'fold_local',
        })

        # Ensemble metrics
        ensemble_preds = self.models['ensemble'].predict(X_scaled)
        all_metrics['ensemble'] = {
            'training_metrics_scope': 'in_sample_fitting_prefix',
            'train_accuracy': accuracy_score(y_fit, ensemble_preds),
            'precision': precision_score(y_fit, ensemble_preds, average='weighted', zero_division=0),
            'recall': recall_score(y_fit, ensemble_preds, average='weighted', zero_division=0),
            'f1': f1_score(y_fit, ensemble_preds, average='weighted', zero_division=0)
        }
        
        # Store metrics for later access
        self.metrics = all_metrics
        
        self.trained_at = datetime.now(timezone.utc)
        
        # ========== CV ACCURACY VALIDATION ==========
        # Check if model meets minimum quality threshold before saving
        from app.config import get_settings
        settings = get_settings()
        min_cv_accuracy = getattr(settings, 'MIN_CV_ACCURACY', 0.38)
        
        avg_cv_accuracy = self.get_average_cv_accuracy()
        if avg_cv_accuracy < min_cv_accuracy:
            logger.warning(f"⚠️ Model {pair} {timeframe} CV accuracy TOO LOW: {avg_cv_accuracy:.2%} < {min_cv_accuracy:.0%}")
            logger.warning(f"⚠️ Candidate FLAGGED as unreliable")
            self.metrics['model_quality'] = 'UNRELIABLE'
            self.metrics['avg_cv_accuracy'] = avg_cv_accuracy
        else:
            logger.info(f"✅ Model {pair} {timeframe} CV accuracy OK: {avg_cv_accuracy:.2%}")
            self.metrics['model_quality'] = 'RELIABLE'
            self.metrics['avg_cv_accuracy'] = avg_cv_accuracy
        
        # Fit only. Installation belongs to train_model's holdout/promotion gate;
        # direct callers must not overwrite an incumbent before evaluation.
        
        logger.info(f"Training complete for {pair} {timeframe}")
        
        return {
            'pair': pair,
            'timeframe': timeframe,
            'samples': len(X),
            'features': len(self.feature_columns),
            'metrics': all_metrics,
            'trained_at': self.trained_at.isoformat()
        }
    
    def predict(self, df: pd.DataFrame) -> Tuple[int, float, Dict[str, float]]:
        """
        Make prediction using ensemble
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Tuple of (prediction, confidence, probabilities)
        """
        if not self.models:
            raise ValueError("Models not trained or loaded")
        
        # Create features for latest bar
        features = create_features(df)
        latest = features.iloc[[-1]]
        
        # Ensure same columns as training
        for col in self.feature_columns:
            if col not in latest.columns:
                latest[col] = 0
        latest = latest[self.feature_columns]
        
        # Scale
        X_scaled = self.scaler.transform(latest)
        
        # Get predictions from ensemble
        if 'ensemble' in self.models:
            model = self.models['ensemble']
        else:
            model = self.models.get('xgb') or list(self.models.values())[0]
        
        proba = model.predict_proba(X_scaled)[0]
        pred = model.predict(X_scaled)[0]
        
        # Map back to original labels
        label_map = {0: -1, 1: 0, 2: 1}  # Reverse mapping
        prediction = label_map.get(pred, 0)
        
        # Get probability for predicted class
        model_classes = np.asarray(getattr(model, 'classes_', np.arange(len(proba))))
        confidence = float(proba[np.flatnonzero(model_classes == pred)[0]])
        
        # Build full 3-class probability dict
        # Handle models trained with fewer than 3 classes
        full_proba = [0.0, 0.0, 0.0]
        model_classes = model.classes_ if hasattr(model, 'classes_') else list(range(len(proba)))
        for i, cls in enumerate(model_classes):
            if cls < 3:
                full_proba[int(cls)] = float(proba[i])
        
        prob_dict = {
            'short': full_proba[0],
            'neutral': full_proba[1],
            'long': full_proba[2]
        }
        
        return prediction, confidence, prob_dict
    
    def predict_with_all_models(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get predictions from all models"""
        features = create_features(df)
        latest = features.iloc[[-1]]
        
        for col in self.feature_columns:
            if col not in latest.columns:
                latest[col] = 0
        latest = latest[self.feature_columns]
        
        X_scaled = self.scaler.transform(latest)
        
        results = {}
        for name, model in self.models.items():
            if name == 'ensemble':
                continue
            try:
                proba = model.predict_proba(X_scaled)[0]
                pred = model.predict(X_scaled)[0]
                label_map = {0: -1, 1: 0, 2: 1}
                
                # Handle models trained with fewer than 3 classes
                full_proba = [0.0, 0.0, 0.0]
                model_classes = model.classes_ if hasattr(model, 'classes_') else list(range(len(proba)))
                for i, cls in enumerate(model_classes):
                    if cls < 3:
                        full_proba[int(cls)] = float(proba[i])
                
                results[name] = {
                    'prediction': label_map.get(pred, 0),
                    'confidence': float(proba[np.flatnonzero(np.asarray(model_classes) == pred)[0]]),
                    'probabilities': {
                        'short': full_proba[0],
                        'neutral': full_proba[1],
                        'long': full_proba[2]
                    }
                }
            except Exception as e:
                logger.error(f"Error predicting with {name}: {e}")
        
        return results
    
    def save(self, pair: str, timeframe: str, model_path: Optional[Path] = None) -> Dict[str, Any]:
        """Serialize models, optionally to an isolated candidate path."""
        try:
            model_path = Path(model_path) if model_path is not None else MODELS_DIR / f"{pair}_{timeframe}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            artifact = {
                'models': self.models,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'trained_at': self.trained_at,
                'metrics': self.metrics,
                'backtest_results': self.backtest_results,
                'training_provenance': self.training_provenance,
            }
            
            joblib.dump(artifact, model_path)
            logger.info(f"Models saved to {model_path}")
            
            return {
                'success': True,
                'path': str(model_path),
                'size': model_path.stat().st_size
            }
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def load(self, pair: str, timeframe: str) -> bool:
        """Load trained models from disk"""
        model_path = MODELS_DIR / f"{pair}_{timeframe}.joblib"
        
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            return False
        
        try:
            # Load without memory mapping to prevent temp folder leaks
            artifact = joblib.load(model_path, mmap_mode=None)
            self.models = artifact['models']
            self.scaler = artifact['scaler']
            self.feature_columns = artifact['feature_columns']
            self.trained_at = artifact.get('trained_at')
            self.metrics = artifact.get('metrics', {})
            self.backtest_results = artifact.get('backtest_results', {})
            self.training_provenance = artifact.get('training_provenance', {})
            
            # Set n_jobs=1 for all loaded models to prevent parallel processing leaks
            for model_name, model in self.models.items():
                if hasattr(model, 'n_jobs'):
                    model.n_jobs = 1
            
            logger.debug(f"Models loaded from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from RF model"""
        if 'rf' not in self.models:
            return {}
        
        rf = self.models['rf']
        importance = rf.feature_importances_
        
        return dict(sorted(
            zip(self.feature_columns, importance),
            key=lambda x: x[1],
            reverse=True
        )[:20])
    
    def needs_retraining(self, max_age_hours: int = 6) -> bool:
        """Unknown/future training clocks are never fresh."""
        return not (0 <= self.get_model_age_hours() <= max_age_hours)

    def get_model_age_hours(self) -> float:
        from .freshness import model_age_hours
        return model_age_hours(self.trained_at)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get stored training metrics"""
        return self.metrics
    
    def get_average_cv_accuracy(self) -> float:
        """Get average cross-validation accuracy across all base models"""
        if not self.metrics:
            return 0.0
        
        cv_accuracies = []
        for name, metrics in self.metrics.items():
            if name == 'ensemble' or name in ['model_quality', 'avg_cv_accuracy']:
                continue
            if isinstance(metrics, dict) and 'cv_accuracy' in metrics:
                cv_accuracies.append(metrics['cv_accuracy'])
        
        if not cv_accuracies:
            return 0.0
        
        return sum(cv_accuracies) / len(cv_accuracies)
    
    def is_model_reliable(self) -> bool:
        """Check if model meets minimum quality thresholds
        
        Uses DYNAMIC thresholds from config, ignoring stored model_quality flag
        so threshold changes take effect immediately without retraining.
        """
        status = self.get_reliability_status()
        return status['status'] in ('reliable', 'probationary')

    def is_probationary(self) -> bool:
        """True if the model is currently allowed to trade ONLY in probationary
        mode (i.e. it doesn't fully meet reliability criteria but is good enough
        to test live with reduced position size)."""
        return self.get_reliability_status()['status'] == 'probationary'

    def get_reliability_status(self) -> Dict[str, Any]:
        """Detailed reliability assessment.

        Returns a dict with:
            status:  'reliable' | 'probationary' | 'blocked'
            reason:  short human-readable explanation
            blockers: list of strings, why it's blocked (only for 'blocked')
            cv_accuracy, executed_trades, realistic_wr, wilson_wr, avg_pnl_r
        """
        from app.config import get_settings
        settings = get_settings()
        min_cv_accuracy = float(getattr(settings, 'MIN_CV_ACCURACY', 0.35))
        min_realistic_wr = float(getattr(settings, 'MIN_REALISTIC_WIN_RATE', 0.45))
        min_bt_trades = int(getattr(settings, 'MIN_BACKTEST_TRADES', 20))
        use_wilson = bool(getattr(settings, 'USE_WILSON_LOWER_BOUND', True))
        prob_enabled = bool(getattr(settings, 'ENABLE_PROBATIONARY_MODE', True))
        prob_min_cv = float(getattr(settings, 'PROBATIONARY_MIN_CV_ACCURACY', 0.50))
        prob_allow_negpnl = bool(getattr(settings, 'PROBATIONARY_ALLOW_NEGATIVE_PNL', False))

        avg_cv = self.get_average_cv_accuracy()
        result: Dict[str, Any] = {
            'status': 'blocked',
            'reason': '',
            'blockers': [],
            'cv_accuracy': float(avg_cv),
            'executed_trades': 0,
            'realistic_wr': 0.0,
            'wilson_wr': 0.0,
            'avg_pnl_r': 0.0,
        }

        # CV and provenance gates run after extracting the actual evidence.

        # Hard fail: no backtest at all (cannot evaluate)
        if not self.backtest_results:
            result['blockers'].append("no backtest data")
            result['reason'] = "no backtest data"
            return result

        trading_sim = self.backtest_results.get('trading_simulation', {}) or {}
        executed = int(trading_sim.get('executed_trades', 0) or 0)
        realistic_wr = float(trading_sim.get('realistic_win_rate', 0) or 0)
        realistic_wins = float(trading_sim.get('realistic_wins', 0) or 0)
        avg_pnl_r = float(trading_sim.get('avg_pnl_r', 0) or 0)
        wilson_wr = float(trading_sim.get('wilson_lower_wr', 0) or 0)
        wf = trading_sim.get('walk_forward', {}) or {}
        recent_wr = wf.get('recent_window_wr')

        result.update({
            'executed_trades': executed,
            'realistic_wr': realistic_wr,
            'avg_pnl_r': avg_pnl_r,
            'wilson_wr': wilson_wr,
            'realistic_wins': realistic_wins,
            'directional_wr': trading_sim.get('win_rate'),
            'recent_window_wr': recent_wr,
            'recent_window_trades': wf.get('recent_window_trades', 0),
            'metrics_schema_version': trading_sim.get('metrics_schema_version', 1),
        })

        result.update({
            'evaluation_scope': self.backtest_results.get('evaluation_scope', 'unknown'),
            'evaluation_verified': self.backtest_results.get('evaluation_verified') is True,
        })
        # Populate evidence before any gate: a CV failure must not erase trades.
        if not all(math.isfinite(value) for value in (avg_cv, realistic_wr, avg_pnl_r, wilson_wr)):
            result['blockers'].append('nonfinite evaluation metrics')
        if avg_cv < min_cv_accuracy:
            result['blockers'].append(f"CV accuracy {avg_cv:.1%} < {min_cv_accuracy:.1%}")
        if not (result['evaluation_verified'] and result['evaluation_scope'] == 'untouched_holdout'):
            result['blockers'].append("independent evaluation unverified (legacy/in-sample evidence)")
        if executed <= 0:
            result['blockers'].append("0 backtest trades")
        if result['blockers']:
            result['reason'] = '; '.join(result['blockers'])
            return result

        soft_blockers: List[str] = []  # Issues that configured probation can override
        if executed < min_bt_trades:
            soft_blockers.append(f"small sample ({executed}<{min_bt_trades})")

        # Issue 1: zero trades = no live evidence
        if executed == 0:
            soft_blockers.append("0 backtest trades")

        # Issue 2: net-negative PnL (model is unprofitable)
        if executed > 0 and avg_pnl_r <= 0:
            soft_blockers.append(f"avg PnL {avg_pnl_r:+.3f}R")

        # Issue 3: small sample, Wilson lower bound below threshold
        if executed > 0 and use_wilson and executed < min_bt_trades:
            if wilson_wr < min_realistic_wr:
                soft_blockers.append(
                    f"small sample ({executed}<{min_bt_trades}) Wilson WR {wilson_wr:.1%}<{min_realistic_wr:.1%}"
                )
        elif executed >= min_bt_trades:
            # Sufficient sample: hard check on point estimate
            if realistic_wr < min_realistic_wr:
                # This is a HARD blocker (we have enough data and it's bad)
                result['blockers'].append(f"WR {realistic_wr:.1%}<{min_realistic_wr:.1%} (n={executed})")
                result['reason'] = result['blockers'][0]
                return result

        # Issue 4: walk-forward instability
        if recent_wr is not None and wf.get('recent_window_trades', 0) >= 5:
            if recent_wr < realistic_wr * 0.70:
                # This is a HARD blocker (regime change detected)
                msg = f"Replay instability: recent {recent_wr:.1%} vs overall {realistic_wr:.1%} (>30% drop)"
                result['blockers'].append(msg)
                result['reason'] = msg
                return result

        # No issues at all → fully reliable
        if not soft_blockers:
            result['status'] = 'reliable'
            result['reason'] = (
                f"CV {avg_cv:.1%}, WR {realistic_wr:.1%}, n={executed}, avg {avg_pnl_r:+.3f}R"
            )
            return result

        # Has soft issues → check if probation can rescue it
        if not prob_enabled:
            result['blockers'].extend(soft_blockers)
            result['reason'] = "; ".join(soft_blockers)
            return result

        if avg_cv < prob_min_cv:
            result['blockers'].extend(soft_blockers)
            result['blockers'].append(f"CV {avg_cv:.1%} < probation min {prob_min_cv:.1%}")
            result['reason'] = (
                f"soft blockers ({'; '.join(soft_blockers)}) but CV {avg_cv:.1%} too low for probation"
            )
            return result

        # If avg PnL is negative AND we don't allow negative-PnL probation, hard fail
        if executed > 0 and avg_pnl_r <= 0 and not prob_allow_negpnl:
            result['blockers'].extend(soft_blockers)
            result['reason'] = (
                f"net-negative PnL ({avg_pnl_r:+.3f}R) not allowed in probation"
            )
            return result

        # Eligible for probation
        result['status'] = 'probationary'
        result['reason'] = (
            f"PROBATION: CV {avg_cv:.1%} ≥ {prob_min_cv:.1%} but {'; '.join(soft_blockers)} "
            f"→ trade allowed with reduced lot"
        )
        return result
    
    def _get_backtest_bars(self, timeframe: str) -> int:
        """Get number of bars to use for backtesting based on timeframe settings"""
        from ..config import get_settings
        settings = get_settings()
        
        # Get days from settings
        if timeframe == 'M5':
            days = getattr(settings, 'BACKTEST_DAYS_M5', 7)
            bars_per_day = 288
        elif timeframe == 'M15':
            days = getattr(settings, 'BACKTEST_DAYS_M15', 14)
            bars_per_day = 96
        elif timeframe == 'M30':
            days = getattr(settings, 'BACKTEST_DAYS_M30', 21)
            bars_per_day = 48
        elif timeframe == 'H1':
            days = getattr(settings, 'BACKTEST_DAYS_H1', 14)
            bars_per_day = 24
        elif timeframe == 'H4':
            days = getattr(settings, 'BACKTEST_DAYS_H4', 30)
            bars_per_day = 6
        elif timeframe == 'D1':
            days = getattr(settings, 'BACKTEST_DAYS_D1', 60)
            bars_per_day = 1
        else:
            days = 14
            bars_per_day = 24
        
        return days * bars_per_day
    
    def _get_mtf_bias_at_time(self, df_h4: pd.DataFrame, df_d1: pd.DataFrame,
                              timestamp: datetime, current_tf: str,
                              df_h1: Optional[pd.DataFrame] = None) -> Dict[str, int]:
        """Independent H1/H4/D1 votes from fully closed historical candles.

        Index is candle OPEN time; naive MT5/export timestamps mean UTC,
        aware timestamps are converted to UTC. Broker session boundaries are
        preserved (never resample/re-anchor D1). Close = open + TF duration,
        not next observed open: weekends/gaps cannot reveal unfinished bars.
        Missing history/indicators are unavailable (omitted), not invented votes.
        The legacy positional H4/D1 API remains valid, with H1 unavailable.
        """
        decision = pd.Timestamp(timestamp)
        decision = decision.tz_localize('UTC') if decision.tzinfo is None else decision.tz_convert('UTC')
        bias = {}
        for tf, frame, hours in [('H1', df_h1, 1), ('H4', df_h4, 4), ('D1', df_d1, 24)]:
            if tf == current_tf or frame is None or frame.empty:
                continue
            try:
                opens = pd.to_datetime(frame.index, utc=True)
                closed = opens + pd.Timedelta(hours=hours) <= decision
                if not closed.any():
                    continue
                row = frame.loc[closed].sort_index().iloc[-1]
                values = [float(row[key]) for key in ('close', 'ema21', 'ema50', 'adx')]
                if not all(math.isfinite(value) for value in values):
                    continue
                close, ema21, ema50, adx = values
                direction = 1 if close > ema21 > ema50 else -1 if close < ema21 < ema50 else 0
                bias[tf] = direction if adx > 20 else 0
            except (KeyError, TypeError, ValueError):
                continue
        return bias

    def _check_mtf_confluence_at_time(self, df_h4: pd.DataFrame, df_d1: pd.DataFrame,
                                       timestamp: datetime, direction: int, min_agreement: int = 2,
                                       current_tf: str = 'H1',
                                       df_h1: Optional[pd.DataFrame] = None) -> Tuple[bool, str]:
        """Apply live independent vote minimum and strict majority; ties fail."""
        bias = self._get_mtf_bias_at_time(df_h4, df_d1, timestamp, current_tf, df_h1=df_h1)
        agreements = sum(value == direction for value in bias.values()) if direction in (-1, 1) else 0
        opinions = sum(value != 0 for value in bias.values())
        needed = max(1, int(min_agreement), opinions // 2 + 1)
        confirmed = agreements >= needed
        return confirmed, f"MTF {'OK' if confirmed else 'FAIL'} ({agreements}/{opinions} need {needed}; available={','.join(bias)})"

    def backtest(self, df: pd.DataFrame, test_size: float = 0.2, timeframe: str = 'H1', 
                 min_confidence: float = None, pair: str = None, disable_filters: bool = False) -> Dict[str, Any]:
        """
        Replay a frozen model; independent only with a verified outer holdout.

        Direct train/backtest callers have no guaranteed untouched boundary.
        Subwindow stability never refits models and is NOT walk-forward
        validation, even when the replay uses the untouched outer holdout.
        
        This backtest now:
        1. Uses correct threshold per timeframe (matching training)
        2. Simulates actual SL/TP hit rates based on price movement
        3. Accounts for slippage, spread cost and realistic exit conditions
        4. Uses timeframe-appropriate backtest period (not too long)
        5. Reports descriptive frozen-model subwindow stability (no refits)
        
        Args:
            df: DataFrame with OHLCV data
            test_size: Fraction of data to use for testing (ignored, uses BACKTEST_DAYS_* instead)
            timeframe: Timeframe for correct parameter selection
            min_confidence: Minimum confidence to execute a trade.
                If None, read from settings (per-TF MIN_CONFIDENCE) so backtest
                threshold matches what live signal generator actually uses.
            
        Returns:
            Backtest results with realistic metrics
        """
        from .features import prepare_training_data
        from ..config import get_settings as _get_settings_local
        
        if not self.models:
            return {'error': 'No models loaded'}

        # Resolve confidence thresholds from settings so backtest matches the
        # live generator's per-timeframe signal gate.
        _settings_for_conf = _get_settings_local()
        confidence_override = min_confidence is not None
        policy_minimum, max_confidence = replay_confidence_bounds(_settings_for_conf, timeframe)
        if min_confidence is None:
            min_confidence = policy_minimum
        
        # Get timeframe-specific parameters (MUST match training!)
        n_bars, threshold = self._get_timeframe_params(timeframe)
        n_bars = int(self.training_provenance.get('label_horizon_bars', n_bars))
        
        # Get backtest bars based on timeframe settings
        backtest_bars = self._get_backtest_bars(timeframe)
        
        logger.info(f"Running REALISTIC backtest: TF={timeframe}, n_bars={n_bars}, "
                   f"threshold={threshold}, backtest_bars={backtest_bars}, "
                   f"confidence={min_confidence:.0%}-{max_confidence:.0%}")
        
        # Compute indicators on df for simulation (ATR, EMA, ADX needed)
        from ..indicators.technical import compute_all_indicators
        indicators_dict = compute_all_indicators(df.copy())
        
        # Create df_with_indicators DataFrame from original df + indicators
        df_with_indicators = df.copy()
        for key, value in indicators_dict.items():
            if isinstance(value, pd.Series) and len(value) == len(df):
                df_with_indicators[key] = value
        
        # Map common indicator names used in simulation
        if 'atr14' in df_with_indicators.columns:
            df_with_indicators['atr'] = df_with_indicators['atr14']
        if 'ema21' not in df_with_indicators.columns and 'ema_21' in df_with_indicators.columns:
            df_with_indicators['ema21'] = df_with_indicators['ema_21']
        if 'ema50' not in df_with_indicators.columns and 'ema_50' in df_with_indicators.columns:
            df_with_indicators['ema50'] = df_with_indicators['ema_50']
        
        # Debug: verify indicator columns exist
        logger.debug(f"Backtest indicators: atr={'atr' in df_with_indicators.columns}, "
                    f"adx={'adx' in df_with_indicators.columns}, "
                    f"ema21={'ema21' in df_with_indicators.columns}, "
                    f"ema50={'ema50' in df_with_indicators.columns}")
        
        # Save original df for prepare_training_data, use df_with_indicators for simulation
        df_original = df.copy()
        df = df_with_indicators
        
        # Prepare data with SAME parameters as training (including pair/timeframe for label alignment)
        X, y = prepare_training_data(df_original, n_bars=n_bars, threshold=threshold,
                                     pair=pair, timeframe=timeframe)
        
        if len(X) < 100:
            return {'error': 'Insufficient data for backtesting'}
        
        # Use fixed number of bars for test (based on timeframe settings)
        # instead of percentage which can be too long for D1
        test_bars = min(backtest_bars, int(len(X) * 0.3))  # Cap at 30% of data
        split_idx = len(X) - test_bars
        
        X_test = X.iloc[split_idx:]
        y_test = y.iloc[split_idx:]

        # A boundary is installed only by train_model, before fitting starts.
        # Historical context may build trailing indicators, but evaluated rows
        # must be outside feature selection, fitting and calibration populations.
        holdout_boundary = getattr(self, '_holdout_boundary', None)
        evaluation_verified = False
        if holdout_boundary is not None:
            X_test = X.loc[X.index >= holdout_boundary]
            y_test = y.loc[X_test.index]
            trained_end = self.training_provenance.get('data_last_bar')
            if trained_end and len(X_test):
                train_end_position = df.index.get_indexer([pd.Timestamp(trained_end)])[0]
                eval_start_position = df.index.get_indexer([X_test.index[0]])[0]
                horizon = int(self.training_provenance.get('label_horizon_bars', 0))
                evaluation_verified = train_end_position >= 0 and horizon > 0 and eval_start_position - train_end_position > horizon
            if not evaluation_verified:
                return {'error': 'Holdout overlaps training targets or provenance is missing'}
        
        # Filter to only use selected features (same as training)
        if self.feature_columns:
            available_cols = [c for c in self.feature_columns if c in X_test.columns]
            if len(available_cols) < len(self.feature_columns):
                logger.warning(f"Backtest: Only {len(available_cols)}/{len(self.feature_columns)} features available")
            X_test = X_test[available_cols]
        
        logger.info(f"Backtest using {len(X_test)} bars ({len(X_test)} candles of {timeframe})")
        
        # Scale features
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert labels: -1 (SELL) -> 0, 0 (HOLD) -> 1, 1 (BUY) -> 2
        y_test_mapped = y_test.map({1: 2, 0: 1, -1: 0}).values
        
        # Get predictions
        if 'ensemble' in self.models:
            preds = self.models['ensemble'].predict(X_test_scaled)
            proba = self.models['ensemble'].predict_proba(X_test_scaled)
        else:
            # Use first available model
            model_name = list(self.models.keys())[0]
            preds = self.models[model_name].predict(X_test_scaled)
            proba = self.models[model_name].predict_proba(X_test_scaled)
        
        # ========== OVERALL METRICS (all predictions) ==========
        accuracy = accuracy_score(y_test_mapped, preds)
        precision = precision_score(y_test_mapped, preds, average='weighted', zero_division=0)
        recall = recall_score(y_test_mapped, preds, average='weighted', zero_division=0)
        f1 = f1_score(y_test_mapped, preds, average='weighted', zero_division=0)
        
        # Per-class metrics (all predictions)
        class_names = ['SELL', 'HOLD', 'BUY']
        per_class = {}
        for i, name in enumerate(class_names):
            mask = y_test_mapped == i
            if mask.sum() > 0:
                class_preds = preds[mask]
                correct = (class_preds == i).sum()
                per_class[name] = {
                    'total': int(mask.sum()),
                    'correct': int(correct),
                    'accuracy': float(correct / mask.sum())
                }
        
        # ========== TRADING SIMULATION (mimics real signal generation) ==========
        # Only count trades where:
        # 1. Prediction is BUY (2) or SELL (0), NOT HOLD (1)
        # 2. Confidence >= min_confidence
        # 3. Confidence <= max_confidence (same sweet-spot cap as live signals)
        
        prediction_model = self.models.get('ensemble', next(iter(self.models.values())))
        model_classes = np.asarray(getattr(prediction_model, 'classes_', np.arange(proba.shape[1])))
        # predict() and predict_proba() need not select the same class (e.g.
        # calibrated or sparse-class estimators). Live predict uses its class column.
        class_columns = {label: column for column, label in enumerate(model_classes)}
        max_proba = np.asarray([proba[row, class_columns[label]]
                                for row, label in enumerate(preds)])
        
        # Mask for tradeable signals (BUY or SELL with high confidence)
        is_buy_or_sell = (preds == 0) | (preds == 2)  # SELL=0, BUY=2
        is_high_confidence = max_proba >= min_confidence
        is_not_overconfident = max_proba <= max_confidence
        filtered_by_confidence_cap = int((is_buy_or_sell & is_high_confidence & ~is_not_overconfident).sum())
        tradeable_mask = is_buy_or_sell & is_high_confidence & is_not_overconfident
        
        # Get indices of tradeable signals in original df
        test_indices = X_test.index
        tradeable_indices = test_indices[tradeable_mask]
        
        # Filter to tradeable signals only
        tradeable_preds = preds[tradeable_mask]
        tradeable_actual = y_test_mapped[tradeable_mask]
        tradeable_proba = max_proba[tradeable_mask]
        
        # Trading metrics
        total_signals = int(tradeable_mask.sum())
        
        # Qualification is a versioned OHLC protocol, not a live-equivalence claim.
        from .evaluation import replay_execution_contract
        settings = _settings_for_conf
        execution_contract = replay_execution_contract(settings, timeframe, pair)
        max_hold_bars = execution_contract['max_hold_bars']
        strategy_mode = execution_contract['strategy_mode']

        # Determine pair type for ATR multiplier adjustment (matching generator.py)
        is_gold = pair and pair.upper() == 'XAUUSD'
        is_silver = pair and pair.upper() == 'XAGUSD'
        is_jpy_pair = pair and 'JPY' in pair.upper()
        
        # ATR multiplier per strategy mode, timeframe, and pair type (matching generator.py exactly)
        if is_gold:
            # Gold: widened H1 ATR multipliers to match generator.py
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.3, 'H4': 1.4, 'D1': 1.7}.get(timeframe, 1.3)
                rr_ratio = 1.3
            elif strategy_mode == 'HYBRID':
                atr_mult = {'M15': 0.9, 'M30': 1.1, 'H1': 1.4, 'H4': 1.6, 'D1': 2.0}.get(timeframe, 1.4)
                rr_ratio = 1.5
            else:  # PRO_TRADER
                atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.5, 'H4': 1.8, 'D1': 2.2}.get(timeframe, 1.5)
                rr_ratio = 1.8
        elif is_silver:
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
                rr_ratio = 1.3
            elif strategy_mode == 'HYBRID':
                atr_mult = {'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(timeframe, 1.1)
                rr_ratio = 1.5
            else:  # PRO_TRADER
                atr_mult = {'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(timeframe, 1.2)
                rr_ratio = 1.8
        elif is_jpy_pair:
            # JPY pairs: reduced multipliers due to large ATR values
            if strategy_mode == 'AGGRESSIVE':
                atr_mult = {'M15': 0.6, 'M30': 0.8, 'H1': 1.0, 'H4': 1.2, 'D1': 1.5}.get(timeframe, 1.0)
                rr_ratio = {'M15': 1.0, 'M30': 1.0, 'H1': 1.3, 'H4': 1.3, 'D1': 1.3}.get(timeframe, 1.3)
            elif strategy_mode == 'HYBRID':
                atr_mult = {'M15': 0.7, 'M30': 0.9, 'H1': 1.1, 'H4': 1.4, 'D1': 1.8}.get(timeframe, 1.1)
                rr_ratio = {'M15': 1.2, 'M30': 1.3, 'H1': 1.6, 'H4': 1.6, 'D1': 1.6}.get(timeframe, 1.6)
            else:  # PRO_TRADER
                atr_mult = {'M15': 0.8, 'M30': 1.0, 'H1': 1.2, 'H4': 1.5, 'D1': 2.0}.get(timeframe, 1.2)
                rr_ratio = {'M15': 1.5, 'M30': 1.5, 'H1': 2.0, 'H4': 2.0, 'D1': 2.0}.get(timeframe, 2.0)
        elif strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.4, 'H4': 1.8, 'D1': 2.2}.get(timeframe, 1.4)
            rr_ratio = {'M15': 1.0, 'M30': 1.0, 'H1': 1.3, 'H4': 1.3, 'D1': 1.3}.get(timeframe, 1.3)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 1.1, 'M30': 1.3, 'H1': 1.6, 'H4': 2.0, 'D1': 2.6}.get(timeframe, 1.6)
            rr_ratio = {'M15': 1.2, 'M30': 1.3, 'H1': 1.6, 'H4': 1.6, 'D1': 1.6}.get(timeframe, 1.6)
        else:  # PRO_TRADER
            atr_mult = {'M15': 1.2, 'M30': 1.5, 'H1': 1.8, 'H4': 2.2, 'D1': 3.0}.get(timeframe, 1.5)
            rr_ratio = {'M15': 1.5, 'M30': 1.5, 'H1': 2.0, 'H4': 2.0, 'D1': 2.0}.get(timeframe, 2.0)
        
        # TP R-multiples per strategy mode (must match SignalGenerator._calculate_sl_tp)
        if strategy_mode == 'AGGRESSIVE':
            tp_r_multiples = [1.0, 1.5, 2.2]
            tp_sizes = [0.40, 0.35, 0.25]
        elif strategy_mode == 'HYBRID':
            tp_r_multiples = [0.9, 1.4, 2.0]
            tp_sizes = [0.40, 0.35, 0.25]
        else:  # PRO_TRADER
            tp_r_multiples = [0.8, 1.3, 2.0]
            tp_sizes = [0.40, 0.35, 0.25]
        
        # Trailing stop pips per timeframe (matching mt5_trader.py)
        trailing_pips_map = {'M15': 10, 'M30': 12, 'H1': 15, 'H4': 30, 'D1': 50}
        base_trailing_pips = trailing_pips_map.get(timeframe, 15)
        tp1_lock_r = execution_contract['tp1_lock_r']
        trail_phase1_r = execution_contract['trail_phase1_r']
        trail_phase2_r = execution_contract['trail_phase2_r']
        trail_phase3_r = execution_contract['trail_phase3_r']
        
        live_sl_tp_calculator = None
        SignalSide = None
        try:
            from copy import copy
            from ..signals.generator import SignalSide as _SignalSide, signal_generator
            SignalSide = _SignalSide
            # Isolate calculator configuration without mutating the live singleton.
            replay_generator = copy(signal_generator)
            replay_generator.settings = settings
            live_sl_tp_calculator = replay_generator._calculate_sl_tp
        except Exception as exc:
            logger.warning(f"Backtest: failed to load live SL/TP calculator, using fallback logic: {exc}")

        logger.info(f"Backtest using {strategy_mode} mode: TP levels={tp_r_multiples}, "
                    f"trailing={base_trailing_pips}pips, "
                    f"TP1 lock={tp1_lock_r:.2f}R, "
                    f"SL/TP source={'live_generator' if live_sl_tp_calculator else 'fallback'}")
        
        realistic_wins = 0
        realistic_losses = 0
        realistic_expired = 0  # Trades that hit max time without SL/TP
        sl_hits = 0
        tp_hits = 0
        total_pnl_r = 0.0  # Track total P&L in R-multiples
        executed_trade_count = 0  # Integer count of completed simulations (for accurate trades counter)
        trade_log = []  # Per-trade outcomes for walk-forward analysis
        # Cost model (spread + slippage). Used to subtract a realistic broker
        # cost in R-multiples from each trade's PnL so backtest reflects net
        # results after costs (not just raw price action).
        spread_pips = execution_contract['spread_pips']
        slippage_pips = execution_contract['slippage_pips']
        # Round-trip cost in price units = spread (paid once at exit) + 2x slippage (entry+exit)
        # Pip value computed below per-trade; cost_in_R derived per trade from risk size
        cost_pips_total = spread_pips + 2.0 * slippage_pips
        use_next_bar = bool(getattr(settings, 'BACKTEST_USE_NEXT_BAR_OPEN', True))
        
        # Get filter settings (matching generator.py)
        # If disable_filters is True (debug mode), skip all filters
        if disable_filters:
            only_trade_trending = False
            require_trend_alignment = False
            enable_mtf_confluence = False
            logger.debug("DEBUG MODE: All quality filters are DISABLED")
        else:
            only_trade_trending = getattr(settings, 'ONLY_TRADE_TRENDING', True)
            require_trend_alignment = getattr(settings, 'REQUIRE_TREND_ALIGNMENT', True)
            enable_mtf_confluence = getattr(settings, 'ENABLE_MTF_CONFLUENCE', True)
            
            # DEBUG: log when all filters are enabled
            if only_trade_trending and require_trend_alignment and enable_mtf_confluence:
                logger.debug("All quality filters are ENABLED (ADX, Trend, MTF)")
            
        # Same configured minimum for every TF; self votes are excluded.
        mtf_min_agreement = int(getattr(settings, 'MTF_MIN_AGREEMENT', 2))
        
        # Track filtered trades
        filtered_by_adx = 0
        filtered_by_trend = 0
        filtered_by_mtf = 0
        filtered_by_rsi = 0
        filtered_by_bb = 0
        filtered_by_volatility = filtered_by_market_admission = 0
        atr_mean50 = df['atr14'].rolling(50).mean() if 'atr14' in df else None
        # Reached is not evaluated: disabled/missing indicators stay explicit.
        funnel_stages = {name: {'reached': 0, 'evaluated': 0}
                         for name in ('adx', 'trend', 'volatility', 'mtf', 'rsi', 'bb', 'market_admission')}
        simulation_errors = incomplete_horizon = 0
        adx_fallback_evaluations = 0
        cost_applied_trades = 0
        cost_total_r = 0.0
        
        # ========== FETCH MTF DATA FOR CONFLUENCE CHECK ==========
        mtf_frames = {'H1': None, 'H4': None, 'D1': None}
        if enable_mtf_confluence and pair:
            from ..data.fetcher import data_fetcher
            from ..config import get_lookback_bars
            for tf in mtf_frames:
                if tf == timeframe:
                    continue
                try:
                    raw = data_fetcher.fetch_ohlcv(pair, tf, limit=get_lookback_bars(tf))
                    if raw is None or raw.empty or len(raw) < 100:
                        continue
                    enriched = raw.copy()
                    for key, value in compute_all_indicators(raw).items():
                        if isinstance(value, pd.Series) and len(value) == len(raw):
                            enriched[key] = value
                    mtf_frames[tf] = enriched
                except Exception as exc:
                    logger.warning(f"Backtest: {tf} history unavailable: {exc}")
        df_h1, df_h4, df_d1 = (mtf_frames[tf] for tf in ('H1', 'H4', 'D1'))
        
        if total_signals > 0:
            for idx, pred, conf in zip(tradeable_indices, tradeable_preds, tradeable_proba):
                try:
                    # Get position in df
                    pos = df.index.get_loc(idx)
                    
                    # ========== FILTER: ADX TRENDING CHECK ==========
                    funnel_stages['adx']['reached'] += 1
                    # Skip if market not trending (timeframe-specific threshold)
                    # Aligned with generator.py: H1=10, H4=12, D1=8 (relaxed for productivity)
                    if only_trade_trending:
                        adx_val = df['adx'].iloc[pos] if 'adx' in df.columns else 25
                        adx_threshold = {'M5': 12, 'M15': 11, 'M30': 11,
                                         'H1': 10, 'H4': 12, 'D1': 8}.get(timeframe, 10)
                        if not pd.isna(adx_val):
                            funnel_stages['adx']['evaluated'] += 1
                            adx_fallback_evaluations += int('adx' not in df.columns)
                        if not pd.isna(adx_val) and adx_val < adx_threshold:
                            filtered_by_adx += 1
                            continue  # Skip this trade
                    
                    # ========== FILTER: TREND ALIGNMENT CHECK ==========
                    funnel_stages['trend']['reached'] += 1
                    # Skip if prediction against major trend (MUST MATCH generator.py logic exactly)
                    if require_trend_alignment:
                        # Check EMA alignment (same as generator.py)
                        if all(col in df.columns for col in ['ema21', 'ema50']):
                            ema21 = df['ema21'].iloc[pos]
                            ema50 = df['ema50'].iloc[pos]
                            ema200 = df['ema200'].iloc[pos] if 'ema200' in df.columns else None
                            close = df['close'].iloc[pos]
                            
                            if not pd.isna(ema21) and not pd.isna(ema50):
                                funnel_stages['trend']['evaluated'] += 1
                                # Determine major trend (same logic as generator.py)
                                major_trend = 'neutral'
                                
                                if ema200 is not None and not pd.isna(ema200):
                                    # Strong bullish: price > ema21 > ema50 > ema200
                                    if close > ema21 > ema50 > ema200:
                                        major_trend = 'bullish'
                                    # Strong bearish: price < ema21 < ema50 < ema200
                                    elif close < ema21 < ema50 < ema200:
                                        major_trend = 'bearish'
                                    # Weak bullish: price > ema50
                                    elif close > ema50:
                                        major_trend = 'weak_bullish'
                                    # Weak bearish: price < ema50
                                    elif close < ema50:
                                        major_trend = 'weak_bearish'
                                else:
                                    # Fallback without EMA200: price > ema21 > ema50
                                    if close > ema21 > ema50:
                                        major_trend = 'bullish'
                                    elif close < ema21 < ema50:
                                        major_trend = 'bearish'
                                    elif close > ema50:
                                        major_trend = 'weak_bullish'
                                    elif close < ema50:
                                        major_trend = 'weak_bearish'
                                
                                # D1 & H4: Only block against STRONG trends (allow weak trend reversals)
                                # H1: Block against both strong and weak counter-trends
                                if timeframe in ['D1', 'H4']:
                                    # D1/H4 RELAXED: Only block strong counter-trend
                                    if pred == 2 and major_trend == 'bearish':
                                        filtered_by_trend += 1
                                        continue
                                    if pred == 0 and major_trend == 'bullish':
                                        filtered_by_trend += 1
                                        continue
                                else:
                                    # H1 STRICT: Block both strong and weak counter-trend
                                    if pred == 2 and major_trend in ['bearish', 'weak_bearish']:
                                        filtered_by_trend += 1
                                        continue
                                    if pred == 0 and major_trend in ['bullish', 'weak_bullish']:
                                        filtered_by_trend += 1
                                        continue
                    
                    # Same causal ATR ratio and instrument caps as generate_signal.
                    funnel_stages['volatility']['reached'] += 1
                    if not disable_filters and atr_mean50 is not None:
                        atr_average = atr_mean50.iloc[pos]
                        current_atr = df['atr14'].iloc[pos]
                        if pd.notna(current_atr) and pd.notna(atr_average) and atr_average > 0:
                            funnel_stages['volatility']['evaluated'] += 1
                            volatile = pair and any(token in pair.upper() for token in ('XAU', 'XAG', 'JPY'))
                            if current_atr / atr_average > (1.8 if volatile else 2.0):
                                filtered_by_volatility += 1
                                continue

                    # ========== FILTER: MTF CONFLUENCE CHECK ==========
                    funnel_stages['mtf']['reached'] += 1
                    # Skip if higher timeframes don't agree with signal direction
                    if enable_mtf_confluence:
                        # Map prediction to direction: 2 (BUY) -> 1, 0 (SELL) -> -1
                        direction = 1 if pred == 2 else -1
                        # Decision follows source candle CLOSE, not its open label.
                        duration_minutes = {'M5': 5, 'M15': 15, 'M30': 30, 'H1': 60, 'H4': 240, 'D1': 1440}[timeframe]
                        timestamp = pd.Timestamp(idx) + pd.Timedelta(minutes=duration_minutes)
                        
                        mtf_ok, mtf_reason = self._check_mtf_confluence_at_time(
                            df_h4, df_d1, timestamp, direction, mtf_min_agreement,
                            current_tf=timeframe, df_h1=df_h1
                        )
                        funnel_stages['mtf']['evaluated'] += 1
                        if not mtf_ok:
                            filtered_by_mtf += 1
                            continue
                    
                    # ========== FILTER: RSI EXTREME (matching generator.py: 78/22) ==========
                    funnel_stages['rsi']['reached'] += 1
                    if not disable_filters and 'rsi14' in df.columns:
                        rsi_val = df['rsi14'].iloc[pos]
                        if not pd.isna(rsi_val):
                            funnel_stages['rsi']['evaluated'] += 1
                            if pred == 2 and rsi_val > 78:  # LONG at overbought
                                filtered_by_rsi += 1
                                continue
                            if pred == 0 and rsi_val < 22:  # SHORT at oversold
                                filtered_by_rsi += 1
                                continue
                    
                    # ========== FILTER: BOLLINGER BAND EXTREME (matching generator.py) ==========
                    funnel_stages['bb']['reached'] += 1
                    # Disabled for D1: daily candles often sit at BB edges in trending markets
                    if not disable_filters and timeframe != 'D1' and 'bb_upper' in df.columns and 'bb_lower' in df.columns:
                        close_val = df['close'].iloc[pos]
                        bb_upper = df['bb_upper'].iloc[pos]
                        bb_lower = df['bb_lower'].iloc[pos]
                        if not pd.isna(bb_upper) and not pd.isna(bb_lower):
                            bb_range = bb_upper - bb_lower
                            if bb_range > 0:
                                funnel_stages['bb']['evaluated'] += 1
                                bb_pos = (close_val - bb_lower) / bb_range
                                if pred == 2 and bb_pos > 0.95:  # LONG at upper BB
                                    filtered_by_bb += 1
                                    continue
                                if pred == 0 and bb_pos < 0.05:  # SHORT at lower BB
                                    filtered_by_bb += 1
                                    continue
                    
                    funnel_stages['market_admission']['reached'] += 1
                    if not disable_filters and live_sl_tp_calculator:
                        causal_indicators = {key: value.iloc[:pos + 1] for key, value in indicators_dict.items()
                                             if isinstance(value, pd.Series) and len(value) == len(df)}
                        health = replay_generator._compute_market_health(df_original.iloc[:pos + 1], causal_indicators)
                        params = replay_generator._get_timeframe_params(timeframe)
                        admission_adx = df['adx'].iloc[pos] if 'adx' in df else 25
                        funnel_stages['market_admission']['evaluated'] += 1
                        if replay_generator._market_admission_wait(admission_adx, health.score, timeframe, params):
                            filtered_by_market_admission += 1
                            continue

                    # Require the whole horizon before observing any outcomes:
                    # admitting early exits alone would bias the boundary sample.
                    if pos + max_hold_bars >= len(df):
                        incomplete_horizon += 1
                        continue

                    # Entry price - use NEXT BAR OPEN to mimic real execution
                    # (signal generated at close of bar `pos`, order fills at open of bar pos+1)
                    if use_next_bar and (pos + 1) < len(df):
                        entry = df['open'].iloc[pos + 1]
                        sim_start_offset = 1  # Entry occurs at this candle's open; its range can stop us out.
                    else:
                        entry = df['close'].iloc[pos]
                        sim_start_offset = 1
                    
                    # Calculate SL/TP with the same function used by live signal generation.
                    if live_sl_tp_calculator and SignalSide:
                        side = SignalSide.LONG if pred == 2 else SignalSide.SHORT
                        # Keep enough history for EMA200/ATR while avoiding a full-dataset
                        # indicator recompute for every simulated trade.
                        history_start = max(0, pos - 260)
                        signal_df = df.iloc[history_start:pos + 1].copy()
                        sl_tp = live_sl_tp_calculator(signal_df, side, timeframe, pair)
                        signal_close = float(df['close'].iloc[pos])
                        entry_shift = float(entry) - signal_close

                        sl = float(sl_tp['stop_loss']) + entry_shift
                        tp_levels_live = sl_tp.get('tp_levels') or []
                        if len(tp_levels_live) < 3:
                            raise ValueError("live SL/TP calculator returned fewer than 3 TP levels")
                        tp1 = float(tp_levels_live[0]['price']) + entry_shift
                        tp2 = float(tp_levels_live[1]['price']) + entry_shift
                        tp3 = float(tp_levels_live[2]['price']) + entry_shift
                        tp_r_multiples = [float(level.get('r', 0)) for level in tp_levels_live[:3]]
                        tp_sizes = [float(level.get('size', 0)) for level in tp_levels_live[:3]]
                        risk = abs(float(entry) - sl)
                    else:
                        # Fallback kept only for resilience if the generator module cannot be imported.
                        atr = df['atr'].iloc[pos] if 'atr' in df.columns and not pd.isna(df['atr'].iloc[pos]) else entry * 0.001
                        risk = atr * atr_mult
                        if pred == 2:  # BUY
                            sl = entry - risk
                            tp1 = entry + (risk * tp_r_multiples[0])
                            tp2 = entry + (risk * tp_r_multiples[1])
                            tp3 = entry + (risk * tp_r_multiples[2])
                        else:  # SELL
                            sl = entry + risk
                            tp1 = entry - (risk * tp_r_multiples[0])
                            tp2 = entry - (risk * tp_r_multiples[1])
                            tp3 = entry - (risk * tp_r_multiples[2])
                    
                    # Pip value for trailing stop calculation
                    if pair:
                        pair_upper = pair.upper()
                        if 'JPY' in pair_upper or pair_upper == 'XAGUSD':
                            pip_val = 0.01
                        elif pair_upper == 'XAUUSD':
                            pip_val = 0.1
                        else:
                            pip_val = 0.0001
                    else:
                        pip_val = 0.0001
                    
                    trailing_distance = base_trailing_pips * pip_val
                    
                    # Simulate forward with TP levels + trailing stop
                    # Track state: which TPs have been hit, breakeven set, current SL
                    current_sl = sl
                    tp1_hit = False
                    tp2_hit = False
                    breakeven_set = False
                    trade_pnl_r = 0.0  # P&L in R-multiples for this trade
                    hit_result = None
                    max_favorable_price = entry
                    
                    for future_bar in range(sim_start_offset, min(max_hold_bars + sim_start_offset, len(df) - pos)):
                        future_pos = pos + future_bar
                        bar_high = df['high'].iloc[future_pos]
                        bar_low = df['low'].iloc[future_pos]
                        bar_close = df['close'].iloc[future_pos]
                        
                        is_buy = (pred == 2)
                        if is_buy:
                            max_favorable_price = max(max_favorable_price, bar_high)
                        else:
                            max_favorable_price = min(max_favorable_price, bar_low)
                        
                        # Check SL hit first (worst case)
                        if is_buy:
                            sl_hit = bar_low <= current_sl
                        else:
                            sl_hit = bar_high >= current_sl
                        
                        if sl_hit:
                            # SL hit - calculate P&L based on partials already closed
                            if breakeven_set:
                                # After breakeven: SL is at entry or better
                                # Partials already banked are profit
                                # Remaining position closes at breakeven (~0R)
                                hit_result = 'SL_BE'  # SL after breakeven
                            else:
                                hit_result = 'SL'
                                trade_pnl_r -= 1.0  # Full loss = -1R on remaining
                            break
                        
                        # Check TP1 hit
                        if not tp1_hit:
                            if (is_buy and bar_high >= tp1) or (not is_buy and bar_low <= tp1):
                                tp1_hit = True
                                trade_pnl_r += tp_r_multiples[0] * tp_sizes[0]  # Partial profit
                                
                                # Match mt5_trader.py: after TP1, lock a tiered
                                # portion of initial risk instead of returning to $0.
                                breakeven_set = True
                                if is_buy:
                                    current_sl = max(current_sl, entry + (tp1_lock_r * risk))
                                else:
                                    current_sl = min(current_sl, entry - (tp1_lock_r * risk))
                        
                        # Check TP2 hit
                        if tp1_hit and not tp2_hit:
                            if (is_buy and bar_high >= tp2) or (not is_buy and bar_low <= tp2):
                                tp2_hit = True
                                trade_pnl_r += tp_r_multiples[1] * tp_sizes[1]  # Partial profit
                        
                        # Check TP3 hit (final target)
                        if tp2_hit:
                            if (is_buy and bar_high >= tp3) or (not is_buy and bar_low <= tp3):
                                trade_pnl_r += tp_r_multiples[2] * tp_sizes[2]  # Final partial
                                hit_result = 'TP3'
                                break
                        
                        # Apply R-based trailing after breakeven (matching mt5_trader.py)
                        if breakeven_set and bool(getattr(settings, 'MT5_TRAILING_STOP', True)):
                            trail_r = trail_phase3_r if tp2_hit else trail_phase2_r if tp1_hit else trail_phase1_r
                            trailing_distance = trail_r * risk
                            if is_buy:
                                proposed_sl = max_favorable_price - trailing_distance
                                if proposed_sl > current_sl:
                                    current_sl = proposed_sl
                            else:
                                proposed_sl = max_favorable_price + trailing_distance
                                if proposed_sl < current_sl:
                                    current_sl = proposed_sl
                    
                    # Terminal reason and economic win are different dimensions.
                    # TP/SL/expired are mutually exclusive terminal event counts.
                    if hit_result == 'TP3':
                        tp_hits += 1
                    elif hit_result in ('SL', 'SL_BE'):
                        sl_hits += 1
                        if hit_result == 'SL_BE':
                            remaining_size = 1.0 - tp_sizes[0] - (tp_sizes[1] if tp2_hit else 0)
                            exit_r = (current_sl - entry) / risk if is_buy else (entry - current_sl) / risk
                            trade_pnl_r += exit_r * remaining_size
                    else:
                        realistic_expired += 1
                        final_pos = min(pos + max_hold_bars, len(df) - 1)
                        final_price = df['close'].iloc[final_pos]
                        remaining_size = 1.0 - (tp_sizes[0] if tp1_hit else 0) - (tp_sizes[1] if tp2_hit else 0)
                        exit_r = (final_price - entry) / risk if is_buy else (entry - final_price) / risk
                        trade_pnl_r += exit_r * remaining_size
                    
                    # ===== Apply realistic broker cost (spread + slippage) =====
                    cost_price = cost_pips_total * pip_val
                    cost_r = (cost_price / risk) if risk > 0 else 0.0
                    trade_pnl_r -= cost_r
                    cost_applied_trades += 1
                    cost_total_r += cost_r

                    # Integer Bernoulli counts AFTER costs, including expiry.
                    realistic_wins += int(trade_pnl_r > 0)
                    realistic_losses += int(trade_pnl_r < 0)
                    total_pnl_r += trade_pnl_r
                    executed_trade_count += 1
                    trade_log.append({
                        'pos': int(pos),
                        'pnl_r': float(trade_pnl_r),
                        'is_win': bool(trade_pnl_r > 0),
                    })
                        
                except Exception as e:
                    logger.debug(f"Backtest simulation error at {idx}: {e}")
                    simulation_errors += 1
                    continue
            
            # Calculate realistic metrics
            total_simulated = executed_trade_count  # includes zero-net breakevens
            realistic_win_rate = float(realistic_wins / total_simulated) if total_simulated > 0 else 0
            
            # Also calculate old metrics for comparison
            correct_trades = (tradeable_preds == tradeable_actual).sum()
            trading_accuracy = float(correct_trades / total_signals)
            
            # Win rate using old method (for reference)
            wins = 0
            losses = 0
            for pred, actual in zip(tradeable_preds, tradeable_actual):
                if pred == actual:
                    wins += 1
                elif pred == 2 and actual == 0:
                    losses += 1
                elif pred == 0 and actual == 2:
                    losses += 1
                else:
                    wins += 0.5
                    losses += 0.5
            
            win_rate = float(wins / total_signals) if total_signals > 0 else 0
            avg_trade_confidence = float(tradeable_proba.mean())
            
            buy_signals = int((tradeable_preds == 2).sum())
            sell_signals = int((tradeable_preds == 0).sum())
            buy_wins = int(((tradeable_preds == 2) & (tradeable_actual == 2)).sum())
            sell_wins = int(((tradeable_preds == 0) & (tradeable_actual == 0)).sum())
            
            # Count actually executed trades (after filters) - integer count of completed sims
            # NOTE: previously this used int(realistic_wins + realistic_losses) which could
            # exceed total_signals due to fractional partial-win accounting (e.g. 0.5 + 0.7).
            executed_trades = executed_trade_count
            # Cap at total_signals as a defensive sanity bound
            if executed_trades > total_signals:
                executed_trades = total_signals

            # Wilson 95% lower bound on the realistic win rate (conservative estimate
            # for small samples; e.g. 2 wins out of 2 -> ~34% lower bound, not 100%).
            wilson_wr = _wilson_lower_bound(realistic_wins, total_simulated) if total_simulated > 0 else 0.0

            # ===== Frozen-model subwindow stability (NOT walk-forward) =====
            # Split completed trades into N chronological windows and compute
            # WR per window. Reject "lucky single-regime" wins by checking
            # that the most-recent window doesn't collapse vs overall.
            wf_windows = max(2, int(getattr(settings, 'BACKTEST_WALK_FORWARD_WINDOWS', 3)))
            walk_forward = {
                'windows': wf_windows,
                'window_wrs': [],
                'window_trades': [],
                'window_pnl_r': [],
                'recent_window_wr': None,
                'recent_window_trades': 0,
                'wr_min': None,
                'wr_max': None,
                'wr_consistency': None,  # 1.0 = identical across windows; 0 = max divergence
            }
            if trade_log:
                # Sort by chronological position (already in order, but defensive)
                sorted_trades = sorted(trade_log, key=lambda t: t['pos'])
                n = len(sorted_trades)
                if n >= wf_windows:
                    chunk_size = max(1, n // wf_windows)
                    for w in range(wf_windows):
                        start = w * chunk_size
                        end = (w + 1) * chunk_size if w < wf_windows - 1 else n
                        chunk = sorted_trades[start:end]
                        if not chunk:
                            continue
                        chunk_wins = sum(1 for t in chunk if t['is_win'])
                        chunk_wr = chunk_wins / len(chunk)
                        chunk_pnl = sum(t['pnl_r'] for t in chunk)
                        walk_forward['window_wrs'].append(round(chunk_wr, 4))
                        walk_forward['window_trades'].append(len(chunk))
                        walk_forward['window_pnl_r'].append(round(chunk_pnl, 3))
                    if walk_forward['window_wrs']:
                        walk_forward['recent_window_wr'] = walk_forward['window_wrs'][-1]
                        walk_forward['recent_window_trades'] = walk_forward['window_trades'][-1]
                        walk_forward['wr_min'] = min(walk_forward['window_wrs'])
                        walk_forward['wr_max'] = max(walk_forward['window_wrs'])
                        spread_wr = walk_forward['wr_max'] - walk_forward['wr_min']
                        walk_forward['wr_consistency'] = round(max(0.0, 1.0 - spread_wr), 3)

            trading_simulation = {
                'total_signals': total_signals,
                'signals_skipped': int(len(preds) - total_signals),
                'filtered_by_adx': filtered_by_adx,
                'filtered_by_trend': filtered_by_trend,
                'filtered_by_mtf': filtered_by_mtf,
                'filtered_by_rsi': filtered_by_rsi,
                'filtered_by_bb': filtered_by_bb,
                'filtered_by_confidence_cap': filtered_by_confidence_cap,
                'executed_trades': executed_trades,
                'min_confidence_used': min_confidence,
                'max_confidence_used': max_confidence,
                'live_signal_rules_matched': False,
                'sl_tp_source': 'SignalGenerator._calculate_sl_tp' if live_sl_tp_calculator else 'fallback',
                'timeframe': timeframe,
                'max_hold_bars': max_hold_bars,
                'strategy_mode': strategy_mode,
                'tp_r_multiples': tp_r_multiples,
                'trailing_pips': base_trailing_pips,
                'tp1_lock_r': tp1_lock_r,
                'trail_phase1_r': trail_phase1_r,
                'trail_phase2_r': trail_phase2_r,
                'trail_phase3_r': trail_phase3_r,
                
                # Cost model used (transparency)
                'spread_pips': spread_pips,
                'slippage_pips': slippage_pips,
                
                # Old metrics (direction only)
                'trading_accuracy': trading_accuracy,
                'win_rate': win_rate,
                
                # Realistic SL/TP + trailing simulation
                'realistic_win_rate': realistic_win_rate,
                'realistic_wins': realistic_wins,
                'realistic_losses': realistic_losses,
                'wilson_lower_wr': round(float(wilson_wr), 4),
                'sufficient_sample': bool(executed_trades >= int(getattr(settings, 'MIN_BACKTEST_TRADES', 20))),
                'tp_hits': tp_hits,
                'sl_hits': sl_hits,
                'expired_trades': realistic_expired,
                'total_pnl_r': round(float(total_pnl_r), 2),
                'avg_pnl_r': round(float(total_pnl_r / executed_trades), 3) if executed_trades > 0 else 0,

                # Walk-forward stability metrics
                'walk_forward': walk_forward,

                'avg_confidence': avg_trade_confidence,
                'buy_signals': buy_signals,
                'buy_wins': buy_wins,
                'buy_accuracy': float(buy_wins / buy_signals) if buy_signals > 0 else 0,
                'sell_signals': sell_signals,
                'sell_wins': sell_wins,
                'sell_accuracy': float(sell_wins / sell_signals) if sell_signals > 0 else 0,
            }
        else:
            trading_simulation = {
                'total_signals': 0,
                'signals_skipped': len(preds),
                'filtered_by_adx': 0,
                'filtered_by_trend': 0,
                'filtered_by_mtf': 0,
                'filtered_by_rsi': 0,
                'filtered_by_bb': 0,
                'filtered_by_confidence_cap': filtered_by_confidence_cap,
                'executed_trades': 0,
                'min_confidence_used': min_confidence,
                'max_confidence_used': max_confidence,
                'live_signal_rules_matched': False,
                'sl_tp_source': 'SignalGenerator._calculate_sl_tp' if live_sl_tp_calculator else 'fallback',
                'timeframe': timeframe,
                'max_hold_bars': 0,
                'strategy_mode': strategy_mode,
                'tp_r_multiples': tp_r_multiples,
                'trailing_pips': base_trailing_pips,
                'tp1_lock_r': tp1_lock_r,
                'trail_phase1_r': trail_phase1_r,
                'trail_phase2_r': trail_phase2_r,
                'trail_phase3_r': trail_phase3_r,
                'spread_pips': spread_pips,
                'slippage_pips': slippage_pips,
                'trading_accuracy': 0,
                'win_rate': 0,
                'realistic_win_rate': 0,
                'realistic_wins': 0,
                'realistic_losses': 0,
                'wilson_lower_wr': 0,
                'sufficient_sample': False,
                'tp_hits': 0,
                'sl_hits': 0,
                'expired_trades': 0,
                'total_pnl_r': 0,
                'avg_pnl_r': 0,
                'walk_forward': {
                    'windows': int(getattr(settings, 'BACKTEST_WALK_FORWARD_WINDOWS', 3)),
                    'window_wrs': [],
                    'window_trades': [],
                    'window_pnl_r': [],
                    'recent_window_wr': None,
                    'recent_window_trades': 0,
                    'wr_min': None,
                    'wr_max': None,
                    'wr_consistency': None,
                },
                'avg_confidence': 0,
                'buy_signals': 0,
                'buy_wins': 0,
                'buy_accuracy': 0,
                'sell_signals': 0,
                'sell_wins': 0,
                'sell_accuracy': 0,
            }
        
        trading_simulation.update({
            'metrics_schema_version': 2,
            'win_rate_definition': 'directional_label_half_credit_before_quality_filters',
            'directional_win_rate': trading_simulation['win_rate'],
            'directional_signal_count': total_signals,
            'realistic_win_rate_definition': 'net_positive_completed_trades / executed_trades',
            'economic_win_rate': trading_simulation['realistic_win_rate'],
            'filtered_by_volatility': filtered_by_volatility,
            'breakeven_trades': sum(t['pnl_r'] == 0 for t in trade_log),
            'outcome_definitions': {
                'tp_hits': 'terminal TP3 exit only',
                'sl_hits': 'terminal stop exit, including profitable partial/trailing stops',
                'expired_trades': 'terminal time exit, marked to final observed close',
                'realistic_wins': 'integer completed trades with net PnL > 0 after costs',
                'realistic_losses': 'integer completed trades with net PnL < 0 after costs',
            },
            'unmatched_live_gates': ['session_news_spread',
                'portfolio_exposure_and_execution_limits', 'live_confidence_adjustments',
                'tick_path_and_fill_execution', 'volume_dependent_partial_exits',
                'early_breakeven_and_broker_stop_constraints', 'wall_clock_and_weekend_exits',
                'dynamic_safety_and_post_target_confidence']
                + (['quality_filters_disabled'] if disable_filters else [])
                + (['explicit_confidence_override'] if confidence_override else []),
            'mtf_vote_pool': ['H1', 'H4', 'D1'],
            'mtf_history_available': [tf for tf, data in mtf_frames.items() if data is not None],
            'mtf_min_agreement': mtf_min_agreement,
            'mtf_clock_convention': 'naive_UTC_or_aware_converted_UTC; broker_open_plus_TF_duration <= source_bar_close',
        })

        # Compatibility key only: these windows are descriptive, correlated
        # trade chunks from one frozen model, not independent refit evaluations.
        trading_simulation['walk_forward'].update({
            'method': 'frozen_model_subwindow_replay',
            'is_walk_forward': False,
            'refit_count': 0,
            'independent_windows': False,
            'evaluation_scope': 'untouched_holdout' if evaluation_verified else 'in_sample',
        })

        # Confidence analysis
        correct_mask = preds == y_test_mapped
        confidence_analysis = {}
        for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
            high_conf_mask = max_proba >= threshold
            if high_conf_mask.sum() > 0:
                high_conf_accuracy = correct_mask[high_conf_mask].mean()
                confidence_analysis[f">={int(threshold*100)}%"] = {
                    'count': int(high_conf_mask.sum()),
                    'accuracy': float(high_conf_accuracy),
                    'percent_of_total': float(high_conf_mask.sum() / len(preds) * 100)
                }
        
        # Store results
        first_blockers = {
            'non_directional': int((~is_buy_or_sell).sum()),
            'confidence_min': int((is_buy_or_sell & ~is_high_confidence).sum()),
            'confidence_max': filtered_by_confidence_cap,
            'adx': filtered_by_adx, 'trend': filtered_by_trend,
            'volatility': filtered_by_volatility,
            'mtf': filtered_by_mtf, 'rsi': filtered_by_rsi, 'bb': filtered_by_bb,
            'market_admission': filtered_by_market_admission,
            'simulation_error': simulation_errors,
            'incomplete_horizon': incomplete_horizon,
        }
        for name, stage in funnel_stages.items():
            stage['rejected'] = first_blockers[name]
            stage['passed'] = stage['evaluated'] - stage['rejected']
            stage['not_evaluated'] = stage['reached'] - stage['evaluated']
        evaluation_funnel = {
            'schema_version': 1,
            'scope': 'recorded_frozen_model_replay',
            'prediction_rows': len(preds),
            'directional_rows': int(is_buy_or_sell.sum()),
            'confidence_eligible_rows': total_signals,
            'completed_trades': executed_trade_count,
            'first_blocker_counts': first_blockers,
            'first_blocker_definition': 'first rejecting replay gate per prediction; exceptions are simulation_error',
            'stages': funnel_stages,
            'adx_fallback_evaluations': adx_fallback_evaluations,
            'not_evaluated_definition': 'reached but disabled, unavailable, or evaluation did not complete; never counted as passed',
            'cost': {'is_gate': False, 'applied_trades': cost_applied_trades,
                     'total_r': _sanitize_float(float(cost_total_r)) if cost_applied_trades else None},
            'unmatched_live_gates': trading_simulation['unmatched_live_gates'],
        }
        self.backtest_results = {
            'evaluation_funnel': evaluation_funnel,
            'evaluation_scope': 'untouched_holdout' if evaluation_verified else 'in_sample',
            'evaluation_verified': bool(evaluation_verified),
            'evaluation_first_bar': X_test.index[0].isoformat() if len(X_test) and hasattr(X_test.index[0], 'isoformat') else None,
            'evaluation_last_bar': X_test.index[-1].isoformat() if len(X_test) and hasattr(X_test.index[-1], 'isoformat') else None,
            'evaluation_protocol': {
                'execution_contract': execution_contract,
                'qualification_eligible': not (disable_filters or confidence_override) and bool(live_sl_tp_calculator),
                'metrics_schema_version': 2, 'label_horizon_bars': int(n_bars),
                'signal_policy': {
                    'version': 1,
                    'confidence_definition': 'predicted_class_probability',
                    'confidence_min': float(min_confidence),
                    'confidence_max': max_confidence,
                    'confidence_override': confidence_override,
                    'static_monitor_floor': policy_minimum,
                    'volatility_ratio_filter': not disable_filters,
                    'volatility_ratio_max': 1.8 if pair and any(
                        token in pair.upper() for token in ('XAU', 'XAG', 'JPY')) else 2.0,
                    'trailing_enabled': bool(getattr(settings, 'MT5_TRAILING_STOP', True)),
                    'tp1_lock_r': tp1_lock_r,
                    'trail_r': [trail_phase1_r, trail_phase2_r, trail_phase3_r],
                    'exit_model': 'fractional_OHLC_not_broker_volume_or_tick_replay',
                    'max_hold_bars': max_hold_bars,
                },
                'quality_filters_disabled': bool(disable_filters),
                'only_trade_trending': bool(only_trade_trending),
                'require_trend_alignment': bool(require_trend_alignment),
                'enable_mtf_confluence': bool(enable_mtf_confluence),
                'mtf_min_agreement': mtf_min_agreement,
                'next_bar_open': bool(getattr(settings, 'BACKTEST_USE_NEXT_BAR_OPEN', True)),
                'source_data_sha256': hashlib.sha256(pd.util.hash_pandas_object(
                    df[[c for c in ('open', 'high', 'low', 'close', 'volume') if c in df]],
                    index=True).values.tobytes()).hexdigest(),
            },
            'test_samples': len(X_test),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'per_class': per_class,
            'confidence_analysis': confidence_analysis,
            'trading_simulation': trading_simulation,
            'tested_at': datetime.now().isoformat()
        }
        
        # Log with realistic metrics (more important than theoretical accuracy)
        realistic_wr = trading_simulation.get('realistic_win_rate', 0)
        tp_h = trading_simulation.get('tp_hits', 0)
        sl_h = trading_simulation.get('sl_hits', 0)
        exp = trading_simulation.get('expired_trades', 0)
        total_executed = tp_h + sl_h + exp
        
        filtered_adx = trading_simulation.get('filtered_by_adx', 0)
        filtered_trend = trading_simulation.get('filtered_by_trend', 0)
        filtered_mtf = trading_simulation.get('filtered_by_mtf', 0)
        executed = trading_simulation.get('executed_trades', 0)
        
        # Show N/A win rate when no trades executed
        win_rate_str = f"{realistic_wr:.1%}" if total_executed > 0 else "N/A"
        pnl_r = trading_simulation.get('total_pnl_r', 0)
        avg_r = trading_simulation.get('avg_pnl_r', 0)
        wilson = trading_simulation.get('wilson_lower_wr', 0)
        wf = trading_simulation.get('walk_forward', {}) or {}
        wf_str = ""
        if wf.get('window_wrs'):
            wrs = wf['window_wrs']
            wf_str = f", replay_windows=[{','.join(f'{w:.0%}' for w in wrs)}] (consistency={wf.get('wr_consistency')})"
        sample_warn = "" if trading_simulation.get('sufficient_sample') else f" ⚠ small sample (Wilson WR={wilson:.1%})"
        
        logger.info(f"Backtest complete for {timeframe} [{strategy_mode}]: "
                   f"Signals={trading_simulation['total_signals']}, "
                   f"Filtered(ADX:{filtered_adx}, Trend:{filtered_trend}, MTF:{filtered_mtf}), "
                   f"Executed={executed}, "
                   f"Win Rate={win_rate_str}{sample_warn} "
                   f"(TP:{tp_h}, SL:{sl_h}, Expired:{exp}), "
                   f"P&L={pnl_r:+.1f}R (avg {avg_r:+.3f}R/trade){wf_str}")
        
        return self.backtest_results
    
    def get_reliability_score(self) -> Dict[str, Any]:
        """
        Calculate overall model reliability score
        
        Returns:
            Reliability assessment with recommendations
        """
        # Get training metrics if available
        metrics = {}
        if self.metrics:
            metrics = self.metrics.get('ensemble', {})
            if not metrics:
                metrics = list(self.metrics.values())[0] if self.metrics else {}
        
        cv_accuracy = metrics.get('cv_accuracy', metrics.get('train_accuracy', 0))
        f1 = metrics.get('f1', 0)
        precision = metrics.get('precision', 0)
        
        # If we have backtest results, use them as primary metrics
        bt_accuracy = 0
        if self.backtest_results:
            bt_accuracy = self.backtest_results.get('accuracy', 0)
            bt_f1 = self.backtest_results.get('f1', 0)
            bt_precision = self.backtest_results.get('precision', 0)
            
            # If no training metrics, use backtest results for display
            if not self.metrics:
                cv_accuracy = bt_accuracy
                f1 = bt_f1
                precision = bt_precision
            
            # Calculate score based on backtest (0-1 values -> 0-100 score)
            # Formula: weighted average * 100
            score = (bt_accuracy * 0.40 + bt_f1 * 0.35 + bt_precision * 0.25) * 100
        elif self.metrics:
            # Calculate score from training metrics only
            score = (cv_accuracy * 0.40 + f1 * 0.35 + precision * 0.25) * 100
        else:
            # No metrics at all
            return {
                'score': 0,
                'rating': 'Unknown',
                'message': 'No metrics available. Run backtest or retrain the model.',
                'cv_accuracy': None,
                'f1_score': None,
                'precision': None,
                'backtest_accuracy': None,
                'recommendations': ['Run backtest to evaluate model performance', 'Or retrain the model to generate metrics']
            }
        
        # Determine rating
        if score >= 85:
            rating = 'Excellent'
            message = 'Model shows strong predictive capability. Consider using signals with confidence >= 75%.'
        elif score >= 70:
            rating = 'Good'
            message = 'Model performs reasonably well. Use signals with confidence >= 80% for safer trades.'
        elif score >= 55:
            rating = 'Fair'
            message = 'Model has moderate accuracy. Only consider signals with very high confidence (>= 85%).'
        else:
            rating = 'Poor'
            message = 'Model needs improvement. Consider retraining with more data or adjusting parameters.'
        
        recommendations = []
        if cv_accuracy < 0.55:
            recommendations.append('Accuracy is low. Consider using more training data.')
        if f1 < 0.5:
            recommendations.append('F1 score indicates class imbalance issues. Check data distribution.')
        if not self.backtest_results:
            recommendations.append('Run backtesting to validate out-of-sample performance.')
        if self.needs_retraining():
            recommendations.append('Model is outdated. Consider retraining with fresh data.')
        
        # Get trading simulation metrics if available
        trading_sim = self.backtest_results.get('trading_simulation', {}) if self.backtest_results else {}
        
        # Get realistic win rate from SL/TP simulation (most accurate metric!)
        realistic_wr = trading_sim.get('realistic_win_rate', 0) if trading_sim else 0
        
        # If realistic win rate is available, use it to adjust overall score
        if realistic_wr > 0:
            # Realistic win rate is the TRUE performance metric
            # Weight: 60% realistic, 40% ML accuracy
            adjusted_score = (realistic_wr * 60) + (score * 0.4)
            score = adjusted_score
            
            # Adjust message based on realistic performance
            if realistic_wr >= 0.55:
                message += f' Realistic trading simulation shows {realistic_wr*100:.1f}% win rate.'
            elif realistic_wr >= 0.45:
                message += f' Caution: Realistic win rate is {realistic_wr*100:.1f}% (near breakeven).'
            else:
                message = f'⚠️ WARNING: Realistic backtest shows only {realistic_wr*100:.1f}% win rate. Model may not be profitable!'
                rating = 'Poor'
        
        # Sanitize all float values to prevent JSON serialization errors with NaN/Inf
        # When backtest exists, report 0 as 0 (not None) - None means "no backtest data"
        has_backtest = bool(self.backtest_results)
        has_trading_sim = bool(trading_sim)
        
        return {
            'score': _sanitize_float(round(score, 1), 0),
            'rating': rating,
            'message': message,
            'cv_accuracy': _sanitize_float(round(cv_accuracy * 100, 1) if cv_accuracy else None),
            'f1_score': _sanitize_float(round(f1 * 100, 1) if f1 else None),
            'precision': _sanitize_float(round(precision * 100, 1) if precision else None),
            'backtest_accuracy': _sanitize_float(round(self.backtest_results.get('accuracy', 0) * 100, 1) if has_backtest else None),
            # Trading simulation results (mimics real signal generation)
            'trading_accuracy': _sanitize_float(round(trading_sim.get('trading_accuracy', 0) * 100, 1) if has_trading_sim else None),
            'win_rate': _sanitize_float(round(trading_sim.get('win_rate', 0) * 100, 1) if has_trading_sim else None),
            # REALISTIC metrics from SL/TP simulation (MOST IMPORTANT!)
            # Use has_trading_sim (not realistic_wr truthiness) to distinguish "0%" from "no data"
            'realistic_win_rate': _sanitize_float(round(realistic_wr * 100, 1)) if has_trading_sim else None,
            'tp_hits': trading_sim.get('tp_hits', 0) if has_trading_sim else None,
            'sl_hits': trading_sim.get('sl_hits', 0) if has_trading_sim else None,
            'expired_trades': trading_sim.get('expired_trades', 0) if has_trading_sim else None,
            # total_trades = actual executed trades (TP + SL + Expired), NOT total_signals
            'total_trades': trading_sim.get('executed_trades', trading_sim.get('tp_hits', 0) + trading_sim.get('sl_hits', 0) + trading_sim.get('expired_trades', 0)) if has_trading_sim else None,
            'total_signals': trading_sim.get('total_signals', 0) if has_trading_sim else None,  # Original signals before filters
            'recommendations': recommendations
        }


from collections import OrderedDict

# Global trainers cache (LRU cache to prevent memory bloat on low spec PCs)
MAX_CACHED_MODELS = 10
_trainers: OrderedDict[str, EnsembleTrainer] = OrderedDict()

def get_trainer(pair: str, timeframe: str, force_reload: bool = False) -> EnsembleTrainer:
    """Get or create trainer for pair/timeframe
    
    Args:
        pair: Trading pair
        timeframe: Timeframe
        force_reload: If True, reload from file even if cached (to get latest backtest results)
    """
    key = f"{pair}_{timeframe}"
    
    if force_reload or key not in _trainers:
        trainer = EnsembleTrainer()
        # Load from file (includes latest backtest_results)
        trainer.load(pair, timeframe)
        _trainers[key] = trainer
    else:
        # Move to end to mark as recently used
        _trainers.move_to_end(key)
        
    # Evict oldest if cache is too large (saves RAM)
    while len(_trainers) > MAX_CACHED_MODELS:
        _trainers.popitem(last=False)
        
    return _trainers[key]


def train_model(df: pd.DataFrame, pair: str, timeframe: str) -> Dict[str, Any]:
    """Fit an isolated candidate; install/cache only after holdout and policy approval."""
    
    # Check if shutdown is in progress
    if not is_training_allowed():
        logger.warning(f"🛑 Training blocked for {pair} {timeframe} - interpreter shutting down")
        return {'error': 'Training blocked during shutdown', 'status': 'blocked'}
    
    # Acquire lock for this specific model to prevent concurrent training
    model_lock = get_model_lock(pair, timeframe)
    
    # Try to acquire lock (non-blocking)
    if not model_lock.acquire(blocking=False):
        logger.warning(f"⏳ Training already in progress for {pair} {timeframe} - skipping")
        return {'error': 'Training already in progress', 'status': 'skipped'}
    
    try:
        logger.info(f"🔒 Acquired lock for training {pair} {timeframe}")
        mark_training_started(pair, timeframe)
        
        trainer = EnsembleTrainer()
        if not df.index.is_monotonic_increasing or not df.index.is_unique or len(df) < 500:
            return {'error': 'Training requires 500+ uniquely ordered bars for untouched holdout'}
        split = int(len(df) * 0.8)
        base_horizon, _ = trainer._get_timeframe_params(timeframe)
        horizon = trainer._get_adaptive_n_bars(df.iloc[:split], timeframe, base_horizon)
        # Purge targets that could otherwise reach into the held-out population.
        fit_frame = df.iloc[:split - horizon].copy()
        trainer._holdout_boundary = df.index[split]
        result = trainer.train(fit_frame, pair, timeframe, n_bars=horizon)
        result['promotion'] = {'promoted': False, 'reason': 'not_evaluated'}
        
        if 'error' not in result:
            # Auto-backtest after training - MANDATORY
            # Check again if shutdown is in progress
            if not is_training_allowed():
                logger.warning(f"🛑 Skipping backtest for {pair} {timeframe} - interpreter shutting down")
                return result
                
            try:
                logger.info(f"🔍 Running auto-backtest for {pair} {timeframe}...")
                backtest_results = trainer.backtest(df, test_size=0.2, timeframe=timeframe, pair=pair)
                if 'error' in backtest_results:
                    # Never let a partial/failed evaluation retain stale approval.
                    backtest_results = {**backtest_results, 'evaluation_verified': False}
                    result['backtest_error'] = str(backtest_results['error'])
                    result['error'] = result['backtest_error']
                
                # Store backtest results
                trainer.backtest_results = backtest_results
                result['backtest_results'] = backtest_results
                
                # Get trading simulation summary
                trading_sim = backtest_results.get('trading_simulation', {})
                result['trading_accuracy'] = trading_sim.get('trading_accuracy', 0)
                # Use realistic_win_rate (actual TP/SL hits), not prediction accuracy
                result['trading_win_rate'] = trading_sim.get('realistic_win_rate', 0)
                # total_trades = actual executed (TP + SL + Expired), NOT total_signals
                result['total_trades'] = trading_sim.get('executed_trades', 0)
                result['total_signals'] = trading_sim.get('total_signals', 0)
                
                # Preserve a cloud-exportable artifact without touching the active
                # model. Keep its basename for the cloud ZIP consumer's policy gate.
                candidate_path = MODELS_DIR / '.candidates' / f"{pair}_{timeframe}.joblib"
                save_result = trainer.save(pair, timeframe, model_path=candidate_path)
                if not save_result or not save_result.get('success'):
                    result['save_error'] = (save_result or {}).get('error', 'Failed to save candidate')
                    result['error'] = result['save_error']
                    result['promotion'] = {'promoted': False, 'reason': 'candidate_save_failed'}
                    return result
                result['candidate_path'] = str(candidate_path)

                # Lazy import avoids coupling trainer module initialization to the
                # downloader. Local and cloud installs must use the same policy.
                from download_cloud_models import _should_promote_model
                from app.config import get_settings as get_promotion_settings
                # The shared helper has legacy fallback defaults on config errors;
                # local installation must fail closed rather than enable promotion.
                policy_settings = get_promotion_settings()
                float(getattr(policy_settings, 'MODEL_PROMOTION_MIN_SCORE_DELTA', -5.0))
                active_path = MODELS_DIR / f"{pair}_{timeframe}.joblib"
                promote, record = _should_promote_model(candidate_path, active_path)
                result['promotion'] = record
                if not promote:
                    logger.info(f"Candidate retained without installation: {record['reason']}")
                    return result
                if not is_training_allowed():
                    result['promotion'] = {'promoted': False, 'reason': 'shutdown'}
                    return result

                # Same-filesystem atomic replacement: failures retain the incumbent.
                candidate_path.replace(active_path)
                result['model_path'] = str(active_path)

                # Cache changes only after the approved artifact is installed.
                key = f"{pair}_{timeframe}"
                _trainers[key] = trainer
                _trainers.move_to_end(key)
                
                # Enforce LRU cache limit
                while len(_trainers) > MAX_CACHED_MODELS:
                    _trainers.popitem(last=False)
                
                # Show realistic metrics - win rate N/A when 0 trades
                win_rate_str = f"{result['trading_win_rate']:.1%}" if result['total_trades'] > 0 else "N/A"
                logger.info(f"✅ Auto-backtest complete for {pair} {timeframe}: "
                           f"Signals={result['total_signals']}, Trades={result['total_trades']}, "
                           f"Win Rate={win_rate_str}")
            except Exception as e:
                logger.error(f"❌ Auto-backtest FAILED for {pair} {timeframe}: {e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                result['backtest_error'] = str(e)
                result['error'] = str(e)
                result['promotion'] = {'promoted': False, 'reason': 'evaluation_or_promotion_failed'}
        else:
            logger.error(f"❌ Training FAILED for {pair} {timeframe}: {result.get('error')}")
        
        return result
    finally:
        mark_training_finished(pair, timeframe)
        model_lock.release()
        logger.info(f"🔓 Released lock for {pair} {timeframe}")


def check_model_needs_retraining(pair: str, timeframe: str, max_age_hours: int = 6) -> bool:
    """Check if a specific model needs retraining"""
    trainer = get_trainer(pair, timeframe)
    return trainer.needs_retraining(max_age_hours)


def get_outdated_models(max_age_hours: int = 6) -> list:
    """Get list of models that need retraining, sorted by age (oldest first)"""
    from ..config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    
    outdated = []
    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            trainer = get_trainer(pair, timeframe)
            if trainer.needs_retraining(max_age_hours):
                age = trainer.get_model_age_hours()
                outdated.append({
                    'pair': pair,
                    'timeframe': timeframe,
                    'age_hours': age if age != float('inf') else None,
                    'trained_at': trainer.trained_at
                })
    
    # Sort by age (oldest first) - prioritize most outdated models
    # Models with no age (None) get sorted last (they're new/missing, not outdated)
    outdated.sort(key=lambda x: (x['age_hours'] is None, -(x['age_hours'] or 0)))
    
    return outdated


def get_all_models_info() -> list:
    """Get info about all trained models"""
    from ..config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    import os
    
    models_info = []
    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            model_path = MODELS_DIR / f"{pair}_{timeframe}.joblib"
            
            info = {
                'pair': pair,
                'timeframe': timeframe,
                'exists': model_path.exists(),
                'trained_at': None,
                'age_hours': None,
                'file_size_kb': None,
                'models_count': 0
            }
            
            if model_path.exists():
                # Get file info
                stat = os.stat(model_path)
                info['file_size_kb'] = round(stat.st_size / 1024, 1)
                
                # Get trainer info
                trainer = get_trainer(pair, timeframe)
                if trainer.trained_at:
                    info['trained_at'] = (trainer.trained_at.isoformat()
                                          if isinstance(trainer.trained_at, datetime) else None)
                    age = trainer.get_model_age_hours()
                    info['age_hours'] = round(age, 1) if np.isfinite(age) else None
                    info['models_count'] = len([k for k in trainer.models.keys() if k != 'ensemble'])
            
            models_info.append(info)
    
    return models_info


def retrain_all_models(force_all: bool = False, max_age_hours: int = 6) -> Dict[str, Any]:
    """
    Retrain all models that need retraining.
    
    Args:
        force_all: If True, retrain all models regardless of age
        max_age_hours: Maximum age in hours before a model is considered outdated
        
    Returns:
        Dictionary with results
    """
    from ..config import TRADING_PAIRS, SIGNAL_TIMEFRAMES
    from ..data.fetcher import DataFetcher
    
    # Check if shutdown is in progress
    if not is_training_allowed():
        logger.warning("🛑 Retrain blocked - interpreter shutting down")
        return {'error': 'Shutdown in progress', 'retrained': 0, 'failed': 0, 'skipped': 0}
    
    logger.info(f"🔄 Starting model retraining (force_all={force_all})")
    
    results = {
        'total_models': 0,
        'retrained': 0,
        'failed': 0,
        'skipped': 0,
        'details': []
    }
    
    fetcher = DataFetcher()
    
    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            # Check shutdown on each iteration
            if not is_training_allowed():
                logger.warning("🛑 Stopping retrain loop - shutdown in progress")
                break
                
            results['total_models'] += 1
            
            try:
                trainer = get_trainer(pair, timeframe)
                
                # Check if retraining is needed
                if not force_all and not trainer.needs_retraining(max_age_hours):
                    results['skipped'] += 1
                    continue
                
                logger.info(f"📊 Retraining {pair} {timeframe}...")
                
                # Fetch data
                from ..config import get_lookback_bars
                df = fetcher.fetch_ohlcv(pair, timeframe, limit=get_lookback_bars(timeframe))
                
                if df is None or len(df) < 200:
                    logger.warning(f"⚠️ Insufficient data for {pair} {timeframe}")
                    results['failed'] += 1
                    results['details'].append({
                        'pair': pair,
                        'timeframe': timeframe,
                        'status': 'failed',
                        'error': 'Insufficient data'
                    })
                    continue
                
                # Train model
                train_result = train_model(df, pair, timeframe)
                
                # Handle blocked/skipped status
                if train_result.get('status') in ['blocked', 'skipped']:
                    results['skipped'] += 1
                    continue
                
                if train_result.get('status') == 'success' or 'error' not in train_result:
                    results['retrained'] += 1
                    results['details'].append({
                        'pair': pair,
                        'timeframe': timeframe,
                        'status': 'success',
                        'accuracy': train_result.get('accuracy', 0)
                    })
                    logger.info(f"✅ {pair} {timeframe} retrained successfully")
                else:
                    results['failed'] += 1
                    results['details'].append({
                        'pair': pair,
                        'timeframe': timeframe,
                        'status': 'failed',
                        'error': train_result.get('error', 'Unknown error')
                    })
                    
            except Exception as e:
                logger.error(f"❌ Failed to retrain {pair} {timeframe}: {e}")
                results['failed'] += 1
                results['details'].append({
                    'pair': pair,
                    'timeframe': timeframe,
                    'status': 'failed',
                    'error': str(e)
                })
    
    logger.info(f"✅ Retraining complete: {results['retrained']} retrained, {results['failed']} failed, {results['skipped']} skipped")
    
    return results
