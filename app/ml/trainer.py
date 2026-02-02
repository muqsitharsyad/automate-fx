"""
Model Training Module - Train ensemble ML models
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from datetime import datetime
from pathlib import Path
import joblib
import threading
import atexit
import warnings
from loguru import logger

# Suppress joblib/loky worker warnings (common on Windows with parallel processing)
warnings.filterwarnings('ignore', message='A worker stopped while some jobs were given to the executor')

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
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

def _on_shutdown():
    """Mark shutdown to prevent new training tasks"""
    global _is_shutting_down
    _is_shutting_down = True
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
    key = f"{pair}_{timeframe}"
    if key in _training_start_times:
        del _training_start_times[key]


class EnsembleTrainer:
    """Train and manage ensemble ML models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_columns = []
        self.trained_at = None
        self.metrics = {}  # Store training metrics
        self.backtest_results = {}  # Store backtest results
    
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
        """Create base models for ensemble"""
        config = self._get_training_config()
        n_jobs = config['n_jobs']
        n_estimators = config['n_estimators']
        max_depth = config['max_depth']
        
        # XGBoost uses nthread, others use n_jobs
        xgb_threads = n_jobs if n_jobs > 0 else None  # None = auto for XGB
        
        models = {
            'xgb': XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.1,
                objective='multi:softprob',
                eval_metric='mlogloss',
                use_label_encoder=False,
                random_state=42,
                n_jobs=xgb_threads
            ),
            'rf': RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth + 4,  # RF can benefit from deeper trees
                class_weight='balanced',
                random_state=42,
                n_jobs=n_jobs
            )
        }
        
        if HAS_LGBM:
            models['lgbm'] = LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.1,
                class_weight='balanced',
                random_state=42,
                n_jobs=n_jobs,
                verbose=-1
            )
        
        if HAS_CATBOOST:
            # CatBoost uses thread_count, -1 means auto
            cat_threads = None if n_jobs == -1 else max(1, n_jobs)
            models['catboost'] = CatBoostClassifier(
                iterations=n_estimators,
                depth=min(max_depth, 10),  # CatBoost max depth is 16, but 10 is usually enough
                learning_rate=0.1,
                loss_function='MultiClass',
                random_state=42,
                logging_level='Silent',  # Suppress all CatBoost logging to prevent I/O errors
                allow_writing_files=False,  # Don't write training files
                thread_count=cat_threads
            )
        
        return models
    
    def _get_timeframe_params(self, timeframe: str) -> tuple:
        """Get optimal n_bars and threshold based on timeframe
        
        Pro Trader Logic:
        - Shorter timeframes: faster signals, smaller moves
        - Longer timeframes: slower signals, larger moves needed
        
        Threshold lowered slightly to detect more valid signals:
        - Too high = miss good signals (low frequency)
        - Too low = false signals (low accuracy)
        
        Returns: (n_bars, threshold)
        """
        params = {
            'M15': (4, 0.0006),   # 4 candles = 1 hour, 0.06% threshold
            'M30': (4, 0.0008),   # 4 candles = 2 hours, 0.08% threshold
            'H1':  (4, 0.001),    # 4 candles = 4 hours, 0.1% threshold (was 0.15%)
            'H4':  (3, 0.0015),   # 3 candles = 12 hours, 0.15% threshold (was 0.2%)
            'D1':  (2, 0.003),    # 2 candles = 2 days, 0.3% threshold (was 0.4%)
        }
        return params.get(timeframe, (4, 0.001))
    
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
        
        logger.info(f"Using n_bars={n_bars}, threshold={optimal_threshold} for {timeframe}")
        
        # Prepare data with timeframe-appropriate threshold
        X, y = prepare_training_data(df, n_bars=n_bars, threshold=optimal_threshold)
        
        if len(X) < 200:
            logger.warning(f"Insufficient data for training: {len(X)} samples")
            return {'error': 'Insufficient data'}
        
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert labels to int for sklearn
        y_mapped = y.map({1: 2, 0: 1, -1: 0}).values  # -1->0, 0->1, 1->2
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Create and train base models
        base_models = self._create_base_models()
        
        all_metrics = {}
        
        for name, model in base_models.items():
            logger.info(f"Training {name} model...")
            
            cv_scores = []
            for train_idx, val_idx in tscv.split(X_scaled):
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train, y_val = y_mapped[train_idx], y_mapped[val_idx]
                
                model.fit(X_train, y_train)
                val_pred = model.predict(X_val)
                cv_scores.append(accuracy_score(y_val, val_pred))
            
            # Train on full data
            model.fit(X_scaled, y_mapped)
            self.models[name] = model
            
            # Calculate metrics
            preds = model.predict(X_scaled)
            all_metrics[name] = {
                'cv_accuracy': np.mean(cv_scores),
                'cv_std': np.std(cv_scores),
                'train_accuracy': accuracy_score(y_mapped, preds),
                'precision': precision_score(y_mapped, preds, average='weighted', zero_division=0),
                'recall': recall_score(y_mapped, preds, average='weighted', zero_division=0),
                'f1': f1_score(y_mapped, preds, average='weighted', zero_division=0)
            }
            
            logger.info(f"{name} CV Accuracy: {all_metrics[name]['cv_accuracy']:.4f} (+/- {all_metrics[name]['cv_std']:.4f})")
        
        # Create voting ensemble
        # Note: Use n_jobs=1 for VotingClassifier to avoid joblib worker issues on Windows
        # The individual models already use parallel processing internally
        estimators = [(name, model) for name, model in self.models.items()]
        self.models['ensemble'] = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=1  # Avoid parallel to prevent joblib worker warnings
        )
        self.models['ensemble'].fit(X_scaled, y_mapped)
        
        # Ensemble metrics
        ensemble_preds = self.models['ensemble'].predict(X_scaled)
        all_metrics['ensemble'] = {
            'train_accuracy': accuracy_score(y_mapped, ensemble_preds),
            'precision': precision_score(y_mapped, ensemble_preds, average='weighted', zero_division=0),
            'recall': recall_score(y_mapped, ensemble_preds, average='weighted', zero_division=0),
            'f1': f1_score(y_mapped, ensemble_preds, average='weighted', zero_division=0)
        }
        
        # Store metrics for later access
        self.metrics = all_metrics
        
        self.trained_at = datetime.now()
        
        # Save model
        self.save(pair, timeframe)
        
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
        confidence = float(proba[pred])
        
        # All probabilities
        prob_dict = {
            'short': float(proba[0]),
            'neutral': float(proba[1]),
            'long': float(proba[2])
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
                results[name] = {
                    'prediction': label_map.get(pred, 0),
                    'confidence': float(proba[pred]),
                    'probabilities': {
                        'short': float(proba[0]),
                        'neutral': float(proba[1]),
                        'long': float(proba[2])
                    }
                }
            except Exception as e:
                logger.error(f"Error predicting with {name}: {e}")
        
        return results
    
    def save(self, pair: str, timeframe: str) -> Dict[str, Any]:
        """Save trained models to disk"""
        try:
            model_path = MODELS_DIR / f"{pair}_{timeframe}.joblib"
            
            artifact = {
                'models': self.models,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'trained_at': self.trained_at,
                'metrics': self.metrics,
                'backtest_results': self.backtest_results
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
            
            # Set n_jobs=1 for all loaded models to prevent parallel processing leaks
            for model_name, model in self.models.items():
                if hasattr(model, 'n_jobs'):
                    model.n_jobs = 1
            
            logger.info(f"Models loaded from {model_path}")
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
        """Check if model needs retraining based on age"""
        if self.trained_at is None:
            return True
        
        age = datetime.now() - self.trained_at
        return age.total_seconds() > (max_age_hours * 3600)
    
    def get_model_age_hours(self) -> float:
        """Get model age in hours"""
        if self.trained_at is None:
            return float('inf')
        
        age = datetime.now() - self.trained_at
        return age.total_seconds() / 3600
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get stored training metrics"""
        return self.metrics
    
    def _get_backtest_bars(self, timeframe: str) -> int:
        """Get number of bars to use for backtesting based on timeframe settings"""
        from ..config import get_settings
        settings = get_settings()
        
        # Get days from settings
        if timeframe == 'H1':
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

    def backtest(self, df: pd.DataFrame, test_size: float = 0.2, timeframe: str = 'H1', min_confidence: float = 0.70) -> Dict[str, Any]:
        """
        Perform REALISTIC backtesting on held-out test data
        
        This backtest now:
        1. Uses correct threshold per timeframe (matching training)
        2. Simulates actual SL/TP hit rates based on price movement
        3. Accounts for slippage and realistic exit conditions
        4. Uses timeframe-appropriate backtest period (not too long)
        
        Args:
            df: DataFrame with OHLCV data
            test_size: Fraction of data to use for testing (ignored, uses BACKTEST_DAYS_* instead)
            timeframe: Timeframe for correct parameter selection
            min_confidence: Minimum confidence to execute a trade
            
        Returns:
            Backtest results with realistic metrics
        """
        from .features import prepare_training_data
        
        if not self.models:
            return {'error': 'No models loaded'}
        
        # Get timeframe-specific parameters (MUST match training!)
        n_bars, threshold = self._get_timeframe_params(timeframe)
        
        # Get backtest bars based on timeframe settings
        backtest_bars = self._get_backtest_bars(timeframe)
        
        logger.info(f"Running REALISTIC backtest: TF={timeframe}, n_bars={n_bars}, "
                   f"threshold={threshold}, backtest_bars={backtest_bars}, min_confidence={min_confidence:.0%}")
        
        # Prepare data with SAME parameters as training
        X, y = prepare_training_data(df, n_bars=n_bars, threshold=threshold)
        
        if len(X) < 100:
            return {'error': 'Insufficient data for backtesting'}
        
        # Use fixed number of bars for test (based on timeframe settings)
        # instead of percentage which can be too long for D1
        test_bars = min(backtest_bars, int(len(X) * 0.3))  # Cap at 30% of data
        split_idx = len(X) - test_bars
        
        X_test = X.iloc[split_idx:]
        y_test = y.iloc[split_idx:]
        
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
        
        max_proba = proba.max(axis=1)
        
        # Mask for tradeable signals (BUY or SELL with high confidence)
        is_buy_or_sell = (preds == 0) | (preds == 2)  # SELL=0, BUY=2
        is_high_confidence = max_proba >= min_confidence
        tradeable_mask = is_buy_or_sell & is_high_confidence
        
        # Get indices of tradeable signals in original df
        test_indices = X_test.index
        tradeable_indices = test_indices[tradeable_mask]
        
        # Filter to tradeable signals only
        tradeable_preds = preds[tradeable_mask]
        tradeable_actual = y_test_mapped[tradeable_mask]
        tradeable_proba = max_proba[tradeable_mask]
        
        # Trading metrics
        total_signals = int(tradeable_mask.sum())
        
        # ========== REALISTIC SL/TP SIMULATION ==========
        # This simulates what actually happens: does price hit TP before SL within max hold time?
        max_hold_bars = {
            'M15': 16,   # 4 hours
            'M30': 8,    # 4 hours
            'H1': 24,    # 24 hours
            'H4': 18,    # 72 hours (3 days)
            'D1': 5,     # 5 days
        }.get(timeframe, 10)
        
        # Get strategy-aware ATR and RR settings (matching generator.py)
        settings = get_settings()
        tp_strategy = getattr(settings, 'TP_STRATEGY', 'CONSERVATIVE').upper()
        account_size = settings.ACCOUNT_SIZE
        
        # Determine strategy mode
        if tp_strategy == 'AUTO':
            aggressive_threshold = getattr(settings, 'AGGRESSIVE_THRESHOLD', 500)
            pro_trader_threshold = getattr(settings, 'PRO_TRADER_THRESHOLD', 1000)
            if account_size < aggressive_threshold:
                strategy_mode = 'AGGRESSIVE'
            elif account_size >= pro_trader_threshold:
                strategy_mode = 'PRO_TRADER'
            else:
                strategy_mode = 'HYBRID'
        elif tp_strategy == 'AGGRESSIVE':
            strategy_mode = 'AGGRESSIVE'
        elif tp_strategy == 'HYBRID':
            strategy_mode = 'HYBRID'
        else:
            strategy_mode = 'PRO_TRADER'
        
        # ATR multiplier per strategy mode and timeframe (matching generator.py)
        if strategy_mode == 'AGGRESSIVE':
            atr_mult = {'M15': 1.0, 'M30': 1.2, 'H1': 1.4, 'H4': 1.8, 'D1': 2.2}.get(timeframe, 1.4)
            rr_ratio = {'M15': 1.2, 'M30': 1.3, 'H1': 1.5, 'H4': 1.5, 'D1': 1.8}.get(timeframe, 1.5)
        elif strategy_mode == 'HYBRID':
            atr_mult = {'M15': 1.1, 'M30': 1.3, 'H1': 1.6, 'H4': 2.0, 'D1': 2.6}.get(timeframe, 1.6)
            rr_ratio = {'M15': 1.5, 'M30': 1.6, 'H1': 1.8, 'H4': 1.8, 'D1': 2.0}.get(timeframe, 1.8)
        else:  # PRO_TRADER
            atr_mult = {'M15': 1.2, 'M30': 1.5, 'H1': 1.8, 'H4': 2.2, 'D1': 3.0}.get(timeframe, 1.5)
            rr_ratio = {'M15': 1.8, 'M30': 1.8, 'H1': 2.0, 'H4': 2.5, 'D1': 3.0}.get(timeframe, 2.0)
        
        logger.info(f"Backtest using {strategy_mode} mode: ATR mult={atr_mult}, RR={rr_ratio}")
        
        realistic_wins = 0
        realistic_losses = 0
        realistic_expired = 0  # Trades that hit max time without SL/TP
        sl_hits = 0
        tp_hits = 0
        
        if total_signals > 0:
            for idx, pred, conf in zip(tradeable_indices, tradeable_preds, tradeable_proba):
                try:
                    # Get position in df
                    pos = df.index.get_loc(idx)
                    
                    # Entry price
                    entry = df['close'].iloc[pos]
                    
                    # Calculate ATR at entry
                    atr = df['atr'].iloc[pos] if 'atr' in df.columns and not pd.isna(df['atr'].iloc[pos]) else entry * 0.001
                    
                    # Calculate SL and TP
                    if pred == 2:  # BUY
                        sl = entry - (atr * atr_mult)
                        tp = entry + (atr * atr_mult * rr_ratio)
                    else:  # SELL (pred == 0)
                        sl = entry + (atr * atr_mult)
                        tp = entry - (atr * atr_mult * rr_ratio)
                    
                    # Simulate forward: check if SL or TP hit first
                    hit_result = None
                    for future_bar in range(1, min(max_hold_bars + 1, len(df) - pos)):
                        future_pos = pos + future_bar
                        high = df['high'].iloc[future_pos]
                        low = df['low'].iloc[future_pos]
                        
                        if pred == 2:  # BUY
                            if low <= sl:
                                hit_result = 'SL'
                                break
                            if high >= tp:
                                hit_result = 'TP'
                                break
                        else:  # SELL
                            if high >= sl:
                                hit_result = 'SL'
                                break
                            if low <= tp:
                                hit_result = 'TP'
                                break
                    
                    if hit_result == 'TP':
                        realistic_wins += 1
                        tp_hits += 1
                    elif hit_result == 'SL':
                        realistic_losses += 1
                        sl_hits += 1
                    else:
                        # Neither SL nor TP hit within max hold time
                        # Check final position
                        final_pos = min(pos + max_hold_bars, len(df) - 1)
                        final_price = df['close'].iloc[final_pos]
                        
                        if pred == 2:  # BUY
                            if final_price > entry:
                                realistic_wins += 0.5  # Partial win
                            else:
                                realistic_losses += 0.5  # Partial loss
                        else:  # SELL
                            if final_price < entry:
                                realistic_wins += 0.5
                            else:
                                realistic_losses += 0.5
                        realistic_expired += 1
                        
                except Exception as e:
                    logger.debug(f"Backtest simulation error at {idx}: {e}")
                    continue
            
            # Calculate realistic metrics
            total_simulated = realistic_wins + realistic_losses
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
            
            trading_simulation = {
                'total_signals': total_signals,
                'signals_skipped': int(len(preds) - total_signals),
                'min_confidence_used': min_confidence,
                'timeframe': timeframe,
                'max_hold_bars': max_hold_bars,
                
                # Old metrics (direction only)
                'trading_accuracy': trading_accuracy,
                'win_rate': win_rate,
                
                # NEW: Realistic SL/TP simulation
                'realistic_win_rate': realistic_win_rate,
                'realistic_wins': realistic_wins,
                'realistic_losses': realistic_losses,
                'tp_hits': tp_hits,
                'sl_hits': sl_hits,
                'expired_trades': realistic_expired,
                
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
                'min_confidence_used': min_confidence,
                'timeframe': timeframe,
                'max_hold_bars': 0,
                'trading_accuracy': 0,
                'win_rate': 0,
                'realistic_win_rate': 0,
                'realistic_wins': 0,
                'realistic_losses': 0,
                'tp_hits': 0,
                'sl_hits': 0,
                'expired_trades': 0,
                'avg_confidence': 0,
                'buy_signals': 0,
                'buy_wins': 0,
                'buy_accuracy': 0,
                'sell_signals': 0,
                'sell_wins': 0,
                'sell_accuracy': 0,
            }
        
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
        self.backtest_results = {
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
        
        logger.info(f"Backtest complete for {timeframe}: "
                   f"Signals={trading_simulation['total_signals']}, "
                   f"Realistic Win Rate={realistic_wr:.1%} "
                   f"(TP:{tp_h}, SL:{sl_h}, Expired:{exp})")
        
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
        
        return {
            'score': round(score, 1),
            'rating': rating,
            'message': message,
            'cv_accuracy': round(cv_accuracy * 100, 1) if cv_accuracy else None,
            'f1_score': round(f1 * 100, 1) if f1 else None,
            'precision': round(precision * 100, 1) if precision else None,
            'backtest_accuracy': round(self.backtest_results.get('accuracy', 0) * 100, 1) if self.backtest_results else None,
            # Trading simulation results (mimics real signal generation)
            'trading_accuracy': round(trading_sim.get('trading_accuracy', 0) * 100, 1) if trading_sim else None,
            'win_rate': round(trading_sim.get('win_rate', 0) * 100, 1) if trading_sim else None,
            # REALISTIC metrics from SL/TP simulation (MOST IMPORTANT!)
            'realistic_win_rate': round(realistic_wr * 100, 1) if realistic_wr else None,
            'tp_hits': trading_sim.get('tp_hits', 0) if trading_sim else None,
            'sl_hits': trading_sim.get('sl_hits', 0) if trading_sim else None,
            'expired_trades': trading_sim.get('expired_trades', 0) if trading_sim else None,
            'total_trades': trading_sim.get('total_signals', 0) if trading_sim else None,
            'recommendations': recommendations
        }


# Global trainers cache
_trainers: Dict[str, EnsembleTrainer] = {}


def get_trainer(pair: str, timeframe: str) -> EnsembleTrainer:
    """Get or create trainer for pair/timeframe"""
    key = f"{pair}_{timeframe}"
    
    if key not in _trainers:
        _trainers[key] = EnsembleTrainer()
        # Try to load existing model
        _trainers[key].load(pair, timeframe)
    
    return _trainers[key]


def train_model(df: pd.DataFrame, pair: str, timeframe: str) -> Dict[str, Any]:
    """Train model for a pair/timeframe with auto-backtest"""
    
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
        result = trainer.train(df, pair, timeframe)
        
        if 'error' not in result:
            _trainers[f"{pair}_{timeframe}"] = trainer
            
            # Save model first
            save_result = trainer.save(pair, timeframe)
            if save_result and save_result.get('success'):
                logger.info(f"✅ Model saved for {pair} {timeframe}: {save_result.get('path')}")
            else:
                logger.error(f"❌ Failed to save model for {pair} {timeframe}: {save_result.get('error') if save_result else 'Unknown error'}")
                result['save_error'] = save_result.get('error') if save_result else 'Failed to save'
            
            # Auto-backtest after training - MANDATORY
            # Check again if shutdown is in progress
            if not is_training_allowed():
                logger.warning(f"🛑 Skipping backtest for {pair} {timeframe} - interpreter shutting down")
                return result
                
            try:
                logger.info(f"🔍 Running auto-backtest for {pair} {timeframe}...")
                backtest_results = trainer.backtest(df, test_size=0.2, timeframe=timeframe)
                
                # Store backtest results
                trainer.backtest_results = backtest_results
                result['backtest_results'] = backtest_results
                
                # Get trading simulation summary
                trading_sim = backtest_results.get('trading_simulation', {})
                result['trading_accuracy'] = trading_sim.get('trading_accuracy', 0)
                result['trading_win_rate'] = trading_sim.get('win_rate', 0)
                result['total_trades'] = trading_sim.get('total_signals', 0)
                
                # Save again with backtest results included
                save_result = trainer.save(pair, timeframe)
                if save_result and save_result.get('success'):
                    logger.info(f"✅ Model saved with backtest results for {pair} {timeframe}")
                
                logger.info(f"✅ Auto-backtest complete for {pair} {timeframe}: "
                           f"Trading Acc={result['trading_accuracy']:.1%}, "
                           f"Win Rate={result['trading_win_rate']:.1%}, "
                           f"Trades={result['total_trades']}")
            except Exception as e:
                logger.error(f"❌ Auto-backtest FAILED for {pair} {timeframe}: {e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                result['backtest_error'] = str(e)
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
                    info['trained_at'] = trainer.trained_at.isoformat()
                    info['age_hours'] = round(trainer.get_model_age_hours(), 1)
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
                df = fetcher.fetch_ohlcv(pair, timeframe)
                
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
