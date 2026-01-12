"""
Model Training Module - Train ensemble ML models
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from datetime import datetime
from pathlib import Path
import joblib
from loguru import logger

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

from .features import create_features, create_labels, prepare_training_data
from ..config import MODELS_DIR


class EnsembleTrainer:
    """Train and manage ensemble ML models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_columns = []
        self.trained_at = None
        self.metrics = {}  # Store training metrics
        self.backtest_results = {}  # Store backtest results
    
    def _create_base_models(self) -> Dict[str, Any]:
        """Create base models for ensemble"""
        models = {
            'xgb': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                objective='multi:softprob',
                eval_metric='mlogloss',
                use_label_encoder=False,
                random_state=42,
                n_jobs=1  # Single job to prevent memory leak
            ),
            'rf': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=1  # Single job to prevent memory leak
            )
        }
        
        if HAS_LGBM:
            models['lgbm'] = LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                class_weight='balanced',
                random_state=42,
                n_jobs=1,  # Single job to prevent memory leak
                verbose=-1
            )
        
        if HAS_CATBOOST:
            models['catboost'] = CatBoostClassifier(
                iterations=100,
                depth=6,
                learning_rate=0.1,
                loss_function='MultiClass',
                random_state=42,
                verbose=False,
                thread_count=1  # Single thread to prevent memory leak
            )
        
        return models
    
    def train(self, df: pd.DataFrame, pair: str, timeframe: str, n_bars: int = 4) -> Dict[str, Any]:
        """
        Train ensemble models
        
        Args:
            df: DataFrame with OHLCV data
            pair: Trading pair symbol
            timeframe: Timeframe string
            n_bars: Bars to look ahead for labels
            
        Returns:
            Training results with metrics
        """
        logger.info(f"Training models for {pair} {timeframe}")
        
        # Prepare data
        X, y = prepare_training_data(df, n_bars=n_bars, threshold=0.001)
        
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
        estimators = [(name, model) for name, model in self.models.items()]
        self.models['ensemble'] = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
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
    
    def backtest(self, df: pd.DataFrame, test_size: float = 0.2, n_bars: int = 4, min_confidence: float = 0.75) -> Dict[str, Any]:
        """
        Perform backtesting on held-out test data - simulates actual trading conditions
        
        This backtest mirrors the real signal generation logic:
        - Only BUY/SELL signals with confidence >= min_confidence are counted as trades
        - HOLD signals and low confidence predictions are skipped (no trade)
        
        Args:
            df: DataFrame with OHLCV data
            test_size: Fraction of data to use for testing (most recent)
            n_bars: Bars to look ahead for labels
            min_confidence: Minimum confidence to execute a trade (same as MIN_CONFIDENCE in config)
            
        Returns:
            Backtest results with various metrics
        """
        from .features import prepare_training_data
        
        if not self.models:
            return {'error': 'No models loaded'}
        
        logger.info(f"Running backtest with min_confidence={min_confidence:.0%}...")
        
        # Prepare data
        X, y = prepare_training_data(df, n_bars=n_bars, threshold=0.001)
        
        if len(X) < 100:
            return {'error': 'Insufficient data for backtesting'}
        
        # Split into train and test (time-based)
        split_idx = int(len(X) * (1 - test_size))
        X_test = X.iloc[split_idx:]
        y_test = y.iloc[split_idx:]
        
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
        
        # Filter to tradeable signals only
        tradeable_preds = preds[tradeable_mask]
        tradeable_actual = y_test_mapped[tradeable_mask]
        tradeable_proba = max_proba[tradeable_mask]
        
        # Trading metrics
        total_signals = int(tradeable_mask.sum())
        
        if total_signals > 0:
            # For trading accuracy, we only care if direction was correct
            # Correct if: predicted SELL and actual was SELL, or predicted BUY and actual was BUY
            correct_trades = (tradeable_preds == tradeable_actual).sum()
            trading_accuracy = float(correct_trades / total_signals)
            
            # Win rate: trades that went in predicted direction
            # Also count partial wins (predicted BUY, got HOLD but not SELL)
            wins = 0
            losses = 0
            for pred, actual in zip(tradeable_preds, tradeable_actual):
                if pred == actual:
                    wins += 1
                elif pred == 2 and actual == 0:  # Predicted BUY, got SELL
                    losses += 1
                elif pred == 0 and actual == 2:  # Predicted SELL, got BUY
                    losses += 1
                else:  # Predicted BUY/SELL, got HOLD - partial (count as 0.5)
                    wins += 0.5
                    losses += 0.5
            
            win_rate = float(wins / total_signals) if total_signals > 0 else 0
            
            # Average confidence of trades
            avg_trade_confidence = float(tradeable_proba.mean())
            
            # Breakdown by direction
            buy_signals = int((tradeable_preds == 2).sum())
            sell_signals = int((tradeable_preds == 0).sum())
            buy_wins = int(((tradeable_preds == 2) & (tradeable_actual == 2)).sum())
            sell_wins = int(((tradeable_preds == 0) & (tradeable_actual == 0)).sum())
            
            trading_simulation = {
                'total_signals': total_signals,
                'signals_skipped': int(len(preds) - total_signals),
                'min_confidence_used': min_confidence,
                'trading_accuracy': trading_accuracy,
                'win_rate': win_rate,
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
                'trading_accuracy': 0,
                'win_rate': 0,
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
            'trading_simulation': trading_simulation,  # NEW: Simulated trading results
            'tested_at': datetime.now().isoformat()
        }
        
        logger.info(f"Backtest complete: Overall Accuracy={accuracy:.2%}, Trading Accuracy={trading_simulation['trading_accuracy']:.2%} ({trading_simulation['total_signals']} trades)")
        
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
        try:
            logger.info(f"🔍 Running auto-backtest for {pair} {timeframe}...")
            backtest_results = trainer.backtest(df, test_size=0.2)
            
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


def check_model_needs_retraining(pair: str, timeframe: str, max_age_hours: int = 6) -> bool:
    """Check if a specific model needs retraining"""
    trainer = get_trainer(pair, timeframe)
    return trainer.needs_retraining(max_age_hours)


def get_outdated_models(max_age_hours: int = 6) -> list:
    """Get list of models that need retraining"""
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
