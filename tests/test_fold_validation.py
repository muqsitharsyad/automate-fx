"""Offline row-level leakage checks; all training/artifacts remain isolated."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from app.ml import trainer as training


class TracedClassifier(ClassifierMixin, BaseEstimator):
    fits = []

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        self.fits.append((self, np.asarray(X)[:, 0].astype(int), np.asarray(y), sample_weight))
        return self

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


@pytest.fixture
def traced(monkeypatch):
    from app import config
    from sklearn import calibration
    selected, scaled, calibrated = [], [], []
    TracedClassifier.fits = []
    settings = SimpleNamespace(ENABLE_PROBABILITY_CALIBRATION=True,
                               CALIBRATION_HOLDOUT_FRACTION=0.2,
                               BALANCE_CLASS_SAMPLE_WEIGHT=True)
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    index = pd.date_range("2026-01-01", periods=600, freq="h")
    frame = pd.DataFrame({"close": np.arange(600)}, index=index)
    def prepare(df, **kw):
        rows = frame.index.get_indexer(df.index)[:-kw["n_bars"]]
        X = pd.DataFrame({"row": rows, "noise": rows ** 2}, index=index[rows])
        # Unequal frequency changes over time, so global weights are detectable.
        y = pd.Series(np.where(rows % 5 == 0, -1, np.where(rows % 3 == 0, 0, 1)), index=X.index)
        return X, y
    monkeypatch.setattr(training, "prepare_training_data", prepare)
    class Scaler:
        def fit_transform(self, X):
            scaled.append(tuple(X.index))
            return np.asarray(X)
        def transform(self, X):
            return np.asarray(X)
    monkeypatch.setattr(training, "StandardScaler", Scaler)
    def select(self, X, y, **kwargs):
        selected.append(tuple(X.index))
        return list(X.columns)
    monkeypatch.setattr(training.EnsembleTrainer, "_select_features", select)
    monkeypatch.setattr(training.EnsembleTrainer, "_create_base_models", lambda self: {"rf": TracedClassifier()})
    original = calibration.CalibratedClassifierCV.fit
    def fit_cal(self, X, y, **kw):
        calibrated.append(np.asarray(X)[:, 0].astype(int))
        return original(self, X, y, **kw)
    monkeypatch.setattr(calibration.CalibratedClassifierCV, "fit", fit_cal)
    trainer = training.EnsembleTrainer()
    orig_train = trainer.train
    trainer.train = lambda *args, **kwargs: orig_train(*args, **{**{'target_type': 'research_target'}, **kwargs})
    return SimpleNamespace(trainer=trainer, frame=frame, selected=selected, scaled=scaled,
                           calibrated=calibrated, settings=settings, prepare=prepare)


def test_fold_preprocessing_weights_and_estimators_are_training_only(traced):
    case = traced
    result = case.trainer.train(case.frame, "TEST", "D1", n_bars=7)
    assert "error" not in result
    fits = TracedClassifier.fits[:5]
    assert len(fits) == 5
    assert len({id(model) for model, *_ in fits}) == 5
    for (_, rows, y, weights), selected, scaled in zip(fits, case.selected[:5], case.scaled[:5]):
        assert tuple(case.frame.index[rows]) == selected == scaled
        classes, counts = np.unique(y, return_counts=True)
        expected = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
        np.testing.assert_allclose(weights, [expected[c] for c in y])
    assert case.calibrated, "calibration must actually run"
    cal_start = case.calibrated[0].min()
    for _, rows, y, weights in TracedClassifier.fits:
        assert rows.max() + 7 < cal_start
        classes, counts = np.unique(y, return_counts=True)
        expected = dict(zip(classes, len(y) / (len(classes) * counts)))
        np.testing.assert_allclose(weights, [expected[c] for c in y])
    assert case.trainer.training_provenance['calibration_status'] == 'applied'
    for rows in case.selected + case.scaled:
        assert rows[-1] < case.frame.index[cal_start - 7]


def test_actual_horizon_purges_each_fold(traced):
    case = traced
    case.settings.ENABLE_PROBABILITY_CALIBRATION = False
    case.trainer.train(case.frame, "TEST", "D1", n_bars=11)
    X, _ = case.prepare(case.frame, n_bars=11)
    folds = training.TimeSeriesSplit(n_splits=5, gap=11).split(X)
    for (_, rows, _, _), (train, validation) in zip(TracedClassifier.fits[:5], folds):
        np.testing.assert_array_equal(rows, train)
        assert rows.max() + 11 < validation.min()


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1), (-1,)])
def test_sparse_classes_are_explicit_and_finite(traced, monkeypatch, labels):
    case = traced
    original = case.prepare
    def sparse(df, **kw):
        X, _ = original(df, **kw)
        return X, pd.Series(np.resize(labels, len(X)), index=X.index)
    monkeypatch.setattr(training, "prepare_training_data", sparse)
    result = case.trainer.train(case.frame, "TEST", "D1", n_bars=7)
    if len(labels) == 1:
        assert "error" in result
        assert not case.trainer.models
    else:
        assert "error" not in result
        model = case.trainer.models["ensemble"]
        np.testing.assert_array_equal(model.classes_, [{-1: 0, 0: 1, 1: 2}[c] for c in labels])
        assert np.isfinite(model.predict_proba([[1, 1]])).all()


def test_outer_holdout_never_reaches_any_fitting_stage(traced, monkeypatch):
    case = traced
    # Stop orchestration before artifact writes or promotion policy.
    case.trainer.backtest = lambda *a, **kw: {"error": "boundary-only fixture"}
    case.trainer.save = lambda *a, **kw: {"success": False, "error": "no writes"}
    case.trainer._get_adaptive_n_bars = lambda *a: 7
    monkeypatch.setattr(training, "EnsembleTrainer", lambda: case.trainer)
    training.train_model(case.frame, "TEST", "D1")
    boundary = 480
    for _, rows, _, _ in TracedClassifier.fits:
        assert rows.max() + 7 < boundary
    assert case.calibrated
    assert case.calibrated[0].max() + 7 < boundary
    for rows in case.selected + case.scaled:
        assert max(rows) < case.frame.index[boundary]


def test_real_selector_does_not_mutate_final_scaler(monkeypatch):
    trainer = training.EnsembleTrainer()
    final_scaler = trainer.scaler
    X = pd.DataFrame(np.arange(60 * 51).reshape(60, 51), columns=[f'f{i}' for i in range(51)])
    fitted = []
    class LocalScaler:
        def fit_transform(self, data):
            fitted.append(tuple(data.index))
            return np.asarray(data)
    monkeypatch.setattr(training, 'StandardScaler', LocalScaler)
    monkeypatch.setattr(training, 'mutual_info_classif', lambda X, y, **kw: np.ones(51))
    monkeypatch.setattr(training, 'RandomForestClassifier', lambda **kw: SimpleNamespace(
        fit=lambda X, y: None, feature_importances_=np.ones(51)))
    assert len(trainer._select_features(X.iloc[:30], np.resize([0, 1, 2], 30))) == 50
    assert fitted == [tuple(range(30))]
    assert trainer.scaler is final_scaler
    assert not hasattr(final_scaler, 'mean_')


def test_calibration_failure_never_refits_on_reserved_rows(traced, monkeypatch):
    from sklearn.calibration import CalibratedClassifierCV
    def fail(*args, **kwargs):
        raise ValueError('isolated calibration failure')
    monkeypatch.setattr(CalibratedClassifierCV, 'fit', fail)
    case = traced
    result = case.trainer.train(case.frame, 'TEST', 'D1', n_bars=7)
    assert 'error' not in result
    provenance = case.trainer.training_provenance
    assert provenance['calibration_status'] == 'failed_raw_prefix_retained'
    fit_end = provenance['fit_samples']
    assert all(rows.max() < fit_end for _, rows, _, _ in TracedClassifier.fits)


@pytest.mark.parametrize('trade', [False, True])
def test_replay_windows_explicitly_disclaim_walk_forward(monkeypatch, trade):
    from app import config
    from app.ml import features
    from app.indicators import technical
    from app.signals.generator import signal_generator
    settings = SimpleNamespace(ACCOUNT_SIZE=1000, TP_STRATEGY='CONSERVATIVE', MAX_CONFIDENCE=1.0)
    monkeypatch.setattr(config, 'get_settings', lambda: settings)
    monkeypatch.setattr(training, 'get_settings', lambda: settings)
    index = pd.date_range('2026-01-01', periods=120, freq='h')
    frame = pd.DataFrame({'open': 100., 'close': 100., 'high': 100.1, 'low': 99.9}, index=index)
    X = pd.DataFrame({'row': np.arange(110)}, index=index[:110])
    horizons = []
    def prepare(*args, **kw):
        horizons.append(kw['n_bars'])
        return X, pd.Series(0, index=X.index)
    monkeypatch.setattr(features, 'prepare_training_data', prepare)
    monkeypatch.setattr(technical, 'compute_all_indicators', lambda df: {})
    monkeypatch.setattr(signal_generator, '_calculate_sl_tp', lambda *a: {
        'stop_loss': 99., 'tp_levels': [{'price': 101+i, 'r': 1+i, 'size': s} for i, s in enumerate([.4, .35, .25])]})
    trainer = training.EnsembleTrainer()
    trainer.feature_columns = ['row']
    trainer.scaler = SimpleNamespace(transform=lambda X: X)
    trainer.training_provenance = {'label_horizon_bars': 7}
    trainer.models = {'rf': SimpleNamespace(
        predict=lambda X: np.full(len(X), 2 if trade else 1),
        predict_proba=lambda X: np.tile([.05, .05, .9], (len(X), 1)))}
    result = trainer.backtest(frame, timeframe='D1', min_confidence=.7, disable_filters=True)
    wf = result['trading_simulation']['walk_forward']
    assert horizons == [7]
    assert wf['method'] == 'frozen_model_subwindow_replay'
    assert wf['is_walk_forward'] is False
    assert wf['refit_count'] == 0
    assert wf['independent_windows'] is False
    assert wf['evaluation_scope'] == 'in_sample'
    assert (result['trading_simulation']['executed_trades'] > 0) is trade
