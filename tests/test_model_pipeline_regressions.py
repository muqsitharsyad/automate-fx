"""Small, offline regression fixtures; never train or write production models."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.ml import trainer as training


def test_cloud_source_sync_includes_changed_labels_and_runtime_dependencies():
    from upload_mt5_training_data import REMOTE_SYNC_FILES
    assert {'app/ml/freshness.py', 'app/ml/evaluation.py', 'app/monitor/model_lifecycle.py'} <= set(REMOTE_SYNC_FILES)
    assert {"app/ml/features.py", "app/monitor/decisions.py", "app/trade_evidence.py",
            "app/ai_supervisor.py", "app/auto_tuner.py", "app/monitor/signal_postmortem.py",
            "app/trading/mt5_trader.py", "app/monitor/live_performance.py"} <= set(REMOTE_SYNC_FILES)
    assert "app/monitor/time_tracker.py" in REMOTE_SYNC_FILES
    assert {"app/monitor/shadow.py", "app/monitor/opportunities.py"} <= set(REMOTE_SYNC_FILES)
    assert "app/mode_policy.py" in REMOTE_SYNC_FILES


def test_training_reserves_purged_untouched_holdout_before_fitting(monkeypatch):
    from unittest.mock import Mock
    frame = pd.DataFrame({"close": np.arange(1000)}, index=pd.date_range("2026-01-01", periods=1000, freq="h"))
    fitted = []
    fake = SimpleNamespace(
        _get_timeframe_params=lambda tf: (5, 0.001),
        _get_adaptive_n_bars=lambda df, tf, n: 7,
        train=lambda df, pair, tf, **kw: fitted.append((df, kw)) or {},
        save=lambda *args, **kw: {"success": False, "error": "boundary-only fixture"},
        backtest=Mock(return_value={"trading_simulation": {}}),
    )
    monkeypatch.setattr(training, "EnsembleTrainer", lambda: fake)
    monkeypatch.setattr(training, "mark_training_started", lambda *args: None)
    monkeypatch.setattr(training, "mark_training_finished", lambda *args: None)
    monkeypatch.setattr(training, "_trainers", training.OrderedDict())
    training.train_model(frame, "TEST", "H1")
    assert len(fitted[0][0]) == 776
    assert fitted[0][1]["n_bars"] == 24
    assert fake._holdout_boundary == frame.index[800]
    assert fitted[0][0].index.max() < fake._holdout_boundary


def test_backtest_verifies_only_explicit_nonoverlapping_holdout(tiny_backtest):
    trainer, frame = tiny_backtest
    trainer._holdout_boundary = frame.index[80]
    trainer.training_provenance = {"data_last_bar": frame.index[70].isoformat(), "label_horizon_bars": 5}
    result = trainer.backtest(frame, timeframe="H1", min_confidence=0.7, disable_filters=True)
    assert result["evaluation_scope"] == "untouched_holdout"
    assert result["evaluation_verified"] is True
    assert result["evaluation_first_bar"] >= frame.index[80].isoformat()


@pytest.mark.parametrize("all_models", [False, True])
def test_sparse_class_confidence_uses_class_column(monkeypatch, all_models):
    model = SimpleNamespace(classes_=np.array([0, 2]),
                            predict_proba=lambda x: np.array([[0.1, 0.9]]),
                            predict=lambda x: np.array([2]))
    trainer = training.EnsembleTrainer()
    trainer.models = {"rf": model}
    trainer.feature_columns = ["x"]
    trainer.scaler = SimpleNamespace(transform=lambda x: x)
    monkeypatch.setattr(training, "create_features", lambda df: pd.DataFrame({"x": [1]}))
    if all_models:
        result = trainer.predict_with_all_models(pd.DataFrame())["rf"]
        assert result["confidence"] == pytest.approx(0.9)
        assert result["prediction"] == 1
    else:
        prediction, confidence, probabilities = trainer.predict(pd.DataFrame())
        assert prediction == 1
        assert confidence == pytest.approx(0.9)
        assert probabilities == {"short": 0.1, "neutral": 0.0, "long": 0.9}


@pytest.mark.parametrize("bias,minimum", [({"H1": 1, "H4": 1, "D1": -1}, 1),
                                         ({"H1": 1, "H4": 1, "D1": 0}, 2),
                                         ({"H1": 1, "H4": 0, "D1": 0}, 1)])
def test_mtf_requires_other_timeframes_minimum_and_strict_majority(bias, minimum):
    from app.signals.generator import SignalGenerator
    generator = SignalGenerator()
    generator.settings = SimpleNamespace(ENABLE_MTF_CONFLUENCE=True, MTF_MIN_AGREEMENT=minimum)
    generator._get_higher_timeframe_bias = lambda pair, timeframe: bias
    assert generator._check_mtf_confluence("EURUSD", "H1", 1)[0] is False


def test_mtf_accepts_sufficient_other_timeframe_majority():
    from app.signals.generator import SignalGenerator
    generator = SignalGenerator()
    generator.settings = SimpleNamespace(ENABLE_MTF_CONFLUENCE=True, MTF_MIN_AGREEMENT=2)
    generator._get_higher_timeframe_bias = lambda *args: {"H1": -1, "H4": 1, "D1": 1}
    assert generator._check_mtf_confluence("EURUSD", "H1", 1)[0] is True


@pytest.mark.parametrize("direction", [1, -1])
def test_label_cannot_resurrect_stopped_direction(monkeypatch, direction):
    from app.ml import features
    from app.indicators.technical import TechnicalIndicators
    df = pd.DataFrame({"close": [100, 100, 104], "high": [100, 102, 105],
                       "low": [100, 98, 103]})
    if direction == -1:
        df = pd.DataFrame({"close": 200 - df.close, "high": 200 - df.low,
                           "low": 200 - df.high})
    monkeypatch.setattr(features, "_get_spread_cost", lambda pair: 0)
    monkeypatch.setattr(features, "_get_label_sl_tp_params", lambda **kw: {"atr_mult": 1, "tp1_r": 1})
    monkeypatch.setattr(TechnicalIndicators, "atr", lambda self, df, n: pd.Series(1.0, index=df.index))
    assert features.create_labels(df, n_bars=2).iloc[0] == 0


def test_csv_default_honors_timeframe_lookback(monkeypatch, tmp_path):
    from app import config
    from app.data.fetcher import DataFetcher
    from app.ml.training_policy import export_training_policy
    df = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=720, freq="h"),
                       "open": 1, "high": 2, "low": 0.5, "close": 1, "volume": 1})
    df.to_csv(tmp_path / "EURUSD_H1.csv", index=False)
    export_training_policy(tmp_path)
    monkeypatch.setenv("CLOUD_TRAINING_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "get_lookback_bars", lambda tf: 650)
    monkeypatch.setattr(DataFetcher, "fetch_ohlcv", DataFetcher.fetch_ohlcv)
    import train_models_manual as manual
    assert manual.install_cloud_data_fetcher()
    fetcher = DataFetcher()
    result = fetcher.fetch_ohlcv("EURUSD", "H1")
    assert len(result) == 650
    assert result.attrs["data_source"] == "mt5_csv_export"
    assert len(fetcher.fetch_ohlcv("EURUSD", "H1", limit=600)) == 600


def test_retrain_requests_configured_lookback(monkeypatch):
    from app import config
    from app.data.fetcher import DataFetcher
    requested = []
    monkeypatch.setattr(config, "TRADING_PAIRS", ["EURUSD"])
    monkeypatch.setattr(config, "SIGNAL_TIMEFRAMES", ["D1"])
    monkeypatch.setattr(config, "get_lookback_bars", lambda tf: 1234)
    monkeypatch.setattr(training, "get_trainer", lambda *args: SimpleNamespace())
    monkeypatch.setattr(DataFetcher, "fetch_ohlcv", lambda self, pair, tf, **kw: requested.append(kw.get("limit")) or pd.DataFrame())
    training.retrain_all_models(force_all=True)
    assert requested == [1234]


def test_generation_diagnostic_preserves_block_reason_without_prediction(monkeypatch):
    from datetime import datetime, timezone
    from app.signals import generator as signals
    generator = signals.SignalGenerator()
    generator.settings = SimpleNamespace(MT5_AUTO_TRADE=True, MT5_ACCOUNT=123, MT5_SERVER="Broker-Demo",
                                         RETRAIN_INTERVAL_HOURS=30)
    generator._get_timeframe_params = lambda tf: {}
    generator._compute_market_health = lambda df: None
    frame = pd.DataFrame({"close": [1] * 110}, index=pd.date_range("2026-01-01", periods=110, freq="h"))
    frame.attrs.update(data_source="mt5", account_scope={"account_login": "123", "account_server": "Broker-Demo"})
    monkeypatch.setattr(signals.data_fetcher, "fetch_ohlcv", lambda *a, **kw: frame)
    monkeypatch.setattr(signals, "compute_all_indicators", lambda df: {})
    def forbidden(*args):
        pytest.fail("blocked model must never predict")
    monkeypatch.setattr(signals, "get_trainer", lambda *a: SimpleNamespace(
        models={"rf": True}, trained_at=datetime.now(timezone.utc), predict=forbidden,
        get_reliability_status=lambda: {"status": "blocked", "reason": "wf_recent_wr_below_min", "cv_accuracy": 0.6}))
    assert generator.generate_signal("EURUSD", "H1") is None
    diagnostic = generator.get_generation_diagnostic("EURUSD", "H1")
    assert diagnostic["stage"] == "model_reliability"
    assert diagnostic["reason"] == "wf_recent_wr_below_min"
    assert diagnostic["data_last_bar"] == frame.index[-1].isoformat()
    assert generator.get_generation_diagnostic("USDJPY", "H1")["reason"] == "generation_no_signal"
    monkeypatch.setattr(signals.data_fetcher, "fetch_ohlcv", lambda *a, **kw: frame.iloc[:0].copy())
    assert generator.generate_signal("EURUSD", "H1") is None
    assert generator.get_generation_diagnostic("EURUSD", "H1")["reason"] == "insufficient_data"
    assert generator.get_generation_diagnostic("EURUSD", "H1").get("data_last_bar") is None


@pytest.mark.parametrize("consumer", ["promotion", "pair_score"])
@pytest.mark.parametrize("simulation,expected", [({"executed_trades": 12}, 12),
                                                ({"executed_trades": 0, "total_trades": 99}, 0),
                                                ({"total_trades": 7}, None)])
def test_scoring_reads_current_executed_trade_schema(monkeypatch, tmp_path, consumer, simulation, expected):
    import joblib
    import download_cloud_models as promotion
    from app.monitor import pair_timeframe_score as scoring
    path = tmp_path / "EURUSD_H1.joblib"
    joblib.dump({"backtest_results": {"trading_simulation": simulation}}, path)
    monkeypatch.setattr(scoring, "MODELS_DIR", tmp_path)
    result = promotion._load_artifact_score(path) if consumer == "promotion" else scoring._model_score("EURUSD", "H1")
    assert result["trades"] == expected


@pytest.fixture
def tiny_backtest(monkeypatch):
    from app.ml import features
    from app.indicators import technical
    from app.signals.generator import signal_generator
    from app import config
    settings = SimpleNamespace(ACCOUNT_SIZE=1000, TP_STRATEGY="CONSERVATIVE", MIN_CONFIDENCE=.70, MAX_CONFIDENCE=1.0,
                               BACKTEST_USE_NEXT_BAR_OPEN=True)
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(training, "get_settings", lambda: settings)
    frame = pd.DataFrame({"open": 100.0, "close": 100.0, "high": 100.1, "low": 99.9},
                         index=pd.date_range("2026-01-01", periods=120, freq="h"))
    frame.iloc[78, frame.columns.get_loc("low")] = 98.0  # entry candle SL
    frame.iloc[79, frame.columns.get_loc("high")] = 105.0  # later winner if entry candle skipped
    x = pd.DataFrame({"x": np.arange(110)}, index=frame.index[:110])
    monkeypatch.setattr(features, "prepare_training_data", lambda *a, **kw: (x, pd.Series(0, index=x.index)))
    monkeypatch.setattr(technical, "compute_all_indicators", lambda df: {})
    monkeypatch.setattr(signal_generator, "_calculate_sl_tp", lambda *a: {
        "stop_loss": 99.0, "tp_levels": [{"price": 101+i, "r": 1+i, "size": s} for i, s in enumerate([0.4, 0.35, 0.25])]})
    trainer = training.EnsembleTrainer()
    trainer.feature_columns = ["x"]
    trainer.scaler = SimpleNamespace(transform=lambda x: x)
    def preds(x):
        return np.where(np.asarray(x)[:, 0] == 77, 2, 1)
    trainer.models = {"rf": SimpleNamespace(predict=preds, predict_proba=lambda x: np.tile([0.05, 0.05, 0.9], (len(x), 1)))}
    trainer._get_backtest_bars = lambda tf: 100
    return trainer, frame


def test_backtest_checks_next_open_entry_candle(tiny_backtest):
    trainer, frame = tiny_backtest
    result = trainer.backtest(frame, timeframe="H1", pair="EURUSD", min_confidence=0.7, disable_filters=True)
    assert result["trading_simulation"]["executed_trades"] == 1
    assert result["trading_simulation"]["sl_hits"] == 1
    assert result["trading_simulation"]["tp_hits"] == 0


def test_training_persists_source_and_last_bar_provenance(monkeypatch, tmp_path):
    import joblib
    from sklearn.dummy import DummyClassifier
    from app import config
    index = pd.date_range("2026-01-01", periods=180, freq="D")
    frame = pd.DataFrame({"open": 1, "high": 2, "low": 0.5, "close": 1}, index=index)
    frame.attrs["data_source"] = "mt5_csv_export"
    x = pd.DataFrame({"x": np.arange(180)}, index=index)
    y = pd.Series(np.tile([-1, 0, 1], 60), index=index)
    monkeypatch.setattr(training, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(training, "prepare_training_data", lambda *a, **kw: (x, y))
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(ENABLE_PROBABILITY_CALIBRATION=False))
    gaps = []
    splitter = training.TimeSeriesSplit
    def capture_splitter(**kwargs):
        gaps.append(kwargs["gap"])
        return splitter(**kwargs)
    monkeypatch.setattr(training, "TimeSeriesSplit", capture_splitter)
    trainer = training.EnsembleTrainer()
    monkeypatch.setattr(trainer, "_create_base_models", lambda: {"rf": DummyClassifier()})
    monkeypatch.setattr(trainer, "_select_features", lambda x, y, **kw: ["x"])
    trainer.train(frame, "EURUSD", "D1", n_bars=7, target_type="research_target")
    assert not (tmp_path / "EURUSD_D1.joblib").exists(), "fit alone cannot install an unevaluated model"
    assert trainer.save("EURUSD", "D1")["success"]
    artifact = joblib.load(tmp_path / "EURUSD_D1.joblib")
    assert artifact['trained_at'].utcoffset() is not None
    assert trainer.get_model_age_hours() < 1
    provenance = artifact["training_provenance"]
    assert provenance["data_source"] == "mt5_csv_export"
    assert provenance["data_last_bar"] == index[-1].isoformat()
    assert provenance["data_first_bar"] == index[0].isoformat()
    assert provenance["raw_rows"] == 180
    assert provenance["label_horizon_bars"] == 7
    reloaded = training.EnsembleTrainer()
    assert reloaded.load("EURUSD", "D1")
    assert reloaded.training_provenance == provenance
    assert gaps and min(gaps) >= 7, "purge cannot be shorter than actual adaptive/explicit label horizon"


def test_current_backtest_is_explicitly_not_independent(tiny_backtest):
    trainer, frame = tiny_backtest
    result = trainer.backtest(frame, timeframe="H1", min_confidence=0.7, disable_filters=True)
    assert result["evaluation_scope"] == "in_sample"
    assert result["evaluation_verified"] is False


@pytest.mark.parametrize("scope,verified", [(None, None), ("in_sample", False), ("untouched_holdout", False)])
@pytest.mark.parametrize("existing_present", [False, True])
def test_promotion_rejects_unverified_evaluation_even_without_incumbent(monkeypatch, tmp_path, scope, verified, existing_present):
    import joblib
    import download_cloud_models as promotion
    from app import config
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(ENABLE_MODEL_PROMOTION=True))
    candidate = tmp_path / "candidate.joblib"
    existing = tmp_path / "existing.joblib"
    bt = {"evaluation_scope": scope, "evaluation_verified": verified,
          "trading_simulation": {"executed_trades": 100, "realistic_win_rate": 0.99, "avg_pnl_r": 2}}
    joblib.dump({"backtest_results": bt}, candidate)
    if existing_present:
        joblib.dump({}, existing)
    allowed, record = promotion._should_promote_model(candidate, existing)
    assert allowed is False
    assert record["reason"] == "unverified_evaluation"


def test_disabled_promotion_does_not_install_even_verified_candidate(monkeypatch, tmp_path):
    import joblib
    import download_cloud_models as promotion
    from app import config
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(ENABLE_MODEL_PROMOTION=False))
    candidate = tmp_path / "candidate.joblib"
    existing = tmp_path / "existing.joblib"
    joblib.dump({"backtest_results": {"evaluation_scope": "untouched_holdout", "evaluation_verified": True,
                                     "trading_simulation": {"executed_trades": 100}}}, candidate)
    allowed, record = promotion._should_promote_model(candidate, existing)
    assert allowed is False
    assert record["reason"] == "promotion_disabled"


@pytest.fixture
def local_training_candidate(monkeypatch, tmp_path):
    import joblib
    from app import config
    frame = pd.DataFrame({"close": np.arange(1000)},
                         index=pd.date_range("2026-01-01", periods=1000, freq="h"))
    trainer = training.EnsembleTrainer()
    trainer.models = {"candidate": "new"}
    # Mocked fitting must still provide the metadata a real fit serializes.
    trainer.metrics = {"rf": {"cv_accuracy": 0.6}}
    trainer.training_provenance = {
        "data_source": "synthetic_test_fixture", "data_first_bar": frame.index[0].isoformat(),
        "data_last_bar": frame.index[792].isoformat(), "label_horizon_bars": 7,
    }
    monkeypatch.setattr(trainer, "train", lambda *a, **kw: {})
    monkeypatch.setattr(trainer, "_get_adaptive_n_bars", lambda *a: 7)
    evaluation = {"evaluation_scope": "untouched_holdout", "evaluation_verified": True,
                  "evaluation_first_bar": frame.index[800].isoformat(),
                  "evaluation_last_bar": frame.index[-1].isoformat(), "test_samples": 200,
                  "evaluation_protocol": {
                      "metrics_schema_version": 2, "label_horizon_bars": 7,
                      "quality_filters_disabled": False, "only_trade_trending": True,
                      "require_trend_alignment": True, "enable_mtf_confluence": True,
                      "mtf_min_agreement": 2, "next_bar_open": True,
                      "source_data_sha256": "a" * 64},
                  "trading_simulation": {"executed_trades": 50, "realistic_win_rate": 0.7,
                                         "timeframe": "H1", "min_confidence_used": .70,
                                         "max_confidence_used": 1.0, "avg_pnl_r": 0.5}}
    monkeypatch.setattr(trainer, "backtest", lambda *a, **kw: evaluation)
    incumbent = object()
    cache = training.OrderedDict([("EURUSD_H1", incumbent)])
    path = tmp_path / "EURUSD_H1.joblib"
    joblib.dump({"models": {"incumbent": "old"}}, path)
    original = path.read_bytes()
    monkeypatch.setattr(training, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(training, "EnsembleTrainer", lambda: trainer)
    monkeypatch.setattr(training, "_trainers", cache)
    policy = SimpleNamespace(**{key: config.Settings.model_fields[key].default for key in (
        "ENABLE_MODEL_PROMOTION", "MODEL_PROMOTION_MIN_SCORE_DELTA", "MIN_BACKTEST_TRADES",
        "MIN_CV_ACCURACY", "MIN_REALISTIC_WIN_RATE")})
    monkeypatch.setattr(config, "get_settings", lambda: policy)
    from app.ml.evaluation import replay_execution_contract
    evaluation['evaluation_protocol'].update(
        qualification_eligible=True,
        execution_contract=replay_execution_contract(policy, 'H1', 'EURUSD'))
    return SimpleNamespace(frame=frame, trainer=trainer, evaluation=evaluation, path=path,
                           incumbent=incumbent, original=original, cache=cache)


def test_local_training_backtest_exception_preserves_incumbent(monkeypatch, local_training_candidate):
    case = local_training_candidate
    def fail(*a, **kw):
        raise RuntimeError("holdout unavailable")
    monkeypatch.setattr(case.trainer, "backtest", fail)
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert case.path.read_bytes() == case.original
    assert case.cache["EURUSD_H1"] is case.incumbent
    assert result["backtest_error"] == "holdout unavailable"


def test_local_training_legacy_directional_sample_cannot_authorize_promotion(local_training_candidate):
    case = local_training_candidate
    simulation = case.evaluation["trading_simulation"]
    simulation.pop("executed_trades")
    simulation["total_trades"] = 10000  # Old directional predictions, not fills.
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert result["promotion"]["promoted"] is False
    assert result["promotion"]["candidate"]["trades"] is None
    assert result["promotion"]["candidate"]["score"] == 0
    assert case.path.read_bytes() == case.original
    assert case.cache["EURUSD_H1"] is case.incumbent


@pytest.mark.parametrize("failure,reason", [
    ("error", "unverified_evaluation"),
    ("verified_error", "unverified_evaluation"),
    ("in_sample", "unverified_evaluation"),
    ("unverified", "unverified_evaluation"),
    ("no_trades", "unverified_evaluation"),
    ("disabled", "promotion_disabled"),
    ("policy", "candidate_score_too_low"),
])
def test_local_training_denied_candidate_preserves_incumbent(monkeypatch, local_training_candidate, failure, reason):
    import joblib
    from app import config
    case = local_training_candidate
    if failure == "error":
        case.evaluation.clear()
        case.evaluation["error"] = "holdout failed"
    elif failure == "verified_error":
        case.evaluation["error"] = "holdout failed despite stale verification"
    elif failure == "in_sample":
        case.evaluation["evaluation_scope"] = "in_sample"
    elif failure == "unverified":
        case.evaluation["evaluation_verified"] = False
    elif failure == "no_trades":
        case.evaluation["trading_simulation"]["executed_trades"] = 0
    elif failure == "disabled":
        monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(ENABLE_MODEL_PROMOTION=False))
    else:
        # Exercise the real relative-score gate against a comparable incumbent,
        # not a fabricated threshold or legacy incomparable model.
        case.evaluation["trading_simulation"]["realistic_win_rate"] = 0.46
        old_evaluation = deepcopy(case.evaluation)
        old_evaluation["trading_simulation"]["realistic_win_rate"] = 0.9
        joblib.dump({"models": {"incumbent": "old"}, "metrics": case.trainer.metrics,
                    "training_provenance": case.trainer.training_provenance,
                    "backtest_results": old_evaluation}, case.path)
        case.original = case.path.read_bytes()
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert case.path.read_bytes() == case.original
    assert case.cache["EURUSD_H1"] is case.incumbent
    assert result["promotion"]["promoted"] is False
    assert result["promotion"]["reason"] == reason
    candidate = training.Path(result["candidate_path"])
    assert candidate.parent != case.path.parent
    assert candidate.name == case.path.name  # cloud ZIP consumer retains the model identity
    stored = joblib.load(candidate)["backtest_results"]
    if failure in {"error", "verified_error"}:
        assert stored["evaluation_verified"] is False
    else:
        assert stored == case.evaluation


def test_local_training_promotes_only_after_policy_reads_staged_artifact(monkeypatch, local_training_candidate):
    import joblib
    import download_cloud_models as promotion
    case = local_training_candidate
    gate = promotion._should_promote_model
    calls = []
    def checked_gate(candidate, existing):
        assert existing == case.path
        assert existing.read_bytes() == case.original
        assert case.cache["EURUSD_H1"] is case.incumbent
        assert candidate != existing
        assert joblib.load(candidate)["backtest_results"] == case.evaluation
        calls.append(candidate)
        return gate(candidate, existing)
    monkeypatch.setattr(promotion, "_should_promote_model", checked_gate)
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert len(calls) == 1
    assert result["promotion"]["promoted"] is True
    assert case.cache["EURUSD_H1"] is case.trainer
    artifact = joblib.load(case.path)
    assert artifact["models"] == {"candidate": "new"}
    assert artifact["backtest_results"] == case.evaluation


@pytest.mark.parametrize("failure", ["save", "gate", "replace", "settings"])
def test_local_training_installation_errors_preserve_incumbent(monkeypatch, local_training_candidate, failure):
    import joblib
    import download_cloud_models as promotion
    from app import config
    case = local_training_candidate
    def fail(*a, **kw):
        raise OSError(f"{failure} unavailable")
    if failure == "save":
        monkeypatch.setattr(joblib, "dump", fail)
    elif failure == "gate":
        monkeypatch.setattr(promotion, "_should_promote_model", fail)
    elif failure == "settings":
        monkeypatch.setattr(config, "get_settings", fail)
    else:
        monkeypatch.setattr(training.Path, "replace", fail)
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert case.path.read_bytes() == case.original
    assert case.cache["EURUSD_H1"] is case.incumbent
    assert result["promotion"]["promoted"] is False
    assert result.get("error")


@pytest.mark.parametrize("verified", [False, True])
def test_local_training_without_incumbent_still_requires_verification(monkeypatch, local_training_candidate, verified):
    import joblib
    case = local_training_candidate
    case.path.unlink()
    case.cache.clear()
    case.evaluation["evaluation_verified"] = verified
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert result["promotion"]["promoted"] is verified
    if verified:
        assert joblib.load(case.path)["backtest_results"] == case.evaluation
        assert case.cache["EURUSD_H1"] is case.trainer
    else:
        assert not case.path.exists()
        assert not case.cache


def test_local_training_shutdown_after_evaluation_preserves_incumbent(monkeypatch, local_training_candidate):
    case = local_training_candidate
    def backtest(*a, **kw):
        monkeypatch.setattr(training, "is_training_allowed", lambda: False)
        return case.evaluation
    monkeypatch.setattr(case.trainer, "backtest", backtest)
    result = training.train_model(case.frame, "EURUSD", "H1")
    assert case.path.read_bytes() == case.original
    assert case.cache["EURUSD_H1"] is case.incumbent
    assert result["promotion"]["promoted"] is False
