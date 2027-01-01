import json
import os
import math
import requests
import zipfile
import io
import shutil
import time
from datetime import datetime
from pathlib import Path
from loguru import logger

from app.github_config import resolve_github_config


PROMOTION_LOG = Path("data/model_promotion_log.json")


def _finite(value: object, lower: float | None = None,
            upper: float | None = None) -> float | None:
    """Parse bounded numbers without converting missing values into observations."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if lower is not None and number < lower:
        return None
    if upper is not None and number > upper:
        return None
    return number


def _score_artifact_metadata(artifact: dict) -> dict:
    """Score executed outcomes only; legacy classification WR is not evidence.

    Fractions are the serialized trainer contract (never guess percent units).
    This pure helper also permits JSON-only audits without loading model objects.
    """
    bt = artifact.get("backtest_results") or {}
    sim = bt.get("trading_simulation") or {}
    provenance = artifact.get("training_provenance") or {}
    n = _finite(sim.get("executed_trades"), 0)
    trades = int(n) if n is not None and n.is_integer() else None
    wr = _finite(sim.get("realistic_win_rate"), 0, 1)
    pnl = _finite(sim.get("avg_pnl_r"))
    pf = _finite(sim.get("profit_factor"), 0)
    metrics = artifact.get("metrics") or {}
    cv_values = [_finite(value.get("cv_accuracy"), 0, 1)
                 for name, value in metrics.items()
                 if name != "ensemble" and isinstance(value, dict)
                 and "cv_accuracy" in value]
    cv = (sum(cv_values) / len(cv_values)
          if cv_values and all(v is not None for v in cv_values) else None)
    provenance_valid = False
    try:
        train_end = datetime.fromisoformat(provenance["data_last_bar"])
        eval_start = datetime.fromisoformat(bt["evaluation_first_bar"])
        horizon = _finite(provenance.get("label_horizon_bars"), 1)
        samples = _finite(bt.get("test_samples"), 1)
        provenance_valid = bool(train_end < eval_start and horizon is not None
                                and horizon.is_integer() and samples is not None
                                and samples.is_integer() and provenance.get("data_source"))
        eval_end = bt.get("evaluation_last_bar")
        if eval_end is not None:
            provenance_valid = provenance_valid and eval_start < datetime.fromisoformat(eval_end)
        protocol = bt.get("evaluation_protocol")
        if protocol is not None:
            if isinstance(protocol, dict):
                digest = protocol.get('source_data_sha256')
                agreement = protocol.get('mtf_min_agreement')
                valid_protocol = (
                    type(protocol.get('metrics_schema_version')) is int
                    and protocol['metrics_schema_version'] == 2
                    and type(protocol.get('label_horizon_bars')) is int
                    and protocol['label_horizon_bars'] == horizon
                    and protocol.get('quality_filters_disabled') is False
                    and all(type(protocol.get(k)) is bool for k in (
                        'only_trade_trending', 'require_trend_alignment',
                        'enable_mtf_confluence', 'next_bar_open'))
                    and type(agreement) is int and 1 <= agreement <= 3
                    and isinstance(digest, str) and len(digest) == 64
                    and all(c in '0123456789abcdef' for c in digest))
            else:
                valid_protocol = isinstance(protocol, str) and bool(protocol.strip())
            provenance_valid = provenance_valid and valid_protocol
    except (KeyError, TypeError, ValueError):
        provenance_valid = False
    verified = bool(bt.get("evaluation_scope") == "untouched_holdout"
                    and bt.get("evaluation_verified") is True and not bt.get("error")
                    and provenance_valid and trades is not None and trades > 0)
    valid = bool(verified and wr is not None and pnl is not None
                 and ("profit_factor" not in sim or pf is not None))
    score = 0.0
    if valid:
        score = 50 + (wr - 0.45) * 100 + min(trades, 80) * 0.20
        score += max(-20, min(20, pnl * 20))
        if pf is not None:
            score += max(-10, min(15, (pf - 1) * 15))
    return {
        "score": round(max(0, min(100, score)), 2),
        "win_rate": wr, "trades": trades, "avg_pnl_r": pnl,
        "profit_factor": pf, "cv_accuracy": cv,
        "evaluation_scope": bt.get("evaluation_scope", "unknown"),
        "evaluation_verified": verified, "evidence_valid": valid,
        "provenance_valid": provenance_valid,
        "training_provenance": provenance,
        "evaluation_first_bar": bt.get("evaluation_first_bar"),
        "evaluation_last_bar": bt.get("evaluation_last_bar"),
        "test_samples": bt.get("test_samples"),
        "evaluation_protocol": bt.get("evaluation_protocol"),
        # Rejected cloud artifacts are deleted after scoring; retain observed
        # gate counts in the promotion journal rather than reconstructing them.
        "evaluation_funnel": bt.get("evaluation_funnel"),
        "simulation_protocol": {key: sim[key] for key in (
            "timeframe", "strategy_mode", "sl_tp_source", "max_hold_bars",
            "spread_pips", "slippage_pips", "min_confidence_used", "max_confidence_used",
            "live_signal_rules_matched", "tp_r_multiples", "trailing_pips", "tp1_lock_r",
            "trail_phase1_r", "trail_phase2_r", "trail_phase3_r") if key in sim},
        "walk_forward": sim.get("walk_forward") or {},
    }


def _load_artifact_score(path: Path) -> dict:
    """Load trusted local artifacts only; callers must establish file trust."""
    try:
        import joblib
        return _score_artifact_metadata(joblib.load(path, mmap_mode=None))
    except Exception as exc:
        logger.warning(f"Could not score model artifact {path.name}: {exc}")
        result = _score_artifact_metadata({})
        result["load_error"] = True
        return result


def _append_promotion_log(record: dict) -> None:
    try:
        PROMOTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        history = []
        if PROMOTION_LOG.exists():
            loaded = json.loads(PROMOTION_LOG.read_text(encoding="utf-8"))
            history = loaded if isinstance(loaded, list) else []
        history.append(record)
        PROMOTION_LOG.write_text(json.dumps(history[-500:], indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to write model promotion log: {e}")


def _confidence_policy_matches(candidate: dict, settings: object) -> bool:
    """Static replay gates must match the receiver; never claim full live parity."""
    from app.ml.trainer import replay_confidence_bounds
    protocol = candidate.get('evaluation_protocol')
    if (not isinstance(protocol, dict)
            or protocol.get('qualification_eligible') is not True
            or not isinstance(protocol.get('execution_contract'), dict)):
        return False
    expected_filters = {
        'quality_filters_disabled': False,
        'only_trade_trending': bool(getattr(settings, 'ONLY_TRADE_TRENDING', True)),
        'require_trend_alignment': bool(getattr(settings, 'REQUIRE_TREND_ALIGNMENT', True)),
        'enable_mtf_confluence': bool(getattr(settings, 'ENABLE_MTF_CONFLUENCE', True)),
        'mtf_min_agreement': int(getattr(settings, 'MTF_MIN_AGREEMENT', 2)),
        'next_bar_open': bool(getattr(settings, 'BACKTEST_USE_NEXT_BAR_OPEN', True)),
    }
    if any(protocol.get(key) != value for key, value in expected_filters.items()):
        return False
    simulation = candidate.get('simulation_protocol') or {}
    timeframe = simulation.get('timeframe')
    if timeframe not in {'M5', 'M15', 'M30', 'H1', 'H4', 'D1'}:
        return False
    from app.ml.evaluation import replay_execution_contract
    execution = protocol['execution_contract']
    pair = execution.get('pair')
    if not isinstance(pair, str) or not pair:
        return False
    if execution != replay_execution_contract(settings, timeframe, pair):
        return False
    minimum, maximum = replay_confidence_bounds(settings, timeframe)
    return (simulation.get('min_confidence_used') == minimum
            and simulation.get('max_confidence_used') == maximum)


def _promotion_decision(candidate: dict, existing: dict | None, settings: object) -> tuple[bool, dict]:
    """Evaluate metadata without side effects; incomparable is never a delta win."""
    comparison = "incomparable" if existing is not None else "no_incumbent"
    delta = None
    reason = "configuration_error"
    promote = False
    try:
        enabled = getattr(settings, "ENABLE_MODEL_PROMOTION")
        if type(enabled) is not bool:
            raise ValueError("ENABLE_MODEL_PROMOTION must be boolean")
        if not enabled:
            reason = "promotion_disabled"
        elif getattr(settings, "ALLOW_UNFILTERED_MODEL_BASELINE", False) is True:
            if existing and existing.get("load_error"):
                reason = "incumbent_load_error"
            elif (
                not candidate.get("load_error")
                and candidate.get("provenance_valid") is True
                and candidate.get("evaluation_scope") == "untouched_holdout"
            ):
                promote = True
                reason = "baseline_open_override"
            else:
                reason = "unverified_evaluation"
        elif not candidate.get("evaluation_verified"):
            reason = "unverified_evaluation"
        else:
            from app.config import get_min_backtest_trades

            sim_tf = (candidate.get("simulation_protocol") or {}).get("timeframe")
            min_delta = _finite(getattr(settings, "MODEL_PROMOTION_MIN_SCORE_DELTA"))
            min_n = get_min_backtest_trades(sim_tf, settings)
            min_cv = _finite(getattr(settings, "MIN_CV_ACCURACY"), 0, 1)
            min_wr = _finite(getattr(settings, "MIN_REALISTIC_WIN_RATE"), 0, 1)
            if None in (min_delta, min_cv, min_wr):
                raise ValueError("Invalid promotion configuration")
            keys = ("evaluation_first_bar", "evaluation_last_bar", "test_samples", "evaluation_protocol")
            cand_prov = candidate.get("training_provenance") or {}
            exist_prov = existing.get("training_provenance") or {} if existing else {}
            comparable = bool(existing and existing.get("evidence_valid")
                              and candidate.get("evidence_valid")
                              and all(candidate.get(k) is not None and candidate.get(k) == existing.get(k)
                                      for k in keys)
                              and candidate.get("evaluation_protocol")
                              and candidate.get("simulation_protocol") == existing.get("simulation_protocol")
                              and cand_prov.get("label_horizon_bars") == exist_prov.get("label_horizon_bars")
                              and cand_prov.get("target_type") == exist_prov.get("target_type")
                              and cand_prov.get("execution_contract") == exist_prov.get("execution_contract"))
            if comparable:
                # An explicit complete window/protocol is required, not just a
                # shared start bar or a training-dependent sample count.
                start = datetime.fromisoformat(candidate["evaluation_first_bar"])
                end = datetime.fromisoformat(candidate["evaluation_last_bar"])
                comparable = start < end
            if comparable:
                comparison = "comparable"
                delta = round(candidate["score"] - existing["score"], 2)
            wf = candidate.get("walk_forward") or {}
            recent_n = _finite(wf.get("recent_window_trades", 0), 0)
            recent_wr = _finite(wf.get("recent_window_wr"), 0, 1)
            if not candidate.get("evidence_valid"):
                reason = "invalid_executed_evidence"
            elif candidate["trades"] < min_n:
                reason = "insufficient_executed_sample"
            elif candidate.get("cv_accuracy") is None or candidate["cv_accuracy"] < min_cv:
                reason = "insufficient_cv_quality"
            elif candidate["avg_pnl_r"] <= 0:
                reason = "nonpositive_expectancy"
            elif candidate["win_rate"] < min_wr:
                reason = "insufficient_executed_win_rate"
            elif (recent_n is None or (recent_n >= 5 and
                  (recent_wr is None or recent_wr < candidate["win_rate"] * 0.70))):
                reason = "replay_instability"
            elif not _confidence_policy_matches(candidate, settings):
                reason = "evaluation_policy_mismatch"
            elif existing and existing.get("load_error"):
                reason = "incumbent_load_error"
            elif comparable:
                promote = delta >= min_delta
                reason = "score_ok" if promote else "candidate_score_too_low"
            else:
                # Absolute qualification is not a claim of superiority. Legacy
                # or different-window results must never inflate the comparator.
                promote = True
                reason = "qualified_replacement" if existing is not None else "new_model"
    except Exception:
        # Settings providers may fail while resolving individual fields too.
        promote = False
        reason = "configuration_error"
    return promote, {"promoted": promote, "reason": reason,
                     "comparison": comparison, "delta": delta,
                     "candidate": candidate, "existing": existing}


def _should_promote_model(candidate: Path, existing: Path, settings: object = None) -> tuple[bool, dict]:
    """Shared cloud/local gate. No config failure may enable installation."""
    candidate_score = _load_artifact_score(candidate)
    existing_score = _load_artifact_score(existing) if existing.exists() else None
    if settings is None:
        try:
            from app.config import get_settings
            settings = get_settings()
        except Exception:
            settings = None
    promote, record = _promotion_decision(candidate_score, existing_score, settings)
    record.update(timestamp=datetime.now().isoformat(), model=existing.name)
    return promote, record


def _github_config() -> tuple[str, str, str]:
    try:
        from app.config import get_settings
        settings = get_settings()
    except Exception:
        settings = None
    return resolve_github_config(settings)

def _requests_get_with_retry(
    url: str,
    headers: dict,
    timeout: int,
    attempts: int = 3,
    base_delay: float = 2.0,
):
    """GET with bounded retry for transient network errors, HTTP 429, and 5xx."""
    last_exc: Exception | None = None
    last_response = None
    for i in range(max(1, attempts)):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            last_response = response
            if response.status_code == 429 or response.status_code >= 500:
                if i + 1 < attempts:
                    delay = min(10.0, base_delay * (2 ** i))
                    logger.warning(
                        f"Transient HTTP {response.status_code} from {url} "
                        f"(attempt {i + 1}/{attempts}); retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)
                    continue
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if i + 1 < attempts:
                delay = min(10.0, base_delay * (2 ** i))
                logger.warning(
                    f"Network error fetching {url}: {exc} "
                    f"(attempt {i + 1}/{attempts}); retrying in {delay:.1f}s"
                )
                time.sleep(delay)
                continue
            raise
    if last_response is not None:
        return last_response
    raise last_exc if last_exc is not None else RuntimeError("Request failed")


def _replace_with_retry(
    src: Path,
    dst: Path,
    attempts: int = 8,
    base_delay: float = 0.25,
) -> None:
    """Atomically replace dst with src, retrying transient Windows/OneDrive locks."""
    last_exc: Exception | None = None
    for i in range(max(1, attempts)):
        try:
            src.replace(dst)
            return
        except (PermissionError, OSError) as exc:
            last_exc = exc
            if i + 1 < attempts:
                delay = min(2.0, base_delay * (2 ** i))
                logger.debug(
                    f"File replace locked for {dst.name}: {exc} "
                    f"(attempt {i + 1}/{attempts}); retrying in {delay:.2f}s"
                )
                time.sleep(delay)
                continue
            raise
    if last_exc is not None:
        raise last_exc


def download_latest_models(*, detailed=False):
    """Keep the legacy promoted boolean while exposing download failures explicitly."""
    outcome = {"state": "failed", "promoted": 0, "rejected": 0,
               "release": None, "readiness": "not_assessed"}
    promoted = _download_latest_models(outcome)
    return outcome if detailed else promoted


def _download_latest_models(outcome):
    """Mengambil file model hasil training terbaru dari GitHub Release"""
    logger.info("Mengecek model terbaru dari Cloud (GitHub)...")
    github_username, github_repo, github_token = _github_config()

    if not github_username or not github_repo:
        logger.error("GitHub owner/repo not configured and could not be inferred from git remote")
        return False
    
    headers = {
        "Accept": "application/vnd.github.v3+json"
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
        
    url = f"https://api.github.com/repos/{github_username}/{github_repo}/releases/tags/latest-models"
    
    try:
        response = _requests_get_with_retry(url, headers=headers, timeout=30)
        if response.status_code != 200:
            logger.warning(f"Belum ada model terbaru di Cloud. Status: {response.status_code}")
            return False
            
        data = response.json()
        assets = data.get("assets", [])
        
        if not assets:
            logger.warning("Release ditemukan tapi tidak ada file model.zip")
            return False
            
        # Cari asset dengan nama latest_models.zip
        selected_asset = None
        for asset in assets:
            if asset["name"] == "latest_models.zip":
                selected_asset = asset
                break
                
        if not selected_asset:
            return False

        version_file = Path("data/cloud_model_version.txt")
        latest_version = f"{selected_asset.get('id')}:{selected_asset.get('updated_at')}"
        outcome['release'] = latest_version
        if version_file.exists() and version_file.read_text().strip() == latest_version:
            outcome['state'] = 'unchanged'
            from workflow_runtime import cloud_release_receipt
            outcome['cohort'] = cloud_release_receipt(version_file.parent)
            logger.info("Cloud release was already processed; skipping download (not a readiness verdict)")
            return False
            
        logger.info(f"Mendownload model dari Cloud...")
        
        # Download ZIP file using asset endpoint (needs specific accept header)
        headers["Accept"] = "application/octet-stream"
        zip_response = _requests_get_with_retry(selected_asset["url"], headers=headers, timeout=120)
        
        if zip_response.status_code == 200:
            # Extract to a temporary folder
            temp_dir = Path("models_temp")
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            temp_dir.mkdir(exist_ok=True)
            
            with zipfile.ZipFile(io.BytesIO(zip_response.content)) as z:
                z.extractall(temp_dir)
                
            # Move files to actual models directory
            models_dir = Path("models")
            models_dir.mkdir(exist_ok=True)
            
            promoted_count = 0
            rejected_count = 0
            candidates: list[tuple[Path, Path, str]] = []
            for root, _, files in os.walk(temp_dir):
                for file in files:
                    if file.endswith('.joblib'):
                        candidates.append((Path(root) / file, models_dir / file, file))

            deferred: list[tuple[Path, Path, str, dict]] = []
            # Pass 1: evaluate and promote candidates; defer transient lock failures
            for src, dst, file in candidates:
                promote, record = _should_promote_model(src, dst)
                record['release'] = latest_version

                if promote:
                    try:
                        _replace_with_retry(src, dst)
                        promoted_count += 1
                        outcome['promoted'] = promoted_count
                        logger.success(f"Model diupdate: {file} (score {record['candidate']['score']}, delta {record['delta']})")
                        _append_promotion_log(record)
                    except (PermissionError, OSError) as exc:
                        logger.warning(f"Deferring locked model {file} for pass 2: {exc}")
                        deferred.append((src, dst, file, record))
                else:
                    rejected_count += 1
                    outcome['rejected'] = rejected_count
                    existing_score = record["existing"]["score"] if record["existing"] else 0
                    logger.warning(
                        f"Model ditolak: {file} reason={record['reason']} "
                        f"comparison={record['comparison']} candidate={record['candidate']['score']} "
                        f"existing={existing_score} delta={record['delta']}"
                    )
                    _append_promotion_log(record)

            # Pass 2: retry any deferred locked files after brief pause
            if deferred:
                time.sleep(1.0)
                still_failed: list[tuple[str, Exception]] = []
                for src, dst, file, record in deferred:
                    try:
                        _replace_with_retry(src, dst)
                        promoted_count += 1
                        outcome['promoted'] = promoted_count
                        logger.success(f"Model diupdate (pass 2): {file} (score {record['candidate']['score']}, delta {record['delta']})")
                        _append_promotion_log(record)
                    except (PermissionError, OSError) as exc:
                        logger.error(f"Gagal mempromosikan model {file} pada pass 2: {exc}")
                        still_failed.append((file, exc))
                if still_failed:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    failed_names = ", ".join(name for name, _ in still_failed[:5])
                    logger.error(
                        f"Cloud model promotion incomplete ({len(still_failed)} locked/failed: {failed_names}); "
                        f"release NOT marked processed"
                    )
                    return False

            # Bersihkan temp
            shutil.rmtree(temp_dir, ignore_errors=True)
            if promoted_count + rejected_count == 0:
                logger.error('Cloud archive contained no model candidates; publication failed')
                return False
            version_file.parent.mkdir(parents=True, exist_ok=True)
            from datetime import timezone
            receipt = {'state': 'processed', 'release': latest_version,
                       'promoted': promoted_count, 'rejected': rejected_count,
                       'processed_at': datetime.now(timezone.utc).isoformat()}
            receipt_path = version_file.with_name('cloud_model_receipt.json')
            temporary = receipt_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(receipt), encoding='utf-8')
            temporary.replace(receipt_path)
            version_file.write_text(latest_version)
            logger.info("✅ Download model dari Cloud berhasil!")
            outcome.update(state='processed', promoted=promoted_count, rejected=rejected_count)
            logger.info(f"Download model dari Cloud selesai: promoted={promoted_count}, rejected={rejected_count}")
            return promoted_count > 0
        else:
            logger.error(f"Gagal mendownload ZIP: {zip_response.status_code}")
            return False
            
    except Exception as e:
        logger.error(f"Error saat mendownload model cloud: {e}")
        return False

if __name__ == "__main__":
    # Test script secara manual
    download_latest_models()
