import argparse
import base64
import io
import json
import os
import shutil
import sys
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from loguru import logger


ROOT_DIR = Path(__file__).parent.absolute()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import SIGNAL_TIMEFRAMES, TRADING_PAIRS, get_lookback_bars, get_settings
from app.data.fetcher import data_fetcher
from app.github_config import resolve_github_config
from app.ml.training_policy import export_training_policy
from workflow_runtime import WorkflowBusy, WorkflowLock, atomic_zip_directory


ASSET_NAME = "latest_mt5_data.zip"
RELEASE_TAG = "latest-mt5-data"
STATUS_FILE = ROOT_DIR / "data" / "cloud_training_status.json"
REMOTE_SYNC_FILES = [
    ".github/workflows/auto_train.yml",
    "download_mt5_training_data.py",
    "train_models_manual.py",
    "app/config.py",
    "app/data/fetcher.py",
    "app/ml/trainer.py",
    "app/ml/evaluation.py",
    "app/ml/freshness.py",
    "app/monitor/model_lifecycle.py",
    "app/ml/features.py",
    "app/ml/execution_outcome.py",
    "app/trade_evidence.py",
    "app/trading/mt5_trader.py",
    "app/ai_supervisor.py",
    "app/auto_tuner.py",
    "app/monitor/decisions.py",
    "app/monitor/shadow.py",
    "app/monitor/opportunities.py",
    "app/monitor/live_performance.py",
    "app/monitor/time_tracker.py",
    "app/monitor/signal_postmortem.py",
    "app/monitor/monitor.py",
    "app/monitor/pair_timeframe_score.py",
    "app/signals/generator.py",
    "app/mode_policy.py",
    "app/ml/training_policy.py",
    "download_cloud_models.py",
    "upload_mt5_training_data.py",
    "workflow_runtime.py",
]


def write_status(state: str, message: str, **extra) -> None:
    payload = {
        "state": state,
        "message": message,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _infer_current_branch(default: str = "main") -> str:
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or default
    except Exception:
        return default


def _github_headers(token: str, accept: str = "application/vnd.github.v3+json") -> dict:
    headers = {"Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _ensure_mt5_initialized() -> bool:
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package is not installed in this environment")
        return False

    settings = get_settings()
    if mt5.terminal_info() is not None:
        return True

    kwargs = {}
    if settings.MT5_ACCOUNT:
        kwargs["login"] = int(settings.MT5_ACCOUNT)
    if settings.MT5_PASSWORD:
        kwargs["password"] = settings.MT5_PASSWORD
    if settings.MT5_SERVER:
        kwargs["server"] = settings.MT5_SERVER

    ok = mt5.initialize(**kwargs) if kwargs else mt5.initialize()
    if not ok:
        logger.error(f"MT5 initialize failed: {mt5.last_error()}")
        return False
    return True


def export_mt5_data(output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = 0

    for pair in TRADING_PAIRS:
        for timeframe in SIGNAL_TIMEFRAMES:
            lookback = get_lookback_bars(timeframe)
            df = data_fetcher._fetch_from_mt5(pair, timeframe, limit=lookback)
            if df.empty:
                logger.warning(f"No MT5 data exported for {pair} {timeframe}")
                continue

            out_path = output_dir / f"{pair}_{timeframe}.csv"
            df = df.tail(lookback).copy()
            df.index.name = "time"
            df.to_csv(out_path)
            exported += 1
            logger.info(f"Exported {len(df)} bars: {out_path}")

    return exported


def zip_directory(source_dir: Path, zip_path: Path) -> Path:
    atomic_zip_directory(source_dir, zip_path)
    logger.info(f"Created {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MB)")
    return zip_path


def get_or_create_release(owner: str, repo: str, token: str) -> dict:
    base_url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = _github_headers(token)

    response = requests.get(f"{base_url}/releases/tags/{RELEASE_TAG}", headers=headers, timeout=30)
    if response.status_code == 200:
        return response.json()
    if response.status_code != 404:
        raise RuntimeError(f"Failed to get release: {response.status_code} {response.text}")

    payload = {
        "tag_name": RELEASE_TAG,
        "name": "Latest MT5 Training Data",
        "body": "Broker-sourced OHLCV data exported from the Windows MT5 machine.",
        "prerelease": False,
    }
    response = requests.post(f"{base_url}/releases", headers=headers, json=payload, timeout=30)
    if response.status_code not in (200, 201):
        raise RuntimeError(f"Failed to create release: {response.status_code} {response.text}")
    return response.json()


def upload_release_asset(owner: str, repo: str, token: str, zip_path: Path) -> None:
    release = get_or_create_release(owner, repo, token)
    headers = _github_headers(token)

    for asset in release.get("assets", []):
        if asset.get("name") == ASSET_NAME:
            delete_url = f"https://api.github.com/repos/{owner}/{repo}/releases/assets/{asset['id']}"
            response = requests.delete(delete_url, headers=headers, timeout=30)
            if response.status_code not in (204, 404):
                raise RuntimeError(f"Failed to delete old asset: {response.status_code} {response.text}")

    upload_url = release["upload_url"].split("{", 1)[0]
    params = {"name": ASSET_NAME}
    upload_headers = _github_headers(token, accept="application/vnd.github.v3+json")
    upload_headers["Content-Type"] = "application/zip"

    with zip_path.open("rb") as fh:
        response = requests.post(upload_url, headers=upload_headers, params=params, data=fh, timeout=120)

    if response.status_code not in (200, 201):
        raise RuntimeError(f"Failed to upload asset: {response.status_code} {response.text}")

    logger.success(f"Uploaded {ASSET_NAME} to GitHub release {RELEASE_TAG}")


def sync_file_to_github(owner: str, repo: str, token: str, ref: str, relative_path: str) -> None:
    local_path = ROOT_DIR / relative_path
    if not local_path.exists():
        raise FileNotFoundError(f"Required cloud file not found: {relative_path}")

    api_path = relative_path.replace("\\", "/")
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{api_path}"
    headers = _github_headers(token)
    params = {"ref": ref}
    sha = None

    get_response = requests.get(url, headers=headers, params=params, timeout=30)
    if get_response.status_code == 200:
        sha = get_response.json().get("sha")
    elif get_response.status_code != 404:
        raise RuntimeError(f"Failed to inspect {relative_path}: {get_response.status_code} {get_response.text}")

    content = base64.b64encode(local_path.read_bytes()).decode("ascii")
    payload = {
        "message": f"Update cloud training pipeline file {api_path}",
        "content": content,
        "branch": ref,
    }
    if sha:
        payload["sha"] = sha

    put_response = requests.put(url, headers=headers, json=payload, timeout=60)
    if put_response.status_code not in (200, 201):
        hint = ""
        if api_path.startswith(".github/workflows/"):
            hint = " Token may need the GitHub 'workflow' permission/scope."
        raise RuntimeError(f"Failed to sync {relative_path}: {put_response.status_code} {put_response.text}{hint}")

    logger.info(f"Synced cloud file to GitHub: {relative_path}")


def sync_cloud_pipeline_files(owner: str, repo: str, token: str, ref: str) -> None:
    logger.info("Syncing required cloud training files to GitHub...")
    for relative_path in REMOTE_SYNC_FILES:
        sync_file_to_github(owner, repo, token, ref, relative_path)
    logger.success("Cloud training files are synced to GitHub")


def dispatch_training_workflow(owner: str, repo: str, token: str, ref: str, workflow: str) -> None:
    url = f"https://api.github.com/repos/{owner}/{repo}/actions/workflows/{workflow}/dispatches"
    response = None
    for attempt in range(1, 6):
        response = requests.post(
            url,
            headers=_github_headers(token),
            json={"ref": ref},
            timeout=30,
        )
        if response.status_code == 204:
            break
        if response.status_code == 404 and attempt < 5:
            logger.info("Workflow is not visible to GitHub Actions yet; retrying dispatch...")
            time.sleep(10)
            continue
        break

    if response is None or response.status_code != 204:
        raise RuntimeError(f"Failed to dispatch workflow: {response.status_code} {response.text}")
    logger.success(f"Triggered GitHub workflow {workflow} on {ref}")


def wait_for_workflow(owner: str, repo: str, token: str, workflow: str, ref: str, started_at: datetime, timeout_minutes: int) -> bool:
    # GitHub created_at truncates fractional seconds; don't discard our own run
    # when dispatch and creation occur within the same second.
    started_at = started_at.replace(microsecond=0)
    deadline = time.time() + timeout_minutes * 60
    headers = _github_headers(token)
    runs_url = f"https://api.github.com/repos/{owner}/{repo}/actions/workflows/{workflow}/runs"
    selected_run_id = None

    logger.info(f"Waiting for GitHub workflow to finish (timeout {timeout_minutes} minutes)...")
    while time.time() < deadline:
        try:
            response = requests.get(
                runs_url,
                headers=headers,
                params={"branch": ref, "event": "workflow_dispatch", "per_page": 10},
                timeout=30,
            )
        except requests.RequestException as e:
            logger.warning(f"Workflow polling connection issue: {e}; retrying...")
            time.sleep(30)
            continue
        if response.status_code != 200:
            logger.warning(f"Failed to poll workflow runs: {response.status_code}")
            time.sleep(20)
            continue

        runs = response.json().get("workflow_runs", [])
        selected_run = None
        for run in runs:
            created_at = datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
            if selected_run_id and run.get("id") == selected_run_id:
                selected_run = run
                break
            if not selected_run_id and created_at >= started_at:
                selected_run = run
                selected_run_id = run.get("id")
                break

        if not selected_run:
            logger.info("Workflow run not visible yet; waiting...")
            time.sleep(15)
            continue

        status = selected_run.get("status")
        conclusion = selected_run.get("conclusion")
        html_url = selected_run.get("html_url")
        logger.info(f"Workflow status: {status}, conclusion: {conclusion or '-'}")

        if status == "completed":
            if conclusion == "success":
                logger.success(f"Cloud training completed: {html_url}")
                return True
            pre_runner_failure = False
            jobs_url = selected_run.get("jobs_url")
            if jobs_url:
                try:
                    jr = requests.get(jobs_url, headers=headers, timeout=15)
                    if jr.status_code == 200:
                        jobs = jr.json().get("jobs", []) or []
                        pre_runner_failure = any(
                            j.get("conclusion") == "failure"
                            and int(j.get("runner_id") or 0) == 0
                            and not (j.get("steps") or [])
                            for j in jobs
                        )
                except requests.RequestException:
                    pass
            failure_msg = (
                "Cloud training failed before runner assignment "
                "(check GitHub Actions monthly quota or spending limit on private repo)"
                if pre_runner_failure
                else f"Cloud training workflow failed: {conclusion or 'unknown'}"
            )
            logger.error(f"{failure_msg}: {html_url}")
            write_status(
                "failed",
                failure_msg,
                workflow_url=html_url,
                workflow_conclusion=conclusion,
                workflow_run_id=selected_run.get("id"),
                pre_runner_failure=pre_runner_failure,
            )
            return False

        time.sleep(30)

    logger.error("Timed out waiting for cloud training workflow")
    write_status(
        "failed",
        "Timed out waiting for cloud training workflow",
        timeout_minutes=timeout_minutes,
        workflow_run_id=selected_run_id,
    )
    return False


def main():
    parser = argparse.ArgumentParser(description="Export MT5 OHLCV data and upload it for cloud training.")
    parser.add_argument("--output-dir", default="data/cloud_training", help="Directory for exported CSV files")
    parser.add_argument("--zip-path", default="data/latest_mt5_data.zip", help="ZIP path to create/upload")
    parser.add_argument("--no-upload", action="store_true", help="Only export and zip locally")
    parser.add_argument("--no-dispatch", action="store_true", help="Upload data but do not trigger training workflow")
    parser.add_argument("--wait", action="store_true", help="Wait until GitHub training finishes")
    parser.add_argument("--download-models", action="store_true", help="Download trained models after a successful workflow")
    parser.add_argument("--timeout-minutes", type=int, default=185, help="Max minutes to wait for cloud training")
    args = parser.parse_args()

    try:
        with WorkflowLock(ROOT_DIR / "data" / "cloud_training.lock"):
            from workflow_runtime import recent_cloud_release
            if not args.no_upload and not args.no_dispatch and recent_cloud_release(ROOT_DIR / 'data'):
                logger.info("Recent completed training; duplicate dispatch deferred without exporting or pausing trading")
                raise SystemExit(75)
            try:
                return run_workflow(args)
            except SystemExit as exc:
                if exc.code:
                    try:
                        terminal_status = json.loads(STATUS_FILE.read_text(encoding='utf-8'))
                    except (OSError, ValueError):
                        terminal_status = {}
                    if terminal_status.get('state') != 'failed':
                        write_status("failed", str(exc) or "Cloud training exited with an error")
                raise
            except Exception as exc:
                write_status("failed", f"Unhandled cloud training error: {exc}")
                raise
    except WorkflowBusy:
        logger.warning("Cloud training already active; skipping duplicate workflow (exit 75)")
        raise SystemExit(75)


def run_workflow(args):
    settings = get_settings()
    owner, repo, token = resolve_github_config(settings, ROOT_DIR)
    ref = settings.GITHUB_WORKFLOW_REF or os.getenv("GITHUB_WORKFLOW_REF", "") or _infer_current_branch()

    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    write_status("starting", "Initializing MT5 data export")
    if not _ensure_mt5_initialized():
        write_status("failed", "MT5 initialization failed")
        raise SystemExit(1)

    write_status("exporting", "Exporting OHLCV data from local MT5")
    exported = export_mt5_data(output_dir)
    if exported == 0:
        write_status("failed", "No MT5 data exported")
        raise SystemExit("No MT5 data exported; check MT5 connection and Market Watch symbols.")

    export_training_policy(output_dir, settings)

    zip_path = zip_directory(output_dir, Path(args.zip_path))
    write_status("exported", "MT5 data export completed", exported_files=exported, zip_path=str(zip_path))

    if args.no_upload:
        write_status("completed", "Export completed without upload", exported_files=exported)
        return
    if not owner or not repo or not token:
        write_status("failed", "GitHub credentials are incomplete")
        raise SystemExit("GITHUB_USERNAME, GITHUB_REPO, and GITHUB_TOKEN are required for upload.")

    write_status("uploading", "Uploading MT5 data to GitHub Release", exported_files=exported)
    upload_release_asset(owner, repo, token, zip_path)
    if not args.no_dispatch:
        write_status("syncing", "Syncing cloud training files to GitHub", exported_files=exported)
        sync_cloud_pipeline_files(owner, repo, token, ref)
        dispatch_started_at = datetime.now(timezone.utc)
        write_status("dispatching", "Starting GitHub Actions cloud training", exported_files=exported)
        dispatch_training_workflow(owner, repo, token, ref, "auto_train.yml")
        if args.wait:
            write_status("waiting", "Waiting for GitHub Actions cloud training to finish", exported_files=exported)
            success = wait_for_workflow(owner, repo, token, "auto_train.yml", ref, dispatch_started_at, args.timeout_minutes)
            if not success:
                existing_status = {}
                if STATUS_FILE.exists():
                    try:
                        existing_status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        existing_status = {}
                if existing_status.get("state") == "failed" and existing_status.get("workflow_run_id"):
                    existing_status.setdefault("exported_files", exported)
                    STATUS_FILE.write_text(json.dumps(existing_status, indent=2), encoding="utf-8")
                else:
                    write_status("failed", "Cloud training workflow failed or timed out", exported_files=exported)
                raise SystemExit(1)
            if args.download_models:
                write_status("downloading", "Downloading cloud-trained models", exported_files=exported)
                from download_cloud_models import download_latest_models
                outcome = download_latest_models(detailed=True)
                if outcome['state'] == 'failed':
                    write_status("failed", "Training completed but model download/publication failed; readiness not verified",
                                 exported_files=exported, training_completed=True, model_download=outcome)
                    raise SystemExit(1)
                write_status("completed", "Training completed; promotion processed, trading readiness not verified",
                             exported_files=exported, training_completed=True, model_download=outcome)
                return
            write_status("completed", "Cloud training completed; models were not downloaded",
                         exported_files=exported, training_completed=True)
    else:
        write_status("completed", "Data uploaded without dispatching workflow", exported_files=exported)


if __name__ == "__main__":
    main()
