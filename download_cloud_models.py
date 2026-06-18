import os
import json
import requests
import zipfile
import io
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from loguru import logger


PROMOTION_LOG = Path("data/model_promotion_log.json")


def _load_artifact_score(path: Path) -> dict:
    try:
        import joblib
        artifact = joblib.load(path, mmap_mode=None)
        bt = artifact.get("backtest_results", {}) or {}
        sim = bt.get("trading_simulation", {}) or {}
        trades = int(sim.get("total_trades", bt.get("total_trades", 0)) or 0)
        win_rate = float(sim.get("win_rate", sim.get("realistic_win_rate", 0)) or 0)
        if win_rate > 1:
            win_rate /= 100.0
        avg_pnl_r = float(sim.get("avg_pnl_r", sim.get("expectancy_r", 0)) or 0)
        profit_factor = float(sim.get("profit_factor", 0) or 0)

        score = 50.0
        score += (win_rate - 0.45) * 100.0
        score += min(trades, 80) * 0.20
        score += max(-20.0, min(20.0, avg_pnl_r * 20.0))
        if profit_factor:
            score += max(-10.0, min(15.0, (profit_factor - 1.0) * 15.0))

        return {
            "score": round(max(0.0, min(100.0, score)), 2),
            "win_rate": round(win_rate, 4),
            "trades": trades,
            "avg_pnl_r": round(avg_pnl_r, 4),
            "profit_factor": round(profit_factor, 3) if profit_factor else 0.0,
        }
    except Exception as e:
        logger.warning(f"Could not score model artifact {path.name}: {e}")
        return {"score": 0.0, "win_rate": 0.0, "trades": 0, "avg_pnl_r": 0.0, "profit_factor": 0.0}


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


def _should_promote_model(candidate: Path, existing: Path) -> tuple[bool, dict]:
    try:
        from app.config import get_settings
        settings = get_settings()
        enabled = bool(getattr(settings, "ENABLE_MODEL_PROMOTION", True))
        min_delta = float(getattr(settings, "MODEL_PROMOTION_MIN_SCORE_DELTA", -5.0))
    except Exception:
        enabled = True
        min_delta = -5.0

    candidate_score = _load_artifact_score(candidate)
    existing_score = _load_artifact_score(existing) if existing.exists() else None
    delta = candidate_score["score"] - (existing_score["score"] if existing_score else 0.0)

    if not enabled or not existing.exists():
        promote = True
        reason = "new_model" if not existing.exists() else "promotion_disabled"
    else:
        promote = delta >= min_delta
        reason = "score_ok" if promote else "candidate_score_too_low"

    return promote, {
        "timestamp": datetime.now().isoformat(),
        "model": existing.name,
        "promoted": promote,
        "reason": reason,
        "delta": round(delta, 2),
        "candidate": candidate_score,
        "existing": existing_score,
    }


def _infer_repo_from_git_remote() -> tuple[str, str]:
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
        )
        remote = result.stdout.strip()
        if remote.endswith(".git"):
            remote = remote[:-4]
        if "github.com/" not in remote:
            return "", ""
        path = remote.split("github.com/", 1)[1].strip("/")
        if ":" in path and "/" in path:
            path = path.split(":", 1)[1]
        owner, repo = path.split("/", 1)
        return owner, repo
    except Exception:
        return "", ""


def _github_config() -> tuple[str, str, str]:
    owner, repo = _infer_repo_from_git_remote()
    token = os.getenv("GITHUB_TOKEN", "")
    try:
        from app.config import get_settings
        settings = get_settings()
        owner = settings.GITHUB_USERNAME or owner
        repo = settings.GITHUB_REPO or repo
        token = settings.GITHUB_TOKEN or token
    except Exception:
        owner = os.getenv("GITHUB_USERNAME", owner)
        repo = os.getenv("GITHUB_REPO", repo)
    return owner, repo, token

def download_latest_models():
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
        response = requests.get(url, headers=headers, timeout=30)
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
        if version_file.exists() and version_file.read_text().strip() == latest_version:
            logger.info("Cloud model is already up to date; skipping download")
            return False
            
        logger.info(f"Mendownload model dari Cloud...")
        
        # Download ZIP file using asset endpoint (needs specific accept header)
        headers["Accept"] = "application/octet-stream"
        zip_response = requests.get(selected_asset["url"], headers=headers, timeout=120)
        
        if zip_response.status_code == 200:
            # Extract to a temporary folder
            temp_dir = Path("models_temp")
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            temp_dir.mkdir(exist_ok=True)
            
            with zipfile.ZipFile(io.BytesIO(zip_response.content)) as z:
                z.extractall(temp_dir)
                
            # Move files to actual models directory
            models_dir = Path("models")
            models_dir.mkdir(exist_ok=True)
            
            promoted_count = 0
            rejected_count = 0

            # Pindahkan semua file yang diextract ke folder models
            for root, _, files in os.walk(temp_dir):
                for file in files:
                    if file.endswith('.joblib'):
                        src = Path(root) / file
                        dst = models_dir / file
                        promote, record = _should_promote_model(src, dst)
                        _append_promotion_log(record)

                        if promote:
                            shutil.move(str(src), str(dst))
                            promoted_count += 1
                            logger.success(f"Model diupdate: {file} (score {record['candidate']['score']}, delta {record['delta']})")
                        else:
                            rejected_count += 1
                            existing_score = record["existing"]["score"] if record["existing"] else 0
                            logger.warning(
                                f"Model ditolak: {file} candidate score {record['candidate']['score']} "
                                f"< existing {existing_score} (delta {record['delta']})"
                            )
                        
            # Bersihkan temp
            shutil.rmtree(temp_dir)
            version_file.parent.mkdir(parents=True, exist_ok=True)
            version_file.write_text(latest_version)
            logger.info("✅ Download model dari Cloud berhasil!")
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
