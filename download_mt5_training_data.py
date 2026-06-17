import io
import os
import shutil
import zipfile
from pathlib import Path

import requests
from loguru import logger


ASSET_NAME = "latest_mt5_data.zip"
RELEASE_TAG = "latest-mt5-data"


def download_mt5_training_data(output_dir: str = "data/cloud_training") -> bool:
    owner = os.getenv("GITHUB_USERNAME", "")
    repo = os.getenv("GITHUB_REPO", "")
    token = os.getenv("GITHUB_TOKEN", "")

    if not owner or not repo:
        logger.warning("GITHUB_USERNAME/GITHUB_REPO not set; skipping MT5 training data download")
        return False

    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    release_url = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{RELEASE_TAG}"
    response = requests.get(release_url, headers=headers, timeout=30)
    if response.status_code != 200:
        logger.warning(f"No MT5 training data release found: {response.status_code}")
        return False

    asset_url = None
    for asset in response.json().get("assets", []):
        if asset.get("name") == ASSET_NAME:
            asset_url = asset.get("url")
            break

    if not asset_url:
        logger.warning(f"Release {RELEASE_TAG} has no {ASSET_NAME} asset")
        return False

    download_headers = dict(headers)
    download_headers["Accept"] = "application/octet-stream"
    asset_response = requests.get(asset_url, headers=download_headers, timeout=120)
    if asset_response.status_code != 200:
        logger.warning(f"Failed to download MT5 training data: {asset_response.status_code}")
        return False

    out_dir = Path(output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(asset_response.content)) as zf:
        zf.extractall(out_dir)

    csv_count = len(list(out_dir.glob("*.csv")))
    logger.success(f"Downloaded MT5 training data to {out_dir} ({csv_count} CSV files)")
    return csv_count > 0


if __name__ == "__main__":
    ok = download_mt5_training_data()
    raise SystemExit(0 if ok else 1)
