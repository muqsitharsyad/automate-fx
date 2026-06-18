import subprocess
import sys
from pathlib import Path

from loguru import logger

from app.config import MODELS_DIR, SIGNAL_TIMEFRAMES, TRADING_PAIRS, get_settings
from download_cloud_models import download_latest_models


ROOT_DIR = Path(__file__).parent.absolute()


def expected_model_files() -> list[Path]:
    return [MODELS_DIR / f"{pair}_{timeframe}.joblib" for pair in TRADING_PAIRS for timeframe in SIGNAL_TIMEFRAMES]


def missing_model_files() -> list[Path]:
    return [path for path in expected_model_files() if not path.exists()]


def _run_cloud_training(timeout_minutes: int) -> int:
    cmd = [
        sys.executable,
        "upload_mt5_training_data.py",
        "--wait",
        "--download-models",
        "--timeout-minutes",
        str(timeout_minutes),
    ]
    logger.info("Starting cloud training because required models are missing...")
    return subprocess.call(cmd, cwd=ROOT_DIR)


def main() -> int:
    settings = get_settings()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Checking cloud model readiness...")
    try:
        download_latest_models()
    except Exception as exc:
        logger.warning(f"Could not download latest cloud models before readiness check: {exc}")

    missing = missing_model_files()
    if not missing:
        logger.success(f"All required models are available ({len(expected_model_files())})")
        return 0

    missing_names = [path.name for path in missing]
    logger.warning(f"Missing {len(missing)} required models: {', '.join(missing_names[:20])}")
    if len(missing_names) > 20:
        logger.warning(f"...and {len(missing_names) - 20} more")

    if not bool(getattr(settings, "REQUIRE_ALL_MODELS_ON_STARTUP", True)):
        logger.warning("REQUIRE_ALL_MODELS_ON_STARTUP=false; continuing with partial models")
        return 0

    if bool(getattr(settings, "STARTUP_TRAIN_MISSING_MODELS", True)):
        timeout = int(getattr(settings, "CLOUD_TRAINING_TIMEOUT_MINUTES", 120))
        code = _run_cloud_training(timeout)
        if code != 0:
            logger.error(f"Startup cloud training failed with exit code {code}")
            return 0 if bool(getattr(settings, "STARTUP_ALLOW_MISSING_MODELS", False)) else code

        try:
            download_latest_models()
        except Exception as exc:
            logger.warning(f"Could not download models after cloud training: {exc}")

        missing = missing_model_files()
        if not missing:
            logger.success(f"All required models are ready after cloud training ({len(expected_model_files())})")
            return 0

        logger.error(f"Still missing {len(missing)} models after cloud training")

    if bool(getattr(settings, "STARTUP_ALLOW_MISSING_MODELS", False)):
        logger.warning("STARTUP_ALLOW_MISSING_MODELS=true; continuing with partial models")
        return 0

    logger.error("Startup blocked because required models are missing")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
