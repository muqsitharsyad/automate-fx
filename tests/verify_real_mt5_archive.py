"""Opt-in real archive validation script for actual 100 CSV MT5 pipeline proof.

Uses existing local scratch archive without network or MT5 broker connection.
Run manually via:
    python tests/verify_real_mt5_archive.py
"""
import sys
import tempfile
import zipfile
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from app.config import Settings
from app.ml.evaluation import replay_execution_contract
from app.ml.trainer import replay_confidence_bounds
from app.ml.training_policy import (
    POLICY_FILENAME,
    export_training_policy,
    validate_and_apply_policy,
    bootstrap_cloud_training_policy,
)
from download_cloud_models import _confidence_policy_matches

SCRATCH_ZIP = Path(r"C:/Users/kinmin/AppData/Local/hermes/profiles/senior-developer/cache/scratch/forex-mt5-20261102.zip")


def verify_real_100_csv_pipeline() -> bool:
    if not SCRATCH_ZIP.exists():
        print(f"[OPT-IN REAL PROOF SKIPPED] Scratch archive not found at: {SCRATCH_ZIP}")
        return True

    print(f"[1/5] Found scratch archive: {SCRATCH_ZIP} ({SCRATCH_ZIP.stat().st_size:,} bytes)")
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "cloud_training"
        data_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(SCRATCH_ZIP) as zf:
            csv_members = [name for name in zf.namelist() if name.endswith(".csv")]
            print(f"[2/5] Extracting {len(csv_members)} CSVs to temporary validation staging...")
            for name in csv_members:
                zf.extract(name, data_dir)

        assert len(list(data_dir.glob("*.csv"))) == 100, f"Expected 100 CSVs, found {len(list(data_dir.glob('*.csv')))}"

        # 3. Simulate host ASUS settings (small account AUTO -> AGGRESSIVE)
        print("[3/5] Exporting host evaluation policy bound to 100 real CSVs...")
        host_settings = Settings()
        host_settings.TP_STRATEGY = "AUTO"
        host_settings.ACCOUNT_SIZE = 100.0
        host_settings.AGGRESSIVE_THRESHOLD = 500.0
        host_settings.PRO_TRADER_THRESHOLD = 1000.0

        policy_path = export_training_policy(data_dir, settings=host_settings)
        assert policy_path.exists()
        print(f"      Policy exported to {policy_path} ({policy_path.stat().st_size} bytes)")

        # 4. Simulate distinct cloud runner starting with default 10,000 balance
        print("[4/5] Bootstrapping policy on distinct cloud runner settings...")
        cloud_settings = Settings()
        cloud_settings.TP_STRATEGY = "AUTO"
        cloud_settings.ACCOUNT_SIZE = 10000.0

        applied = bootstrap_cloud_training_policy(data_dir=data_dir, target_settings=cloud_settings)
        assert applied is True
        assert cloud_settings.ACCOUNT_SIZE == 100.0
        assert cloud_settings.TP_STRATEGY == "AUTO"

        # 5. Verify contract matches across all timeframes and test pairs
        print("[5/5] Verifying execution contracts and replay bounds parity...")
        for tf in ("M5", "M15", "M30", "H1", "H4", "D1"):
            for pair in ("EURUSD", "USDJPY", "NZDUSD", "XAUUSD"):
                host_contract = replay_execution_contract(host_settings, tf, pair)
                cloud_contract = replay_execution_contract(cloud_settings, tf, pair)
                assert host_contract == cloud_contract, f"Contract mismatch on {pair} {tf}"

            host_bounds = replay_confidence_bounds(host_settings, tf)
            cloud_bounds = replay_confidence_bounds(cloud_settings, tf)
            assert host_bounds == cloud_bounds, f"Bounds mismatch on {tf}"

        # Receiver verification
        h1_contract = replay_execution_contract(cloud_settings, "H1", "EURUSD")
        h1_bounds = replay_confidence_bounds(cloud_settings, "H1")
        candidate = {
            "evaluation_protocol": {
                "qualification_eligible": True,
                "execution_contract": h1_contract,
                "quality_filters_disabled": False,
                "only_trade_trending": cloud_settings.ONLY_TRADE_TRENDING,
                "require_trend_alignment": cloud_settings.REQUIRE_TREND_ALIGNMENT,
                "enable_mtf_confluence": cloud_settings.ENABLE_MTF_CONFLUENCE,
                "mtf_min_agreement": cloud_settings.MTF_MIN_AGREEMENT,
                "next_bar_open": cloud_settings.BACKTEST_USE_NEXT_BAR_OPEN,
            },
            "simulation_protocol": {
                "timeframe": "H1",
                "min_confidence_used": h1_bounds[0],
                "max_confidence_used": h1_bounds[1],
            },
        }
        assert _confidence_policy_matches(candidate, host_settings) is True
        print("[SUCCESS] Real 100 CSV pipeline proof verified with zero contract drift!")
        return True


if __name__ == "__main__":
    success = verify_real_100_csv_pipeline()
    sys.exit(0 if success else 1)
