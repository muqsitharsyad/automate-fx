import os
import sys
from pathlib import Path
import pandas as pd

# Ensure the root path is in sys.path
root_dir = Path(__file__).parent.absolute()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Ensure import-time singleton settings timing before training/fetch dependencies
from app.ml.training_policy import bootstrap_cloud_training_policy
bootstrap_cloud_training_policy()

from app.ml.trainer import retrain_all_models


def install_cloud_data_fetcher():
    """Use exported MT5 CSV data when data/cloud_training is available."""
    data_dir = Path(os.getenv("CLOUD_TRAINING_DATA_DIR", "data/cloud_training"))
    if not data_dir.exists():
        return False

    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        return False

    # Bind and verify cloud training evaluation policy against CSV dataset
    from app.ml.training_policy import bootstrap_cloud_training_policy
    bootstrap_cloud_training_policy(data_dir)

    from app.data.fetcher import DataFetcher

    def fetch_ohlcv_from_csv(self, pair: str, timeframe: str = "H1", limit: int = None, use_cache: bool = True):
        if limit is None:
            from app.config import get_lookback_bars
            limit = get_lookback_bars(timeframe)
        csv_path = data_dir / f"{pair}_{timeframe}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=["time"])
            df.set_index("time", inplace=True)
            expected_cols = ["open", "high", "low", "close", "volume"]
            df = df[[c for c in expected_cols if c in df.columns]].dropna()
            df.attrs['data_source'] = 'mt5_csv_export'
            return df.tail(limit)
        return pd.DataFrame()

    DataFetcher.fetch_ohlcv = fetch_ohlcv_from_csv
    print(f"Using exported MT5 training data from {data_dir} ({len(csv_files)} files)")
    return True

def main():
    print("=====================================================")
    print("Automate Analysis Forex - Manual Model Training")
    print("=====================================================")
    print("This script will retrain all models sequentially.")
    print("It may take a while depending on your PC specifications.")
    print("Using all available CPU cores as configured in .env.")
    print("=====================================================")

    install_cloud_data_fetcher()
    
    # Run the synchronous retrain_all_models
    results = retrain_all_models(force_all=True)
    
    print("\nTraining Complete!")
    print(f"Total Models Checked: {results['total_models']}")
    print(f"Successfully Retrained: {results['retrained']}")
    print(f"Failed: {results['failed']}")
    print(f"Skipped: {results['skipped']}")

if __name__ == "__main__":
    main()
