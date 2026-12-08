"""Generate data, compare forecasting models, and save benchmark artifacts."""

from pathlib import Path

import pandas as pd

from src.benchmark import run_benchmark, save_artifacts
from src.data_gen import generate_historical_data, save_historical_data


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "synthetic_exam_data.csv"


def main():
    if not DATA_PATH.exists():
        save_historical_data(generate_historical_data(), DATA_PATH)
    data = pd.read_csv(DATA_PATH)
    results = run_benchmark(data)
    bundle_path = save_artifacts(data, results, ROOT)
    print(f"Rows: {len(data)}")
    print("Validation comparison:")
    print(results["comparison"].round(4).to_string(index=False))
    print(f"Selected model: {results['selected_name']}")
    print("Final test metrics:")
    print(results["metrics"].round(4).to_string(index=False))
    print(f"Observed test range coverage: {results['predictions']['covered'].mean():.1%}")
    print(f"Saved model bundle: {bundle_path}")
    print(f"Saved reports and figures: {ROOT / 'reports'}")


if __name__ == "__main__":
    main()
