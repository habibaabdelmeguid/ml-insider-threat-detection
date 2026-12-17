from __future__ import annotations

import argparse
from pathlib import Path

from src.models import get_model_registry
from src.pipeline import run_pipeline


DATA_FILE = Path("data/remaining_behavior_ext.csv")
OUTPUT_DIR = Path("outputs")


def parse_args() -> argparse.Namespace:
    registry = get_model_registry()
    parser = argparse.ArgumentParser(description="Run dynamic HR security threat analysis pipeline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_FILE,
        help="Path to input dataset CSV.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(registry.keys()),
        choices=list(registry.keys()),
        help="One or more model keys to train.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_pipeline(dataset_path=args.dataset, selected_model_keys=args.models, output_dir=OUTPUT_DIR)

    print("\nDynamic analysis complete.")
    print("Dataset:", result["dataset_path"])
    print("Selected models:", ", ".join(result["selected_models"]))
    print("Outputs saved to:", OUTPUT_DIR)
    print("-", OUTPUT_DIR / "cleaned_selected_dataset.csv")
    print("-", OUTPUT_DIR / "preprocessed_behavior_data.csv")
    print("-", OUTPUT_DIR / "preprocessed_behavior_features_scaled.csv")
    print("-", OUTPUT_DIR / "target_risk_label.csv")
    print("-", OUTPUT_DIR / "selected_model_comparison_results.csv")
    print("-", OUTPUT_DIR / "selected_model_weights.csv")
    print("-", OUTPUT_DIR / "selected_behavioral_risk_results.csv")
    if not result["feature_importance"].empty:
        print("-", OUTPUT_DIR / "feature_importance.csv")


if __name__ == "__main__":
    main()