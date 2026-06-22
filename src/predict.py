"""Load a saved churn model and score customer-level records."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path("models/churn_model.joblib")


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}. Run src/train.py first.")
    return joblib.load(model_path)


def predict_scores(records: pd.DataFrame, model_path: str | Path = DEFAULT_MODEL_PATH) -> pd.DataFrame:
    """Return churn probabilities for records already at customer grain."""
    artifact = load_model(model_path)
    feature_columns = artifact["feature_columns"]
    model = artifact["model"]

    scoring_frame = records.copy()
    for col in feature_columns:
        if col not in scoring_frame.columns:
            scoring_frame[col] = np.nan
    x_score = scoring_frame[feature_columns].replace([np.inf, -np.inf], np.nan)

    scores = model.predict_proba(x_score)[:, 1]
    output = pd.DataFrame({"churn_score": scores})
    if "customer_id" in records.columns:
        output.insert(0, "customer_id", records["customer_id"].values)
    output["churn_prediction"] = (output["churn_score"] >= artifact.get("threshold", 0.30)).astype(int)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customer-level records for churn risk.")
    parser.add_argument("--input", required=True, help="CSV file with customer-level model features.")
    parser.add_argument("--output", default="reports/predictions.csv", help="Output CSV path.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Saved model artifact path.")
    args = parser.parse_args()

    records = pd.read_csv(args.input)
    predictions = predict_scores(records, args.model_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"Saved predictions: {output_path}")


if __name__ == "__main__":
    main()

