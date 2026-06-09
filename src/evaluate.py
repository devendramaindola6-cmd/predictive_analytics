from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from preprocess import ROOT, load_training_data, make_classification_dataset, make_regression_dataset, split_dataset


def existing_model_dir(preferred: Path | None = None) -> Path:
    candidates = []
    if preferred is not None:
        candidates.append(preferred)
    candidates.extend([ROOT / "models", ROOT / "notebooks" / "models"])

    for directory in candidates:
        if (directory / "best_regressor.pkl").exists() and (directory / "best_classifier.pkl").exists():
            return directory
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find trained models. Searched: {searched}")


def evaluate_regressor(model_dir: Path) -> None:
    df = load_training_data()
    X, y = make_regression_dataset(df)
    _, X_test, _, y_test = split_dataset(X, y)

    model = joblib.load(model_dir / "best_regressor.pkl")
    preds = model.predict(X_test)

    y_true_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(preds)
    print("Regression")
    print(f"R2:    {r2_score(y_test, preds):.4f}")
    print(f"MAE:   ${mean_absolute_error(y_true_orig, y_pred_orig):,.0f}")
    print(f"RMSE:  ${np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)):,.0f}")
    print(f"RMSLE: {np.sqrt(mean_squared_error(y_test, preds)):.4f}")


def evaluate_classifier(model_dir: Path) -> None:
    df = load_training_data()
    X, y = make_classification_dataset(df)
    _, X_test, _, y_test = split_dataset(X, y, stratify=True)

    model = joblib.load(model_dir / "best_classifier.pkl")
    model_classes = getattr(model, "classes_", None)
    if model_classes is not None and pd.api.types.is_numeric_dtype(pd.Series(model_classes)):
        y_test = pd.qcut(
            df.loc[X_test.index, "SalePrice"],
            q=4,
            labels=False,
        )
    preds = model.predict(X_test)

    print("\nClassification")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    print("\nClassification report:")
    print(classification_report(y_test, preds))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained house price models.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Directory containing best_regressor.pkl and best_classifier.pkl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = existing_model_dir(args.model_dir)
    print(f"Using models from {model_dir}")
    evaluate_regressor(model_dir)
    evaluate_classifier(model_dir)


if __name__ == "__main__":
    main()
