from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from preprocess import (
    ROOT,
    build_preprocessor,
    load_training_data,
    make_classification_dataset,
    make_regression_dataset,
    split_dataset,
)

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - exercised only when xgboost is unavailable.
    XGBRegressor = None


def regression_models() -> dict[str, object]:
    models: dict[str, object] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=0.001, max_iter=5000),
        "RandomForest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
            eval_metric="rmse",
        )
    return models


def train_regressor(output_dir: Path):
    df = load_training_data()
    X, y = make_regression_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    results = {}
    for name, model in regression_models().items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        y_true_orig = np.expm1(y_test)
        y_pred_orig = np.expm1(preds)
        results[name] = {
            "r2": r2_score(y_test, preds),
            "mae": mean_absolute_error(y_true_orig, y_pred_orig),
            "rmse": np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)),
            "rmsle": np.sqrt(mean_squared_error(y_test, preds)),
            "pipe": pipe,
        }
        print(
            f"{name:18s} | R2={results[name]['r2']:.4f} | "
            f"MAE=${results[name]['mae']:,.0f} | RMSLE={results[name]['rmsle']:.4f}"
        )

    best_name = max(results, key=lambda model_name: results[model_name]["r2"])
    best_pipe = results[best_name]["pipe"]
    joblib.dump(best_pipe, output_dir / "best_regressor.pkl")
    joblib.dump(best_pipe, output_dir / "tuned_xgb_regressor.pkl")
    print(f"Best regressor: {best_name}")
    return best_name, results[best_name]


def train_classifier(output_dir: Path):
    df = load_training_data()
    X, y = make_classification_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y, stratify=True)

    pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    f1_macro = f1_score(y_test, preds, average="macro")
    joblib.dump(pipe, output_dir / "best_classifier.pkl")
    print(f"RandomForestClassifier | Accuracy={accuracy:.4f} | F1-macro={f1_macro:.4f}")
    return {"accuracy": accuracy, "f1_macro": f1_macro, "pipe": pipe}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train house price regression and tier classification models.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models",
        help="Directory where trained .pkl model files will be written.",
    )
    parser.add_argument(
        "--skip-classifier",
        action="store_true",
        help="Train only the regression model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing models to {args.output_dir}")
    train_regressor(args.output_dir)
    if not args.skip_classifier:
        train_classifier(args.output_dir)


if __name__ == "__main__":
    main()
