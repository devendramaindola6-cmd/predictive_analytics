from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"

REGRESSION_DROP_COLUMNS = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "Id"]


def load_training_data(path: Path = TRAIN_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBaths"] = df["FullBath"] + 0.5 * df["HalfBath"]
    df["HouseAge"] = 2010 - df["YearBuilt"]
    df["RemodAge"] = 2010 - df["YearRemodAdd"]
    df["IsRemodeled"] = (df["YearBuilt"] != df["YearRemodAdd"]).astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = X.select_dtypes(include="object").columns.tolist()
    numeric_columns = X.select_dtypes(exclude="object").columns.tolist()

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ]
    )


def make_regression_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    prepared = df.drop(columns=REGRESSION_DROP_COLUMNS, errors="ignore")
    prepared = add_engineered_features(prepared)

    numeric_columns = prepared.select_dtypes(include=[np.number]).columns.drop("SalePrice")
    skewed = prepared[numeric_columns].apply(lambda column: column.skew()).abs()
    skewed_columns = skewed[skewed > 0.75].index
    prepared[skewed_columns] = np.log1p(prepared[skewed_columns].clip(lower=0))

    y = np.log1p(prepared["SalePrice"])
    X = prepared.drop(columns=["SalePrice"])
    return X, y


def make_classification_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["Id", "SalePrice"], errors="ignore")
    y = pd.qcut(
        df["SalePrice"],
        q=4,
        labels=["Budget", "Mid", "Premium", "Luxury"],
    )
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    stratify: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
):
    stratify_values = y if stratify else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )


def main() -> None:
    df = load_training_data()
    X_reg, y_reg = make_regression_dataset(df)
    X_clf, y_clf = make_classification_dataset(df)

    print(f"Loaded {len(df):,} rows from {TRAIN_PATH}")
    print(f"Regression matrix: {X_reg.shape[0]:,} rows x {X_reg.shape[1]:,} columns")
    print(f"Classification matrix: {X_clf.shape[0]:,} rows x {X_clf.shape[1]:,} columns")
    print(f"Regression target range: {np.expm1(y_reg).min():,.0f} - {np.expm1(y_reg).max():,.0f}")
    print("Classification target counts:")
    print(y_clf.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
