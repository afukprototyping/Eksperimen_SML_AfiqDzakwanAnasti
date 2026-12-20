"""Automated preprocessing pipeline for IBM Telco Customer Churn dataset.

Converted from Eksperimen_AfiqDzakwanAnasti.ipynb to support reproducible,
automated preprocessing locally and via GitHub Actions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = BASE_DIR / "telco_churn_raw" / "Telco-Customer-Churn.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "telco_churn_preprocessing"
TARGET_COL = "Churn"
ID_COL = "customerID"
CONTINUOUS_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(raw_path: Path) -> pd.DataFrame:
    """Load raw CSV dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    return pd.read_csv(raw_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Customer Churn data matching notebook experimentation."""
    cleaned = df.copy()

    # 1. Drop identifier column (no predictive value)
    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    # 2. Coerce TotalCharges (contains blank whitespace strings) to numeric
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(
            cleaned["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )

    # 3. Strip whitespace on object columns
    object_cols = cleaned.select_dtypes(include=["object"]).columns.tolist()
    for col in object_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # 4. Drop exact duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 5. Handle missing values in target (if any) and encode target Yes/No -> 1/0
    cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    if cleaned[TARGET_COL].dtype == object:
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"No": 0, "Yes": 1})
    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    # 6. Ensure SeniorCitizen is integer/categorical-friendly numeric
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = pd.to_numeric(
            cleaned["SeniorCitizen"], errors="coerce"
        ).fillna(0).astype(int)

    # 7. Binning tenure into lifecycle segments (mirrors notebook step)
    if "tenure" in cleaned.columns:
        cleaned["tenure_group"] = pd.cut(
            cleaned["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12m", "13-24m", "25-48m", "49-72m"],
        ).astype(str)

    return cleaned


def cap_outliers_iqr(
    X_train: pd.DataFrame, X_test: pd.DataFrame, cols: list[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clip continuous outliers using IQR bounds fitted on training data only."""
    X_train_capped = X_train.copy()
    X_test_capped = X_test.copy()

    for col in cols:
        if col not in X_train_capped.columns:
            continue
        series = X_train_capped[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        X_train_capped[col] = X_train_capped[col].clip(lower=lower, upper=upper)
        X_test_capped[col] = X_test_capped[col].clip(lower=lower, upper=upper)

    return X_train_capped, X_test_capped


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer for numeric & categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def preprocess_data(
    raw_path: Path = DEFAULT_RAW_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Run full automated preprocessing and persist train-ready outputs.

    Returns:
        X_train_df, X_test_df, y_train, y_test
    """
    raw_df = load_data(raw_path)
    cleaned_df = clean_data(raw_df)

    X = cleaned_df.drop(columns=[TARGET_COL])
    y = cleaned_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit IQR outlier bounds on training set only (prevent data leakage)
    X_train, X_test = cap_outliers_iqr(X_train, X_test, CONTINUOUS_COLS)

    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)

    # Persist processed datasets and fitted preprocessor pipeline
    output_dir.mkdir(parents=True, exist_ok=True)

    train_processed = X_train_df.copy()
    train_processed[TARGET_COL] = y_train.values
    test_processed = X_test_df.copy()
    test_processed[TARGET_COL] = y_test.values

    train_path = output_dir / "train_processed.csv"
    test_path = output_dir / "test_processed.csv"
    preprocessor_path = output_dir / "preprocessor.joblib"
    columns_path = output_dir / "feature_columns.csv"

    train_processed.to_csv(train_path, index=False)
    test_processed.to_csv(test_path, index=False)
    joblib.dump(preprocessor, preprocessor_path)
    pd.DataFrame(columns=X.columns).to_csv(columns_path, index=False)

    print(f"Raw shape: {raw_df.shape}")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Train processed shape: {train_processed.shape} -> {train_path}")
    print(f"Test processed shape:  {test_processed.shape} -> {test_path}")
    print(f"Saved preprocessor:    {preprocessor_path}")

    return X_train_df, X_test_df, y_train, y_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated preprocessing for Telco Customer Churn dataset."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to raw CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save processed datasets and artifacts.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_data(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
