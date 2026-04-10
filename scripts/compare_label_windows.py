from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "label_window_comparison.json"

LEAKAGE_COLUMNS = {
    "label",
    "close_hour",
    "stat_day",
    "stat_ts",
    "ad_create_time",
    "ad_channel_advertising_id",
    "advertising_id",
    "ad_channel_project_id",
    "advertising_name",
    "ad_channel_status",
    "ad_channel_first_status",
    "ad_channel_second_status",
}


def build_label(df: pd.DataFrame, hours: int) -> pd.Series:
    return (
        df["close_hour"].notna()
        & (df["stat_ts"] >= df["close_hour"].dt.floor("h") - pd.to_timedelta(hours, unit="h"))
        & (df["stat_ts"] < df["close_hour"].dt.floor("h"))
    ).astype(int)


def select_numeric_features(df: pd.DataFrame) -> list[str]:
    features = []
    for column in df.columns:
        if column in LEAKAGE_COLUMNS or column.startswith("label_"):
            continue
        if pd.api.types.is_numeric_dtype(df[column]) and df[column].notna().any():
            features.append(column)
    return features


def precision_at_top_k(actual: pd.Series, probability: np.ndarray, ratio: float) -> float:
    k = max(int(len(actual) * ratio), 1)
    order = np.argsort(-probability)[:k]
    return float(actual.iloc[order].mean())


def run_one_window(df: pd.DataFrame, hours: int, feature_columns: list[str]) -> dict:
    label_column = f"label_{hours}h"
    df[label_column] = build_label(df, hours)
    split_date = df["stat_ts"].max().normalize() - pd.Timedelta(days=14)
    train_df = df[df["stat_ts"] < split_date].copy()
    test_df = df[df["stat_ts"] >= split_date].copy()

    y_train = train_df[label_column].astype(int)
    y_test = test_df[label_column].astype(int)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            (
                "model",
                SGDClassifier(
                    loss="log_loss",
                    class_weight="balanced",
                    max_iter=2000,
                    tol=1e-3,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(train_df[feature_columns], y_train)
    proba = model.predict_proba(test_df[feature_columns])[:, 1]

    return {
        "label_hours": hours,
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "train_positive_rows": int(y_train.sum()),
        "test_positive_rows": int(y_test.sum()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "top_1pct_precision": precision_at_top_k(y_test, proba, 0.01),
        "top_5pct_precision": precision_at_top_k(y_test, proba, 0.05),
        "top_10pct_precision": precision_at_top_k(y_test, proba, 0.10),
    }


def main() -> None:
    df = pd.read_csv(DATASET_PATH, parse_dates=["stat_ts", "close_hour", "stat_day"], low_memory=False)
    if "ad_create_time" in df.columns:
        df["ad_create_time"] = pd.to_datetime(df["ad_create_time"], errors="coerce")
        df["ad_age_hours"] = (
            (df["stat_ts"] - df["ad_create_time"]).dt.total_seconds().div(3600).clip(lower=0)
        )

    feature_columns = select_numeric_features(df)
    results = [run_one_window(df.copy(), hours, feature_columns) for hours in [4, 12, 24]]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
