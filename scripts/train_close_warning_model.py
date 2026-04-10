from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "close_warning_sgd.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "outputs" / "close_warning_metrics.json"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "close_warning_holdout_predictions.csv"

LEAKAGE_COLUMNS = {
    "label",
    "label_4h",
    "label_12h",
    "label_24h",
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

CORE_ACTIVITY_COLUMNS = [
    "cost",
    "show_number",
    "click_number",
    "convert_number",
    "total_revenue",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练广告关停预警基线模型")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="输入数据集路径")
    parser.add_argument("--model-output", default=str(DEFAULT_MODEL_PATH), help="模型输出路径")
    parser.add_argument("--metrics-output", default=str(DEFAULT_METRICS_PATH), help="指标输出路径")
    parser.add_argument(
        "--predictions-output",
        default=str(DEFAULT_PREDICTIONS_PATH),
        help="Holdout 预测输出路径",
    )
    parser.add_argument("--test-days", type=int, default=14, help="回测 holdout 天数，默认 14")
    parser.add_argument(
        "--label-hours",
        type=int,
        default=12,
        help="正样本窗口小时数，默认 12，推荐 12 或 24",
    )
    parser.add_argument(
        "--drop-core-zero",
        action="store_true",
        help="过滤 cost/show/click/convert/revenue 全为 0 的行。",
    )
    return parser.parse_args()


def safe_json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_label(df: pd.DataFrame, label_hours: int) -> pd.Series:
    return (
        df["close_hour"].notna()
        & (df["stat_ts"] >= df["close_hour"].dt.floor("h") - pd.to_timedelta(label_hours, unit="h"))
        & (df["stat_ts"] < df["close_hour"].dt.floor("h"))
    ).astype(int)


def drop_core_zero_rows(df: pd.DataFrame) -> pd.DataFrame:
    existing = [column for column in CORE_ACTIVITY_COLUMNS if column in df.columns]
    if not existing:
        return df
    keep_mask = df[existing].fillna(0).sum(axis=1) > 0
    return df[keep_mask].copy()


def load_dataset(path: Path, label_hours: int, drop_zero: bool) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["stat_ts", "close_hour", "stat_day"], low_memory=False)
    if "ad_create_time" in df.columns:
        df["ad_create_time"] = pd.to_datetime(df["ad_create_time"], errors="coerce")
        df["ad_age_hours"] = (
            (df["stat_ts"] - df["ad_create_time"]).dt.total_seconds().div(3600).clip(lower=0)
        )
    if drop_zero:
        df = drop_core_zero_rows(df)
    df[f"label_{label_hours}h"] = build_label(df, label_hours)
    return df


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    numeric_columns = []
    for column in df.columns:
        if column in LEAKAGE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[column]) and df[column].notna().any():
            numeric_columns.append(column)
    return numeric_columns


def classification_metrics(actual: pd.Series, probability: np.ndarray) -> dict:
    prediction = (probability >= 0.5).astype(int)
    metrics = {
        "precision_at_0_5": float(precision_score(actual, prediction, zero_division=0)),
        "recall_at_0_5": float(recall_score(actual, prediction, zero_division=0)),
        "f1_at_0_5": float(f1_score(actual, prediction, zero_division=0)),
    }
    if actual.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(actual, probability))
        metrics["average_precision"] = float(average_precision_score(actual, probability))
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None
    return metrics


def precision_at_top_k(actual: pd.Series, probability: np.ndarray, ratio: float) -> float:
    k = max(int(len(actual) * ratio), 1)
    order = np.argsort(-probability)[:k]
    return float(actual.iloc[order].mean())


def recall_at_top_k(actual: pd.Series, probability: np.ndarray, ratio: float) -> float:
    positives = max(int(actual.sum()), 1)
    k = max(int(len(actual) * ratio), 1)
    order = np.argsort(-probability)[:k]
    return float(actual.iloc[order].sum() / positives)


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    model_path = Path(args.model_output).resolve()
    metrics_path = Path(args.metrics_output).resolve()
    predictions_path = Path(args.predictions_output).resolve()

    df = load_dataset(dataset_path, args.label_hours, args.drop_core_zero)
    label_column = f"label_{args.label_hours}h"

    if float(df[label_column].sum()) <= 0:
        raise ValueError(f"数据集中 {label_column} 全为 0，需先修复样本构建 SQL 再训练。")

    feature_columns = select_feature_columns(df)
    if not feature_columns:
        raise ValueError("未找到可训练的数值特征列。")

    split_date = df["stat_ts"].max().normalize() - timedelta(days=args.test_days)
    train_df = df[df["stat_ts"] < split_date].copy()
    test_df = df[df["stat_ts"] >= split_date].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("按当前 test_days 切分后，训练集或测试集为空。")

    if train_df[label_column].nunique() < 2 or test_df[label_column].nunique() < 2:
        raise ValueError("训练集或测试集只有一个类别，无法完成稳定评估。")

    pipeline = Pipeline(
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

    X_train = train_df[feature_columns]
    y_train = train_df[label_column].astype(int)
    X_test = test_df[feature_columns]
    y_test = test_df[label_column].astype(int)

    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]

    test_df = test_df.copy()
    test_df["risk_score"] = proba
    test_df["label_used"] = y_test

    metrics = {
        "dataset_path": str(dataset_path),
        "label_hours": args.label_hours,
        "drop_core_zero": bool(args.drop_core_zero),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "split_date": split_date.strftime("%Y-%m-%d"),
        "feature_count": len(feature_columns),
        "top_1pct_precision": precision_at_top_k(y_test, proba, 0.01),
        "top_5pct_precision": precision_at_top_k(y_test, proba, 0.05),
        "top_10pct_precision": precision_at_top_k(y_test, proba, 0.10),
        "top_1pct_recall": recall_at_top_k(y_test, proba, 0.01),
        "top_5pct_recall": recall_at_top_k(y_test, proba, 0.05),
        "top_10pct_recall": recall_at_top_k(y_test, proba, 0.10),
        "classification": classification_metrics(y_test, proba),
        "features": feature_columns,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "feature_columns": feature_columns,
            "split_date": split_date.strftime("%Y-%m-%d"),
            "label_hours": args.label_hours,
            "drop_core_zero": bool(args.drop_core_zero),
        },
        model_path,
    )
    safe_json_dump(metrics, metrics_path)

    output_columns = [
        column
        for column in [
            "stat_ts",
            "ad_channel_advertising_id",
            "label_used",
            "risk_score",
            "cost",
            "recharge",
            "iaa_amount",
            "roi",
            "ctr",
            "cvr",
            "hours_since_start",
        ]
        if column in test_df.columns
    ]
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    test_df[output_columns].sort_values("risk_score", ascending=False).to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"训练完成，模型保存在: {model_path}")
    print(f"指标保存在: {metrics_path}")
    print(f"Holdout 预测保存在: {predictions_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
