from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "close_warning_sgd.joblib"
POLICY_PATH = PROJECT_ROOT / "outputs" / "auto_close_policy_report.json"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "auto_close_candidates.csv"


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["stat_ts", "close_hour", "stat_day"], low_memory=False)
    if "ad_create_time" in df.columns:
        df["ad_create_time"] = pd.to_datetime(df["ad_create_time"], errors="coerce")
        df["ad_age_hours"] = (
            (df["stat_ts"] - df["ad_create_time"]).dt.total_seconds().div(3600).clip(lower=0)
        )
    return df


def main() -> None:
    df = load_dataset(DATASET_PATH)
    artifact = joblib.load(MODEL_PATH)
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    snapshot_time = df["stat_ts"].max()
    snapshot = df[df["stat_ts"] == snapshot_time].copy()
    snapshot["model_score"] = artifact["model"].predict_proba(snapshot[artifact["feature_columns"]])[:, 1]

    cfg = policy["auto_policy"]
    recent_roi = snapshot["roi_r6h_mean"].fillna(snapshot["roi"]).fillna(0.0)
    auto_stop = snapshot[
        (snapshot["model_score"] >= cfg["threshold"])
        & (snapshot["hours_since_start"] >= cfg["min_age_hours"])
        & (recent_roi <= cfg["max_recent_roi"])
    ].copy()
    auto_stop["decision"] = "auto_stop"

    keep = [
        column
        for column in [
            "stat_ts",
            "ad_channel_advertising_id",
            "advertising_id",
            "advertising_name",
            "model_score",
            "hours_since_start",
            "cost",
            "recharge",
            "iaa_amount",
            "total_revenue",
            "roi",
            "roi_r6h_mean",
            "ctr",
            "cvr",
            "material_count",
            "decision",
        ]
        if column in auto_stop.columns
    ]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    auto_stop.sort_values("model_score", ascending=False)[keep].to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Snapshot time: {snapshot_time}")
    print(f"Auto stop candidates: {len(auto_stop)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
