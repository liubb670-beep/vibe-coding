from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "close_warning_sgd.joblib"
POLICY_PATH = PROJECT_ROOT / "outputs" / "close_policy_report.json"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "auto_close_policy_report.json"


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["stat_ts", "close_hour", "stat_day"], low_memory=False)
    if "ad_create_time" in df.columns:
        df["ad_create_time"] = pd.to_datetime(df["ad_create_time"], errors="coerce")
        df["ad_age_hours"] = (
            (df["stat_ts"] - df["ad_create_time"]).dt.total_seconds().div(3600).clip(lower=0)
        )
    return df


def build_label(df: pd.DataFrame, hours: int) -> pd.Series:
    return (
        df["close_hour"].notna()
        & (df["stat_ts"] >= df["close_hour"].dt.floor("h") - pd.to_timedelta(hours, unit="h"))
        & (df["stat_ts"] < df["close_hour"].dt.floor("h"))
    ).astype(int)


def build_remaining_until_close(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ad_channel_advertising_id", "stat_ts"]).copy()
    for col in ["cost", "total_revenue"]:
        df[f"remaining_{col}_until_close"] = 0.0

    for _, index in df.groupby("ad_channel_advertising_id").groups.items():
        group = df.loc[index].sort_values("stat_ts")
        for col in ["cost", "total_revenue"]:
            values = group[col].fillna(0.0).to_numpy(dtype=float)
            remaining = np.cumsum(values[::-1])[::-1] - values
            df.loc[group.index, f"remaining_{col}_until_close"] = remaining

    df["remaining_profit_until_close"] = (
        df["remaining_total_revenue_until_close"] - df["remaining_cost_until_close"]
    )
    df["stop_gain_until_close"] = -df["remaining_profit_until_close"]
    return df


def pick_auto_stops(
    df: pd.DataFrame,
    *,
    threshold: float,
    min_age_hours: int,
    max_recent_roi: float,
) -> pd.DataFrame:
    recent_roi = df["roi_r6h_mean"].fillna(df["roi"]).fillna(0.0)
    eligible = df[
        (df["model_score"] >= threshold)
        & (df["hours_since_start"] >= min_age_hours)
        & (recent_roi <= max_recent_roi)
    ].copy()
    if eligible.empty:
        return eligible
    eligible = eligible.sort_values(
        ["ad_channel_advertising_id", "stat_ts", "model_score"],
        ascending=[True, True, False],
    )
    return eligible.groupby("ad_channel_advertising_id", as_index=False).first()


def summarize(triggered: pd.DataFrame, totals: dict[str, float]) -> dict:
    if triggered.empty:
        return {
            "ads_triggered": 0,
            "trigger_rate": 0.0,
            "baseline_subset_cost_until_close": 0.0,
            "baseline_subset_revenue_until_close": 0.0,
            "baseline_subset_profit_until_close": 0.0,
            "profit_change_until_close": 0.0,
            "avg_profit_change_per_trigger": 0.0,
            "profit_uplift_vs_subset_cost_pct": 0.0,
            "profit_uplift_vs_subset_abs_profit_pct": None,
            "affected_cost_share_of_holdout_pct": 0.0,
            "affected_profit_share_of_holdout_pct": 0.0,
            "bad_stop_rate": 0.0,
            "label_precision": 0.0,
            "median_lead_hours": None,
            "p90_lead_hours": None,
        }

    baseline_cost = float(triggered["remaining_cost_until_close"].sum())
    baseline_revenue = float(triggered["remaining_total_revenue_until_close"].sum())
    baseline_profit = float(triggered["remaining_profit_until_close"].sum())
    profit_change = float(triggered["stop_gain_until_close"].sum())
    lead_hours = (triggered["close_hour"] - triggered["stat_ts"]).dt.total_seconds().div(3600)

    return {
        "ads_triggered": int(len(triggered)),
        "trigger_rate": float(len(triggered) / totals["ads_total"]) if totals["ads_total"] else 0.0,
        "baseline_subset_cost_until_close": baseline_cost,
        "baseline_subset_revenue_until_close": baseline_revenue,
        "baseline_subset_profit_until_close": baseline_profit,
        "profit_change_until_close": profit_change,
        "avg_profit_change_per_trigger": float(profit_change / len(triggered)),
        "profit_uplift_vs_subset_cost_pct": float(profit_change / baseline_cost) if baseline_cost else 0.0,
        "profit_uplift_vs_subset_abs_profit_pct": (
            float(profit_change / abs(baseline_profit)) if baseline_profit != 0 else None
        ),
        "affected_cost_share_of_holdout_pct": float(baseline_cost / totals["total_cost"]) if totals["total_cost"] else 0.0,
        "affected_profit_share_of_holdout_pct": (
            float(profit_change / abs(totals["total_profit"])) if totals["total_profit"] else 0.0
        ),
        "bad_stop_rate": float((triggered["remaining_profit_until_close"] > 0).mean()),
        "label_precision": float(triggered["label_used"].mean()),
        "median_lead_hours": float(lead_hours.median()),
        "p90_lead_hours": float(lead_hours.quantile(0.9)),
    }


def main() -> None:
    df = load_dataset(DATASET_PATH)
    artifact = joblib.load(MODEL_PATH)
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    label_hours = int(artifact["label_hours"])
    split_date = pd.to_datetime(artifact["split_date"])
    threshold = float(policy["top_policies"][1]["threshold"])
    min_age_hours = 6
    max_recent_roi = 1.0

    df["label_used"] = build_label(df, label_hours)
    df["model_score"] = artifact["model"].predict_proba(df[artifact["feature_columns"]])[:, 1]
    df = build_remaining_until_close(df)

    holdout = df[(df["stat_ts"] >= split_date) & df["close_hour"].notna()].copy()
    holdout = holdout[holdout["stat_ts"] < holdout["close_hour"]].copy()
    holdout["week_start"] = holdout["stat_ts"].dt.to_period("W-MON").apply(lambda p: p.start_time)

    totals = {
        "ads_total": int(holdout["ad_channel_advertising_id"].nunique()),
        "total_cost": float(holdout["cost"].fillna(0.0).sum()),
        "total_revenue": float(holdout["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(holdout["total_revenue"].fillna(0.0).sum() - holdout["cost"].fillna(0.0).sum()),
    }

    overall_triggered = pick_auto_stops(
        holdout,
        threshold=threshold,
        min_age_hours=min_age_hours,
        max_recent_roi=max_recent_roi,
    )

    weekly_rows = []
    for week_start, week_df in holdout.groupby("week_start"):
        week_totals = {
            "ads_total": int(week_df["ad_channel_advertising_id"].nunique()),
            "total_cost": float(week_df["cost"].fillna(0.0).sum()),
            "total_revenue": float(week_df["total_revenue"].fillna(0.0).sum()),
            "total_profit": float(week_df["total_revenue"].fillna(0.0).sum() - week_df["cost"].fillna(0.0).sum()),
        }
        triggered = pick_auto_stops(
            week_df,
            threshold=threshold,
            min_age_hours=min_age_hours,
            max_recent_roi=max_recent_roi,
        )
        row = {
            "week_start": pd.Timestamp(week_start).strftime("%Y-%m-%d"),
            "period_ads_total": week_totals["ads_total"],
            "period_total_cost": week_totals["total_cost"],
            "period_total_revenue": week_totals["total_revenue"],
            "period_total_profit": week_totals["total_profit"],
        }
        row.update(summarize(triggered, week_totals))
        weekly_rows.append(row)

    weekly_df = pd.DataFrame(weekly_rows)
    positive_weeks = weekly_df["profit_change_until_close"] > 0

    payload = {
        "dataset_path": str(DATASET_PATH),
        "model_path": str(MODEL_PATH),
        "policy_path": str(POLICY_PATH),
        "auto_policy": {
            "threshold": threshold,
            "min_age_hours": min_age_hours,
            "max_recent_roi": max_recent_roi,
        },
        "holdout_totals": totals,
        "overall_result": summarize(overall_triggered, totals),
        "weekly_summary": {
            "weeks": int(len(weekly_df)),
            "positive_weeks": int(positive_weeks.sum()),
            "positive_week_rate": float(positive_weeks.mean()) if len(weekly_df) else 0.0,
            "total_profit_change_until_close": float(weekly_df["profit_change_until_close"].sum()),
            "mean_profit_change_until_close": float(weekly_df["profit_change_until_close"].mean()),
            "median_profit_change_until_close": float(weekly_df["profit_change_until_close"].median()),
            "worst_week_profit_change": float(weekly_df["profit_change_until_close"].min()),
            "best_week_profit_change": float(weekly_df["profit_change_until_close"].max()),
            "mean_bad_stop_rate": float(weekly_df["bad_stop_rate"].mean()),
        },
        "weekly_detail": weekly_rows,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
