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
JSON_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "tiered_close_policy_backtest.json"
CSV_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "tiered_close_policy_backtest_weekly.csv"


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


def build_remaining_until_close(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    df = df.sort_values(["ad_channel_advertising_id", "stat_ts"]).copy()
    for column in value_columns:
        df[f"remaining_{column}_until_close"] = 0.0

    for _, index in df.groupby("ad_channel_advertising_id").groups.items():
        group = df.loc[index].sort_values("stat_ts")
        for column in value_columns:
            values = group[column].fillna(0.0).to_numpy(dtype=float)
            reverse_cumsum = np.cumsum(values[::-1])[::-1]
            remaining = reverse_cumsum - values
            df.loc[group.index, f"remaining_{column}_until_close"] = remaining

    df["remaining_profit_until_close"] = (
        df["remaining_total_revenue_until_close"] - df["remaining_cost_until_close"]
    )
    df["stop_gain_until_close"] = -df["remaining_profit_until_close"]
    return df


def first_tier_trigger(
    df: pd.DataFrame, *, review_threshold: float, strong_threshold: float, min_age_hours: int
) -> pd.DataFrame:
    eligible = df[
        (df["hours_since_start"] >= min_age_hours) & (df["model_score"] >= review_threshold)
    ].copy()
    if eligible.empty:
        eligible["tier"] = pd.Series(dtype="object")
        return eligible
    eligible = eligible.sort_values(["ad_channel_advertising_id", "stat_ts", "model_score"])
    first_hits = eligible.groupby("ad_channel_advertising_id", as_index=False).first()
    first_hits["tier"] = np.where(
        first_hits["model_score"] >= strong_threshold,
        "strong_stop",
        "review_stop",
    )
    return first_hits


def summarize_subset(triggered: pd.DataFrame, holdout_totals: dict[str, float]) -> dict:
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
        "trigger_rate": float(len(triggered) / holdout_totals["ads_total"]) if holdout_totals["ads_total"] else 0.0,
        "baseline_subset_cost_until_close": baseline_cost,
        "baseline_subset_revenue_until_close": baseline_revenue,
        "baseline_subset_profit_until_close": baseline_profit,
        "profit_change_until_close": profit_change,
        "avg_profit_change_per_trigger": float(profit_change / len(triggered)),
        "profit_uplift_vs_subset_cost_pct": float(profit_change / baseline_cost) if baseline_cost else 0.0,
        "profit_uplift_vs_subset_abs_profit_pct": (
            float(profit_change / abs(baseline_profit)) if baseline_profit != 0 else None
        ),
        "affected_cost_share_of_holdout_pct": (
            float(baseline_cost / holdout_totals["total_cost"]) if holdout_totals["total_cost"] else 0.0
        ),
        "affected_profit_share_of_holdout_pct": (
            float(profit_change / abs(holdout_totals["total_profit"])) if holdout_totals["total_profit"] else 0.0
        ),
        "bad_stop_rate": float((triggered["remaining_profit_until_close"] > 0).mean()),
        "label_precision": float(triggered["label_used"].mean()),
        "median_lead_hours": float(lead_hours.median()),
        "p90_lead_hours": float(lead_hours.quantile(0.9)),
    }


def evaluate_weekly(df: pd.DataFrame, review_threshold: float, strong_threshold: float, min_age_hours: int) -> pd.DataFrame:
    rows = []
    for week_start, week_df in df.groupby("week_start"):
        holdout_totals = {
            "ads_total": int(week_df["ad_channel_advertising_id"].nunique()),
            "total_cost": float(week_df["cost"].fillna(0.0).sum()),
            "total_revenue": float(week_df["total_revenue"].fillna(0.0).sum()),
            "total_profit": float(week_df["total_revenue"].fillna(0.0).sum() - week_df["cost"].fillna(0.0).sum()),
        }
        first_hits = first_tier_trigger(
            week_df,
            review_threshold=review_threshold,
            strong_threshold=strong_threshold,
            min_age_hours=min_age_hours,
        )
        strong_hits = first_hits[first_hits["tier"] == "strong_stop"].copy()
        review_hits = first_hits[first_hits["tier"] == "review_stop"].copy()
        all_hits = first_hits.copy()

        for tier_name, subset in [
            ("strong_stop", strong_hits),
            ("review_stop", review_hits),
            ("all_alerts", all_hits),
        ]:
            row = {
                "week_start": pd.Timestamp(week_start).strftime("%Y-%m-%d"),
                "tier": tier_name,
                "period_ads_total": holdout_totals["ads_total"],
                "period_total_cost": holdout_totals["total_cost"],
                "period_total_revenue": holdout_totals["total_revenue"],
                "period_total_profit": holdout_totals["total_profit"],
            }
            row.update(summarize_subset(subset, holdout_totals))
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_weekly_rows(rows: pd.DataFrame) -> dict:
    positive = rows["profit_change_until_close"] > 0
    return {
        "periods": int(len(rows)),
        "positive_periods": int(positive.sum()),
        "positive_period_rate": float(positive.mean()) if len(rows) else 0.0,
        "total_profit_change_until_close": float(rows["profit_change_until_close"].sum()),
        "mean_profit_change_until_close": float(rows["profit_change_until_close"].mean()),
        "median_profit_change_until_close": float(rows["profit_change_until_close"].median()),
        "mean_profit_uplift_vs_period_cost_pct": float(rows["profit_uplift_vs_subset_cost_pct"].mean()),
        "mean_bad_stop_rate": float(rows["bad_stop_rate"].mean()),
        "mean_trigger_rate": float(rows["trigger_rate"].mean()),
    }


def main() -> None:
    df = load_dataset(DATASET_PATH)
    artifact = joblib.load(MODEL_PATH)
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    label_hours = int(artifact["label_hours"])
    split_date = pd.to_datetime(artifact["split_date"])
    review_threshold = float(policy["best_policy"]["threshold"])
    strong_threshold = float(policy["top_policies"][1]["threshold"])
    min_age_hours = 6

    df["label_used"] = build_label(df, label_hours)
    df["model_score"] = artifact["model"].predict_proba(df[artifact["feature_columns"]])[:, 1]
    df = build_remaining_until_close(df, ["cost", "total_revenue"])

    holdout = df[(df["stat_ts"] >= split_date) & df["close_hour"].notna()].copy()
    holdout = holdout[holdout["stat_ts"] < holdout["close_hour"]].copy()
    holdout["week_start"] = holdout["stat_ts"].dt.to_period("W-MON").apply(lambda p: p.start_time)

    holdout_totals = {
        "ads_total": int(holdout["ad_channel_advertising_id"].nunique()),
        "total_cost": float(holdout["cost"].fillna(0.0).sum()),
        "total_revenue": float(holdout["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(holdout["total_revenue"].fillna(0.0).sum() - holdout["cost"].fillna(0.0).sum()),
    }

    first_hits = first_tier_trigger(
        holdout,
        review_threshold=review_threshold,
        strong_threshold=strong_threshold,
        min_age_hours=min_age_hours,
    )
    strong_hits = first_hits[first_hits["tier"] == "strong_stop"].copy()
    review_hits = first_hits[first_hits["tier"] == "review_stop"].copy()

    overall = {
        "strong_stop": summarize_subset(strong_hits, holdout_totals),
        "review_stop": summarize_subset(review_hits, holdout_totals),
        "all_alerts": summarize_subset(first_hits, holdout_totals),
    }

    weekly_df = evaluate_weekly(
        holdout,
        review_threshold=review_threshold,
        strong_threshold=strong_threshold,
        min_age_hours=min_age_hours,
    )

    payload = {
        "dataset_path": str(DATASET_PATH),
        "model_path": str(MODEL_PATH),
        "policy_path": str(POLICY_PATH),
        "thresholds": {
            "review_threshold": review_threshold,
            "strong_threshold": strong_threshold,
            "min_age_hours": min_age_hours,
        },
        "holdout_totals": holdout_totals,
        "overall_tier_results": overall,
        "weekly_summary": {
            tier: aggregate_weekly_rows(weekly_df[weekly_df["tier"] == tier].copy())
            for tier in ["strong_stop", "review_stop", "all_alerts"]
        },
    }

    JSON_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    CSV_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    weekly_df.to_csv(CSV_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Weekly tier detail saved to: {CSV_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
