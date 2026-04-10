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
JSON_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "rolling_close_strategy_backtest.json"
CSV_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "rolling_close_strategy_backtest.csv"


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


def build_simple_rule_scores(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    roi_component = 1.0 - work["roi_r6h_mean"].fillna(work["roi"]).fillna(0.0).clip(lower=0, upper=3) / 3.0
    ctr_component = 1.0 - work["ctr_r6h_mean"].fillna(work["ctr"]).fillna(0.0).clip(lower=0, upper=0.2) / 0.2
    cvr_component = 1.0 - work["cvr"].fillna(0.0).clip(lower=0, upper=1.0)
    report_component = work["report_r6h_mean"].fillna(work["report_max"]).fillna(0.0).clip(lower=0, upper=5) / 5.0
    spend_component = work["cost_r6h_mean"].fillna(work["cost"]).fillna(0.0).clip(lower=0, upper=5000) / 5000.0
    work["rule_score"] = (
        0.40 * roi_component
        + 0.20 * ctr_component
        + 0.20 * cvr_component
        + 0.10 * report_component
        + 0.10 * spend_component
    )
    return work


def pick_first_trigger(df: pd.DataFrame, score_col: str, threshold: float, min_age_hours: int) -> pd.DataFrame:
    eligible = df[(df[score_col] >= threshold) & (df["hours_since_start"] >= min_age_hours)].copy()
    if eligible.empty:
        return eligible
    eligible = eligible.sort_values(
        ["ad_channel_advertising_id", "stat_ts", score_col],
        ascending=[True, True, False],
    )
    return eligible.groupby("ad_channel_advertising_id", as_index=False).first()


def summarize_period(period_df: pd.DataFrame) -> dict[str, float]:
    total_cost = float(period_df["cost"].fillna(0.0).sum())
    total_revenue = float(period_df["total_revenue"].fillna(0.0).sum())
    total_profit = total_revenue - total_cost
    return {
        "period_total_cost": total_cost,
        "period_total_revenue": total_revenue,
        "period_total_profit": total_profit,
    }


def evaluate_strategy_on_period(
    period_df: pd.DataFrame,
    *,
    strategy_name: str,
    score_col: str,
    threshold: float,
    min_age_hours: int,
) -> dict:
    triggered = pick_first_trigger(period_df, score_col, threshold, min_age_hours)
    ads_total = int(period_df["ad_channel_advertising_id"].nunique())
    period_totals = summarize_period(period_df)

    if triggered.empty:
        return {
            "strategy_name": strategy_name,
            "ads_total": ads_total,
            "ads_triggered": 0,
            "trigger_rate": 0.0,
            **period_totals,
            "baseline_subset_cost_until_close": 0.0,
            "baseline_subset_revenue_until_close": 0.0,
            "baseline_subset_profit_until_close": 0.0,
            "profit_change_until_close": 0.0,
            "profit_uplift_vs_period_cost_pct": 0.0,
            "profit_uplift_vs_period_abs_profit_pct": (
                0.0 if period_totals["period_total_profit"] != 0 else None
            ),
            "bad_stop_rate": 0.0,
            "label_precision": 0.0,
            "median_lead_hours": None,
        }

    lead_hours = (triggered["close_hour"] - triggered["stat_ts"]).dt.total_seconds().div(3600)
    baseline_cost = float(triggered["remaining_cost_until_close"].sum())
    baseline_revenue = float(triggered["remaining_total_revenue_until_close"].sum())
    baseline_profit = float(triggered["remaining_profit_until_close"].sum())
    profit_change = float(triggered["stop_gain_until_close"].sum())
    period_profit = period_totals["period_total_profit"]

    return {
        "strategy_name": strategy_name,
        "ads_total": ads_total,
        "ads_triggered": int(len(triggered)),
        "trigger_rate": float(len(triggered) / ads_total) if ads_total else 0.0,
        **period_totals,
        "baseline_subset_cost_until_close": baseline_cost,
        "baseline_subset_revenue_until_close": baseline_revenue,
        "baseline_subset_profit_until_close": baseline_profit,
        "profit_change_until_close": profit_change,
        "profit_uplift_vs_period_cost_pct": (
            float(profit_change / period_totals["period_total_cost"])
            if period_totals["period_total_cost"]
            else 0.0
        ),
        "profit_uplift_vs_period_abs_profit_pct": (
            float(profit_change / abs(period_profit)) if period_profit != 0 else None
        ),
        "bad_stop_rate": float((triggered["remaining_profit_until_close"] > 0).mean()),
        "label_precision": float(triggered["label_used"].mean()),
        "median_lead_hours": float(lead_hours.median()),
    }


def aggregate_strategy(period_rows: list[dict]) -> dict:
    rows = pd.DataFrame(period_rows)
    positive_periods = rows["profit_change_until_close"] > 0
    return {
        "periods": int(len(rows)),
        "positive_periods": int(positive_periods.sum()),
        "positive_period_rate": float(positive_periods.mean()) if len(rows) else 0.0,
        "total_period_profit_change": float(rows["profit_change_until_close"].sum()),
        "mean_period_profit_change": float(rows["profit_change_until_close"].mean()),
        "median_period_profit_change": float(rows["profit_change_until_close"].median()),
        "worst_period_profit_change": float(rows["profit_change_until_close"].min()),
        "best_period_profit_change": float(rows["profit_change_until_close"].max()),
        "mean_profit_uplift_vs_period_cost_pct": float(rows["profit_uplift_vs_period_cost_pct"].mean()),
        "mean_bad_stop_rate": float(rows["bad_stop_rate"].mean()),
        "mean_trigger_rate": float(rows["trigger_rate"].mean()),
    }


def main() -> None:
    df = load_dataset(DATASET_PATH)
    artifact = joblib.load(MODEL_PATH)
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    label_hours = int(artifact["label_hours"])
    split_date = pd.to_datetime(artifact["split_date"])

    df["label_used"] = build_label(df, label_hours)
    df["model_score"] = artifact["model"].predict_proba(df[artifact["feature_columns"]])[:, 1]
    df = build_simple_rule_scores(df)
    df = build_remaining_until_close(df, ["cost", "total_revenue"])

    holdout = df[(df["stat_ts"] >= split_date) & df["close_hour"].notna()].copy()
    holdout = holdout[holdout["stat_ts"] < holdout["close_hour"]].copy()
    holdout["week_start"] = holdout["stat_ts"].dt.to_period("W-MON").apply(lambda p: p.start_time)

    strategies = [
        {
            "strategy_name": "model_best_net_gain",
            "score_col": "model_score",
            "threshold": float(policy["best_policy"]["threshold"]),
            "min_age_hours": 6,
        },
        {
            "strategy_name": "model_conservative",
            "score_col": "model_score",
            "threshold": float(policy["top_policies"][1]["threshold"]),
            "min_age_hours": 6,
        },
        {
            "strategy_name": "model_wait_12h",
            "score_col": "model_score",
            "threshold": float(policy["best_policy"]["threshold"]),
            "min_age_hours": 12,
        },
        {
            "strategy_name": "simple_rule_top_2pct",
            "score_col": "rule_score",
            "threshold": float(holdout["rule_score"].quantile(0.98)),
            "min_age_hours": 6,
        },
    ]

    period_results: list[dict] = []
    for week_start, period_df in holdout.groupby("week_start"):
        for strategy in strategies:
            row = evaluate_strategy_on_period(period_df, **strategy)
            row["week_start"] = pd.Timestamp(week_start).strftime("%Y-%m-%d")
            period_results.append(row)

    period_df = pd.DataFrame(period_results).sort_values(["week_start", "strategy_name"])
    summary = {
        strategy["strategy_name"]: aggregate_strategy(
            [row for row in period_results if row["strategy_name"] == strategy["strategy_name"]]
        )
        for strategy in strategies
    }

    payload = {
        "dataset_path": str(DATASET_PATH),
        "model_path": str(MODEL_PATH),
        "policy_path": str(POLICY_PATH),
        "holdout_closed_ads": int(holdout["ad_channel_advertising_id"].nunique()),
        "holdout_rows": int(len(holdout)),
        "weeks": sorted(period_df["week_start"].unique().tolist()),
        "strategy_summary": summary,
    }

    JSON_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    CSV_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    period_df.to_csv(CSV_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Weekly detail saved to: {CSV_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
