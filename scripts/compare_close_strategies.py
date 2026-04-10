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
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "close_strategy_comparison.json"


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


def pick_first_trigger(df: pd.DataFrame, score_col: str, threshold: float, min_age_hours: int) -> pd.DataFrame:
    eligible = df[(df[score_col] >= threshold) & (df["hours_since_start"] >= min_age_hours)].copy()
    if eligible.empty:
        return eligible
    eligible = eligible.sort_values(["ad_channel_advertising_id", "stat_ts", score_col], ascending=[True, True, False])
    return eligible.groupby("ad_channel_advertising_id", as_index=False).first()


def evaluate_strategy(
    df: pd.DataFrame,
    *,
    strategy_name: str,
    score_col: str,
    threshold: float,
    min_age_hours: int,
    holdout_totals: dict[str, float],
) -> dict:
    triggered = pick_first_trigger(df, score_col, threshold, min_age_hours)
    ads_total = int(df["ad_channel_advertising_id"].nunique())
    if triggered.empty:
        return {
            "strategy_name": strategy_name,
            "score_col": score_col,
            "threshold": float(threshold),
            "min_age_hours": int(min_age_hours),
            "ads_total": ads_total,
            "ads_triggered": 0,
            "trigger_rate": 0.0,
            "baseline_subset_cost_until_close": 0.0,
            "baseline_subset_revenue_until_close": 0.0,
            "baseline_subset_profit_until_close": 0.0,
            "cost_saved_until_close": 0.0,
            "revenue_lost_until_close": 0.0,
            "profit_change_until_close": 0.0,
            "avg_profit_change_per_trigger": 0.0,
            "profit_uplift_vs_subset_cost_pct": 0.0,
            "profit_uplift_vs_subset_abs_profit_pct": None,
            "affected_cost_share_of_holdout_pct": 0.0,
            "affected_profit_share_of_holdout_pct": 0.0,
            "bad_stop_rate": 0.0,
            "median_lead_hours": None,
            "p90_lead_hours": None,
            "label_precision": 0.0,
        }

    lead_hours = (triggered["close_hour"] - triggered["stat_ts"]).dt.total_seconds().div(3600)
    baseline_cost = float(triggered["remaining_cost_until_close"].sum())
    baseline_revenue = float(triggered["remaining_total_revenue_until_close"].sum())
    baseline_profit = float(triggered["remaining_profit_until_close"].sum())
    profit_change = float(triggered["stop_gain_until_close"].sum())
    holdout_cost = holdout_totals["total_cost"]
    holdout_profit = holdout_totals["total_profit"]
    return {
        "strategy_name": strategy_name,
        "score_col": score_col,
        "threshold": float(threshold),
        "min_age_hours": int(min_age_hours),
        "ads_total": ads_total,
        "ads_triggered": int(len(triggered)),
        "trigger_rate": float(len(triggered) / ads_total) if ads_total else 0.0,
        "baseline_subset_cost_until_close": baseline_cost,
        "baseline_subset_revenue_until_close": baseline_revenue,
        "baseline_subset_profit_until_close": baseline_profit,
        "cost_saved_until_close": baseline_cost,
        "revenue_lost_until_close": baseline_revenue,
        "profit_change_until_close": profit_change,
        "avg_profit_change_per_trigger": float(triggered["stop_gain_until_close"].mean()),
        "profit_uplift_vs_subset_cost_pct": float(profit_change / baseline_cost) if baseline_cost else 0.0,
        "profit_uplift_vs_subset_abs_profit_pct": (
            float(profit_change / abs(baseline_profit)) if baseline_profit != 0 else None
        ),
        "affected_cost_share_of_holdout_pct": float(baseline_cost / holdout_cost) if holdout_cost else 0.0,
        "affected_profit_share_of_holdout_pct": float(profit_change / abs(holdout_profit)) if holdout_profit else 0.0,
        "bad_stop_rate": float((triggered["remaining_profit_until_close"] > 0).mean()),
        "median_lead_hours": float(lead_hours.median()),
        "p90_lead_hours": float(lead_hours.quantile(0.9)),
        "label_precision": float(triggered["label_used"].mean()),
    }


def build_simple_rule_scores(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    roi_component = 1.0 - work["roi_r6h_mean"].fillna(work["roi"]).fillna(0.0).clip(lower=0, upper=3) / 3.0
    ctr_component = 1.0 - work["ctr_r6h_mean"].fillna(work["ctr"]).fillna(0.0).clip(lower=0, upper=0.2) / 0.2
    cvr_component = 1.0 - work["cvr"].fillna(0.0).clip(lower=0, upper=1.0)
    report_component = work["report_r6h_mean"].fillna(work["report_max"]).fillna(0.0).clip(lower=0, upper=5) / 5.0
    spend_component = work["cost_r6h_mean"].fillna(work["cost"]).fillna(0.0)
    spend_component = spend_component.clip(lower=0, upper=5000) / 5000.0

    work["rule_score"] = (
        0.40 * roi_component
        + 0.20 * ctr_component
        + 0.20 * cvr_component
        + 0.10 * report_component
        + 0.10 * spend_component
    )
    return work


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
    holdout_totals = {
        "total_cost": float(holdout["cost"].fillna(0.0).sum()),
        "total_revenue": float(holdout["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(
            holdout["total_revenue"].fillna(0.0).sum() - holdout["cost"].fillna(0.0).sum()
        ),
    }

    score_thresholds = {
        "model_best": float(policy["best_policy"]["threshold"]),
        "model_conservative": float(policy["top_policies"][1]["threshold"]),
        "model_precision": float(policy["top_policies"][2]["threshold"]),
        "rule_top_2pct": float(holdout["rule_score"].quantile(0.98)),
    }

    results = [
        evaluate_strategy(
            holdout,
            strategy_name="model_best_net_gain",
            score_col="model_score",
            threshold=score_thresholds["model_best"],
            min_age_hours=6,
            holdout_totals=holdout_totals,
        ),
        evaluate_strategy(
            holdout,
            strategy_name="model_conservative",
            score_col="model_score",
            threshold=score_thresholds["model_conservative"],
            min_age_hours=6,
            holdout_totals=holdout_totals,
        ),
        evaluate_strategy(
            holdout,
            strategy_name="model_wait_12h",
            score_col="model_score",
            threshold=score_thresholds["model_best"],
            min_age_hours=12,
            holdout_totals=holdout_totals,
        ),
        evaluate_strategy(
            holdout,
            strategy_name="simple_rule_top_2pct",
            score_col="rule_score",
            threshold=score_thresholds["rule_top_2pct"],
            min_age_hours=6,
            holdout_totals=holdout_totals,
        ),
    ]

    payload = {
        "dataset_path": str(DATASET_PATH),
        "model_path": str(MODEL_PATH),
        "policy_path": str(POLICY_PATH),
        "holdout_closed_ads": int(holdout["ad_channel_advertising_id"].nunique()),
        "holdout_rows": int(len(holdout)),
        "holdout_subset_totals": holdout_totals,
        "results": sorted(results, key=lambda item: item["profit_change_until_close"], reverse=True),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
