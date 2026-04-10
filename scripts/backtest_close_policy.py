from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "close_warning_sgd.joblib"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "close_policy_report.json"
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "outputs" / "close_policy_candidates.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="回测广告关停策略并推荐生产阈值")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="输入数据集路径")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="模型路径")
    parser.add_argument("--report-output", default=str(DEFAULT_REPORT_PATH), help="策略报告输出路径")
    parser.add_argument(
        "--candidates-output",
        default=str(DEFAULT_CANDIDATES_PATH),
        help="最佳策略命中的 holdout 候选样本输出路径",
    )
    parser.add_argument(
        "--min-age-grid",
        default="6,12,24,48",
        help="策略搜索的最小投放小时数，逗号分隔",
    )
    parser.add_argument(
        "--quantile-grid",
        default="0.90,0.95,0.97,0.98,0.99,0.995",
        help="策略搜索的风险分数分位数，逗号分隔",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["stat_ts", "close_hour", "stat_day"], low_memory=False)
    if "ad_create_time" in df.columns:
        df["ad_create_time"] = pd.to_datetime(df["ad_create_time"], errors="coerce")
        df["ad_age_hours"] = (
            (df["stat_ts"] - df["ad_create_time"]).dt.total_seconds().div(3600).clip(lower=0)
        )
    return df


def build_forward_window_sums(
    df: pd.DataFrame, hours: int, value_columns: list[str]
) -> pd.DataFrame:
    df = df.sort_values(["ad_channel_advertising_id", "stat_ts"]).copy()
    for column in value_columns:
        df[f"future_{hours}h_{column}"] = 0.0
    df[f"future_{hours}h_rows"] = 0

    for _, index in df.groupby("ad_channel_advertising_id").groups.items():
        group = df.loc[index].sort_values("stat_ts")
        ts = group["stat_ts"].to_numpy(dtype="datetime64[ns]")
        end_ts = ts + np.timedelta64(hours, "h")
        end_idx = np.searchsorted(ts, end_ts, side="right")
        start_idx = np.arange(len(group)) + 1

        for column in value_columns:
            values = group[column].fillna(0.0).to_numpy(dtype=float)
            cumsum = np.concatenate(([0.0], np.cumsum(values)))
            future_values = cumsum[end_idx] - cumsum[np.minimum(start_idx, len(group))]
            df.loc[group.index, f"future_{hours}h_{column}"] = future_values

        df.loc[group.index, f"future_{hours}h_rows"] = np.maximum(end_idx - start_idx, 0)

    revenue_col = f"future_{hours}h_total_revenue"
    cost_col = f"future_{hours}h_cost"
    df[f"future_{hours}h_profit"] = df[revenue_col] - df[cost_col]
    df[f"stop_net_gain_{hours}h"] = -df[f"future_{hours}h_profit"]
    return df


def choose_first_trigger(df: pd.DataFrame, threshold: float, min_age_hours: int) -> pd.DataFrame:
    eligible = df[(df["risk_score"] >= threshold) & (df["hours_since_start"] >= min_age_hours)].copy()
    if eligible.empty:
        return eligible
    eligible = eligible.sort_values(["ad_channel_advertising_id", "stat_ts", "risk_score"])
    return eligible.groupby("ad_channel_advertising_id", as_index=False).first()


def evaluate_policy(
    holdout_df: pd.DataFrame,
    threshold: float,
    min_age_hours: int,
    horizon_hours: int,
    holdout_totals: dict[str, float],
) -> dict:
    stops = choose_first_trigger(holdout_df, threshold, min_age_hours)
    total_ads = int(holdout_df["ad_channel_advertising_id"].nunique())
    if stops.empty:
        return {
            "threshold": threshold,
            "min_age_hours": min_age_hours,
            "ads_total": total_ads,
            "ads_stopped": 0,
            "stop_rate": 0.0,
            "baseline_subset_future_cost": 0.0,
            "baseline_subset_future_revenue": 0.0,
            "baseline_subset_future_profit": 0.0,
            "future_cost_saved": 0.0,
            "future_revenue_lost": 0.0,
            "future_profit_removed": 0.0,
            "net_gain_from_stop": 0.0,
            "avg_net_gain_per_stop": 0.0,
            "profit_uplift_vs_subset_cost_pct": 0.0,
            "profit_uplift_vs_subset_abs_profit_pct": None,
            "affected_cost_share_of_holdout_pct": 0.0,
            "affected_profit_share_of_holdout_pct": 0.0,
            "positive_label_precision": 0.0,
            "bad_stop_rate": 0.0,
        }

    cost_col = f"future_{horizon_hours}h_cost"
    revenue_col = f"future_{horizon_hours}h_total_revenue"
    profit_col = f"future_{horizon_hours}h_profit"
    gain_col = f"stop_net_gain_{horizon_hours}h"

    bad_stop_rate = float((stops[profit_col] > 0).mean())
    baseline_cost = float(stops[cost_col].sum())
    baseline_revenue = float(stops[revenue_col].sum())
    baseline_profit = float(stops[profit_col].sum())
    net_gain = float(stops[gain_col].sum())
    return {
        "threshold": float(threshold),
        "min_age_hours": int(min_age_hours),
        "ads_total": total_ads,
        "ads_stopped": int(len(stops)),
        "stop_rate": float(len(stops) / total_ads) if total_ads else 0.0,
        "baseline_subset_future_cost": baseline_cost,
        "baseline_subset_future_revenue": baseline_revenue,
        "baseline_subset_future_profit": baseline_profit,
        "future_cost_saved": baseline_cost,
        "future_revenue_lost": baseline_revenue,
        "future_profit_removed": baseline_profit,
        "net_gain_from_stop": net_gain,
        "avg_net_gain_per_stop": float(stops[gain_col].mean()),
        "profit_uplift_vs_subset_cost_pct": float(net_gain / baseline_cost) if baseline_cost else 0.0,
        "profit_uplift_vs_subset_abs_profit_pct": (
            float(net_gain / abs(baseline_profit)) if baseline_profit != 0 else None
        ),
        "affected_cost_share_of_holdout_pct": (
            float(baseline_cost / holdout_totals["total_cost"]) if holdout_totals["total_cost"] else 0.0
        ),
        "affected_profit_share_of_holdout_pct": (
            float(net_gain / abs(holdout_totals["total_profit"])) if holdout_totals["total_profit"] else 0.0
        ),
        "positive_label_precision": float(stops["label_used"].mean()),
        "bad_stop_rate": bad_stop_rate,
    }


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()
    model_path = Path(args.model_path).resolve()
    report_path = Path(args.report_output).resolve()
    candidates_path = Path(args.candidates_output).resolve()

    artifact = joblib.load(model_path)
    df = load_dataset(dataset_path)
    label_hours = int(artifact["label_hours"])
    label_column = f"label_{label_hours}h"

    df[label_column] = (
        df["close_hour"].notna()
        & (df["stat_ts"] >= df["close_hour"].dt.floor("h") - pd.to_timedelta(label_hours, unit="h"))
        & (df["stat_ts"] < df["close_hour"].dt.floor("h"))
    ).astype(int)

    feature_columns = artifact["feature_columns"]
    model = artifact["model"]
    split_date = pd.to_datetime(artifact["split_date"])

    df["risk_score"] = model.predict_proba(df[feature_columns])[:, 1]
    df["label_used"] = df[label_column]
    df = build_forward_window_sums(df, label_hours, ["cost", "total_revenue"])

    holdout_df = df[df["stat_ts"] >= split_date].copy()
    holdout_totals = {
        "total_cost": float(holdout_df["cost"].fillna(0.0).sum()),
        "total_revenue": float(holdout_df["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(
            holdout_df["total_revenue"].fillna(0.0).sum() - holdout_df["cost"].fillna(0.0).sum()
        ),
    }
    quantiles = [float(item) for item in args.quantile_grid.split(",") if item.strip()]
    min_age_grid = [int(item) for item in args.min_age_grid.split(",") if item.strip()]
    score_thresholds = sorted({float(holdout_df["risk_score"].quantile(q)) for q in quantiles})

    evaluations = []
    for threshold in score_thresholds:
        for min_age_hours in min_age_grid:
            evaluations.append(
                evaluate_policy(holdout_df, threshold, min_age_hours, label_hours, holdout_totals)
            )

    ranked = sorted(
        evaluations,
        key=lambda item: (
            item["net_gain_from_stop"],
            item["positive_label_precision"],
            -item["bad_stop_rate"],
        ),
        reverse=True,
    )
    best = ranked[0]

    best_candidates = choose_first_trigger(
        holdout_df,
        threshold=best["threshold"],
        min_age_hours=best["min_age_hours"],
    ).copy()
    best_candidates = best_candidates.sort_values("risk_score", ascending=False)

    report = {
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "label_hours": label_hours,
        "split_date": split_date.strftime("%Y-%m-%d"),
        "holdout_subset_totals": holdout_totals,
        "search_space": {
            "quantiles": quantiles,
            "min_age_grid": min_age_grid,
        },
        "best_policy": best,
        "production_hint": {
            "absolute_threshold": best["threshold"],
            "min_age_hours": best["min_age_hours"],
            "target_stop_rate": best["stop_rate"],
        },
        "top_policies": ranked[:10],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    best_candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Best policy candidates saved to: {candidates_path}")


if __name__ == "__main__":
    main()
