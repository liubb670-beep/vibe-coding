from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "close_warning_sgd.joblib"
CURRENT_POLICY_PATH = PROJECT_ROOT / "outputs" / "auto_close_policy_report.json"
BAYES_DIR = PROJECT_ROOT / "outputs" / "bayesian"
REPORT_PATH = BAYES_DIR / "bayesian_stop_policy_report.json"
DETAIL_PATH = BAYES_DIR / "bayesian_stop_policy_detail.csv"


AGE_BINS = [-1, 6, 12, 24, 48, 96, 99999]
AGE_LABELS = ["0_6h", "6_12h", "12_24h", "24_48h", "48_96h", "96h_plus"]
ROI_BINS = [-999999, 0, 0.5, 1.0, 1.5, 3.0, 999999]
ROI_LABELS = ["le_0", "0_0.5", "0.5_1.0", "1.0_1.5", "1.5_3.0", "gt_3.0"]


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


def build_feature_buckets(train_df: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    quantiles = np.linspace(0, 1, 11)
    edges = sorted(set(float(train_df["model_score"].quantile(q)) for q in quantiles))
    if len(edges) < 3:
        edges = [0.0, 0.5, 1.0]
    if edges[0] > 0.0:
        edges = [0.0] + edges
    if edges[-1] < 1.0:
        edges = edges + [1.0]

    work = df.copy()
    work["score_bucket"] = pd.cut(
        work["model_score"],
        bins=edges,
        include_lowest=True,
        duplicates="drop",
    ).astype(str)
    recent_roi = work["roi_r6h_mean"].fillna(work["roi"]).fillna(0.0)
    work["roi_bucket"] = pd.cut(
        recent_roi,
        bins=ROI_BINS,
        labels=ROI_LABELS,
        include_lowest=True,
    ).astype(str)
    work["age_bucket"] = pd.cut(
        work["hours_since_start"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    ).astype(str)
    return work, edges


def build_empirical_bayes_tables(train_df: pd.DataFrame) -> dict:
    global_mean = float(train_df["stop_gain_until_close"].mean())
    global_positive_rate = float((train_df["stop_gain_until_close"] > 0).mean())
    mean_prior_strength = 20.0
    prob_prior_strength = 20.0
    alpha0 = global_positive_rate * prob_prior_strength
    beta0 = (1.0 - global_positive_rate) * prob_prior_strength

    def summarize(group_cols: list[str]) -> pd.DataFrame:
        stats = (
            train_df.groupby(group_cols, dropna=False)
            .agg(
                n=("stop_gain_until_close", "size"),
                mean_gain=("stop_gain_until_close", "mean"),
                positive_cnt=("stop_gain_until_close", lambda x: int((x > 0).sum())),
            )
            .reset_index()
        )
        stats["posterior_mean_gain"] = (
            stats["n"] * stats["mean_gain"] + mean_prior_strength * global_mean
        ) / (stats["n"] + mean_prior_strength)
        stats["posterior_positive_prob"] = (
            stats["positive_cnt"] + alpha0
        ) / (stats["n"] + alpha0 + beta0)
        return stats

    return {
        "global_mean_gain": global_mean,
        "global_positive_rate": global_positive_rate,
        "full": summarize(["score_bucket", "age_bucket", "roi_bucket"]),
        "score_age": summarize(["score_bucket", "age_bucket"]),
        "score_only": summarize(["score_bucket"]),
    }


def apply_empirical_bayes(df: pd.DataFrame, tables: dict) -> pd.DataFrame:
    work = df.copy()

    full = tables["full"].rename(
        columns={
            "posterior_mean_gain": "full_mean_gain",
            "posterior_positive_prob": "full_positive_prob",
            "n": "full_n",
        }
    )
    score_age = tables["score_age"].rename(
        columns={
            "posterior_mean_gain": "score_age_mean_gain",
            "posterior_positive_prob": "score_age_positive_prob",
            "n": "score_age_n",
        }
    )
    score_only = tables["score_only"].rename(
        columns={
            "posterior_mean_gain": "score_only_mean_gain",
            "posterior_positive_prob": "score_only_positive_prob",
            "n": "score_only_n",
        }
    )

    work = work.merge(
        full[["score_bucket", "age_bucket", "roi_bucket", "full_mean_gain", "full_positive_prob", "full_n"]],
        on=["score_bucket", "age_bucket", "roi_bucket"],
        how="left",
    )
    work = work.merge(
        score_age[["score_bucket", "age_bucket", "score_age_mean_gain", "score_age_positive_prob", "score_age_n"]],
        on=["score_bucket", "age_bucket"],
        how="left",
    )
    work = work.merge(
        score_only[["score_bucket", "score_only_mean_gain", "score_only_positive_prob", "score_only_n"]],
        on=["score_bucket"],
        how="left",
    )

    work["posterior_mean_gain"] = (
        work["full_mean_gain"]
        .combine_first(work["score_age_mean_gain"])
        .combine_first(work["score_only_mean_gain"])
        .fillna(tables["global_mean_gain"])
    )
    work["posterior_positive_prob"] = (
        work["full_positive_prob"]
        .combine_first(work["score_age_positive_prob"])
        .combine_first(work["score_only_positive_prob"])
        .fillna(tables["global_positive_rate"])
    )
    work["posterior_support"] = (
        work["full_n"].combine_first(work["score_age_n"]).combine_first(work["score_only_n"]).fillna(0)
    )
    return work


def pick_stops(
    df: pd.DataFrame,
    *,
    prob_threshold: float,
    gain_threshold: float,
    min_age_hours: int,
    max_recent_roi: float,
) -> pd.DataFrame:
    recent_roi = df["roi_r6h_mean"].fillna(df["roi"]).fillna(0.0)
    eligible = df[
        (df["posterior_positive_prob"] >= prob_threshold)
        & (df["posterior_mean_gain"] >= gain_threshold)
        & (df["hours_since_start"] >= min_age_hours)
        & (recent_roi <= max_recent_roi)
    ].copy()
    if eligible.empty:
        return eligible
    eligible = eligible.sort_values(
        ["ad_channel_advertising_id", "stat_ts", "posterior_positive_prob", "posterior_mean_gain"],
        ascending=[True, True, False, False],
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
            "avg_posterior_positive_prob": None,
            "avg_posterior_mean_gain": None,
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
        "avg_posterior_positive_prob": float(triggered["posterior_positive_prob"].mean()),
        "avg_posterior_mean_gain": float(triggered["posterior_mean_gain"].mean()),
    }


def evaluate_weekly(
    df: pd.DataFrame,
    *,
    prob_threshold: float,
    gain_threshold: float,
    min_age_hours: int,
    max_recent_roi: float,
) -> list[dict]:
    rows = []
    for week_start, week_df in df.groupby("week_start"):
        totals = {
            "ads_total": int(week_df["ad_channel_advertising_id"].nunique()),
            "total_cost": float(week_df["cost"].fillna(0.0).sum()),
            "total_revenue": float(week_df["total_revenue"].fillna(0.0).sum()),
            "total_profit": float(week_df["total_revenue"].fillna(0.0).sum() - week_df["cost"].fillna(0.0).sum()),
        }
        triggered = pick_stops(
            week_df,
            prob_threshold=prob_threshold,
            gain_threshold=gain_threshold,
            min_age_hours=min_age_hours,
            max_recent_roi=max_recent_roi,
        )
        row = {
            "week_start": pd.Timestamp(week_start).strftime("%Y-%m-%d"),
            "period_ads_total": totals["ads_total"],
            "period_total_cost": totals["total_cost"],
            "period_total_revenue": totals["total_revenue"],
            "period_total_profit": totals["total_profit"],
        }
        row.update(summarize(triggered, totals))
        rows.append(row)
    return rows


def main() -> None:
    df = load_dataset(DATASET_PATH)
    artifact = joblib.load(MODEL_PATH)
    current_policy = json.loads(CURRENT_POLICY_PATH.read_text(encoding="utf-8"))

    label_hours = int(artifact["label_hours"])
    test_start = pd.to_datetime(artifact["split_date"])
    valid_start = test_start - pd.Timedelta(days=14)

    df["label_used"] = build_label(df, label_hours)
    df["model_score"] = artifact["model"].predict_proba(df[artifact["feature_columns"]])[:, 1]
    df = build_remaining_until_close(df)
    df = df[df["close_hour"].notna() & (df["stat_ts"] < df["close_hour"])].copy()
    df["week_start"] = df["stat_ts"].dt.to_period("W-MON").apply(lambda p: p.start_time)

    train_df = df[df["stat_ts"] < valid_start].copy()
    valid_df = df[(df["stat_ts"] >= valid_start) & (df["stat_ts"] < test_start)].copy()
    test_df = df[df["stat_ts"] >= test_start].copy()

    train_df, score_edges = build_feature_buckets(train_df, train_df)
    tables = build_empirical_bayes_tables(train_df)
    valid_df, _ = build_feature_buckets(train_df, valid_df)
    test_df, _ = build_feature_buckets(train_df, test_df)
    valid_df = apply_empirical_bayes(valid_df, tables)
    test_df = apply_empirical_bayes(test_df, tables)

    valid_totals = {
        "ads_total": int(valid_df["ad_channel_advertising_id"].nunique()),
        "total_cost": float(valid_df["cost"].fillna(0.0).sum()),
        "total_revenue": float(valid_df["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(valid_df["total_revenue"].fillna(0.0).sum() - valid_df["cost"].fillna(0.0).sum()),
    }

    search_results = []
    for prob_threshold in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        for gain_threshold in [0, 100, 200, 300, 500]:
            for min_age_hours in [6, 12, 24]:
                for max_recent_roi in [1.5, 1.0, 0.8]:
                    triggered = pick_stops(
                        valid_df,
                        prob_threshold=prob_threshold,
                        gain_threshold=gain_threshold,
                        min_age_hours=min_age_hours,
                        max_recent_roi=max_recent_roi,
                    )
                    summary = summarize(triggered, valid_totals)
                    weekly_rows = evaluate_weekly(
                        valid_df,
                        prob_threshold=prob_threshold,
                        gain_threshold=gain_threshold,
                        min_age_hours=min_age_hours,
                        max_recent_roi=max_recent_roi,
                    )
                    positive_weeks = float(
                        np.mean([row["profit_change_until_close"] > 0 for row in weekly_rows])
                    ) if weekly_rows else 0.0
                    search_results.append(
                        {
                            "prob_threshold": prob_threshold,
                            "gain_threshold": gain_threshold,
                            "min_age_hours": min_age_hours,
                            "max_recent_roi": max_recent_roi,
                            "profit_change_until_close": summary["profit_change_until_close"],
                            "bad_stop_rate": summary["bad_stop_rate"],
                            "ads_triggered": summary["ads_triggered"],
                            "positive_week_rate": positive_weeks,
                            "avg_profit_change_per_trigger": summary["avg_profit_change_per_trigger"],
                        }
                    )

    search_df = pd.DataFrame(search_results)
    search_df["objective"] = (
        search_df["profit_change_until_close"]
        - 10000 * search_df["bad_stop_rate"]
        + 5000 * search_df["positive_week_rate"]
    )
    best_row = search_df.sort_values(
        ["positive_week_rate", "profit_change_until_close", "avg_profit_change_per_trigger", "bad_stop_rate"],
        ascending=[False, False, False, True],
    ).iloc[0].to_dict()

    test_totals = {
        "ads_total": int(test_df["ad_channel_advertising_id"].nunique()),
        "total_cost": float(test_df["cost"].fillna(0.0).sum()),
        "total_revenue": float(test_df["total_revenue"].fillna(0.0).sum()),
        "total_profit": float(test_df["total_revenue"].fillna(0.0).sum() - test_df["cost"].fillna(0.0).sum()),
    }

    bayes_triggered = pick_stops(
        test_df,
        prob_threshold=float(best_row["prob_threshold"]),
        gain_threshold=float(best_row["gain_threshold"]),
        min_age_hours=int(best_row["min_age_hours"]),
        max_recent_roi=float(best_row["max_recent_roi"]),
    )
    bayes_overall = summarize(bayes_triggered, test_totals)
    bayes_weekly = evaluate_weekly(
        test_df,
        prob_threshold=float(best_row["prob_threshold"]),
        gain_threshold=float(best_row["gain_threshold"]),
        min_age_hours=int(best_row["min_age_hours"]),
        max_recent_roi=float(best_row["max_recent_roi"]),
    )
    bayes_positive_weeks = int(sum(row["profit_change_until_close"] > 0 for row in bayes_weekly))

    current_overall = current_policy["overall_result"]
    current_weekly = current_policy["weekly_detail"]

    payload = {
        "dataset_path": str(DATASET_PATH),
        "base_model_path": str(MODEL_PATH),
        "current_auto_policy_path": str(CURRENT_POLICY_PATH),
        "score_bucket_edges": score_edges,
        "data_sufficiency": {
            "train_rows": int(len(train_df)),
            "valid_rows": int(len(valid_df)),
            "test_rows": int(len(test_df)),
            "train_ads": int(train_df["ad_channel_advertising_id"].nunique()),
            "valid_ads": int(valid_df["ad_channel_advertising_id"].nunique()),
            "test_ads": int(test_df["ad_channel_advertising_id"].nunique()),
            "train_mean_stop_gain": float(train_df["stop_gain_until_close"].mean()),
            "train_positive_gain_rate": float((train_df["stop_gain_until_close"] > 0).mean()),
        },
        "bayesian_policy": {
            "prob_threshold": float(best_row["prob_threshold"]),
            "gain_threshold": float(best_row["gain_threshold"]),
            "min_age_hours": int(best_row["min_age_hours"]),
            "max_recent_roi": float(best_row["max_recent_roi"]),
        },
        "validation_search_top10": search_df.sort_values(
            ["positive_week_rate", "profit_change_until_close", "avg_profit_change_per_trigger", "bad_stop_rate"],
            ascending=[False, False, False, True],
        ).head(10).to_dict(orient="records"),
        "test_comparison": {
            "bayesian_overall": bayes_overall,
            "bayesian_weekly": {
                "weeks": len(bayes_weekly),
                "positive_weeks": bayes_positive_weeks,
                "positive_week_rate": float(bayes_positive_weeks / len(bayes_weekly)) if bayes_weekly else 0.0,
                "total_profit_change_until_close": float(sum(row["profit_change_until_close"] for row in bayes_weekly)),
                "detail": bayes_weekly,
            },
            "current_auto_overall": current_overall,
            "current_auto_weekly": current_weekly,
        },
        "field_recommendations": {
            "existing_dataset_is_enough_for_first_bayesian_layer": True,
            "why": [
                "当前数据已包含小时级消耗、收入、ROI、CTR、CVR、素材互动和广告年龄，足够做经验贝叶斯后验收益估计。",
                "已有真实关停结果，可估计‘如果更早停会少亏多少钱’的后验期望。"
            ],
            "recommended_new_fields_for_next_iteration": [
                "关停原因/策略来源字段：区分系统策略关停、人工关停、预算耗尽、审核失败等不同终局。",
                "更稳定的商业目标字段：如投放目标、出价方式、ROI 目标、预算类型、预算剩余。",
                "更完整的内容字段：素材标签、文案/视频类型、题材、长度、生成方式。",
                "更真实的价值字段：毛利、回收窗口、LTV 或后续充值回传，避免仅用短期收入。"
            ],
        },
    }

    BAYES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not bayes_triggered.empty:
        bayes_triggered.to_csv(DETAIL_PATH, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(DETAIL_PATH, index=False, encoding="utf-8-sig")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
