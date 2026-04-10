from __future__ import annotations

import json
from html import escape
from pathlib import Path
from numbers import Number

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MD_PATH = OUTPUT_DIR / "strategy_report.md"
HTML_PATH = OUTPUT_DIR / "strategy_report.html"


def load_json(path: str) -> dict:
    return json.loads((OUTPUT_DIR / path).read_text(encoding="utf-8"))


def fmt_num(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def fmt_pct(value) -> str:
    if value is None:
        return "-"
    if not isinstance(value, Number):
        return str(value)
    return f"{value * 100:.2f}%"


def md_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    headers = "| " + " | ".join(title for title, _ in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        vals = []
        for _, key in columns:
            value = row.get(key)
            if "pct" in key or "rate" in key or "precision" in key:
                vals.append(fmt_pct(value))
            else:
                vals.append(fmt_num(value))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([headers, sep, *body])


def html_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    thead = "<tr>" + "".join(f"<th>{escape(title)}</th>" for title, _ in columns) + "</tr>"
    trs = []
    for row in rows:
        tds = []
        for _, key in columns:
            value = row.get(key)
            if "pct" in key or "rate" in key or "precision" in key:
                text = fmt_pct(value)
            else:
                text = fmt_num(value)
            tds.append(f"<td>{escape(text)}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead>{thead}</thead><tbody>{''.join(trs)}</tbody></table>"


def main() -> None:
    auto_policy = load_json("auto_close_policy_report.json")
    strategy_cmp = load_json("close_strategy_comparison.json")
    rolling = load_json("rolling_close_strategy_backtest.json")
    tiered = load_json("tiered_close_policy_backtest.json")

    auto_candidates_path = OUTPUT_DIR / "auto_close_candidates.csv"
    auto_candidates_count = 0
    if auto_candidates_path.exists():
        auto_candidates_count = len(pd.read_csv(auto_candidates_path))

    auto_cfg = auto_policy["auto_policy"]
    auto_overall = auto_policy["overall_result"]
    holdout_totals = auto_policy["holdout_totals"]

    compare_rows = strategy_cmp["results"]
    compare_columns = [
        ("Strategy", "strategy_name"),
        ("Ads", "ads_triggered"),
        ("Profit Change", "profit_change_until_close"),
        ("Cost Affected", "baseline_subset_cost_until_close"),
        ("Bad Stop Rate", "bad_stop_rate"),
        ("Lead Hours P50", "median_lead_hours"),
    ]

    tier_rows = [
        {"tier": tier, **values}
        for tier, values in tiered["overall_tier_results"].items()
    ]
    tier_columns = [
        ("Tier", "tier"),
        ("Ads", "ads_triggered"),
        ("Profit Change", "profit_change_until_close"),
        ("Cost Affected", "baseline_subset_cost_until_close"),
        ("Bad Stop Rate", "bad_stop_rate"),
        ("Trigger Rate", "trigger_rate"),
    ]

    weekly_rows = []
    weekly_csv_path = OUTPUT_DIR / "rolling_close_strategy_backtest.csv"
    if weekly_csv_path.exists():
        weekly_df = pd.read_csv(weekly_csv_path)
        weekly_rows = weekly_df[
            weekly_df["strategy_name"].isin(["model_conservative", "model_best_net_gain", "simple_rule_top_2pct"])
        ].to_dict(orient="records")
    weekly_columns = [
        ("Week", "week_start"),
        ("Strategy", "strategy_name"),
        ("Period Profit", "period_total_profit"),
        ("Profit Change", "profit_change_until_close"),
        ("Trigger Rate", "trigger_rate"),
        ("Bad Stop Rate", "bad_stop_rate"),
    ]

    md = f"""# 自动关停策略报告

## 当前推荐策略

- 规则：`model_score >= {auto_cfg['threshold']:.4f}` 且 `hours_since_start >= {auto_cfg['min_age_hours']}` 且 `roi_r6h_mean <= {auto_cfg['max_recent_roi']:.1f}`
- 目标：全自动关停，不做人工审核
- 最新生产快照自动关停候选数：`{auto_candidates_count}`

## 关键结论

- 回测子集总消耗：`{fmt_num(holdout_totals['total_cost'])}`
- 回测子集总收入：`{fmt_num(holdout_totals['total_revenue'])}`
- 回测子集总利润：`{fmt_num(holdout_totals['total_profit'])}`
- 自动关停命中广告数：`{fmt_num(auto_overall['ads_triggered'])}`，占比 `"{fmt_pct(auto_overall['trigger_rate'])}"`
- 自动关停可减少后续亏损：`{fmt_num(auto_overall['profit_change_until_close'])}`
- 受影响后续消耗：`{fmt_num(auto_overall['baseline_subset_cost_until_close'])}`
- 相对受影响子集成本的利润提升：`{fmt_pct(auto_overall['profit_uplift_vs_subset_cost_pct'])}`
- 相对整个回测亏损池的利润挽回：`{fmt_pct(auto_overall['affected_profit_share_of_holdout_pct'])}`
- 误停率：`{fmt_pct(auto_overall['bad_stop_rate'])}`
- 中位提前关停时间：`{fmt_num(auto_overall['median_lead_hours'])}` 小时

## 策略对比

{md_table(compare_rows, compare_columns)}

## 分层规则回测

{md_table(tier_rows, tier_columns)}

## 周度稳定性

- 自动关停正收益周占比：`{fmt_pct(auto_policy['weekly_summary']['positive_week_rate'])}`
- 自动关停总周度利润提升：`{fmt_num(auto_policy['weekly_summary']['total_profit_change_until_close'])}`
- 自动关停最差周利润提升：`{fmt_num(auto_policy['weekly_summary']['worst_week_profit_change'])}`
- 自动关停最好周利润提升：`{fmt_num(auto_policy['weekly_summary']['best_week_profit_change'])}`

{md_table(weekly_rows, weekly_columns) if weekly_rows else '无周度明细'}

## 产物位置

- 自动关停回测：`outputs/auto_close_policy_report.json`
- 策略对比：`outputs/close_strategy_comparison.json`
- 周度回测：`outputs/rolling_close_strategy_backtest.json`
- 分层回测：`outputs/tiered_close_policy_backtest.json`
- 生产候选：`outputs/auto_close_candidates.csv`
"""

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>自动关停策略报告</title>
  <style>
    body {{ font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 32px; color: #1f2937; background: #f7f6f2; }}
    h1,h2 {{ color: #102a43; }}
    .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 4px 18px rgba(16,42,67,0.06); }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .metric {{ background: #f0f4f8; border-radius: 10px; padding: 12px 14px; }}
    .metric .label {{ font-size: 12px; color: #486581; }}
    .metric .value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; padding: 10px 8px; text-align: left; font-size: 14px; }}
    th {{ background: #f8fafc; }}
    ul {{ margin: 0; padding-left: 20px; }}
    code {{ background: #eef2f7; padding: 2px 6px; border-radius: 6px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>自动关停策略报告</h1>
    <p>当前推荐策略：<code>model_score &gt;= {auto_cfg['threshold']:.4f}</code> 且 <code>hours_since_start &gt;= {auto_cfg['min_age_hours']}</code> 且 <code>roi_r6h_mean &lt;= {auto_cfg['max_recent_roi']:.1f}</code></p>
    <p>最新生产快照自动关停候选数：<strong>{auto_candidates_count}</strong></p>
  </div>

  <div class="card">
    <h2>关键指标</h2>
    <div class="metrics">
      <div class="metric"><div class="label">回测子集总消耗</div><div class="value">{fmt_num(holdout_totals['total_cost'])}</div></div>
      <div class="metric"><div class="label">回测子集总利润</div><div class="value">{fmt_num(holdout_totals['total_profit'])}</div></div>
      <div class="metric"><div class="label">自动关停命中广告</div><div class="value">{fmt_num(auto_overall['ads_triggered'])}</div></div>
      <div class="metric"><div class="label">减少后续亏损</div><div class="value">{fmt_num(auto_overall['profit_change_until_close'])}</div></div>
      <div class="metric"><div class="label">利润提升/受影响成本</div><div class="value">{fmt_pct(auto_overall['profit_uplift_vs_subset_cost_pct'])}</div></div>
      <div class="metric"><div class="label">误停率</div><div class="value">{fmt_pct(auto_overall['bad_stop_rate'])}</div></div>
    </div>
  </div>

  <div class="card">
    <h2>策略对比</h2>
    {html_table(compare_rows, compare_columns)}
  </div>

  <div class="card">
    <h2>分层规则回测</h2>
    {html_table(tier_rows, tier_columns)}
  </div>

  <div class="card">
    <h2>周度稳定性</h2>
    <ul>
      <li>自动关停正收益周占比：{fmt_pct(auto_policy['weekly_summary']['positive_week_rate'])}</li>
      <li>自动关停总周度利润提升：{fmt_num(auto_policy['weekly_summary']['total_profit_change_until_close'])}</li>
      <li>自动关停最差周利润提升：{fmt_num(auto_policy['weekly_summary']['worst_week_profit_change'])}</li>
      <li>自动关停最好周利润提升：{fmt_num(auto_policy['weekly_summary']['best_week_profit_change'])}</li>
    </ul>
    {html_table(weekly_rows, weekly_columns) if weekly_rows else '<p>无周度明细</p>'}
  </div>
</body>
</html>
"""

    MD_PATH.write_text(md, encoding="utf-8")
    HTML_PATH.write_text(html, encoding="utf-8")
    print(MD_PATH)
    print(HTML_PATH)


if __name__ == "__main__":
    main()
