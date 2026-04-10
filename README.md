# Advertisement Auto Stop

当前项目已收敛为一套“广告自动停投”方案，主目标是：

- 从 Hologres 重建广告小时级样本
- 训练临近关停风险模型
- 基于历史利润回测选择停投阈值
- 产出可接生产接口的自动停投名单

## 当前主链路

1. `scripts/inspect_hologres_schema.py`
   用于探查 Hologres 表结构，确认字段和时间口径。
2. `scripts/build_close_model_dataset.py`
   从 Hologres 抽取并生成 `data/close_model_dataset.csv`。
3. `scripts/compare_label_windows.py`
   比较 `4h / 12h / 24h` 标签窗口效果。
4. `scripts/train_close_warning_model.py`
   训练 `model_score` 模型并输出 holdout 指标与预测。
5. `scripts/backtest_close_policy.py`
   在历史数据上搜索分数阈值与最优关停策略。
6. `scripts/compare_close_strategies.py`
   对比模型策略与简单规则的历史利润表现。
7. `scripts/rolling_close_strategy_backtest.py`
   做按周滚动回测，验证策略稳定性。
8. `scripts/backtest_tiered_close_policy.py`
   回测分层关停策略。
9. `scripts/backtest_auto_close_policy.py`
   回测当前最终自动停投策略。
10. `scripts/score_auto_close_production.py`
    对最新小时快照打分，生成自动停投名单。
11. `scripts/backtest_bayesian_stop_policy.py`
    独立评估贝叶斯/经验后验收益方案，不覆盖当前生产方案。
12. `scripts/render_strategy_report.py`
    生成便于查看的 Markdown / HTML 策略报告。

## 当前关键文件

- `data/close_model_dataset.csv`
  当前真实训练与回测数据集。
- `src/ad_pipeline/sql/build_close_model_dataset.sql`
  重建关停样本的核心 SQL。
- `outputs/models/close_warning_sgd.joblib`
  当前使用的风险模型。
- `outputs/close_warning_metrics.json`
  模型 holdout 指标。
- `outputs/close_policy_report.json`
  分数阈值搜索与候选策略结果。
- `outputs/auto_close_policy_report.json`
  当前自动停投生产策略的正式回测结果。
- `outputs/auto_close_candidates.csv`
  最新时刻自动停投候选。
- `outputs/strategy_report.md`
  当前方案的文字版报告。
- `outputs/strategy_report.html`
  当前方案的网页查看版报告。
- `outputs/bayesian/bayesian_stop_policy_report.json`
  新利润后验方案的独立评估结果。

## 推荐执行顺序

```bash
python scripts/inspect_hologres_schema.py
python scripts/build_close_model_dataset.py
python scripts/compare_label_windows.py
python scripts/train_close_warning_model.py
python scripts/backtest_close_policy.py
python scripts/backtest_auto_close_policy.py
python scripts/score_auto_close_production.py
python scripts/render_strategy_report.py
```

## 项目说明

- 当前生产推荐规则不是“见高分就停”，而是：
  `model_score >= threshold` 且 `hours_since_start >= 6` 且 `roi_r6h_mean <= 1.0`
- 贝叶斯方案已独立评估，但目前未超过现有自动停投策略，因此未替换生产方案。

更详细的文件说明见 [docs/FILE_GUIDE.md](docs/FILE_GUIDE.md)。
