# File Guide

这个文件说明当前项目清理后的保留内容，以及每类文件的作用。

## 根目录

- `README.md`
  项目总览、主链路和推荐执行顺序。
- `.gitignore`
  忽略缓存文件和本地敏感配置。

## scripts

- `inspect_hologres_schema.py`
  探查表结构和样本字段。
- `build_close_model_dataset.py`
  重建训练数据集。
- `compare_label_windows.py`
  对比不同关停预测窗口。
- `train_close_warning_model.py`
  训练 `model_score` 风险模型。
- `backtest_close_policy.py`
  搜索候选停投阈值。
- `compare_close_strategies.py`
  对比不同停投策略的利润表现。
- `rolling_close_strategy_backtest.py`
  做周度稳定性回测。
- `backtest_tiered_close_policy.py`
  回测分层停投方案。
- `backtest_auto_close_policy.py`
  回测当前自动停投方案。
- `score_auto_close_production.py`
  生成生产停投名单。
- `backtest_bayesian_stop_policy.py`
  独立评估贝叶斯收益后验方案。
- `render_strategy_report.py`
  生成最终可读报告。

## src/ad_pipeline/sql

- `build_close_model_dataset.sql`
  真实建样本 SQL，供 `build_close_model_dataset.py` 调用。

## data

- `close_model_dataset.csv`
  当前训练、回测、生产打分共用的数据底表。

## outputs

- `close_warning_metrics.json`
  模型基础指标。
- `close_warning_holdout_predictions.csv`
  holdout 样本逐行预测分数。
- `label_window_comparison.json`
  `4h / 12h / 24h` 标签窗口对比结果。
- `close_policy_report.json`
  候选阈值与策略搜索报告。
- `close_strategy_comparison.json`
  模型策略与简单规则对比结果。
- `rolling_close_strategy_backtest.json`
  周度滚动回测汇总。
- `rolling_close_strategy_backtest.csv`
  周度滚动回测明细。
- `tiered_close_policy_backtest.json`
  分层停投回测汇总。
- `tiered_close_policy_backtest_weekly.csv`
  分层停投周度明细。
- `auto_close_policy_report.json`
  当前自动停投策略的正式回测报告。
- `auto_close_candidates.csv`
  最新小时快照下的自动停投候选。
- `strategy_report.md`
  文字版策略报告。
- `strategy_report.html`
  网页版策略报告。

## outputs/models

- `close_warning_sgd.joblib`
  当前生产使用的风险模型。

## outputs/schema_probe

- `schema_report.json`
  Hologres 字段结构和样例结果。
- `schema_summary.csv`
  字段结构摘要。

## outputs/bayesian

- `bayesian_stop_policy_report.json`
  贝叶斯后验收益策略评估报告。
- `bayesian_stop_policy_detail.csv`
  贝叶斯方案命中明细。


