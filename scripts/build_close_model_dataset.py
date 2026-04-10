from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from datetime import date
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQL_PATH = PROJECT_ROOT / "src" / "ad_pipeline" / "sql" / "build_close_model_dataset.sql"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "close_model_dataset.csv"
DEFAULT_START_DATE = os.getenv("DATASET_START_DATE", "2026-01-01")
DEFAULT_END_DATE = os.getenv("DATASET_END_DATE", date.today().isoformat())


def get_engine():
    host = os.getenv("HOLOGRES_HOST", "hgprecn-cn-wuf3vnbux003-cn-beijing.hologres.aliyuncs.com")
    port = int(os.getenv("HOLOGRES_PORT", "80"))
    database = os.getenv("HOLOGRES_DATABASE", "roc_new_media_pro")
    user = os.getenv("HOLOGRES_USER", "BASIC$roc_readonly")
    password = os.getenv("HOLOGRES_PASSWORD", "lt99^ziPPjhblrv")
    sslmode = os.getenv("HOLOGRES_SSLMODE", "prefer")

    if not password:
        raise ValueError("缺少 HOLOGRES_PASSWORD 环境变量。")

    url = (
        "postgresql+psycopg2://"
        f"{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{database}?sslmode={sslmode}"
    )
    return create_engine(url, pool_pre_ping=True)


def resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def render_sql(sql_path: Path, start_date: str, end_date: str) -> str:
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL 文件不存在: {sql_path}")
    template = sql_path.read_text(encoding="utf-8")
    return template.format(start_date=start_date, end_date=end_date)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 Hologres 重建广告关停预警数据集")
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE,
        help=f"开始日期，格式 YYYY-MM-DD，默认 {DEFAULT_START_DATE}",
    )
    parser.add_argument(
        "--end-date",
        default=DEFAULT_END_DATE,
        help=f"结束日期，格式 YYYY-MM-DD，默认 {DEFAULT_END_DATE}",
    )
    parser.add_argument(
        "--sql-path",
        default=str(DEFAULT_SQL_PATH),
        help=f"SQL 模板路径，默认 {DEFAULT_SQL_PATH}",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"输出 CSV 路径，默认 {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--print-sql-only",
        action="store_true",
        help="仅渲染并打印 SQL，不执行查询。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = PROJECT_ROOT
    sql_path = resolve_path(args.sql_path, base_dir)
    output_path = resolve_path(args.output, base_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        sql = render_sql(sql_path, args.start_date, args.end_date)

        if args.print_sql_only:
            print(sql)
            return

        engine = get_engine()

        start = time.time()
        print("开始从 Hologres 抽取广告关停预警数据集...")
        print(f"项目目录: {PROJECT_ROOT}")
        print(f"时间范围: {args.start_date} ~ {args.end_date}")
        print(f"SQL 模板: {sql_path}")
        print(f"输出文件: {output_path}")

        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql), conn)

        if "stat_ts" in df.columns:
            df["stat_ts"] = pd.to_datetime(df["stat_ts"])
        if "close_hour" in df.columns:
            df["close_hour"] = pd.to_datetime(df["close_hour"])
        if "stat_day" in df.columns:
            df["stat_day"] = pd.to_datetime(df["stat_day"])

        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        duration = time.time() - start
        print(f"抽取完成，耗时 {duration:.2f}s")
        print(f"样本行数: {len(df)}")
        if "ad_channel_advertising_id" in df.columns:
            print(f"广告数: {df['ad_channel_advertising_id'].nunique()}")
        if "label" in df.columns and len(df):
            print(f"正样本占比: {df['label'].mean():.4f}")
    except Exception as exc:
        print(f"执行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
