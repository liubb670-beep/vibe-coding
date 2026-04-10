from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus


DB_CONFIG = {
    "host": os.getenv("HOLOGRES_HOST", "hgprecn-cn-wuf3vnbux003-cn-beijing.hologres.aliyuncs.com"),
    "port": int(os.getenv("HOLOGRES_PORT", "80")),
    "database": os.getenv("HOLOGRES_DATABASE", "roc_new_media_pro"),
    "user": os.getenv("HOLOGRES_USER", "BASIC$roc_readonly"),
    "password": os.getenv("HOLOGRES_PASSWORD", "lt99^ziPPjhblrv"),
    "sslmode": os.getenv("HOLOGRES_SSLMODE", "prefer"),
}

TABLE_NAMES = [
    "ad_advertising_close_log",
    "ad_advertising",
    "ads_advertising_stat_hour",
    "ads_material_stat_hour",
    "ad_advertising_close_log_detail",
]

OUTPUT_DIR = Path("outputs/schema_probe")
MAX_SAMPLE_ROWS = 5


def get_engine():
    user = quote_plus(DB_CONFIG["user"])
    password = quote_plus(DB_CONFIG["password"])
    url = (
        "postgresql+psycopg2://"
        f"{user}:{password}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}"
        f"/{DB_CONFIG['database']}?sslmode={DB_CONFIG['sslmode']}"
    )
    return create_engine(url, pool_pre_ping=True)


def fetch_table_candidates(engine, table_name: str) -> pd.DataFrame:
    sql = text(
        """
        SELECT
          n.nspname AS schema_name,
          c.relname AS table_name,
          c.oid AS table_oid,
          c.reltuples::bigint AS estimated_rows
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'p', 'v', 'm')
          AND c.relname = :table_name
          AND n.nspname NOT IN ('pg_catalog', 'information_schema')
        ORDER BY
          CASE WHEN n.nspname = 'public' THEN 0 ELSE 1 END,
          n.nspname
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params={"table_name": table_name})


def fetch_columns(engine, schema_name: str, table_name: str) -> pd.DataFrame:
    sql = text(
        """
        SELECT
          cols.ordinal_position,
          cols.column_name,
          cols.data_type,
          cols.udt_name,
          cols.is_nullable,
          cols.column_default,
          pgd.description AS column_comment
        FROM information_schema.columns cols
        JOIN pg_class pc
          ON pc.relname = cols.table_name
        JOIN pg_namespace pn
          ON pn.oid = pc.relnamespace
         AND pn.nspname = cols.table_schema
        LEFT JOIN pg_description pgd
          ON pgd.objoid = pc.oid
         AND pgd.objsubid = cols.ordinal_position
        WHERE cols.table_schema = :schema_name
          AND cols.table_name = :table_name
        ORDER BY cols.ordinal_position
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(
            sql,
            conn,
            params={"schema_name": schema_name, "table_name": table_name},
        )


def fetch_constraints(engine, schema_name: str, table_name: str) -> pd.DataFrame:
    sql = text(
        """
        SELECT
          tc.constraint_type,
          kcu.column_name,
          tc.constraint_name
        FROM information_schema.table_constraints tc
        LEFT JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
         AND tc.table_name = kcu.table_name
        WHERE tc.table_schema = :schema_name
          AND tc.table_name = :table_name
        ORDER BY tc.constraint_type, kcu.ordinal_position
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(
            sql,
            conn,
            params={"schema_name": schema_name, "table_name": table_name},
        )


def fetch_table_comment(engine, schema_name: str, table_name: str) -> str | None:
    sql = text(
        """
        SELECT obj_description(c.oid) AS table_comment
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = :schema_name
          AND c.relname = :table_name
        """
    )
    with engine.connect() as conn:
        row = conn.execute(
            sql, {"schema_name": schema_name, "table_name": table_name}
        ).fetchone()
    return None if row is None else row[0]


def identify_time_columns(columns_df: pd.DataFrame) -> list[str]:
    time_types = {"timestamp", "timestamp without time zone", "timestamp with time zone", "date"}
    result = []
    for _, row in columns_df.iterrows():
        name = str(row["column_name"])
        data_type = str(row["data_type"]).lower()
        if data_type in time_types or any(token in name.lower() for token in ["time", "date", "day", "hour", "dt"]):
            result.append(name)
    return result


def fetch_time_profiles(
    engine, schema_name: str, table_name: str, time_columns: list[str]
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    with engine.connect() as conn:
        for column in time_columns[:6]:
            sql = text(
                f"""
                SELECT
                  MIN("{column}") AS min_value,
                  MAX("{column}") AS max_value,
                  COUNT(*) AS row_count,
                  COUNT("{column}") AS non_null_count
                FROM "{schema_name}"."{table_name}"
                """
            )
            row = conn.execute(sql).mappings().first()
            profiles[column] = {
                "min_value": None if row is None else row["min_value"],
                "max_value": None if row is None else row["max_value"],
                "row_count": None if row is None else int(row["row_count"]),
                "non_null_count": None if row is None else int(row["non_null_count"]),
            }
    return profiles


def fetch_samples(engine, schema_name: str, table_name: str) -> list[dict[str, Any]]:
    sql = text(f'SELECT * FROM "{schema_name}"."{table_name}" LIMIT {MAX_SAMPLE_ROWS}')
    with engine.connect() as conn:
        df = pd.read_sql_query(sql, conn)
    return json.loads(df.to_json(orient="records", force_ascii=False, date_format="iso"))


def inspect_table(engine, table_name: str) -> dict[str, Any]:
    candidates = fetch_table_candidates(engine, table_name)
    if candidates.empty:
        return {"table_name": table_name, "found": False}

    resolved = candidates.iloc[0]
    schema_name = str(resolved["schema_name"])
    resolved_table = str(resolved["table_name"])

    columns_df = fetch_columns(engine, schema_name, resolved_table)
    constraints_df = fetch_constraints(engine, schema_name, resolved_table)
    time_columns = identify_time_columns(columns_df)

    return {
        "table_name": table_name,
        "found": True,
        "resolved_schema": schema_name,
        "resolved_table": resolved_table,
        "estimated_rows": None
        if pd.isna(resolved["estimated_rows"])
        else int(resolved["estimated_rows"]),
        "table_comment": fetch_table_comment(engine, schema_name, resolved_table),
        "columns": columns_df.to_dict(orient="records"),
        "constraints": constraints_df.to_dict(orient="records"),
        "time_columns": time_columns,
        "time_profiles": fetch_time_profiles(engine, schema_name, resolved_table, time_columns),
        "samples": fetch_samples(engine, schema_name, resolved_table),
    }


def main() -> None:
    if not DB_CONFIG["password"]:
        raise ValueError("请先设置 HOLOGRES_PASSWORD，或直接在脚本中填写密码。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = get_engine()

    results = []
    for table_name in TABLE_NAMES:
        print(f"Inspecting {table_name} ...")
        results.append(inspect_table(engine, table_name))

    output_path = OUTPUT_DIR / "schema_report.json"
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    summary_rows = []
    for item in results:
        summary_rows.append(
            {
                "table_name": item["table_name"],
                "found": item["found"],
                "resolved_schema": item.get("resolved_schema"),
                "estimated_rows": item.get("estimated_rows"),
                "time_columns": ",".join(item.get("time_columns", [])),
                "sample_rows": len(item.get("samples", [])),
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "schema_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Schema report written to {output_path}")


if __name__ == "__main__":
    main()
