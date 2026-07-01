import re
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SQL_DIR = ROOT / "sql"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

SQL_FILES = [
    "01_cohort_analysis.sql",
    "02_revenue_metrics.sql",
    "03_churn_segments.sql",
]

TENURE_BAND_CASE = """
CASE
    WHEN tenure <= 12 THEN '0-12'
    WHEN tenure <= 24 THEN '13-24'
    WHEN tenure <= 36 THEN '25-36'
    WHEN tenure <= 48 THEN '37-48'
    WHEN tenure <= 60 THEN '49-60'
    ELSE '60+'
END
"""


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def build_customers_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    con.register("customers_raw", df)
    con.execute(
        f"""
        CREATE TABLE customers AS
        SELECT *, {TENURE_BAND_CASE} AS tenure_band
        FROM customers_raw
        """
    )


def split_statements(sql_text: str) -> list[str]:
    # Strip full-line comments before splitting so trailing "--" comments
    # inside a statement don't accidentally swallow the next statement.
    lines = [line for line in sql_text.splitlines()]
    cleaned = "\n".join(re.sub(r"--.*$", "", line) for line in lines)
    statements = [s.strip() for s in cleaned.split(";")]
    return [s for s in statements if s]


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> list[pd.DataFrame]:
    sql_text = sql_path.read_text()
    statements = split_statements(sql_text)
    results = []
    for stmt in statements:
        results.append(con.execute(stmt).df())
    return results


def main() -> None:
    df = load_data()
    con = duckdb.connect(database=":memory:")
    build_customers_table(con, df)

    for sql_filename in SQL_FILES:
        sql_path = SQL_DIR / sql_filename
        print("=" * 100)
        print(f"FILE: {sql_filename}")
        print("=" * 100)

        stem = sql_path.stem
        results = run_sql_file(con, sql_path)

        for i, result_df in enumerate(results, start=1):
            label = stem if len(results) == 1 else f"{stem}_query{i}"
            print(f"\n--- {label} ---")
            print(result_df.to_string(index=False))

            out_path = RESULTS_DIR / f"{label}.csv"
            result_df.to_csv(out_path, index=False)
            print(f"[saved to {out_path.relative_to(ROOT)}]")

        print()

    con.close()


if __name__ == "__main__":
    main()
