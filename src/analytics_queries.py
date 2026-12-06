"""Parameterized DuckDB queries shared by reports and benchmarks."""

from pathlib import Path
from typing import Any


QUERIES = {
    "q1_total": """SELECT count(*) AS bills, sum(amount_due) AS amount_due
                   FROM read_parquet(?, hive_partitioning=true)""",
    "q2_region": """SELECT count(*) AS bills, sum(consumption_kwh) AS consumption_kwh,
                          sum(amount_due) AS amount_due
                   FROM read_parquet(?, hive_partitioning=true) WHERE region_id = ?""",
    "q3_grouped": """SELECT region_id, customer_class, count(*) AS bills,
                            sum(consumption_kwh) AS consumption_kwh, sum(amount_due) AS amount_due
                     FROM read_parquet(?, hive_partitioning=true)
                     GROUP BY region_id, customer_class ORDER BY region_id, customer_class""",
    "q4_high_usage": """SELECT count(*) AS bills, sum(consumption_kwh) AS consumption_kwh
                         FROM read_parquet(?, hive_partitioning=true) WHERE consumption_kwh > ?""",
}


def parameters(
    query: str,
    layout: dict[str, Any],
    region: int,
    threshold: float,
) -> list[object]:
    """Build positional parameters for one report query."""
    args = [str(Path(layout["path"]) / "*" / "*.parquet")]
    if query == "q2_region":
        args.append(region)
    elif query == "q4_high_usage":
        args.append(threshold)
    return args


__all__ = ["QUERIES", "parameters"]
