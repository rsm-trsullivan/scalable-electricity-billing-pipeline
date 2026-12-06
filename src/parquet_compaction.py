"""Parquet inventory, compaction, and exact record-preservation checks."""

from pathlib import Path
from time import perf_counter


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def identifier(value):
    return '"' + value.replace('"', '""') + '"'


def inventory(path, bills):
    path = Path(path).resolve()
    files = sorted(path.glob("region_id=*/*.parquet"))
    if not files or set(files) != set(path.rglob("*.parquet")):
        raise ValueError(f"Invalid regional Parquet layout: {path}")
    sizes = [file.stat().st_size for file in files]
    return {
        "path": str(path),
        "bills": bills,
        "parquet_files": len(files),
        "output_mib": sum(sizes) / 2**20,
        "regions": sorted({int(file.parent.name.split("=", 1)[1]) for file in files}),
        "min_file_bytes": min(sizes),
        "max_file_bytes": max(sizes),
    }


def compact(conn, source, destination, row_group_size):
    """Write one Snappy file per region without changing records."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if (
        destination == source
        or destination.is_relative_to(source)
        or source.is_relative_to(destination)
    ):
        raise ValueError("Source and destination must be disjoint")
    if row_group_size < 2048:
        raise ValueError("Row group size must be at least 2048")
    regions = inventory(source, 0)["regions"]
    start = perf_counter()
    destination.mkdir(parents=True, exist_ok=False)
    for region in regions:
        folder = destination / f"region_id={region}"
        folder.mkdir()
        glob = source / f"region_id={region}" / "*.parquet"
        output = folder / "part-000.parquet"
        conn.execute(
            f"""COPY (SELECT * EXCLUDE (region_id)
            FROM read_parquet({literal(glob)}, hive_partitioning=true))
            TO {literal(output)} (FORMAT PARQUET, COMPRESSION SNAPPY,
            ROW_GROUP_SIZE {int(row_group_size)})"""
        )
    return perf_counter() - start


def verify_exact(conn, original, compacted, expected_bills):
    """Check exact multiset equality region by region."""
    left, right = inventory(original, expected_bills), inventory(compacted, expected_bills)
    if left["regions"] != right["regions"] or right["parquet_files"] != len(left["regions"]):
        raise AssertionError("Region coverage or compacted file count differs")
    total = 0
    rows = []
    for region in left["regions"]:
        patterns = [
            str(Path(value["path"]) / f"region_id={region}" / "*.parquet")
            for value in (left, right)
        ]
        scans = [f"read_parquet({literal(pattern)}, hive_partitioning=true)" for pattern in patterns]
        schemas = [conn.execute("DESCRIBE SELECT * FROM " + scan).fetchall() for scan in scans]
        types = [{row[0]: row[1] for row in schema} for schema in schemas]
        if types[0] != types[1]:
            raise AssertionError(f"Schema differs in region {region}: {types}")
        columns = ", ".join(identifier(row[0]) for row in schemas[0])
        selects = [f"SELECT {columns} FROM {scan}" for scan in scans]
        left_select, right_select = selects
        counts = conn.execute(
            f"""SELECT
              (SELECT count(*) FROM ({left_select})),
              (SELECT count(*) FROM ({right_select})),
              (SELECT count(*) FROM ({left_select} EXCEPT ALL {right_select})),
              (SELECT count(*) FROM ({right_select} EXCEPT ALL {left_select}))"""
        ).fetchone()
        source_count, compacted_count, missing, extra = counts
        if source_count != compacted_count or missing or extra:
            raise AssertionError(
                f"Region {region}: source={source_count}, compacted={compacted_count}, "
                f"missing={missing}, extra={extra}"
            )
        total += source_count
        rows.append(dict(region_id=region, bills=source_count, missing=missing, extra=extra))
    if total != expected_bills:
        raise AssertionError(f"Expected {expected_bills} bills, found {total}")
    return rows


def row_group_stats(conn, layout):
    pattern = str(Path(layout["path"]) / "*" / "*.parquet")
    count, smallest, largest = conn.execute(
        """SELECT count(*), min(row_group_num_rows), max(row_group_num_rows)
        FROM (SELECT DISTINCT file_name, row_group_id, row_group_num_rows
              FROM parquet_metadata(?))""",
        [pattern],
    ).fetchone()
    return dict(row_groups=count, min_row_group_rows=smallest, max_row_group_rows=largest)


__all__ = ["compact", "identifier", "inventory", "literal", "row_group_stats", "verify_exact"]
