"""Replicate the billing inputs with collision-free keys and regional locality.

Run from the repository root: python -m src.generate_scaled_dataset --scale 2
Only original input tables are copied; expected answer files are not generated.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import csv
from decimal import Decimal, InvalidOperation
import gzip
import json
from pathlib import Path
import shutil
import tempfile

from .billing_contract import REGIONAL_TABLES

TABLES = ("regions", "tariffs", "buildings", "spaces", "accounts", "meters", "meter_readings", "ledger")
PK = {"regions": "region_id", "tariffs": "tariff_id", "buildings": "building_id", "spaces": "space_id", "accounts": "account_id", "meters": "meter_id", "ledger": "ledger_event_id"}
# Identifier namespaces shared by primary and foreign keys.
NAMESPACE = {"building_id": "building_id", "space_id": "space_id", "account_id": "account_id", "meter_id": "meter_id", "master_meter_id": "meter_id", "ledger_event_id": "ledger_event_id"}
IDS = {
    "regions": {"region_id"}, "tariffs": {"tariff_id", "region_id"},
    "buildings": {"building_id", "region_id", "master_meter_id"},
    "spaces": {"space_id", "building_id", "region_id"},
    "accounts": {"account_id", "space_id", "building_id", "region_id"},
    "meters": {"meter_id", "building_id", "space_id", "region_id"},
    "meter_readings": {"meter_id", "region_id"},
    "ledger": {"ledger_event_id", "account_id", "region_id"},
}
MAX_LONG = 2**63 - 1
REFERENCE_TABLES = frozenset({"regions", "tariffs"})


def integer_id(value):
    """Parse exact integer IDs, including CSV encodings such as '1002.0'."""
    if value is None or not value.strip():
        raise ValueError("Missing required identifier")
    try:
        n = int(value)
    except ValueError:
        try:
            d = Decimal(value)
            if not d.is_finite() or d != d.to_integral_value():
                raise ValueError(f"Noninteger identifier: {value!r}")
            n = int(d)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid identifier: {value!r}") from exc
    if not 0 <= n <= MAX_LONG:
        raise ValueError(f"Identifier outside supported nonnegative int64 range: {n}")
    return n


@contextmanager
def source_rows(raw, table):
    with gzip.open(raw / f"{table}.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or {c for c in header if c.endswith("_id")} != IDS[table]:
            raise ValueError(f"Unexpected ID schema in {table}: {header}")
        yield header, reader


def parse_ids(table, row):
    if None in row or any(v is None for v in row.values()):
        raise ValueError(f"Malformed CSV row in {table}")
    result = {}
    for col in IDS[table]:
        value = row[col]
        if table == "meters" and col == "space_id" and not value.strip():
            result[col] = None
        else:
            result[col] = integer_id(value)
    return result


def inspect_source(raw):
    """Check source primary keys and regional/building/space foreign keys."""
    indexes, counts = {}, {}
    active_accounts = 0
    for table in TABLES:
        index = {}
        count = 0
        with source_rows(raw, table) as (_, rows):
            for row in rows:
                ids = parse_ids(table, row)
                count += 1
                region = ids["region_id"]
                if table != "regions" and region not in indexes["regions"]:
                    raise ValueError(f"Unknown region in {table}: {region}")
                if table in {"spaces", "accounts", "meters"}:
                    parent = indexes["buildings"].get(ids["building_id"])
                    if parent is None or parent["region_id"] != region:
                        raise ValueError(f"Invalid building/region relationship in {table}: {ids}")
                if table in {"accounts", "meters"} and ids["space_id"] is not None:
                    parent = indexes["spaces"].get(ids["space_id"])
                    if parent is None or any(parent[k] != ids[k] for k in ("building_id", "region_id")):
                        raise ValueError(f"Invalid space relationship in {table}: {ids}")
                if table in {"meter_readings", "ledger"}:
                    parent_table, key = ("meters", "meter_id") if table == "meter_readings" else ("accounts", "account_id")
                    parent = indexes[parent_table].get(ids[key])
                    if parent is None or parent["region_id"] != region:
                        raise ValueError(f"Invalid {parent_table} relationship in {table}: {ids}")
                if table == "accounts" and row.get("account_status") == "ACTIVE":
                    active_accounts += 1
                if table == "meters":
                    ids["meter_type"] = row["meter_type"]
                    if (ids["meter_type"] == "MASTER") != (ids["space_id"] is None):
                        raise ValueError(f"Invalid master/space meter relationship: {ids}")
                if table in PK:
                    key = ids[PK[table]]
                    if key in index:
                        raise ValueError(f"Duplicate primary key in {table}: {key}")
                    index[key] = ids
        if not count:
            raise ValueError(f"Empty source table: {table}")
        if table in PK:
            indexes[table] = index
        counts[table] = count
    for building, ids in indexes["buildings"].items():
        meter = indexes["meters"].get(ids["master_meter_id"])
        if meter is None or meter["building_id"] != building or meter["region_id"] != ids["region_id"] or meter["meter_type"] != "MASTER":
            raise ValueError(f"Invalid master meter reference for building {building}")
    strides, maxima = {}, {}
    for table, key in PK.items():
        if key in NAMESPACE:
            keys = indexes[table].keys()
            maxima[key] = max(keys)
            strides[key] = maxima[key] - min(keys) + 1
    return counts, sorted(indexes["regions"]), strides, maxima, active_accounts


def _write_scaled_table(raw, target, table, scale, regions, strides, counts, compresslevel):
    """Write one table while reading its source exactly once."""
    dest = target / "data" / f"{table}.csv.gz"
    if table in REFERENCE_TABLES:
        shutil.copyfile(raw / dest.name, dest)
        return {"rows": counts[table]}

    regional_counts = {region: 0 for region in regions}
    written = 0
    namespace_columns = [col for col in IDS[table] if col in NAMESPACE]

    with ExitStack() as stack:
        raw_handle = stack.enter_context(
            gzip.open(
                dest,
                "wt",
                encoding="utf-8",
                newline="",
                compresslevel=compresslevel,
            )
        )
        region_handles = {}
        if table in REGIONAL_TABLES:
            folder = target / "partitioned_by_region" / table
            folder.mkdir()
            for region in regions:
                region_handles[region] = stack.enter_context(
                    gzip.open(
                        folder / f"region_id={region}.csv.gz",
                        "wt",
                        encoding="utf-8",
                        newline="",
                        compresslevel=compresslevel,
                    )
                )

        with source_rows(raw, table) as (header, rows):
            raw_writer = csv.DictWriter(
                raw_handle,
                fieldnames=header,
                lineterminator="\n",
            )
            raw_writer.writeheader()
            region_writers = {
                region: csv.DictWriter(
                    handle,
                    fieldnames=header,
                    lineterminator="\n",
                )
                for region, handle in region_handles.items()
            }
            for writer in region_writers.values():
                writer.writeheader()

            for row in rows:
                ids = parse_ids(table, row)
                for replica in range(scale):
                    output_row = row.copy()
                    for column in namespace_columns:
                        offset = replica * strides[NAMESPACE[column]]
                        output_row[column] = (
                            "" if ids[column] is None else str(ids[column] + offset)
                        )

                    raw_writer.writerow(output_row)
                    written += 1
                    if table in REGIONAL_TABLES:
                        region = ids["region_id"]
                        region_writers[region].writerow(output_row)
                        regional_counts[region] += 1

    if written != scale * counts[table]:
        raise RuntimeError(f"Unexpected row count for {table}")

    info = {"rows": written}
    if table in REGIONAL_TABLES:
        info["rows_by_region"] = regional_counts
    return info


def generate_scaled_dataset(source, output, scale, compresslevel=6):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not isinstance(scale, int) or scale < 1:
        raise ValueError("Scale must be a positive integer")
    if output.exists():
        raise FileExistsError(
        f"Output already exists: {output}. Choose a new path."
    )
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Output must be separate from the source dataset")
    if not 1 <= compresslevel <= 9:
        raise ValueError("Compression level must be between 1 and 9")
    raw = source / "data"
    counts, regions, strides, maxima, active = inspect_source(raw)
    for key, stride in strides.items():
        if maxima[key] + (scale - 1) * stride > MAX_LONG:
            raise OverflowError(f"Scaled {key} exceeds int64")
    # Nullable space IDs may be inferred as float64 by existing Pandas code.
    if maxima["space_id"] + (scale - 1) * strides["space_id"] > 2**53:
        raise OverflowError("Scaled space_id may lose precision in nullable float64 columns")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scale-", dir=output.parent) as tmp:
        target = Path(tmp) / "dataset"
        (target / "data").mkdir(parents=True)
        (target / "partitioned_by_region").mkdir()
        manifest = {
            "scale": scale,
            "source": str(source),
            "compression_level": compresslevel,
            "id_strides": strides,
            "regions": regions,
            "tables": {},
            "expected_active_accounts": active * scale,
            "regional_layout": "one gzip file per region per regional table",
            "row_order": "row-major replicas; row order is not semantic",
            "reference_tables": sorted(REFERENCE_TABLES),
            "expected_reference_outputs_copied": False,
        }
        for table in TABLES:
            info = _write_scaled_table(
                raw,
                target,
                table,
                scale,
                regions,
                strides,
                counts,
                compresslevel,
            )
            manifest["tables"][table] = info
            print(f"{table}: {info['rows']:,} rows", flush=True)
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        if output.exists():
            raise FileExistsError(output)
        target.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("NY_Electricity_Billing_Dataset"))
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compresslevel", type=int, default=6)
    args = parser.parse_args(argv)
    output = args.output or Path("datasets") / f"scale_{args.scale}x"
    manifest = generate_scaled_dataset(args.source, output, args.scale, args.compresslevel)
    print(f"Saved {output}: {manifest['expected_active_accounts']:,} expected active accounts")


if __name__ == "__main__":
    main()
