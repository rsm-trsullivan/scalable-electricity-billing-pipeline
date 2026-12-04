"""Benchmark complete billing pipelines, including input I/O and result collection.

Run from the repository root with python -m benchmarks.benchmark_end_to_end.
The driver collection is intentional for this bounded dataset, not a production
recommendation. Engine startup, validation, and CSV reporting are not timed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter

import pandas as pd
import psutil

from src.pandas_pipeline import compute_bills_pandas
from src.validation import assert_agreement

ENGINES = ("pandas", "dask", "spark")
EXACT_COLUMNS = (
    "billing_period", "space_id", "building_id", "region_id",
    "customer_class", "consumption_source", "tariff_id",
)
NUMERIC_TOLERANCES = {
    "consumption_kwh": 0.001 + 1e-9,
    "current_charge": 0.01 + 1e-9,
    "prior_unpaid_balance": 1e-9,
    "advance_payment": 1e-9,
    "overcharge_credit": 1e-9,
    "other_adjustment": 1e-9,
    "amount_due": 0.01 + 1e-9,
}


def validate_result(actual, expected, engine):
    """Check every output field against the validated Pandas implementation."""
    if list(actual.columns) != list(expected.columns):
        raise ValueError(f"{engine}: output column mismatch")
    tolerances = dict(NUMERIC_TOLERANCES)
    if engine in ("pandas", "dask"):
        tolerances["consumption_kwh"] = 1e-7
    assert_agreement(actual, expected, "account_id", EXACT_COLUMNS, tolerances)


@contextmanager
def engine_runner(engine, args):
    """Yield a complete execution callable and actual engine settings."""
    root = args.dataset_root
    if engine == "pandas":
        yield lambda: compute_bills_pandas(root), {"execution": "local eager"}
    elif engine == "dask":
        from distributed import Client, LocalCluster
        from src.dask_pipeline import compute_bills_dask
        import os

        worker_memory = os.environ.get(
            "BILLING_DASK_MEMORY_LIMIT", "1GiB"
        )
        with (
            LocalCluster(
                n_workers=args.cores,
                threads_per_worker=1,
                processes=True,
                memory_limit=worker_memory,
                dashboard_address=None,
            ) as cluster,
            Client(cluster) as client,
        ):
            client.wait_for_workers(args.cores)
            workers = client.scheduler_info()["workers"]
            from distributed import get_client
            import pandas as pd
            collection_mode = os.environ.get(
                "BILLING_DASK_COLLECTION", "compute"
            )

            def execute_dask():
                bills = compute_bills_dask(root)

                if collection_mode == "compute":
                    return bills.compute()

                if collection_mode == "partitions":
                    client = get_client()

                    partitions = bills.to_delayed()
                    futures = client.compute(partitions)

                    frames = client.gather(futures)

                    return pd.concat(
                        frames,
                        ignore_index=True
                    )

                raise ValueError(
                    f"Unknown collection mode: {collection_mode}"
                )
            yield (
                execute_dask,
                {
                    "execution": "local distributed scheduler",
                    "workers": len(workers),
                    "threads_per_worker": [w["nthreads"] for w in workers.values()],
                    "memory_limit_bytes_per_worker": [
                        w["memory_limit"] for w in workers.values()
                    ],
                    "input_layout": "regional gzip files",
                    "collection_mode": collection_mode,
                },
            )
    elif engine == "spark":
        import pyspark
        from pyspark.sql import SparkSession
        from src.spark_pipeline import compute_bills_spark
        import os
        arrow_enabled = os.environ.get("BILLING_SPARK_ARROW", "false").lower()
        spark = (
            SparkSession.builder.master(f"local[{args.cores}]")
            .appName("ElectricityBillingBenchmark")
            .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.execution.arrow.pyspark.enabled", arrow_enabled)
            .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "false")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        print(
            "Arrow enabled:",
            spark.conf.get("spark.sql.execution.arrow.pyspark.enabled"),
        )
        heap_gib = (
        spark.sparkContext._jvm.java.lang.Runtime
        .getRuntime()
        .maxMemory() / 2**30
            )

        print(f"Actual JVM maximum heap: {heap_gib:.2f} GiB")
        try:
            if spark.version != pyspark.__version__:
                raise RuntimeError(f"Spark JVM {spark.version} != PySpark {pyspark.__version__}")
            if spark.sparkContext.master != f"local[{args.cores}]":
                raise RuntimeError("Unexpected Spark master; run in a fresh process")
            spark.sparkContext.setLogLevel("ERROR")
            spark.range(1).count()  # Exclude initial JVM/job startup.
            output_partitions = int(
                os.environ.get("BILLING_SPARK_OUTPUT_PARTITIONS", "0")
            )

            def execute_spark():
                bills = compute_bills_spark(spark, root)

                if output_partitions > 0:
                    bills = bills.repartition(output_partitions)

                return bills.toPandas()
            yield (
                execute_spark,
                {
                    "execution": "local Spark JVM",
                    "master": spark.sparkContext.master,
                    "spark_version": spark.version,
                    "java_version": spark.sparkContext._jvm.java.lang.System.getProperty(
                        "java.version"
                    ),
                    "shuffle_partitions": spark.conf.get(
                        "spark.sql.shuffle.partitions"
                    ),
                    "aqe": spark.conf.get("spark.sql.adaptive.enabled"),
                    "arrow_conversion": spark.conf.get(
                        "spark.sql.execution.arrow.pyspark.enabled"
                    ),
                    "driver_memory": spark.sparkContext.getConf().get(
                        "spark.driver.memory", "default"
                    ),
                    "input_layout": "regional gzip files",
                    "output_partitions": output_partitions,
                },
            )
        finally:
            spark.stop()
    else:
        raise ValueError(f"Unknown engine: {engine}")


def summarize(records):
    """Summarize timed repetitions only; speedup is relative to Pandas."""
    rows = []
    for engine in ENGINES:
        times = [r["seconds"] for r in records if r["engine"] == engine and r["phase"] == "timed"]
        if not times:
            raise ValueError(f"No timed runs for {engine}")
        rows.append({
            "engine": engine,
            "runs": len(times),
            "median_seconds": statistics.median(times),
            "mean_seconds": statistics.mean(times),
            "min_seconds": min(times),
            "max_seconds": max(times),
            "std_seconds": statistics.stdev(times) if len(times) > 1 else 0.0,
        })
    summary = pd.DataFrame(rows)
    summary["speedup_vs_pandas"] = summary.loc[0, "median_seconds"] / summary["median_seconds"]
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path("NY_Electricity_Billing_Dataset"))
    p.add_argument("--output-dir", type=Path, default=Path("results/end_to_end"))
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--shuffle-partitions", type=int, default=8)
    p.add_argument("--dask-memory-limit", default="1GiB")
    p.add_argument("--seed", type=int, default=42, help="Seed for engine-block order")
    args = p.parse_args(argv)
    if min(args.cores, args.runs, args.shuffle_partitions) < 1 or args.warmups < 0:
        p.error("cores, runs and shuffle-partitions must be positive; warmups must be nonnegative")
    args.dataset_root = args.dataset_root.expanduser().resolve()
    if not (args.dataset_root / "data").is_dir() or not (args.dataset_root / "partitioned_by_region").is_dir():
        p.error("dataset-root must contain data/ and partitioned_by_region/")
    return args


def main(argv=None):
    args = parse_args(argv)
    engine_order = list(ENGINES)
    random.Random(args.seed).shuffle(engine_order)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir / stamp
    output.mkdir(parents=True, exist_ok=False)

    # Compute a reference once, outside all benchmark timing windows.
    expected = compute_bills_pandas(args.dataset_root)
    if expected.shape != (222_613, 15) or not expected["account_id"].is_unique:
        raise ValueError("Expected the full statewide dataset with 222,613 unique bills and 15 columns")
    validate_result(expected, expected, "pandas")
    try:
        available_cpus = len(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError):
        available_cpus = os.cpu_count()
    if available_cpus is not None and args.cores > available_cpus:
        raise ValueError(f"Requested {args.cores} execution slots, but only {available_cpus} CPUs visible")
    metadata = {
        "created_utc": stamp,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "affinity_cpu_count": available_cpus,
        "system_ram_bytes": psutil.virtual_memory().total,
        "versions": {name: version(name) for name in (
            "pandas", "numpy", "dask", "distributed", "pyarrow", "pyspark", "psutil"
        )},
        "dataset_name": args.dataset_root.name,
        "bill_count": len(expected),
        "columns": len(expected.columns),
        "warmups": args.warmups,
        "timed_repetitions": args.runs,
        "seed": args.seed,
        "engine_block_order": engine_order,
        "native_thread_env": {k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"
        )},
        "timing_scope": "input loading + plan construction + full billing calculation + local Pandas materialization",
        "excluded": "engine startup, validation, reference calculation, explicit garbage collection and reporting",
        "cache_policy": "no explicit intermediate persistence; OS and runtime caches may be warm",
        "validation_tolerances_spark": NUMERIC_TOLERANCES,
        "validation_consumption_tolerance_pandas_dask": 1e-7,
        "engine_settings": {},
    }
    records = []
    print(f"Engine order: {engine_order}; {args.warmups} warm-ups and {args.runs} timed runs each", flush=True)
    for engine in engine_order:
        # Keep just one distributed runtime alive at a time.
        with engine_runner(engine, args) as (execute, settings):
            metadata["engine_settings"][engine] = settings
            if engine == "pandas":
                settings["input_layout"] = "consolidated gzip files"
            for phase, repetitions in (("warmup", args.warmups), ("timed", args.runs)):
                for i in range(1, repetitions + 1):
                    gc.collect()
                    start = perf_counter()
                    result = execute()
                    elapsed = perf_counter() - start
                    validate_result(result, expected, engine)
                    records.append({"engine": engine, "phase": phase, "run": i,
                                    "seconds": elapsed, "bills": len(result), "validated": True})
                    del result
                    print(f"{engine:7s} {phase:6s} {i:2d}: {elapsed:.3f}s (validated)", flush=True)
    summary = summarize(records)
    pd.DataFrame(records).to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("\n" + summary.round(4).to_string(index=False))
    print(f"\nSaved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
