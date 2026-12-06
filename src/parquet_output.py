"""Parquet output and bounded read-back validation for the billing job."""

from contextlib import contextmanager

import numpy as np
import pandas as pd

from .pandas_pipeline import compute_bills_pandas
from .validation import validate_result


class BatchValidator:
    """Verify replica values and exact global account coverage with a bitmap."""

    def __init__(self, base, manifest, engine):
        self.base = base.sort_values("account_id").reset_index(drop=True)
        self.ids = self.base["account_id"].to_numpy(dtype=np.int64)
        if not len(self.ids) or not self.base["account_id"].is_unique:
            raise ValueError("Base account IDs must be nonempty and unique")
        self.manifest = manifest
        self.engine = engine
        self.stride = manifest["id_strides"]["account_id"]
        if self.stride <= int(self.ids[-1]) - int(self.ids[0]):
            raise ValueError("Overlapping replica ID ranges")
        self.seen = np.zeros((manifest["scale"], len(self.ids)), dtype=bool)
        self.rows = 0

    def add(self, frame):
        if len(frame.columns) != len(self.base.columns) or set(frame.columns) != set(self.base.columns):
            raise AssertionError("Parquet billing schema mismatch")
        frame = frame.loc[:, self.base.columns]
        ids = frame["account_id"]
        if ids.isna().any() or not ids.is_unique:
            raise AssertionError("Missing or duplicate account ID in batch")
        if not pd.api.types.is_integer_dtype(ids.dtype):
            raise AssertionError("Expected integer account IDs")
        arr = ids.to_numpy(dtype=np.int64)
        if not len(arr):
            return
        low = int(self.ids[0])
        high = int(self.ids[-1]) + (self.manifest["scale"] - 1) * self.stride
        if (arr < low).any() or (arr > high).any():
            raise AssertionError("Account ID outside expected replica ranges")
        replicas = (arr - low) // self.stride
        if (replicas < 0).any() or (replicas >= self.manifest["scale"]).any():
            raise AssertionError("Account ID outside expected replica ranges")
        for replica in np.unique(replicas):
            part = frame.loc[replicas == replica].copy()
            for col in ("account_id", "space_id", "building_id"):
                part[col] = part[col] - int(replica) * self.manifest["id_strides"][col]
            original = part["account_id"].to_numpy(dtype=np.int64)
            positions = np.searchsorted(self.ids, original)
            valid_positions = positions < len(self.ids)
            if not valid_positions.all() or not np.array_equal(
                self.ids[positions[valid_positions]], original[valid_positions]
            ):
                raise AssertionError("Unknown account ID in replica")
            if self.seen[replica, positions].any():
                raise AssertionError("Duplicate account ID across batches")
            validate_result(part, self.base.iloc[positions], self.engine)
            self.seen[replica, positions] = True
        self.rows += len(frame)

    def finish(self):
        if self.rows != self.manifest["expected_active_accounts"] or not self.seen.all():
            raise AssertionError("Missing bills or incorrect total output count")
        return self.rows


def validate_parquet(path, base, manifest, engine, batch_size=65536):
    """Validate a Hive-partitioned Parquet directory in bounded batches."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise AssertionError("No Parquet files written")
    regions = set()
    for file in files:
        parts = file.relative_to(path).parts
        if len(parts) != 2 or not parts[0].startswith("region_id="):
            raise AssertionError(f"Unexpected Parquet layout: {file}")
        regions.add(int(parts[0].split("=", 1)[1]))
    if regions != set(map(int, base["region_id"].unique())):
        raise AssertionError("Missing or unexpected region directories")
    dataset = ds.dataset(
        str(path),
        format="parquet",
        partitioning=ds.partitioning(
            pa.schema([("region_id", pa.int64())]), flavor="hive"
        ),
    )
    if set(dataset.schema.names) != set(base.columns) or len(dataset.schema.names) != len(base.columns):
        raise AssertionError("Parquet schema mismatch")
    validator = BatchValidator(base, manifest, engine)
    scanner = dataset.scanner(
        columns=list(base.columns),
        batch_size=batch_size,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )
    for batch in scanner.to_batches():
        validator.add(batch.to_pandas())
    return {
        "bills": validator.finish(),
        "parquet_files": len(files),
        "output_mib": sum(file.stat().st_size for file in files) / 2**20,
        "region_directories": len(regions),
    }


@contextmanager
def parquet_runner(engine, root, args):
    """Start one engine and yield a native write callable."""
    common = {"compression": "snappy", "partition_by": "region_id", "output": "parquet"}
    if engine == "pandas":
        def write(path):
            compute_bills_pandas(root).to_parquet(
                path,
                engine="pyarrow",
                index=False,
                compression="snappy",
                partition_cols=["region_id"],
            )

        yield write, dict(common, execution="local eager")
    elif engine == "dask":
        from distributed import Client, LocalCluster
        from .dask_pipeline import compute_bills_dask

        with (
            LocalCluster(
                n_workers=args.cores,
                threads_per_worker=1,
                processes=True,
                memory_limit=args.dask_memory_limit,
                dashboard_address=None,
            ) as cluster,
            Client(cluster) as client,
        ):
            client.wait_for_workers(args.cores)
            workers = client.scheduler_info()["workers"]

            def write(path):
                compute_bills_dask(root).to_parquet(
                    str(path),
                    engine="pyarrow",
                    compression="snappy",
                    partition_on=["region_id"],
                    write_index=False,
                    write_metadata_file=False,
                    compute=True,
                )

            yield write, dict(
                common,
                execution="local distributed",
                workers=len(workers),
                threads_per_worker=[w["nthreads"] for w in workers.values()],
                memory_limit_bytes_per_worker=[w["memory_limit"] for w in workers.values()],
            )
    elif engine == "spark":
        import pyspark
        from pyspark.sql import SparkSession
        from .spark_pipeline import compute_bills_spark

        spark = (
            SparkSession.builder.master(f"local[{args.cores}]")
            .appName("BillingParquetPipeline")
            .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        try:
            if spark.version != pyspark.__version__ or spark.sparkContext.master != f"local[{args.cores}]":
                raise RuntimeError("Unexpected Spark JVM or master")
            spark.sparkContext.setLogLevel("WARN")
            heap = spark.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory()
            spark.range(1).count()

            def write(path):
                (
                    compute_bills_spark(spark, root)
                    .write.mode("errorifexists")
                    .option("compression", "snappy")
                    .partitionBy("region_id")
                    .parquet(path.as_uri())
                )

            yield write, dict(
                common,
                execution="local JVM",
                master=spark.sparkContext.master,
                spark_version=spark.version,
                heap_max_bytes=heap,
                shuffle_partitions=spark.conf.get("spark.sql.shuffle.partitions"),
                aqe=spark.conf.get("spark.sql.adaptive.enabled"),
                arrow_conversion=False,
                explicit_final_repartition=False,
            )
        finally:
            spark.stop()
    else:
        raise ValueError(engine)


__all__ = ["BatchValidator", "parquet_runner", "validate_parquet"]
