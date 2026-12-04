"""Benchmark CSV-to-region-partitioned Parquet billing, without full collection.

Run from the project root. Every output is checked in bounded read-back batches.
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
import shutil
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from benchmarks.benchmark_end_to_end import ENGINES, validate_result
from benchmarks.benchmark_data_scaling import MemorySampler, load_manifest, summarize_scaling, write_json
from src.pandas_pipeline import compute_bills_pandas


class BatchValidator:
    """Verify replica values and exact global account coverage with a bitmap."""
    def __init__(self, base, manifest, engine):
        self.base = base.sort_values('account_id').reset_index(drop=True)
        self.ids = self.base['account_id'].to_numpy(dtype=np.int64)
        if not len(self.ids) or not self.base['account_id'].is_unique:
            raise ValueError('Base account IDs must be nonempty and unique')
        self.manifest = manifest
        self.engine = engine
        self.stride = manifest['id_strides']['account_id']
        if self.stride <= int(self.ids[-1]) - int(self.ids[0]):
            raise ValueError('Overlapping replica ID ranges')
        self.seen = np.zeros((manifest['scale'], len(self.ids)), dtype=bool)
        self.rows = 0

    def add(self, frame):
        if len(frame.columns) != len(self.base.columns) or set(frame.columns) != set(self.base.columns):
            raise AssertionError('Parquet billing schema mismatch')
        frame = frame.loc[:, self.base.columns]
        ids = frame['account_id']
        if ids.isna().any() or not ids.is_unique:
            raise AssertionError('Missing or duplicate account ID in batch')
        if not pd.api.types.is_integer_dtype(ids.dtype):
            raise AssertionError('Expected integer account IDs')
        arr = ids.to_numpy(dtype=np.int64)
        if not len(arr):
            return
        low = int(self.ids[0])
        high = int(self.ids[-1]) + (self.manifest['scale'] - 1) * self.stride
        if (arr < low).any() or (arr > high).any():
            raise AssertionError('Account ID outside expected replica ranges')
        replicas = (arr - low) // self.stride
        for r in np.unique(replicas):
            part = frame.loc[replicas == r].copy()
            for col in ('account_id', 'space_id', 'building_id'):
                part[col] = part[col] - int(r) * self.manifest['id_strides'][col]
            original = part['account_id'].to_numpy(dtype=np.int64)
            positions = np.searchsorted(self.ids, original)
            if (positions >= len(self.ids)).any() or not np.array_equal(self.ids[positions], original):
                raise AssertionError('Unknown account ID in replica')
            if self.seen[r, positions].any():
                raise AssertionError('Duplicate account ID across batches')
            validate_result(part, self.base.iloc[positions], self.engine)
            self.seen[r, positions] = True
        self.rows += len(frame)

    def finish(self):
        if self.rows != self.manifest['expected_active_accounts'] or not self.seen.all():
            raise AssertionError('Missing bills or incorrect total output count')
        return self.rows


def validate_parquet(path, base, manifest, engine, batch_size=65536):
    import pyarrow as pa
    import pyarrow.dataset as ds
    files = sorted(path.rglob('*.parquet'))
    if not files:
        raise AssertionError('No Parquet files written')
    # All engines must use the same logical Hive region layout.
    regions = set()
    for f in files:
        parts = f.relative_to(path).parts
        if len(parts) != 2 or not parts[0].startswith('region_id='):
            raise AssertionError(f'Unexpected Parquet layout: {f}')
        regions.add(int(parts[0].split('=', 1)[1]))
    if regions != set(map(int, base['region_id'].unique())):
        raise AssertionError('Missing or unexpected region directories')
    dataset = ds.dataset(str(path), format='parquet', partitioning=ds.partitioning(
        pa.schema([('region_id', pa.int64())]), flavor='hive'))
    if set(dataset.schema.names) != set(base.columns) or len(dataset.schema.names) != len(base.columns):
        raise AssertionError('Parquet schema mismatch')
    validator = BatchValidator(base, manifest, engine)
    # Scan one bounded batch at a time, avoiding whole-output Pandas collection.
    scanner = dataset.scanner(columns=list(base.columns), batch_size=batch_size,
                              batch_readahead=1, fragment_readahead=1, use_threads=False)
    for batch in scanner.to_batches():
        validator.add(batch.to_pandas())
    return dict(bills=validator.finish(), parquet_files=len(files),
                output_mib=sum(f.stat().st_size for f in files)/2**20,
                region_directories=len(regions))


@contextmanager
def parquet_runner(engine, root, args):
    """Start engine once; yield a native write callable, never a collected result."""
    common = dict(compression='snappy', partition_by='region_id', output='parquet')
    if engine == 'pandas':
        def write(path):
            compute_bills_pandas(root).to_parquet(path, engine='pyarrow', index=False,
                compression='snappy', partition_cols=['region_id'])
        yield write, dict(common, execution='local eager')
    elif engine == 'dask':
        from distributed import Client, LocalCluster
        from src.dask_pipeline import compute_bills_dask
        with LocalCluster(n_workers=args.cores, threads_per_worker=1, processes=True,
                          memory_limit=args.dask_memory_limit, dashboard_address=None) as cluster, Client(cluster) as client:
            client.wait_for_workers(args.cores)
            workers = client.scheduler_info()['workers']
            def write(path):
                compute_bills_dask(root).to_parquet(str(path), engine='pyarrow',
                    compression='snappy', partition_on=['region_id'], write_index=False,
                    write_metadata_file=False, compute=True)
            yield write, dict(common, execution='local distributed', workers=len(workers),
                threads_per_worker=[w['nthreads'] for w in workers.values()],
                memory_limit_bytes_per_worker=[w['memory_limit'] for w in workers.values()])
    elif engine == 'spark':
        import pyspark
        from pyspark.sql import SparkSession
        from src.spark_pipeline import compute_bills_spark
        spark = (SparkSession.builder.master(f'local[{args.cores}]').appName('BillingParquetBenchmark')
                 .config('spark.sql.shuffle.partitions', str(args.shuffle_partitions))
                 .config('spark.sql.adaptive.enabled', 'true')
                 .config('spark.sql.execution.arrow.pyspark.enabled', 'false')
                 .config('spark.ui.enabled', 'false').getOrCreate())
        try:
            if spark.version != pyspark.__version__ or spark.sparkContext.master != f'local[{args.cores}]':
                raise RuntimeError('Unexpected Spark JVM or master')
            spark.sparkContext.setLogLevel('WARN')
            heap = spark.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory()
            spark.range(1).count()
            def write(path):
                (compute_bills_spark(spark, root).write.mode('errorifexists')
                 .option('compression', 'snappy').partitionBy('region_id').parquet(path.as_uri()))
            yield write, dict(common, execution='local JVM', master=spark.sparkContext.master,
                spark_version=spark.version, heap_max_bytes=heap,
                shuffle_partitions=spark.conf.get('spark.sql.shuffle.partitions'),
                aqe=spark.conf.get('spark.sql.adaptive.enabled'), arrow_conversion=False,
                explicit_final_repartition=False)
        finally:
            spark.stop()
    else:
        raise ValueError(engine)


def worker(args):
    scale, engine = args.scales[0], args.worker_engine
    out = args.output_dir.resolve()
    root = (args.datasets_dir / f'scale_{scale}x').resolve()
    base = compute_bills_pandas(args.source.resolve())
    if base.shape != (222613, 15):
        raise ValueError('Expected original course billing dataset')
    validate_result(base, base, 'pandas')
    manifest = load_manifest(root, scale, len(base))
    records = []
    with parquet_runner(engine, root, args) as (write, settings):
        write_json(out / 'settings.json', settings)
        for phase, count in [('warmup', args.warmups), ('timed', args.runs)]:
            for run in range(1, count+1):
                dest = out / f'{phase}_{run:02d}.parquet'
                if dest.exists():
                    raise FileExistsError(dest)
                gc.collect()
                with MemorySampler(args.sample_interval) as memory:
                    start = perf_counter()
                    write(dest)
                    seconds = perf_counter() - start
                info = validate_parquet(dest, base, manifest, engine, args.batch_size)
                keep = phase == 'timed' and run == args.runs
                records.append(dict(scale=scale, engine=engine, phase=phase, run=run,
                    seconds=seconds, validated=True, **info,
                    baseline_rss_mib=memory.baseline/2**20, peak_rss_mib=memory.peak/2**20,
                    rss_increase_mib=(memory.peak-memory.baseline)/2**20, memory_samples=memory.samples,
                    retained_output=str(dest.relative_to(out)) if keep else ''))
                pd.DataFrame(records).to_csv(out / 'runs.csv', index=False)
                print(f'{scale}x {engine} {phase} {run}: {seconds:.3f}s; '
                      f'RSS {memory.peak/2**20:.0f} MiB; {info["parquet_files"]} files; '
                      f'{info["output_mib"]:.2f} MiB (validated)', flush=True)
                if not keep:
                    shutil.rmtree(dest)
    return 0


def summarize_parquet(records, statuses, runs):
    summary = summarize_scaling(records, statuses, runs)
    for i, row in summary.iterrows():
        if row['status'] != 'ok':
            continue
        timed = [r for r in records if r['scale']==row['scale'] and r['engine']==row['engine']
                 and r['phase']=='timed' and r['validated']]
        summary.loc[i, 'median_output_mib'] = statistics.median(r['output_mib'] for r in timed)
        summary.loc[i, 'median_parquet_files'] = statistics.median(r['parquet_files'] for r in timed)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scales', nargs='+', type=int, default=[1,5,10])
    p.add_argument('--engines', nargs='+', choices=ENGINES, default=list(ENGINES))
    p.add_argument('--source', type=Path, default=Path('NY_Electricity_Billing_Dataset'))
    p.add_argument('--datasets-dir', type=Path, default=Path('datasets'))
    p.add_argument('--output-dir', type=Path, default=Path('results/parquet_output'))
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--dask-memory-limit', default='1GiB')
    p.add_argument('--spark-driver-memory', default='2g')
    p.add_argument('--shuffle-partitions', type=int, default=8)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--sample-interval', type=float, default=.05)
    p.add_argument('--batch-size', type=int, default=65536)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--worker-engine', choices=ENGINES, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if min(*args.scales,args.cores,args.shuffle_partitions,args.runs,args.batch_size)<1 or args.warmups<0 or args.sample_interval<=0:
        p.error('Positive scales, cores, partitions, runs, batch size and interval required; warmups >= 0')
    if len(set(args.scales)) != len(args.scales) or len(set(args.engines)) != len(args.engines):
        p.error('Scales and engines must be unique')
    if args.worker_engine:
        if len(args.scales) != 1:
            p.error('Worker requires a single scale')
        return worker(args)
    manifests = {s:load_manifest(args.datasets_dir/f'scale_{s}x',s,222613) for s in args.scales}
    if len({m['compression_level'] for m in manifests.values()}) != 1:
        p.error('Input compression settings must match')
    out = (args.output_dir/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    order = list(args.engines)
    random.Random(args.seed).shuffle(order)
    write_json(out/'metadata.json', dict(scales=args.scales, engine_order=order, seed=args.seed,
        cores=args.cores, dask_memory_limit=args.dask_memory_limit, spark_driver_memory=args.spark_driver_memory,
        shuffle_partitions=args.shuffle_partitions, warmups=args.warmups, timed_runs=args.runs,
        sample_interval=args.sample_interval, validation_batch_size=args.batch_size,
        python=platform.python_version(), platform=platform.platform(), visible_cpus=os.cpu_count(),
        system_ram_bytes=psutil.virtual_memory().total,
        versions={k:version(k) for k in ('pandas','numpy','dask','distributed','pyspark','pyarrow','psutil')},
        manifests=manifests, timing_scope='input reads + billing + native parquet write; excludes startup, read-back validation and cleanup',
        memory_scope='sampled summed process-tree RSS during write workload; shared pages may be double-counted',
        output_layout='Hive region_id, Snappy; engine-native file counts and row group sizes'))
    records, statuses = [], []
    for scale in args.scales:
        root = args.datasets_dir/f'scale_{scale}x'
        for engine in order:
            dest = out/f'scale_{scale}x'/engine
            dest.mkdir(parents=True)
            cmd = [sys.executable,'-u','-m','benchmarks.benchmark_parquet_output',
                   '--worker-engine',engine,'--scales',str(scale),'--source',str(args.source.resolve()),
                   '--datasets-dir',str(args.datasets_dir.resolve()),'--output-dir',str(dest),
                   '--cores',str(args.cores),'--dask-memory-limit',args.dask_memory_limit,
                   '--shuffle-partitions',str(args.shuffle_partitions),'--warmups',str(args.warmups),
                   '--runs',str(args.runs),'--sample-interval',str(args.sample_interval),'--batch-size',str(args.batch_size)]
            env = dict(os.environ)
            env.pop('SPARK_HOME',None)
            env.pop('PYTHONPATH',None)
            env.update(PYSPARK_PYTHON=sys.executable,PYSPARK_DRIVER_PYTHON=sys.executable,
                       PYSPARK_SUBMIT_ARGS=f'--driver-memory {args.spark_driver_memory} pyspark-shell')
            logpath = dest/'execution.log'
            print(f'=== {scale}x {engine}: {logpath} ===',flush=True)
            with logpath.open('w',encoding='utf-8') as log:
                result = subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            if (dest/'runs.csv').exists():
                records.extend(pd.read_csv(dest/'runs.csv').to_dict('records'))
            statuses.append(dict(scale=scale,engine=engine,bills=manifests[scale]['expected_active_accounts'],
                input_rows=sum(t['rows'] for t in manifests[scale]['tables'].values()),
                dataset_mib=sum(f.stat().st_size for f in root.rglob('*') if f.is_file())/2**20,
                returncode=result.returncode,status='ok' if result.returncode==0 else 'failed'))
            print(f'{engine} {scale}x: {statuses[-1]["status"]}',flush=True)
            if result.returncode:
                with logpath.open(encoding='utf-8',errors='replace') as log:
                    from collections import deque
                    print(''.join(deque(log,maxlen=25)),flush=True)
            pd.DataFrame(records).to_csv(out/'runs.csv',index=False)
            pd.DataFrame(statuses).to_csv(out/'status.csv',index=False)
            summarize_parquet(records,statuses,args.runs).to_csv(out/'summary.csv',index=False)
    summary = summarize_parquet(records,statuses,args.runs)
    print(summary.round(3).to_string(index=False))
    print(f'Saved: {out}')
    return int(not summary['status'].eq('ok').all())


if __name__ == '__main__':
    raise SystemExit(main())
