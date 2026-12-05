"""Run a validated CSV-to-Parquet billing job with optional compaction and reports.

Run as a fresh CLI process from the project root. No existing output is overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from time import perf_counter
from importlib.metadata import version, PackageNotFoundError

from . import analytics, storage
from .monitoring import MemorySampler


def now():
    return datetime.now(timezone.utc).isoformat()


def package_versions():
    result = {}
    for name in ('pandas', 'numpy', 'pyarrow', 'dask', 'distributed', 'pyspark', 'duckdb', 'psutil'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def json_file(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False)+'\n', encoding='utf-8')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--source', type=Path, default=Path('NY_Electricity_Billing_Dataset'),
                   help='Original unscaled source used for validation')
    p.add_argument('--engine', choices=('pandas','dask','spark'), default='dask')
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--dask-memory-limit', default='1GiB')
    p.add_argument('--spark-driver-memory', default='2g')
    p.add_argument('--shuffle-partitions', type=int, default=8)
    p.add_argument('--duckdb-threads', type=int, default=4)
    p.add_argument('--duckdb-memory-limit', default='2GiB')
    p.add_argument('--compact', action='store_true')
    p.add_argument('--row-group-size', type=int, default=65536)
    p.add_argument('--batch-size', type=int, default=65536)
    p.add_argument('--region', type=int, default=3)
    p.add_argument('--threshold', type=float, default=1000.)
    p.add_argument('--sample-interval', type=float, default=.05)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args(argv)
    if min(args.cores,args.shuffle_partitions,args.duckdb_threads,args.batch_size) < 1 or args.row_group_size < 2048:
        p.error('Positive counts and row group size >= 2048 required')
    if not math.isfinite(args.threshold) or args.threshold < 0 or not math.isfinite(args.sample_interval) or args.sample_interval <= 0:
        p.error('Finite nonnegative threshold and positive sample interval required')
    if not re.fullmatch(r'[1-9][0-9]*[kKmMgGtT]', args.spark_driver_memory):
        p.error('Spark heap must be a size such as 2g')
    return args


def configure_spark(args):
    # Called only in a fresh CLI process, before the JVM starts.
    os.environ.pop('SPARK_HOME', None)
    os.environ.pop('PYTHONPATH', None)
    os.environ.update(PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable,
                      PYSPARK_SUBMIT_ARGS=f'--driver-memory {args.spark_driver_memory} pyspark-shell')


def run(args):
    root, source = args.dataset_root.resolve(), args.source.resolve()
    target = storage.disjoint_output(root, source, args.output_dir)
    started = now()
    whole_start = perf_counter()
    times = {}
    print('Preparing billing reference...', flush=True)
    t = perf_counter()
    base, manifest = storage.reference(root, source)
    expected = manifest['expected_active_accounts']
    if args.region not in set(map(int, base['region_id'].unique())):
        raise ValueError(f'Report region {args.region} not present in reference')
    times['reference_seconds'] = perf_counter()-t
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.engine == 'spark':
        configure_spark(args)
    import duckdb
    # TemporaryDirectory is a sibling of target, so publication is a same-filesystem rename.
    with tempfile.TemporaryDirectory(prefix='.billing-stage-', dir=target.parent) as tmp:
        stage = Path(tmp) / 'job'
        stage.mkdir()
        raw = stage / ('intermediate' if args.compact else 'parquet')
        print(f'Writing {expected:,} expected bills with {args.engine}...', flush=True)
        t = perf_counter()
        with storage.parquet_runner(args.engine, root, args) as (write, settings):
            times['engine_startup_seconds'] = perf_counter()-t
            with MemorySampler(args.sample_interval) as memory:
                start = perf_counter()
                write(raw)
                times['compute_write_seconds'] = perf_counter()-start
            t = perf_counter()
        times['engine_shutdown_seconds'] = perf_counter()-t
        mem = dict(baseline_rss_mib=memory.baseline/2**20, peak_rss_mib=memory.peak/2**20,
                   rss_increase_mib=(memory.peak-memory.baseline)/2**20, samples=memory.samples)
        print('Validating written billing records...', flush=True)
        t = perf_counter()
        original = storage.validate_parquet(raw, base, manifest, args.engine, args.batch_size)
        times['billing_validation_seconds'] = perf_counter()-t
        validation = dict(status='passed', reference='original Pandas billing implementation with replica ID remapping',
                          expected_bills=expected, actual_bills=original['bills'],
                          full_record_batch_validation=True, compaction_exact_validation=None)
        del base
        final = stage/'parquet'
        conn = duckdb.connect(':memory:', config={'threads':str(args.duckdb_threads),
                                                   'memory_limit':args.duckdb_memory_limit,
                                                   'temp_directory':str(Path(tmp)/'duckdb-spill')})
        try:
            if args.compact:
                print('Compacting Parquet and checking exact record equality...', flush=True)
                times['compaction_seconds'] = storage.compact(conn, raw, final, args.row_group_size)
                t = perf_counter()
                validation['compaction_exact_validation'] = storage.verify_exact(conn, raw, final, expected)
                times['compaction_validation_seconds'] = perf_counter()-t
            print('Generating analytical reports...', flush=True)
            t = perf_counter()
            report_info = analytics.write_reports(conn, final, stage/'reports', args.region, args.threshold, expected)
            times['reports_seconds'] = perf_counter()-t
        finally:
            conn.close()
        files = list(final.glob('region_id=*/*.parquet'))
        final_info = dict(bills=expected, parquet_files=len(files),
                          output_mib=sum(f.stat().st_size for f in files)/2**20,
                          region_directories=len({f.parent for f in files}))
        if args.compact:
            import shutil
            shutil.rmtree(raw)
        json_file(stage/'validation.json', validation)
        metadata = dict(status='ok', started_utc=started, completed_utc=now(),
                        settings=vars(args), engine_settings=settings, source=str(source), dataset_root=str(root),
                        scale=manifest['scale'], expected_bills=expected,
                        input_rows=sum(x['rows'] for x in manifest['tables'].values()) if 'tables' in manifest else None,
                        versions=package_versions(), python=platform.python_version(), platform=platform.platform(),
                        timings_seconds=times, compute_write_memory=mem,
                        initial_storage=original, final_storage=final_info, analytics=report_info,
                        elapsed_before_publication_seconds=perf_counter()-whole_start,
                        timing_note='One execution, not a benchmark median; elapsed includes validation, startup and reports.',
                        memory_note='Sampled summed process-tree RSS during compute/write only; not full job peak or exact RAM.')
        json_file(stage/'run_metadata.json', metadata)
        # Recheck immediately before publish. CLI is intended for a single writer per destination.
        storage.disjoint_output(root, source, target)
        stage.rename(target)
    print(f'Published {expected:,} validated bills: {target}', flush=True)
    print(f'Files: {final_info["parquet_files"]}; size: {final_info["output_mib"]:.3f} MiB', flush=True)
    return metadata


def main(argv=None):
    run(parse_args(argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


__all__ = [
    'configure_spark', 'json_file', 'main', 'now', 'package_versions',
    'parse_args', 'run',
]
