"""Run full-result billing benchmarks on generated workloads in fresh processes.

From the repo root: python -m benchmarks.benchmark_data_scaling --scales 1 2 5
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd

from benchmarks.benchmark_end_to_end import engine_runner
from src.manifest import load_manifest
from src.monitoring import MemorySampler, tree_rss
from src.pandas_pipeline import compute_bills_pandas
from src.parquet_output import BatchValidator
from src.validation import ENGINES, validate_reference, validate_result


def validate_scaled(actual, base, manifest, engine):
    """Check every bill against its original counterpart, not a scaled Pandas run."""
    validator = BatchValidator(base, manifest, engine)
    validator.add(actual)
    validator.finish()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def summarize_scaling(records, statuses, requested_runs):
    rows = []
    for status in statuses:
        scale, engine = status['scale'], status['engine']
        timed = [r for r in records if r['scale'] == scale and r['engine'] == engine
                 and r['phase'] == 'timed' and r['validated']]
        row = dict(status, runs=len(timed))
        if status['status'] == 'ok' and len(timed) == requested_runs:
            times = [r['seconds'] for r in timed]
            median = statistics.median(times)
            row.update(median_seconds=median, mean_seconds=statistics.mean(times),
                       min_seconds=min(times), max_seconds=max(times),
                       std_seconds=statistics.stdev(times) if len(times)>1 else 0.0,
                       bills_per_second=status['bills']/median,
                       median_peak_rss_mib=statistics.median(r['peak_rss_mib'] for r in timed),
                       max_peak_rss_mib=max(r['peak_rss_mib'] for r in timed),
                       median_rss_increase_mib=statistics.median(r['rss_increase_mib'] for r in timed))
        elif status['status'] == 'ok':
            row['status'] = 'incomplete'
        rows.append(row)
    baseline = {r['scale']: r['median_seconds'] for r in rows
                if r['engine'] == 'pandas' and 'median_seconds' in r}
    for r in rows:
        r['speedup_vs_pandas'] = (baseline[r['scale']]/r['median_seconds']
                                 if r['scale'] in baseline and 'median_seconds' in r else None)
    return pd.DataFrame(rows).sort_values(['scale','engine']).reset_index(drop=True)


def worker(args):
    scale, engine = args.scales[0], args.worker_engine
    out = args.output_dir
    base = compute_bills_pandas(args.source)
    if base.shape != (222_613, 15):
        raise ValueError('Expected original 222,613-bill source dataset')
    validate_reference(base)
    args.dataset_root = (args.datasets_dir / f'scale_{scale}x').resolve()
    manifest = load_manifest(args.dataset_root, scale, len(base))
    records = []
    # Startup is outside the timing window, as in the baseline benchmark.
    with engine_runner(engine, args) as (execute, settings):
        write_json(out / 'settings.json', settings)
        for phase, repetitions in [('warmup', args.warmups), ('timed', args.runs)]:
            for run in range(1, repetitions + 1):
                gc.collect()
                with MemorySampler(args.sample_interval) as memory:
                    start = perf_counter()
                    result = execute()
                    seconds = perf_counter() - start
                # Validation is deliberately outside both timing and sampling.
                validate_scaled(result, base, manifest, engine)
                records.append(dict(scale=scale, engine=engine, phase=phase, run=run,
                                    seconds=seconds, bills=len(result), validated=True,
                                    baseline_rss_mib=memory.baseline/2**20,
                                    peak_rss_mib=memory.peak/2**20,
                                    rss_increase_mib=(memory.peak-memory.baseline)/2**20,
                                    memory_samples=memory.samples))
                del result
                pd.DataFrame(records).to_csv(out / 'runs.csv', index=False)
                print(f'{scale}x {engine:6s} {phase} {run}: {seconds:.3f}s; '
                      f'peak summed RSS {memory.peak/2**20:.0f} MiB (validated)', flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scales', nargs='+', type=int, default=[1,2,5])
    p.add_argument('--source', type=Path, default=Path('NY_Electricity_Billing_Dataset'))
    p.add_argument('--datasets-dir', type=Path, default=Path('datasets'))
    p.add_argument('--output-dir', type=Path, default=Path('results/data_scaling'))
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--shuffle-partitions', type=int, default=8)
    p.add_argument('--dask-memory-limit', default='1GiB')
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--sample-interval', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--worker-engine', choices=ENGINES, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if min(*args.scales, args.cores, args.shuffle_partitions, args.runs) < 1 or args.warmups < 0 or args.sample_interval <= 0:
        p.error('Positive scales, cores, shuffle partitions, runs and sampling interval required; warmups >= 0')
    if len(set(args.scales)) != len(args.scales):
        p.error('Scales must be unique')
    if args.worker_engine:
        return worker(args)
    manifests = {s: load_manifest(args.datasets_dir / f'scale_{s}x', s, 222_613) for s in args.scales}
    if len({m['compression_level'] for m in manifests.values()}) != 1:
        p.error('All generated datasets must use the same compression level')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = (args.output_dir / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    order = list(ENGINES)
    random.Random(args.seed).shuffle(order)
    try:
        affinity = len(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError):
        affinity = os.cpu_count()
    if affinity is not None and args.cores > affinity:
        p.error('Requested cores exceed visible CPU affinity')
    metadata = dict(scales=args.scales, engine_order=order, seed=args.seed,
                    cores=args.cores, shuffle_partitions=args.shuffle_partitions,
                    dask_memory_limit=args.dask_memory_limit, warmups=args.warmups,
                    timed_runs=args.runs, sample_interval_seconds=args.sample_interval,
                    platform=platform.platform(), python=platform.python_version(),
                    visible_cpus=affinity, system_ram_bytes=psutil.virtual_memory().total,
                    versions={k: version(k) for k in ('pandas','numpy','dask','distributed','pyspark','pyarrow','psutil')},
                    native_thread_env={k: os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
                    manifests=manifests,
                    timing_scope='input loading + plan construction + billing + full local Pandas result collection; excludes startup and validation',
                    memory_scope='sampled sum of driver and descendant RSS during execution; includes retained original reference and runtime baseline; shared pages can be double counted; validation excluded',
                    cache_policy='no explicit intermediate persistence; OS/runtime caches may be warm')
    write_json(output / 'metadata.json', metadata)
    records, statuses = [], []
    for scale in args.scales:
        root = args.datasets_dir / f'scale_{scale}x'
        disk_bytes = sum(f.stat().st_size for f in root.rglob('*') if f.is_file())
        for engine in order:
            dest = output / f'scale_{scale}x' / engine
            dest.mkdir(parents=True)
            cmd = [sys.executable, '-m', 'benchmarks.benchmark_data_scaling',
                   '--worker-engine', engine, '--scales', str(scale), '--source', str(args.source.resolve()),
                   '--datasets-dir', str(args.datasets_dir.resolve()), '--output-dir', str(dest),
                   '--cores', str(args.cores), '--shuffle-partitions', str(args.shuffle_partitions),
                   '--dask-memory-limit', args.dask_memory_limit, '--warmups', str(args.warmups),
                   '--runs', str(args.runs), '--sample-interval', str(args.sample_interval)]
            print(f'\n=== {scale}x {engine} ===', flush=True)
            env = dict(os.environ)
            env.pop('SPARK_HOME', None)
            env.pop('PYTHONPATH', None)
            env.update(PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable)
            log_path = dest / "execution.log"

            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    cmd,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True
                )

            print(
                f"{engine} at {scale}x: "
                f"returncode={completed.returncode}, "
                f"log={log_path}",
                flush=True
            )
            runfile = dest / 'runs.csv'
            if runfile.exists():
                records.extend(pd.read_csv(runfile).to_dict('records'))
            status = dict(scale=scale, engine=engine, bills=manifests[scale]['expected_active_accounts'],
                          input_rows=sum(t['rows'] for t in manifests[scale]['tables'].values()),
                          dataset_mib=disk_bytes/2**20, returncode=completed.returncode,
                          status='ok' if completed.returncode == 0 else 'failed')
            statuses.append(status)
            pd.DataFrame(records).to_csv(output / 'runs.csv', index=False)
            pd.DataFrame(statuses).to_csv(output / 'status.csv', index=False)
            summarize_scaling(records, statuses, args.runs).to_csv(output / 'summary.csv', index=False)
    summary = summarize_scaling(records, statuses, args.runs)
    print('\n' + summary.round(3).to_string(index=False))
    print(f'\nSaved: {output}')
    return int(not summary['status'].eq('ok').all())


if __name__ == '__main__':
    raise SystemExit(main())
