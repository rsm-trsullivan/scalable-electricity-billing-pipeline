"""Compare DuckDB queries over validated, engine-native billing Parquet layouts."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter

ENGINES = ('pandas', 'dask', 'spark')
QUERIES = {
    'q1_total': '''SELECT count(*) AS bills, sum(amount_due) AS amount_due
                   FROM read_parquet(?, hive_partitioning=true)''',
    'q2_region': '''SELECT count(*) AS bills, sum(consumption_kwh) AS consumption_kwh,
                          sum(amount_due) AS amount_due
                   FROM read_parquet(?, hive_partitioning=true) WHERE region_id = ?''',
    'q3_grouped': '''SELECT region_id, customer_class, count(*) AS bills,
                            sum(consumption_kwh) AS consumption_kwh, sum(amount_due) AS amount_due
                     FROM read_parquet(?, hive_partitioning=true)
                     GROUP BY region_id, customer_class ORDER BY region_id, customer_class''',
    'q4_high_usage': '''SELECT count(*) AS bills, sum(consumption_kwh) AS consumption_kwh
                         FROM read_parquet(?, hive_partitioning=true) WHERE consumption_kwh > ?''',
}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + '\n', encoding='utf-8')


def discover_layouts(run_dir, scales):
    """Require successful, retained outputs from one complete upstream run."""
    statuses = {(int(r['scale']), r['engine']): r for r in read_csv(run_dir / 'status.csv')}
    layouts = {}
    for scale in scales:
        for engine in ENGINES:
            status = statuses.get((scale, engine))
            if not status or status['status'] != 'ok' or int(status['returncode']) != 0:
                raise ValueError(f'No successful {scale}x {engine} in {run_dir}')
            folder = run_dir / f'scale_{scale}x' / engine
            retained = [r for r in read_csv(folder / 'runs.csv')
                        if r['phase'] == 'timed' and r['validated'].lower() == 'true'
                        and r.get('retained_output')]
            if len(retained) != 1:
                raise ValueError(f'Expected exactly one validated retained output: {folder}')
            dest = (folder / retained[0]['retained_output']).resolve()
            if not dest.is_relative_to(folder.resolve()):
                raise ValueError(f'Invalid retained path: {dest}')
            files = sorted(dest.rglob('*.parquet'))
            if not files:
                raise ValueError(f'No Parquet files in {dest}')
            regions = set()
            for f in files:
                parts = f.relative_to(dest).parts
                if len(parts) != 2 or not parts[0].startswith('region_id='):
                    raise ValueError(f'Unexpected Hive layout: {f}')
                regions.add(int(parts[0].split('=', 1)[1]))
            if len(files) != int(retained[0]['parquet_files']):
                raise ValueError(f'File count differs from validated run: {dest}')
            if int(retained[0]['bills']) != int(status['bills']):
                raise ValueError(f'Bill count differs from validated run: {dest}')
            layouts[(scale, engine)] = dict(path=str(dest), bills=int(status['bills']),
                parquet_files=len(files), output_mib=sum(f.stat().st_size for f in files)/2**20,
                regions=sorted(regions), min_file_bytes=min(f.stat().st_size for f in files),
                max_file_bytes=max(f.stat().st_size for f in files))
        if len({v['bills'] for (s, _), v in layouts.items() if s == scale}) != 1:
            raise ValueError(f'Inconsistent expected bill counts at {scale}x')
        if len({tuple(v['regions']) for (s, _), v in layouts.items() if s == scale}) != 1:
            raise ValueError(f'Inconsistent region coverage at {scale}x')
    return layouts


def select_run(parent, scales):
    for folder in sorted(parent.iterdir(), reverse=True):
        if not folder.is_dir() or not (folder / 'status.csv').is_file():
            continue
        try:
            layouts = discover_layouts(folder, scales)
        except (OSError, ValueError, KeyError):
            continue
        return folder.resolve(), layouts
    raise ValueError(f'No complete three-engine Parquet run for {scales} under {parent}')


def parameters(query, layout, region, threshold):
    args = [str(Path(layout['path']) / '*' / '*.parquet')]
    if query == 'q2_region':
        args.append(region)
    elif query == 'q4_high_usage':
        args.append(threshold)
    return args


def assert_results(actual, reference, columns, rtol=1e-7, atol=.01):
    """Counts and dimensions exact; floating aggregates explicitly tolerant."""
    if len(actual) != len(reference):
        raise AssertionError('Different aggregate result row count')
    for a, b in zip(actual, reference):
        if len(a) != len(columns) or len(b) != len(columns):
            raise AssertionError('Different aggregate result column count')
        for col, x, y in zip(columns, a, b):
            if col in ('bills', 'region_id', 'customer_class') or x is None or y is None:
                same = x == y
            else:
                same = math.isclose(float(x), float(y), rel_tol=rtol, abs_tol=atol)
            if not same:
                raise AssertionError(f'{col}: {x!r} != {y!r}')


def summarize(records):
    groups = {}
    for r in records:
        if r['phase'] == 'timed':
            groups.setdefault((r['scale'], r['layout'], r['query']), []).append(r)
    rows = []
    for (scale, layout, query), rs in sorted(groups.items()):
        times = [r['seconds']*1000 for r in rs]
        rows.append(dict(scale=scale, layout=layout, query=query, runs=len(times),
            median_ms=statistics.median(times), mean_ms=statistics.mean(times),
            min_ms=min(times), max_ms=max(times),
            std_ms=statistics.stdev(times) if len(times)>1 else 0,
            parquet_files=rs[0]['parquet_files'], output_mib=rs[0]['output_mib'],
            matched_bills=rs[0]['matched_bills']))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parquet-run', type=Path, help='Explicit upstream run directory')
    p.add_argument('--parquet-parent', type=Path, default=Path('results/parquet_output'))
    p.add_argument('--output-dir', type=Path, default=Path('results/duckdb_queries'))
    p.add_argument('--scales', nargs='+', type=int, default=[1,5,10])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--region', type=int, default=3)
    p.add_argument('--threshold', type=float, default=1000.0)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)
    if (min(*args.scales, args.threads, args.runs) < 1 or args.warmups < 0
            or len(set(args.scales)) != len(args.scales) or not math.isfinite(args.threshold)):
        p.error('Invalid scales, threads, repetitions or threshold')
    if args.parquet_run:
        upstream = args.parquet_run.resolve()
        layouts = discover_layouts(upstream, args.scales)
    else:
        upstream, layouts = select_run(args.parquet_parent, args.scales)
    if any(args.region not in v['regions'] for v in layouts.values()):
        p.error('Selected region must be present in every layout')
    import duckdb
    out = (args.output_dir / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'plans').mkdir()
    inventory = [dict(scale=s, layout=e, **v) for (s,e),v in layouts.items()]
    write_json(out / 'metadata.json', dict(upstream_run=str(upstream), duckdb_version=duckdb.__version__,
        python=platform.python_version(), platform=platform.platform(), scales=args.scales,
        threads=args.threads, warmups=args.warmups, runs=args.runs, region=args.region,
        high_usage_threshold_kwh=args.threshold, seed=args.seed, queries=QUERIES,
        timing='SQL execute + fetchall; excludes connection setup, comparison and EXPLAIN ANALYZE',
        cache='Repeated local queries; OS/engine caches not cleared; randomized per-round order',
        aggregate_validation='Exact dimensions/counts; numeric math.isclose rel_tol=1e-7 abs_tol=0.01',
        source_layouts=inventory))
    write_csv(out / 'layout_inventory.csv', inventory)
    print(f'Upstream: {upstream}', flush=True)
    conn = duckdb.connect(':memory:', config={'threads': str(args.threads)})
    records, references, columns_by_query = [], {}, {}
    rng = random.Random(args.seed)
    try:
        # Reference queries run outside timing on the previously validated Pandas layout.
        for s in args.scales:
            for q, sql in QUERIES.items():
                cursor = conn.execute(sql, parameters(q, layouts[s,'pandas'], args.region, args.threshold))
                refs = cursor.fetchall()
                cols = [c[0] for c in cursor.description]
                references[s,q], columns_by_query[q] = refs, cols
                if q in ('q1_total', 'q3_grouped'):
                    if sum(r[cols.index('bills')] for r in refs) != layouts[s,'pandas']['bills']:
                        raise AssertionError(f'Incorrect reference coverage at {s}x {q}')
        write_json(out / 'reference_results.json', {f'{s}x/{q}': dict(columns=columns_by_query[q], rows=v)
            for (s,q),v in references.items()})
        for s in args.scales:
            jobs = [(e,q) for e in ENGINES for q in QUERIES]
            for phase, repetitions in [('warmup',args.warmups),('timed',args.runs)]:
                for run in range(1,repetitions+1):
                    order = jobs.copy()
                    rng.shuffle(order)
                    for order_index,(engine,q) in enumerate(order,1):
                        layout = layouts[s,engine]
                        params = parameters(q,layout,args.region,args.threshold)
                        start = perf_counter()
                        result = conn.execute(QUERIES[q],params).fetchall()
                        seconds = perf_counter()-start
                        cols = [c[0] for c in conn.description]
                        if cols != columns_by_query[q]:
                            raise AssertionError(f'Unexpected columns: {s}x {engine} {q}')
                        try:
                            assert_results(result,references[s,q],cols)
                        except AssertionError as exc:
                            write_json(out/'validation_failure.json', dict(scale=s,layout=engine,query=q,
                                phase=phase,run=run,actual=result,expected=references[s,q],error=str(exc)))
                            raise
                        records.append(dict(scale=s,layout=engine,query=q,phase=phase,run=run,
                            order=order_index,seconds=seconds,validated=True,
                            matched_bills=sum(r[cols.index('bills')] for r in result),
                            parquet_files=layout['parquet_files'],output_mib=layout['output_mib']))
                        write_csv(out/'runs.csv',records)
                    print(f'{s}x {phase} {run}/{repetitions}: all 12 queries validated',flush=True)
        write_csv(out/'summary.csv',summarize(records))
        # Plans run after timing: EXPLAIN ANALYZE executes queries again.
        for (s,e),layout in layouts.items():
            for q,sql in QUERIES.items():
                plan=conn.execute('EXPLAIN ANALYZE '+sql,parameters(q,layout,args.region,args.threshold)).fetchall()
                (out/'plans'/f'{s}x_{e}_{q}.txt').write_text('\n'.join(str(row[-1]) for row in plan)+'\n',encoding='utf-8')
    except Exception as exc:
        write_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)))
        raise
    finally:
        conn.close()
    print(f'Saved: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
