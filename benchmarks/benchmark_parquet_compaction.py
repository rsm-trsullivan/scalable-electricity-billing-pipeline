"""Compact validated Dask Parquet by region and benchmark downstream DuckDB queries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import random
import statistics
from time import perf_counter

from benchmarks.benchmark_duckdb_queries import (
    QUERIES, assert_results, discover_layouts, parameters, select_run,
    summarize, write_csv, write_json,
)
from src.parquet_compaction import (
    compact,
    identifier,
    inventory,
    literal,
    row_group_stats,
    verify_exact,
)


def break_even(compaction_seconds, original_ms, compacted_ms):
    """Return None when there is no positive estimated saving."""
    saving = original_ms-compacted_ms
    return math.ceil(compaction_seconds*1000/saving) if saving > 0 else None


def compare(summary, compaction_seconds):
    by = {(r['layout'],r['query']):r for r in summary}
    rows = []
    for q in QUERIES:
        a = by['dask_original',q]['median_ms']
        b = by['dask_compacted',q]['median_ms']
        rows.append(dict(query=q, original_ms=a, compacted_ms=b,
                         savings_ms=a-b, latency_reduction_pct=100*(a-b)/a if a else None,
                         speedup=a/b if b else None,
                         break_even_queries=break_even(compaction_seconds,a,b)))
    a=sum(r['original_ms'] for r in rows)
    b=sum(r['compacted_ms'] for r in rows)
    rows.append(dict(query='one_of_each_sum_of_medians',original_ms=a,compacted_ms=b,
                     savings_ms=a-b,latency_reduction_pct=100*(a-b)/a if a else None,
                     speedup=a/b if b else None,
                     break_even_queries=break_even(compaction_seconds,a,b)))
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parquet-run',type=Path)
    p.add_argument('--scale',type=int,default=10)
    p.add_argument('--output-dir',type=Path,default=Path('results/parquet_compaction'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--row-group-size',type=int,default=65536)
    p.add_argument('--warmups',type=int,default=2)
    p.add_argument('--runs',type=int,default=20)
    p.add_argument('--compaction-runs',type=int,default=3)
    p.add_argument('--region',type=int,default=3)
    p.add_argument('--threshold',type=float,default=1000.)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args(argv)
    if (min(args.scale,args.threads,args.runs,args.compaction_runs)<1 or args.warmups<0
        or args.row_group_size<2048 or not math.isfinite(args.threshold)):
        p.error('Invalid benchmark settings')
    if args.parquet_run:
        upstream=args.parquet_run.resolve()
        layouts=discover_layouts(upstream,[args.scale])
    else:
        upstream,layouts=select_run(Path('results/parquet_output'),[args.scale])
    src=layouts[args.scale,'dask']
    if args.region not in src['regions']:
        p.error('Selected region is missing')
    import duckdb
    out=(args.output_dir/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'plans').mkdir()
    write_json(out/'metadata.json',dict(upstream=str(upstream),source=src,
        duckdb_version=duckdb.__version__,settings=vars(args),queries=QUERIES,
        compaction='One file per region, Snappy, no explicit sort; COPY sequentially by region',
        timing='Compaction includes writes, not validation or output deletion; query execute + fetchall',
        cache='Repeated local queries, no cache clearing; randomized within each round',
        caveat='Compaction also changes row group sizes, encoding, ordering and writer; not a file-count-only intervention'))
    conn=duckdb.connect(':memory:',config={'threads':str(args.threads)})
    try:
        import shutil
        costs=[]
        for run in range(1,args.compaction_runs+1):
            dest=out/f'compacted_{run:02d}'
            seconds=compact(conn,src['path'],dest,args.row_group_size)
            validation=verify_exact(conn,src['path'],dest,src['bills'])
            info=inventory(dest,src['bills'])
            costs.append(dict(run=run,seconds=seconds,validated=True,**info))
            write_csv(out/'compaction_runs.csv',costs)
            write_csv(out/f'validation_{run:02d}.csv',validation)
            print(f'Compaction {run}: {seconds:.3f}s; {info["parquet_files"]} files; exact validation passed',flush=True)
            if run<args.compaction_runs:
                shutil.rmtree(dest)
        cost=statistics.median(r['seconds'] for r in costs)
        variants={'dask_original':src,'dask_compacted':info,
                  'pandas':layouts[args.scale,'pandas'],'spark':layouts[args.scale,'spark']}
        write_csv(out/'layout_inventory.csv',[dict(scale=args.scale,layout=k,**v,**row_group_stats(conn,v)) for k,v in variants.items()])
        refs={}
        for q,sql in QUERIES.items():
            result=conn.execute(sql,parameters(q,src,args.region,args.threshold)).fetchall()
            refs[q]=(result,[r[0] for r in conn.description])
        rng=random.Random(args.seed)
        records=[]
        for phase,n in [('warmup',args.warmups),('timed',args.runs)]:
            for run in range(1,n+1):
                jobs=[(e,q) for e in variants for q in QUERIES]
                rng.shuffle(jobs)
                for order,(e,q) in enumerate(jobs,1):
                    v=variants[e]
                    params=parameters(q,v,args.region,args.threshold)
                    start=perf_counter()
                    result=conn.execute(QUERIES[q],params).fetchall()
                    seconds=perf_counter()-start
                    cols=[r[0] for r in conn.description]
                    if cols!=refs[q][1]:
                        raise AssertionError(f'Unexpected columns: {e}/{q}')
                    assert_results(result,refs[q][0],cols)
                    records.append(dict(scale=args.scale,layout=e,query=q,phase=phase,run=run,
                        order=order,seconds=seconds,validated=True,
                        matched_bills=sum(r[cols.index('bills')] for r in result),
                        parquet_files=v['parquet_files'],output_mib=v['output_mib']))
                    write_csv(out/'runs.csv',records)
                print(f'{phase} {run}/{n}: all 16 queries validated',flush=True)
        summary=summarize(records)
        write_csv(out/'summary.csv',summary)
        write_csv(out/'comparison.csv',compare(summary,cost))
        for e,v in variants.items():
            for q,sql in QUERIES.items():
                plan=conn.execute('EXPLAIN ANALYZE '+sql,parameters(q,v,args.region,args.threshold)).fetchall()
                (out/'plans'/f'{e}_{q}.txt').write_text('\n'.join(str(r[-1]) for r in plan)+'\n',encoding='utf-8')
        print(f'Median compaction: {cost:.3f}s; saved: {out}')
    except Exception as exc:
        write_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)))
        raise
    finally:
        conn.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
