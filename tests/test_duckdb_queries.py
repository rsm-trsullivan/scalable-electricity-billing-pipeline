import csv
from pathlib import Path
import pytest
from benchmarks.benchmark_duckdb_queries import (assert_results, discover_layouts, select_run,
    summarize, parameters, QUERIES)


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def fixture_run(path, engines):
    path.mkdir()
    save_csv(path/'status.csv',[dict(scale=10,engine=e,status='ok',returncode=0,bills=2) for e in engines])
    for e in engines:
        folder=path/'scale_10x'/e
        file=folder/'timed_05.parquet'/'region_id=3'/'part.parquet'
        file.parent.mkdir(parents=True); file.write_bytes(b'fixture')
        save_csv(folder/'runs.csv',[dict(phase='timed',validated=True,retained_output='timed_05.parquet',parquet_files=1,bills=2)])


def test_select_complete_not_latest_partial(tmp_path):
    fixture_run(tmp_path/'20260101', ('pandas','dask','spark'))
    fixture_run(tmp_path/'20260102', ('pandas',))
    chosen,layouts=select_run(tmp_path,[10])
    assert chosen.name=='20260101' and len(layouts)==3
    assert layouts[10,'spark']['regions']==[3]


def test_missing_file_rejected(tmp_path):
    fixture_run(tmp_path/'run', ('pandas','dask','spark'))
    next((tmp_path/'run'/'scale_10x'/'dask').rglob('part.parquet')).unlink()
    with pytest.raises(ValueError, match='No Parquet files'):
        discover_layouts(tmp_path/'run',[10])


def test_aggregate_validation():
    assert_results([(3,'A',2,100.001)],[(3,'A',2,100.)],['region_id','customer_class','bills','amount_due'])
    with pytest.raises(AssertionError, match='bills'):
        assert_results([(3,1)],[(3,2)],['region_id','bills'])
    with pytest.raises(AssertionError, match='amount_due'):
        assert_results([(2,100.)],[(2,101.)],['bills','amount_due'])


def test_summary_excludes_warmup():
    base=dict(scale=10,layout='dask',query='q1_total',parquet_files=200,output_mib=78.,matched_bills=2)
    rows=[dict(base,phase='warmup',seconds=9.),dict(base,phase='timed',seconds=.01),dict(base,phase='timed',seconds=.03)]
    assert summarize(rows)[0]['median_ms']==20.
    assert summarize(rows)[0]['runs']==2


def test_real_duckdb_query_round_trip(tmp_path):
    duckdb=pytest.importorskip('duckdb')
    con=duckdb.connect(':memory:')
    try:
        folder=tmp_path/'region_id=3'; folder.mkdir()
        target=str(folder/'part.parquet').replace("'","''")
        con.execute(f"COPY (SELECT * FROM (VALUES ('A', 100.0, 5.0), ('B', 1200.0, 10.0)) t(customer_class, consumption_kwh, amount_due)) TO '{target}' (FORMAT PARQUET)")
        layout={'path':str(tmp_path)}
        expected={'q1_total':2,'q2_region':2,'q3_grouped':2,'q4_high_usage':1}
        for q,sql in QUERIES.items():
            params=parameters(q,layout,3,1000.)
            cur=con.execute(sql,params); result=cur.fetchall()
            names=[c[0] for c in cur.description]
            assert sum(row[names.index('bills')] for row in result)==expected[q]
            assert con.execute('EXPLAIN ANALYZE '+sql,params).fetchall()
    finally:
        con.close()
