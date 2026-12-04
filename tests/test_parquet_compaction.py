from pathlib import Path
import pytest
from benchmarks.benchmark_parquet_compaction import (
    break_even, compact, compare, inventory, literal, verify_exact,
)
from benchmarks.benchmark_duckdb_queries import QUERIES


def test_break_even():
    assert break_even(1, 11, 6)==200
    assert break_even(1, 6, 6) is None
    assert break_even(1, 6, 11) is None


def test_compare():
    rows=[dict(layout=layout,query=q,median_ms=ms) for q in QUERIES
          for layout,ms in [('dask_original',10),('dask_compacted',5)]]
    result=compare(rows,1)
    assert result[0]['speedup']==2
    assert result[-1]['break_even_queries']==50


def test_inventory_and_disjoint_paths(tmp_path):
    source=tmp_path/'source'
    for region in [1,2]:
        folder=source/f'region_id={region}'
        folder.mkdir(parents=True)
        (folder/'part.parquet').write_bytes(b'123')
    assert inventory(source,3)['regions']==[1,2]
    assert inventory(source,3)['parquet_files']==2
    with pytest.raises(ValueError,match='disjoint'):
        compact(None,source,source/'nested',65536)
    assert literal("a'b")=="'a''b'"


def test_duckdb_roundtrip(tmp_path):
    duckdb=pytest.importorskip('duckdb')
    conn=duckdb.connect(':memory:',config={'threads':'2'})
    source=tmp_path/'source'
    try:
        for region in [1,2]:
            folder=source/f'region_id={region}'
            folder.mkdir(parents=True)
            for i in range(2):
                conn.execute(f'''COPY (SELECT {region*10+i}::BIGINT AS account_id,
                  1.25::DOUBLE AS amount_due, 'RES' AS customer_class) TO
                  {literal(folder/f'part{i}.parquet')} (FORMAT PARQUET)''')
        dest=tmp_path/'compacted'
        assert compact(conn,source,dest,65536)>=0
        assert inventory(dest,4)['parquet_files']==2
        assert sum(r['bills'] for r in verify_exact(conn,source,dest,4))==4
        # Same row count, different records must fail.
        path=dest/'region_id=1'/'part-000.parquet'
        path.unlink()
        conn.execute(f'''COPY (SELECT 99::BIGINT AS account_id, 1.25::DOUBLE AS amount_due,
                     'RES' AS customer_class FROM range(2)) TO {literal(path)} (FORMAT PARQUET)''')
        with pytest.raises(AssertionError,match='missing='):
            verify_exact(conn,source,dest,4)
    finally:
        conn.close()
