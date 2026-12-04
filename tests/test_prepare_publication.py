import json
from pathlib import Path
import pandas as pd
import pytest
from scripts.prepare_publication import (KNOWN, ENGINES, QUERIES, clean_text,
    select_unique, main)


def test_redaction(tmp_path):
    assert clean_text(str(tmp_path/'results/a'),tmp_path)=='results/a'
    with pytest.raises(ValueError): clean_text('/home/other/private',tmp_path)


def test_ambiguous_run(tmp_path):
    for name in ('a','b'): (tmp_path/name).mkdir()
    with pytest.raises(ValueError,match='found 2'): select_unique(tmp_path,lambda p: True)
    assert select_unique(tmp_path,lambda p:True,tmp_path/'a')==tmp_path/'a'


def test_publication_roundtrip(tmp_path):
    def put(path,rows,meta):
        path.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(path/'summary.csv',index=False)
        (path/'metadata.json').write_text(json.dumps(meta))
        return path
    def rows(scales,engines,runs=5):
        return [dict(scale=s,engine=e,status='ok',runs=runs,bills=222613*s,input_rows=1170992*s+30,
                     median_seconds=s*(i+1),median_peak_rss_mib=100*s*(i+1)) for s in scales for i,e in enumerate(engines)]
    for k,v in KNOWN.items():
        scales=[1,5,10] if k=='parquet_main' else [5] if k=='parquet_pandas_5x_repeat' else [20]
        engines=['pandas'] if k=='parquet_pandas_5x_repeat' else ['dask'] if k=='parquet_20x_dask_adjusted' else ['pandas','spark'] if k=='parquet_20x_pandas_spark' else ENGINES
        put(tmp_path/v,rows(scales,engines),dict(dask_memory_limit='2GiB' if k=='parquet_20x_dask_adjusted' else '1GiB'))
    for c in (1,2,4): put(tmp_path/f'results/strong_scaling/cores_{c}/test',rows([10],['dask','spark']),dict(cores=c))
    put(tmp_path/'results/end_to_end/test',[dict(engine=e,runs=5) for e in ENGINES],{})
    upstream=str(tmp_path/KNOWN['parquet_main'])
    for kind,scales,layouts,n,key in [('duckdb_queries',[1,5,10],ENGINES,10,'upstream_run'),('parquet_compaction',[10],['dask_original','dask_compacted','pandas','spark'],20,'upstream')]:
        path=put(tmp_path/f'results/{kind}/test',[dict(scale=s,layout=e,query=q,runs=n,median_ms=1) for s in scales for e in layouts for q in QUERIES],{key:upstream})
        (path/'plans').mkdir(); (path/'plans/plan.txt').write_text(upstream)
        if kind=='parquet_compaction': pd.DataFrame([dict(query=q,original_ms=20,compacted_ms=10) for q in QUERIES]).to_csv(path/'comparison.csv',index=False)
    pipe=tmp_path/'output/billing_20x'; pipe.mkdir(parents=True)
    (pipe/'run_metadata.json').write_text(json.dumps(dict(status='ok',scale=20,settings=dict(engine='dask'),timings_seconds=dict(compute_write_seconds=8,billing_validation_seconds=12),elapsed_before_publication_seconds=20)))
    (pipe/'validation.json').write_text(json.dumps(dict(status='passed',actual_bills=4452260,expected_bills=4452260,full_record_batch_validation=True,compaction_exact_validation=[dict(bills=4452260,missing=0,extra=0)])))
    (tmp_path/'evidence/benchmarks').mkdir(parents=True)
    assert main(['--root',str(tmp_path)])==0
    selected=pd.read_csv(tmp_path/'evidence/benchmarks/parquet_selected.csv')
    assert len(selected)==12
    assert selected.query('scale == 20 and engine == "dask"').iloc[0].dask_memory_limit=='2GiB'
    assert len(list((tmp_path/'assets').glob('*.png')))==6
    assert str(tmp_path) not in (tmp_path/'evidence/provenance.json').read_text()
    assert main(['--root',str(tmp_path),'--figures-only'])==0
