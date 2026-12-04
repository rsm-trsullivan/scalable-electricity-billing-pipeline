from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from src import pipeline, storage


def arguments(tmp_path, *extra):
    source = tmp_path/'source'
    (source/'data').mkdir(parents=True, exist_ok=True)
    return pipeline.parse_args(['--dataset-root',str(source),'--source',str(source),
        '--engine','pandas','--region','1','--output-dir',str(tmp_path/'output'),*extra])


def base_frame():
    return pd.DataFrame({'billing_period':['2026-09']*2,'account_id':[11,19],
        'space_id':[31,33],'building_id':[1,2],'region_id':[1,2],
        'customer_class':['RES','COM'],'consumption_source':['INDIVIDUAL_METER','AREA_ALLOCATION'],
        'consumption_kwh':[23.5,1400.2],'tariff_id':[1,2],'current_charge':[5.,9.],
        'prior_unpaid_balance':[0.,1.],'advance_payment':[0.,0.],'overcharge_credit':[0.,0.],
        'other_adjustment':[0.,0.],'amount_due':[5.,10.]})


def test_original_reference(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    monkeypatch.setattr(storage,'compute_bills_pandas',lambda root: base_frame())
    base, manifest = storage.reference(args.dataset_root,args.source)
    assert len(base)==manifest['expected_active_accounts']==2
    assert manifest['scale']==1 and manifest['id_strides']['account_id']==9


def test_generated_reference(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    root = tmp_path/'scaled'
    (root/'data').mkdir(parents=True)
    monkeypatch.setattr(storage,'compute_bills_pandas',lambda root: base_frame())
    with pytest.raises(ValueError,match='manifest.json'):
        storage.reference(root,args.source)
    manifest = dict(scale=2,expected_active_accounts=4,id_strides={'account_id':9,'space_id':3,'building_id':2})
    (root/'manifest.json').write_text(json.dumps(manifest))
    assert storage.reference(root,args.source)[1]==manifest
    manifest['expected_active_accounts']=5
    (root/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='Inconsistent'):
        storage.reference(root,args.source)


def test_refuse_existing_and_overlapping_paths(tmp_path):
    args = arguments(tmp_path)
    with pytest.raises(ValueError,match='separate'):
        storage.disjoint_output(args.dataset_root,args.source,args.source/'new')
    args.output_dir.mkdir()
    sentinel=args.output_dir/'keep.txt'
    sentinel.write_text('keep')
    with pytest.raises(FileExistsError):
        pipeline.run(args)
    assert sentinel.read_text()=='keep'


@pytest.fixture
def fake_dependencies(monkeypatch):
    base=base_frame()
    manifest=dict(scale=1,expected_active_accounts=2,id_strides={'account_id':9,'space_id':3,'building_id':2})
    monkeypatch.setattr(storage,'reference',lambda *args:(base,manifest))
    def write(path):
        folder=path/'region_id=1'
        folder.mkdir(parents=True)
        (folder/'part.parquet').write_bytes(b'fixture')
    @contextmanager
    def runner(*args):
        yield write, {'execution':'fixture'}
    monkeypatch.setattr(storage,'parquet_runner',runner)
    monkeypatch.setattr(storage,'validate_parquet',lambda *args:dict(bills=2,parquet_files=1,output_mib=1,region_directories=1))
    monkeypatch.setattr(storage,'compact',lambda conn,raw,final,size:(write(final),.1)[1])
    monkeypatch.setattr(storage,'verify_exact',lambda *args:[dict(region_id=1,bills=2,missing=0,extra=0)])
    monkeypatch.setitem(sys.modules,'duckdb',SimpleNamespace(connect=lambda *a,**kw:SimpleNamespace(close=lambda:None)))
    def reports(conn,parquet,destination,*args):
        destination.mkdir()
        (destination/'billing_summary.csv').write_text('bills\n2\n')
        return {'report_bill_counts':{'q1_total':2}}
    monkeypatch.setattr(pipeline.analytics,'write_reports',reports)


def test_successful_publish(tmp_path, fake_dependencies):
    args=arguments(tmp_path,'--compact')
    info=pipeline.run(args)
    assert info['status']=='ok'
    assert (args.output_dir/'parquet/region_id=1/part.parquet').is_file()
    assert not (args.output_dir/'intermediate').exists()
    assert (args.output_dir/'reports/billing_summary.csv').is_file()
    assert json.loads((args.output_dir/'validation.json').read_text())['status']=='passed'
    assert not list(tmp_path.glob('.billing-stage-*'))


def test_failed_validation_never_publishes(tmp_path, fake_dependencies, monkeypatch):
    args=arguments(tmp_path)
    def fail(*args):
        raise AssertionError('incorrect bills')
    monkeypatch.setattr(storage,'validate_parquet',fail)
    with pytest.raises(AssertionError,match='incorrect bills'):
        pipeline.run(args)
    assert not args.output_dir.exists()
    assert not list(tmp_path.glob('.billing-stage-*'))


def test_failed_compaction_never_publishes(tmp_path, fake_dependencies, monkeypatch):
    args=arguments(tmp_path,'--compact')
    def fail(*args):
        raise AssertionError('rewrite differs')
    monkeypatch.setattr(storage,'verify_exact',fail)
    with pytest.raises(AssertionError,match='rewrite differs'):
        pipeline.run(args)
    assert not args.output_dir.exists()
    assert not list(tmp_path.glob('.billing-stage-*'))


def test_real_parquet_and_duckdb_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip('pyarrow')
    pytest.importorskip('duckdb')
    from benchmarks import benchmark_parquet_output
    args=arguments(tmp_path,'--compact')
    monkeypatch.setattr(storage,'compute_bills_pandas',lambda root:base_frame())
    monkeypatch.setattr(benchmark_parquet_output,'compute_bills_pandas',lambda root:base_frame())
    metadata=pipeline.run(args)
    assert metadata['final_storage']['bills']==2
    assert metadata['final_storage']['parquet_files']==2
    assert metadata['analytics']['report_bill_counts']=={'q1_total':2,'q2_region':1,'q3_grouped':2,'q4_high_usage':1}
    report=pd.read_csv(args.output_dir/'reports/billing_summary.csv')
    assert report.loc[0,'amount_due']==15
