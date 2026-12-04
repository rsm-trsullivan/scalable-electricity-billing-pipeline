import pandas as pd
import pytest

from benchmarks.benchmark_parquet_output import BatchValidator, validate_parquet, summarize_parquet


def fixture():
    base = pd.DataFrame({
        'billing_period':['2026-09']*2, 'account_id':[11,19], 'space_id':[31,33],
        'building_id':[1,2], 'region_id':[1,2], 'customer_class':['RES','COM'],
        'consumption_source':['INDIVIDUAL_METER','AREA_ALLOCATION'],
        'consumption_kwh':[23.5,45.2], 'tariff_id':[1,2], 'current_charge':[5.,9.],
        'prior_unpaid_balance':[0.,1.], 'advance_payment':[0.,0.], 'overcharge_credit':[0.,0.],
        'other_adjustment':[0.,0.], 'amount_due':[5.,10.]})
    manifest = {'scale':2,'expected_active_accounts':4,
                'id_strides':{'account_id':10,'space_id':5,'building_id':2}}
    replica = base.copy()
    for c, stride in manifest['id_strides'].items():
        replica[c] += stride
    scaled = pd.concat([base,replica],ignore_index=True).iloc[[3,0,2,1]]
    return base,manifest,scaled


def test_batch_validation_mixed_replicas():
    base,manifest,scaled=fixture()
    v=BatchValidator(base,manifest,'pandas')
    for i in range(0,len(scaled),2):
        v.add(scaled.iloc[i:i+2])
    assert v.finish()==4


def test_duplicate_across_batches():
    base,manifest,scaled=fixture()
    v=BatchValidator(base,manifest,'dask')
    v.add(scaled.iloc[:2])
    with pytest.raises(AssertionError,match='Duplicate'):
        v.add(scaled.iloc[:2])


def test_missing_bill():
    base,manifest,scaled=fixture()
    v=BatchValidator(base,manifest,'spark')
    v.add(scaled.iloc[:3])
    with pytest.raises(AssertionError,match='Missing'):
        v.finish()


def test_incorrect_bill():
    base,manifest,scaled=fixture()
    scaled=scaled.copy()
    scaled.loc[scaled.index[0],'amount_due']+=1
    with pytest.raises(AssertionError):
        BatchValidator(base,manifest,'spark').add(scaled)


def test_partitioned_readback(tmp_path):
    pytest.importorskip('pyarrow')
    base,manifest,scaled=fixture()
    dest=tmp_path/'bills'
    scaled.to_parquet(dest,engine='pyarrow',compression='snappy',index=False,partition_cols=['region_id'])
    result=validate_parquet(dest,base,manifest,'pandas',batch_size=1)
    assert result['bills']==4
    assert result['region_directories']==2
    assert result['parquet_files']==2


def test_summary_excludes_failed_and_warmup():
    statuses=[dict(scale=1,engine=e,status=s,bills=4) for e,s in [('pandas','ok'),('dask','failed')]]
    records=[dict(scale=1,engine=e,phase=ph,validated=True,seconds=t,peak_rss_mib=10,
                  rss_increase_mib=2,output_mib=1,parquet_files=2)
             for e,ph,t in [('pandas','warmup',9),('pandas','timed',2),('dask','timed',1)]]
    summary=summarize_parquet(records,statuses,1).set_index('engine')
    assert summary.loc['pandas','median_seconds']==2
    assert summary.loc['pandas','median_parquet_files']==2
    assert pd.isna(summary.loc['dask','median_seconds'])
