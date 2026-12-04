import pandas as pd
import pytest

from benchmarks.benchmark_data_scaling import validate_scaled, summarize_scaling, MemorySampler
from benchmarks.benchmark_end_to_end import EXACT_COLUMNS, NUMERIC_TOLERANCES


def test_replicated_validation():
    base = pd.DataFrame([{'account_id': 1, **{c: 1 for c in EXACT_COLUMNS},
                          **{c: 1.0 for c in NUMERIC_TOLERANCES}}])
    second = base.copy()
    for c in ('account_id','space_id','building_id'):
        second[c] += 10
    actual = pd.concat([second, base], ignore_index=True)
    manifest = {'scale': 2, 'expected_active_accounts': 2,
                'id_strides': {c: 10 for c in ('account_id','space_id','building_id')}}
    validate_scaled(actual, base, manifest, 'spark')
    actual.loc[0, 'amount_due'] += 1
    with pytest.raises(AssertionError):
        validate_scaled(actual, base, manifest, 'spark')


def test_summary_excludes_warmup_and_failed_configs():
    statuses = [dict(scale=1, engine=e, bills=100, status=s) for e,s in
                [('pandas','ok'),('dask','ok'),('spark','failed')]]
    records = [dict(scale=1, engine=e, phase=p, seconds=t, validated=True,
                    peak_rss_mib=20, rss_increase_mib=5)
               for e,p,t in [('pandas','warmup',100),('pandas','timed',1),
                             ('dask','timed',2),('spark','timed',3)]]
    summary = summarize_scaling(records, statuses, 1).set_index('engine')
    assert summary.loc['pandas','median_seconds'] == 1
    assert summary.loc['dask','speedup_vs_pandas'] == 0.5
    assert pd.isna(summary.loc['spark','median_seconds'])


def test_memory_sampler():
    with MemorySampler(0.01) as m:
        data = bytearray(1024*1024)
    assert len(data) == 1024*1024
    assert m.peak >= m.baseline > 0
    assert m.samples >= 2
