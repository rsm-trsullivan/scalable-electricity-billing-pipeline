"""Dataset-independent checks for benchmark aggregation and validation."""
import pandas as pd
import pytest

from benchmarks.benchmark_end_to_end import summarize, validate_result, EXACT_COLUMNS, NUMERIC_TOLERANCES


def test_summary_excludes_warmups():
    records = []
    for engine, times in {"pandas": [1, 3], "dask": [2, 4], "spark": [4, 6]}.items():
        records.append({"engine": engine, "phase": "warmup", "seconds": 99})
        records.extend({"engine": engine, "phase": "timed", "seconds": t} for t in times)
    summary = summarize(records).set_index("engine")
    assert summary["median_seconds"].to_dict() == {"pandas": 2, "dask": 3, "spark": 5}
    assert summary.loc["spark", "speedup_vs_pandas"] == pytest.approx(0.4)
    assert summary["runs"].eq(2).all()


def test_validation_rejects_wrong_bill():
    row = {"account_id": 1, **{c: 1 for c in EXACT_COLUMNS},
           **{c: 1.0 for c in NUMERIC_TOLERANCES}}
    expected = pd.DataFrame([row])
    validate_result(expected.copy(), expected, "spark")
    actual = expected.copy()
    actual.loc[0, "amount_due"] += 1
    with pytest.raises(AssertionError):
        validate_result(actual, expected, "spark")
