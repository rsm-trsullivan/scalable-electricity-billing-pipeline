"""Shared, engine-independent checks for materialized billing DataFrames."""

import numpy as np
import pandas as pd


def assert_agreement(actual, expected, key, exact_columns, tolerances):
    """Compare all selected fields by unique key, independent of row order."""
    assert actual[key].notna().all() and expected[key].notna().all()
    assert actual[key].is_unique and expected[key].is_unique
    assert len(actual) == len(expected)
    a = actual.set_index(key).sort_index()
    e = expected.set_index(key).sort_index()
    pd.testing.assert_index_equal(a.index, e.index, exact=False)

    for col in exact_columns:
        assert a[col].notna().all() and e[col].notna().all(), col
        pd.testing.assert_series_equal(
            a[col], e[col], check_dtype=False, check_names=False, check_exact=True
        )
    for col, atol in tolerances.items():
        av = a[col].to_numpy(dtype=float)
        ev = e[col].to_numpy(dtype=float)
        assert np.isfinite(av).all() and np.isfinite(ev).all(), col
        np.testing.assert_allclose(
            av, ev, rtol=0, atol=atol, err_msg=f"Mismatch in {col}"
        )
