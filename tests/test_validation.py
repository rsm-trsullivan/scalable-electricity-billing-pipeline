"""Small, dataset-independent tests of the shared comparison utility."""
import pandas as pd
import pytest

from src.validation import assert_agreement


@pytest.fixture
def reference():
    return pd.DataFrame({"account_id": [1, 2], "source": ["METER", "AREA"], "charge": [10.0, 20.0]})


def compare(actual, expected):
    assert_agreement(actual, expected, "account_id", ("source",), {"charge": 1e-8})


def test_row_order_and_float_tolerance(reference):
    actual = reference.iloc[::-1].copy()
    actual.loc[0, "charge"] += 1e-9
    compare(actual, reference)


@pytest.mark.parametrize("problem", ["duplicate_key", "missing_key", "wrong_label", "wrong_charge", "nonfinite_charge"])
def test_detects_invalid_results(reference, problem):
    actual = reference.copy()
    if problem == "duplicate_key":
        actual.loc[1, "account_id"] = 1
    elif problem == "missing_key":
        actual.loc[1, "account_id"] = 3
    elif problem == "wrong_label":
        actual.loc[1, "source"] = "METER"
    elif problem == "wrong_charge":
        actual.loc[1, "charge"] += 0.01
    else:
        actual.loc[1, "charge"] = float("nan")
    with pytest.raises(AssertionError):
        compare(actual, reference)
