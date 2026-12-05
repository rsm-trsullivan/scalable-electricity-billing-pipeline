"""Small, dataset-independent tests of the shared comparison utility."""
import pandas as pd
import pytest

from src.billing_contract import BILL_COLUMNS
from src.validation import assert_agreement, validate_reference


@pytest.fixture
def reference():
    return pd.DataFrame({"account_id": [1, 2], "source": ["METER", "AREA"], "charge": [10.0, 20.0]})


def compare(actual, expected):
    assert_agreement(actual, expected, "account_id", ("source",), {"charge": 1e-8})


def valid_bills():
    return pd.DataFrame({
        "billing_period": ["2026-09", "2026-09"],
        "account_id": [1, 2],
        "space_id": [11, 12],
        "building_id": [101, 102],
        "region_id": [1, 1],
        "customer_class": ["RES", "COM"],
        "consumption_source": ["INDIVIDUAL_METER", "AREA_ALLOCATION"],
        "consumption_kwh": [10.0, 20.0],
        "tariff_id": [7, 8],
        "current_charge": [1.0, 2.0],
        "prior_unpaid_balance": [0.0, 0.0],
        "advance_payment": [0.0, 0.0],
        "overcharge_credit": [0.0, 0.0],
        "other_adjustment": [0.0, 0.0],
        "amount_due": [1.0, 2.0],
    })[list(BILL_COLUMNS)]


def test_reference_contract_accepts_valid_bills():
    validate_reference(valid_bills())


def test_reference_contract_rejects_duplicate_account():
    bills = valid_bills()
    bills.loc[1, "account_id"] = bills.loc[0, "account_id"]
    with pytest.raises(AssertionError, match="unique"):
        validate_reference(bills)


def test_reference_contract_rejects_nonfinite_amount():
    bills = valid_bills()
    bills.loc[1, "amount_due"] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        validate_reference(bills)


def test_reference_contract_rejects_wrong_schema():
    bills = valid_bills().drop(columns="amount_due")
    with pytest.raises(ValueError, match="15-column"):
        validate_reference(bills)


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
