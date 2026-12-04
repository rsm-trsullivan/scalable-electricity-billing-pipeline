"""Cross-framework integration test for the original course dataset."""
import os
from pathlib import Path

import pytest

from src.validation import assert_agreement

DATASET = os.environ.get("BILLING_DATASET_ROOT")




@pytest.mark.skipif(not DATASET, reason="Set BILLING_DATASET_ROOT to run dataset integration tests")
def test_dask_agrees_with_pandas():
    import dask
    import dask.dataframe as dd
    from src.pandas_pipeline import compute_bills_pandas
    from src.dask_pipeline import compute_bills_dask

    root = Path(DATASET)
    expected, pandas_stages = compute_bills_pandas(root, return_stages=True)
    lazy_bills, inputs, stages = compute_bills_dask(root, return_stages=True)
    assert isinstance(lazy_bills, dd.DataFrame)
    assert all(isinstance(df, dd.DataFrame) for df in inputs.values())
    # Compute together so shared upstream tasks can be reused.
    bills, buildings = dask.compute(lazy_bills, stages["Building residuals"])

    assert len(bills) == 222_613
    assert len(buildings) == 12_000
    assert list(bills.columns) == list(expected.columns)
    assert bills.notna().all().all()

    assert_agreement(
        buildings, pandas_stages["building_allocation"], "building_id", (),
        {col: 1e-6 for col in (
            "master_consumption_kwh", "metered_space_consumption_kwh",
            "residual_for_unmetered_kwh", "total_unmetered_area_sqft",
        )},
    )

    assert_agreement(
        bills, expected, "account_id",
        ("billing_period", "space_id", "building_id", "region_id",
         "customer_class", "consumption_source", "tariff_id"),
        {
            "consumption_kwh": 1e-7,
            # One-cent tolerance with a tiny cushion for binary float error.
            "current_charge": 0.01 + 1e-9,
            "prior_unpaid_balance": 1e-9,
            "advance_payment": 1e-9,
            "overcharge_credit": 1e-9,
            "other_adjustment": 1e-9,
            "amount_due": 0.01 + 1e-9,
        },
    )
