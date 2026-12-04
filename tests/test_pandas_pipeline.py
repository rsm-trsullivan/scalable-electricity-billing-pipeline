"""Smoke/integration tests against the course dataset when available."""
import os
from pathlib import Path
import pytest

from src.pandas_pipeline import compute_bills_pandas

DATASET = os.environ.get("BILLING_DATASET_ROOT")

@pytest.mark.skipif(not DATASET, reason="Set BILLING_DATASET_ROOT to run dataset integration tests")
def test_billing_output():
    bills, stages = compute_bills_pandas(Path(DATASET), return_stages=True)
    assert len(bills) == 222_613
    assert bills["account_id"].is_unique
    assert len(bills.columns) == 15
    assert bills["billing_period"].eq("2026-09").all()
    assert len(stages["building_allocation"]) == 12_000
    assert len(stages["meter_consumption"]) == 200_717
    assert bills["amount_due"].notna().all()
