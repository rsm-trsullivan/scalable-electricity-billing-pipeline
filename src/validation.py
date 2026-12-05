"""Shared, engine-independent checks for materialized billing DataFrames."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .billing_contract import BILL_COLUMNS


ENGINES = ("pandas", "dask", "spark")
EXACT_COLUMNS = (
    "billing_period", "space_id", "building_id", "region_id",
    "customer_class", "consumption_source", "tariff_id",
)
NUMERIC_TOLERANCES = {
    "consumption_kwh": 0.001 + 1e-9,
    "current_charge": 0.01 + 1e-9,
    "prior_unpaid_balance": 1e-9,
    "advance_payment": 1e-9,
    "overcharge_credit": 1e-9,
    "other_adjustment": 1e-9,
    "amount_due": 0.01 + 1e-9,
}


def require(condition: bool, message: str) -> None:
    """Raise a runtime error when a data contract is violated.

    Assertions can be disabled with ``python -O``. Pipeline validation should
    remain active regardless of interpreter optimization flags.
    """
    if not condition:
        # Keep the familiar validation exception type without using the
        # optimization-sensitive ``assert`` statement.
        raise AssertionError(message)


def assert_agreement(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    key: str,
    exact_columns: Sequence[str],
    tolerances: Mapping[str, float],
) -> None:
    """Compare all selected fields by unique key, independent of row order."""
    require(
        actual[key].notna().all() and expected[key].notna().all(),
        f"Missing values in comparison key: {key}",
    )
    require(
        actual[key].is_unique and expected[key].is_unique,
        f"Comparison key is not unique: {key}",
    )
    require(
        len(actual) == len(expected),
        f"Row-count mismatch: actual={len(actual)}, expected={len(expected)}",
    )
    a = actual.set_index(key).sort_index()
    e = expected.set_index(key).sort_index()
    pd.testing.assert_index_equal(a.index, e.index, exact=False)

    for col in exact_columns:
        require(
            a[col].notna().all() and e[col].notna().all(),
            f"Missing values in exact comparison column: {col}",
        )
        pd.testing.assert_series_equal(
            a[col], e[col], check_dtype=False, check_names=False, check_exact=True
        )
    for col, atol in tolerances.items():
        av = a[col].to_numpy(dtype=float)
        ev = e[col].to_numpy(dtype=float)
        require(
            np.isfinite(av).all() and np.isfinite(ev).all(),
            f"Non-finite values in tolerance comparison column: {col}",
        )
        np.testing.assert_allclose(
            av, ev, rtol=0, atol=atol, err_msg=f"Mismatch in {col}"
        )


def validate_reference(frame: pd.DataFrame) -> None:
    """Validate the structural invariants required of the Pandas reference."""
    if frame.empty or list(frame.columns) != list(BILL_COLUMNS):
        raise ValueError("Expected nonempty 15-column billing reference")
    require(
        frame["account_id"].notna().all() and frame["account_id"].is_unique,
        "Reference account IDs must be non-null and unique",
    )
    for col in EXACT_COLUMNS:
        require(frame[col].notna().all(), f"Reference contains missing {col}")
    for col in NUMERIC_TOLERANCES:
        values = frame[col].to_numpy(dtype=float)
        require(np.isfinite(values).all(), f"Reference contains non-finite {col}")


def validate_result(actual: pd.DataFrame, expected: pd.DataFrame, engine: str) -> None:
    """Compare an engine result with the validated Pandas billing result."""
    if list(actual.columns) != list(expected.columns):
        raise ValueError(f"{engine}: output column mismatch")
    tolerances = dict(NUMERIC_TOLERANCES)
    if engine in ("pandas", "dask"):
        tolerances["consumption_kwh"] = 1e-7
    assert_agreement(actual, expected, "account_id", EXACT_COLUMNS, tolerances)


__all__ = [
    "ENGINES", "EXACT_COLUMNS", "NUMERIC_TOLERANCES", "assert_agreement",
    "require", "validate_reference", "validate_result",
]
