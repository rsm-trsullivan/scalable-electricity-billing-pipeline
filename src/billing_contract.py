"""Shared billing-period and output-contract definitions.

Engine implementations remain separate because Pandas, Dask, and Spark have
different execution models. These values are shared so a business-rule change
does not require manually editing every engine implementation.
"""

from datetime import date


BILLING_PERIOD = "2026-09"
BILLING_DATE = date(2026, 9, 30)

EVENT_TYPES = (
    "UNPAID_BALANCE",
    "ADVANCE_PAYMENT",
    "OVERCHARGE_CREDIT",
    "OTHER_DEBIT",
    "OTHER_CREDIT",
)

REGIONAL_TABLES = frozenset({
    "spaces",
    "accounts",
    "meter_readings",
    "ledger",
})

BILL_COLUMNS = (
    "billing_period",
    "account_id",
    "space_id",
    "building_id",
    "region_id",
    "customer_class",
    "consumption_source",
    "consumption_kwh",
    "tariff_id",
    "current_charge",
    "prior_unpaid_balance",
    "advance_payment",
    "overcharge_credit",
    "other_adjustment",
    "amount_due",
)


__all__ = [
    "BILLING_DATE",
    "BILLING_PERIOD",
    "BILL_COLUMNS",
    "EVENT_TYPES",
    "REGIONAL_TABLES",
]
