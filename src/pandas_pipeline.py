"""Pandas reference implementation extracted from DSC204 HW2.

Billing calculations are preserved from the original notebook.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.billing_contract import (
    BILLING_DATE,
    BILLING_PERIOD,
    BILL_COLUMNS,
    EVENT_TYPES,
)
from src.validation import require

RAW_NAMES = (
    "buildings", "spaces", "accounts", "meters",
    "meter_readings", "tariffs", "ledger", "regions",
)


def find_raw_dir(dataset_root):
    """Accept either a dataset root containing data/ or the data/ directory."""
    root = Path(dataset_root).expanduser()
    for candidate in (root / "data", root):
        if (candidate / "buildings.csv.gz").is_file():
            return candidate
    raise FileNotFoundError(f"No buildings.csv.gz under {root} or {root / 'data'}")


def compute_bills_pandas(dataset_root, return_stages=False):
    """Return one correct bill per active account, using only raw input files."""
    data_dir = find_raw_dir(dataset_root)
    # Read in raw tables
    raw = {name: pd.read_csv(data_dir / f"{name}.csv.gz") for name in RAW_NAMES}
    readings = raw["meter_readings"].copy()
    readings["reading_timestamp"] = pd.to_datetime(readings["reading_timestamp"])
    readings_sorted = readings.sort_values(by=["meter_id", "reading_timestamp"])
    per_meter = readings_sorted.groupby("meter_id")["reading_kwh"].agg(
        start_reading="first", end_reading="last"
    )
    per_meter["consumption_kwh"] = per_meter["end_reading"] - per_meter["start_reading"]

    # Compute per-meter consumption and merge with meters table
    meter_consumption = raw["meters"].merge(
        per_meter[["consumption_kwh"]],
        left_on="meter_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )

    # Separate master meters from space meters
    master_meters = meter_consumption[
        meter_consumption["meter_type"] == "MASTER"
    ].copy()
    space_meters = meter_consumption[meter_consumption["meter_type"] == "SPACE"].copy()

    # Compute building-level residuals
    occupied_metered = (
        raw["spaces"]
        .loc[
            (raw["spaces"]["occupancy_status"] == "OCCUPIED")
            & (raw["spaces"]["has_individual_meter"])
        ]
        .copy()
    )
    occupied_metered = occupied_metered.merge(
        space_meters[["space_id", "consumption_kwh"]],
        on="space_id",
        how="left",
        validate="one_to_one",
    )
    building_metered = occupied_metered.groupby("building_id", as_index=False).agg(
        metered_space_consumption_kwh=("consumption_kwh", "sum")
    )
    occupied_unmetered = (
        raw["spaces"]
        .loc[
            (raw["spaces"]["occupancy_status"] == "OCCUPIED")
            & (~raw["spaces"]["has_individual_meter"])
        ]
        .copy()
    )
    building_unmetered_area = occupied_unmetered.groupby(
        "building_id", as_index=False
    ).agg(total_unmetered_area_sqft=("area_sqft", "sum"))
    building_allocation = (
        raw["buildings"][["building_id", "master_meter_id"]]
        .merge(
            master_meters[["meter_id", "consumption_kwh"]],
            left_on="master_meter_id",
            right_on="meter_id",
            how="left",
            validate="one_to_one",
        )
        .rename(columns={"consumption_kwh": "master_consumption_kwh"})
        .drop(columns="meter_id")
        .merge(building_metered, on="building_id", how="left", validate="one_to_one")
        .merge(
            building_unmetered_area, on="building_id", how="left", validate="one_to_one"
        )
    )
    building_allocation[
        ["metered_space_consumption_kwh", "total_unmetered_area_sqft"]
    ] = building_allocation[
        ["metered_space_consumption_kwh", "total_unmetered_area_sqft"]
    ].fillna(0)
    building_allocation["residual_for_unmetered_kwh"] = (
        building_allocation["master_consumption_kwh"]
        - building_allocation["metered_space_consumption_kwh"]
    )
    unmetered_allocated = occupied_unmetered.merge(
        building_allocation[
            ["building_id", "residual_for_unmetered_kwh", "total_unmetered_area_sqft"]
        ],
        on="building_id",
        how="left",
        validate="many_to_one",
    )

    unmetered_allocated["consumption_kwh"] = (
        unmetered_allocated["residual_for_unmetered_kwh"]
        * unmetered_allocated["area_sqft"]
        / unmetered_allocated["total_unmetered_area_sqft"].replace(0, np.nan)
    ).fillna(0)

    # Space allocation
    space_cols = [
        "space_id",
        "building_id",
        "region_id",
        "customer_class",
        "consumption_kwh",
    ]
    space_consumption = pd.concat(
        [occupied_metered[space_cols], unmetered_allocated[space_cols]],
        ignore_index=True,
    )
    active_accounts = (
        raw["accounts"].loc[raw["accounts"]["account_status"] == "ACTIVE"].copy()
    )
    account_consumption = active_accounts.merge(
        space_consumption,
        on=["space_id", "building_id", "region_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    require(
        account_consumption["_merge"].eq("both").all(),
        "Some active accounts have no matching space consumption",
    )
    account_consumption = account_consumption.drop(columns="_merge")

    billing_date = pd.Timestamp(BILLING_DATE)
    tariffs = raw["tariffs"].copy()
    tariffs["effective_start"] = pd.to_datetime(tariffs["effective_start"])
    tariffs["effective_end"] = pd.to_datetime(tariffs["effective_end"])
    current_tariffs = tariffs.loc[
        (tariffs["effective_start"] <= billing_date)
        & (tariffs["effective_end"] >= billing_date)
    ].copy()
    account_priced = account_consumption.merge(
        current_tariffs,
        on=["region_id", "customer_class"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    require(
        account_priced["_merge"].eq("both").all(),
        "Some active accounts have no tariff effective on the billing date",
    )
    account_priced = account_priced.drop(columns="_merge")

    c = account_priced["consumption_kwh"]
    t1 = account_priced["tier1_limit_kwh"]
    t2 = account_priced["tier2_limit_kwh"]
    tier1_kwh = np.minimum(c, t1)
    tier2_kwh = np.minimum(np.maximum(c - t1, 0), t2 - t1)
    tier3_kwh = np.maximum(c - t2, 0)
    account_priced["current_charge"] = (
        account_priced["base_charge"]
        + tier1_kwh * account_priced["tier1_rate"]
        + tier2_kwh * account_priced["tier2_rate"]
        + tier3_kwh * account_priced["tier3_rate"]
    ).round(2)
    ledger = raw["ledger"].loc[
        raw["ledger"]["billing_period_applied"] == BILLING_PERIOD
    ].copy()
    unknown_event_types = set(ledger["event_type"].dropna()) - set(EVENT_TYPES)
    require(
        not unknown_event_types,
        f"Unsupported ledger event types: {sorted(unknown_event_types)}",
    )
    event_types = list(EVENT_TYPES)
    ledger_totals = (
        ledger.pivot_table(
            index="account_id",
            columns="event_type",
            values="amount",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=event_types, fill_value=0)
        .reset_index()
    )
    account_billed = account_priced.merge(
        ledger_totals, on="account_id", how="left", validate="one_to_one"
    )
    account_billed[event_types] = account_billed[event_types].fillna(0)
    account_billed["other_adjustment"] = (
        account_billed["OTHER_DEBIT"] - account_billed["OTHER_CREDIT"]
    )
    account_billed["amount_due"] = (
        account_billed["current_charge"]
        + account_billed["UNPAID_BALANCE"]
        - account_billed["ADVANCE_PAYMENT"]
        - account_billed["OVERCHARGE_CREDIT"]
        + account_billed["other_adjustment"]
    ).round(2)
    ledger_signed = ledger.groupby("account_id")["amount_effect_on_due"].sum()
    ledger_pivot_signed = ledger_totals.set_index("account_id")
    calculated_effect = (
        ledger_pivot_signed["UNPAID_BALANCE"]
        - ledger_pivot_signed["ADVANCE_PAYMENT"]
        - ledger_pivot_signed["OVERCHARGE_CREDIT"]
        + ledger_pivot_signed["OTHER_DEBIT"]
        - ledger_pivot_signed["OTHER_CREDIT"]
    )
    comparison_index = ledger_signed.index.union(calculated_effect.index)
    signed_effect = ledger_signed.reindex(comparison_index, fill_value=0)
    expected_effect = calculated_effect.reindex(comparison_index, fill_value=0)
    require(
        np.allclose(
            signed_effect.to_numpy(dtype=float),
            expected_effect.to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        ),
        "Ledger amount_effect_on_due does not reconcile with event amounts",
    )
    bills = account_billed.merge(
        raw["spaces"][["space_id", "has_individual_meter"]],
        on="space_id",
        how="left",
        validate="one_to_one",
    )
    bills["consumption_source"] = np.where(
        bills["has_individual_meter"], "INDIVIDUAL_METER", "AREA_ALLOCATION"
    )
    bills["billing_period"] = BILLING_PERIOD
    bills = bills.rename(
        columns={
            "UNPAID_BALANCE": "prior_unpaid_balance",
            "ADVANCE_PAYMENT": "advance_payment",
            "OVERCHARGE_CREDIT": "overcharge_credit",
        }
    )
    bills["consumption_kwh"] = bills["consumption_kwh"].round(3)
    bill_columns = list(BILL_COLUMNS)
    bills = bills[bill_columns].sort_values("account_id").reset_index(drop=True)
    if return_stages:
        return bills, {
            "meter_consumption": meter_consumption,
            "building_allocation": building_allocation,
        }

    return bills
