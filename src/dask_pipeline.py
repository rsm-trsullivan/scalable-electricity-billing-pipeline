"""Dask billing implementation extracted from DSC204 HW2 (cells 25-28).

Preserves the regional gzip inputs, keyed joins and aggregations, explicit
partition metadata, and lazy output of the original notebook.
"""
from pathlib import Path

import dask.dataframe as dd
import numpy as np
import pandas as pd


def read_region_partitioned_csv(table_name, partition_root):
    paths = sorted((Path(partition_root) / table_name).rglob("*.csv.gz"))

    if not paths:
        raise FileNotFoundError(f"No regional files found for {table_name}")

    return dd.read_csv([str(p) for p in paths], compression="gzip", blocksize=None)


def meter_consumption_partition(pdf):
    """Calculate meter consumption within one partition."""

    pdf = pdf.copy()
    pdf["reading_timestamp"] = pd.to_datetime(pdf["reading_timestamp"])
    pdf = pdf.sort_values(["meter_id", "reading_timestamp"])

    result = (
        pdf.groupby("meter_id")["reading_kwh"]
        .agg(start_reading="first", end_reading="last")
        .reset_index()
    )
    result["consumption_kwh"] = result["end_reading"] - result["start_reading"]

    return result[["meter_id", "consumption_kwh"]]


def calculate_tariff_partition(pdf):
    """Calculate progressive electricity charges within one partition."""

    pdf = pdf.copy()

    # Work with positionally aligned NumPy arrays
    c = pdf["consumption_kwh"].to_numpy(dtype="float64")
    t1 = pdf["tier1_limit_kwh"].to_numpy(dtype="float64")
    t2 = pdf["tier2_limit_kwh"].to_numpy(dtype="float64")
    tier1_kwh = np.minimum(c, t1)
    tier2_kwh = np.minimum(np.maximum(c - t1, 0), t2 - t1)
    tier3_kwh = np.maximum(c - t2, 0)

    current_charge = (
        pdf["base_charge"].to_numpy(dtype="float64")
        + tier1_kwh * pdf["tier1_rate"].to_numpy(dtype="float64")
        + tier2_kwh * pdf["tier2_rate"].to_numpy(dtype="float64")
        + tier3_kwh * pdf["tier3_rate"].to_numpy(dtype="float64")
    )
    pdf["current_charge"] = np.round(current_charge, 2)

    return pdf


def finish_ledger_partition(pdf):
    """Compute final account charges within each partition."""
    pdf = pdf.copy()

    pdf["other_adjustment"] = pdf["OTHER_DEBIT"] - pdf["OTHER_CREDIT"]

    pdf["amount_due"] = (
        pdf["current_charge"]
        + pdf["UNPAID_BALANCE"]
        - pdf["ADVANCE_PAYMENT"]
        - pdf["OVERCHARGE_CREDIT"]
        + pdf["other_adjustment"]
    ).round(2)

    return pdf


def compute_bills_dask(dataset_root, return_stages=False):
    """Build a lazy Dask DataFrame of September 2026 account bills.

    dataset_root must contain data/ and partitioned_by_region/. Each meter's
    readings must be colocated in a single regional input file, as in the
    course dataset. Do not arbitrarily split or mix those files.

    With return_stages=True, return (bills, regional_inputs, stages), where
    all values are lazy Dask DataFrames. CSV schema inference may read samples
    during construction; the billing computation runs on compute().
    """

    dataset_root = Path(dataset_root).expanduser()
    raw_dir = dataset_root / "data"
    partition_root = dataset_root / "partitioned_by_region"

    # Regional inputs
    regional_inputs = {
        name: read_region_partitioned_csv(name, partition_root)
        for name in ["meter_readings", "spaces", "accounts", "ledger"]
    }
    # Regional DataFrames
    spaces_dd = regional_inputs["spaces"]
    accounts_dd = regional_inputs["accounts"]

    # Only active accounts receive bills
    active_accounts_dd = accounts_dd.loc[accounts_dd["account_status"] == "ACTIVE"]
    # Small reference tables
    meters_dd = dd.read_csv(
        str(raw_dir / "meters.csv.gz"), compression="gzip", blocksize=None
    )
    buildings_dd = dd.read_csv(
        str(raw_dir / "buildings.csv.gz"), compression="gzip", blocksize=None
    )
    tariffs_dd = dd.read_csv(
        str(raw_dir / "tariffs.csv.gz"), compression="gzip", blocksize=None
    )

    meter_meta = pd.DataFrame(
        {
            "meter_id": pd.Series(dtype="int64"),
            "consumption_kwh": pd.Series(dtype="float64"),
        }
    )
    per_meter_dd = regional_inputs["meter_readings"].map_partitions(
        meter_consumption_partition, meta=meter_meta
    )
    # Join meter consumption to metadata
    meter_consumption_dd = meters_dd.merge(per_meter_dd, on="meter_id", how="left")
    # Separate MASTER and SPACE meters
    master_meters_dd = meter_consumption_dd.loc[
        meter_consumption_dd["meter_type"] == "MASTER", ["meter_id", "consumption_kwh"]
    ]
    space_meters_dd = meter_consumption_dd.loc[
        meter_consumption_dd["meter_type"] == "SPACE", ["space_id", "consumption_kwh"]
    ]
    # MASTER meters have missing space_id, so the CSV reader may infer float64 for this column.
    space_meters_dd = space_meters_dd.astype({"space_id": "int64"})

    occupied_metered_dd = spaces_dd.loc[
        (spaces_dd["occupancy_status"] == "OCCUPIED")
        & (spaces_dd["has_individual_meter"])
    ]
    occupied_metered_dd = occupied_metered_dd.merge(
        space_meters_dd, on="space_id", how="left"
    )
    building_metered_dd = (
        occupied_metered_dd.groupby("building_id")["consumption_kwh"]
        .sum()
        .rename("metered_space_consumption_kwh")
        .reset_index()
    )
    occupied_unmetered_dd = spaces_dd.loc[
        (spaces_dd["occupancy_status"] == "OCCUPIED")
        & (~spaces_dd["has_individual_meter"])
    ]

    building_unmetered_area_dd = (
        occupied_unmetered_dd.groupby("building_id")["area_sqft"]
        .sum()
        .rename("total_unmetered_area_sqft")
        .reset_index()
    )
    building_allocation_dd = (
        buildings_dd[["building_id", "master_meter_id"]]
        .merge(
            master_meters_dd, left_on="master_meter_id", right_on="meter_id", how="left"
        )
        .rename(columns={"consumption_kwh": "master_consumption_kwh"})
        .drop(columns=["meter_id"])
        .merge(building_metered_dd, on="building_id", how="left")
        .merge(building_unmetered_area_dd, on="building_id", how="left")
    )

    fill_cols = ["metered_space_consumption_kwh", "total_unmetered_area_sqft"]

    building_allocation_dd[fill_cols] = building_allocation_dd[fill_cols].fillna(0)
    building_allocation_dd["residual_for_unmetered_kwh"] = (
        building_allocation_dd["master_consumption_kwh"]
        - building_allocation_dd["metered_space_consumption_kwh"]
    )

    unmetered_allocated_dd = occupied_unmetered_dd.merge(
        building_allocation_dd[
            ["building_id", "residual_for_unmetered_kwh", "total_unmetered_area_sqft"]
        ],
        on="building_id",
        how="left",
    )
    # Allocate each building's residual by occupied unmetered area
    unmetered_allocated_dd["consumption_kwh"] = (
        unmetered_allocated_dd["residual_for_unmetered_kwh"]
        * unmetered_allocated_dd["area_sqft"]
        / unmetered_allocated_dd["total_unmetered_area_sqft"].replace(0, np.nan)
    ).fillna(0)

    space_cols = [
        "space_id",
        "building_id",
        "region_id",
        "customer_class",
        "consumption_kwh",
    ]

    metered_tagged_dd = occupied_metered_dd[space_cols].assign(
        consumption_source="INDIVIDUAL_METER"
    )

    unmetered_tagged_dd = unmetered_allocated_dd[space_cols].assign(
        consumption_source="AREA_ALLOCATION"
    )

    space_consumption_dd = dd.concat(
        [metered_tagged_dd, unmetered_tagged_dd], interleave_partitions=True
    )

    # Join active accounts with occupied-space consumption
    account_consumption_dd = active_accounts_dd.merge(
        space_consumption_dd, on=["space_id", "building_id", "region_id"], how="left"
    )

    billing_date = pd.Timestamp("2026-09-30")

    tariffs_dd["effective_start"] = dd.to_datetime(tariffs_dd["effective_start"])
    tariffs_dd["effective_end"] = dd.to_datetime(tariffs_dd["effective_end"])

    current_tariffs_dd = tariffs_dd.loc[
        (tariffs_dd["effective_start"] <= billing_date)
        & (tariffs_dd["effective_end"] >= billing_date)
    ]
    account_consumption_dd = account_consumption_dd.astype(
        {"region_id": "int64", "account_id": "int64"}
    )

    current_tariffs_dd = current_tariffs_dd.astype({"region_id": "int64"})

    ledger_dd = regional_inputs["ledger"]
    ledger_dd = ledger_dd.loc[ledger_dd["billing_period_applied"] == "2026-09"].copy()

    event_types = [
        "UNPAID_BALANCE",
        "ADVANCE_PAYMENT",
        "OVERCHARGE_CREDIT",
        "OTHER_DEBIT",
        "OTHER_CREDIT",
    ]

    # Each event contributes to its corresponding column
    ledger_events_dd = ledger_dd[["account_id", "event_type", "amount"]].copy()

    for event in event_types:
        ledger_events_dd[event] = ledger_events_dd["amount"].where(
            ledger_events_dd["event_type"] == event, 0.0
        )

    # Combine events by account
    ledger_totals_dd = (
        ledger_events_dd.groupby("account_id")[event_types].sum().reset_index()
    )
    # Rebuild the tariff join without the NumPy calculations
    tariff_join_dd = account_consumption_dd.merge(
        current_tariffs_dd, on=["region_id", "customer_class"], how="left"
    )

    tariff_meta = tariff_join_dd._meta.copy()
    tariff_meta["current_charge"] = pd.Series(dtype="float64")

    # Apply tariff calculations independently to each partition
    account_priced_dd = tariff_join_dd.map_partitions(
        calculate_tariff_partition, meta=tariff_meta
    )
    ledger_totals_dd = ledger_totals_dd.astype({"account_id": "int64"})

    account_priced_dd = account_priced_dd.astype({"account_id": "int64"})
    # Join priced accounts to their ledger totals
    account_billed_dd = account_priced_dd.merge(
        ledger_totals_dd, on="account_id", how="left"
    )

    # Fill missing ledger events without column-by-column reassignment
    account_billed_dd = account_billed_dd.fillna({event: 0.0 for event in event_types})

    # Explicitly describe the output schema for Dask
    billing_meta = account_billed_dd._meta.copy()
    billing_meta["other_adjustment"] = pd.Series(dtype="float64")
    billing_meta["amount_due"] = pd.Series(dtype="float64")

    # Calculate ledger adjustments and final amount due
    account_billed_dd = account_billed_dd.map_partitions(
        finish_ledger_partition, meta=billing_meta
    )

    bill_columns = [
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
    ]

    def finalize_partition(pdf):
        pdf = pdf.reset_index(drop=True).copy()

        pdf = pdf.rename(
            columns={
                "UNPAID_BALANCE": "prior_unpaid_balance",
                "ADVANCE_PAYMENT": "advance_payment",
                "OVERCHARGE_CREDIT": "overcharge_credit",
            }
        )

        pdf["billing_period"] = "2026-09"
        pdf["consumption_kwh"] = pdf["consumption_kwh"].round(3)

        return pdf[bill_columns]

    final_meta = finalize_partition(account_billed_dd._meta)
    bills_dd = account_billed_dd.map_partitions(
        finalize_partition, meta=final_meta, clear_divisions=True
    )

    # Expose lazy stages for architectural inspection
    stages = {
        "Meter consumption": per_meter_dd,
        "Meter metadata join": meter_consumption_dd,
        "Building metered aggregation": building_metered_dd,
        "Unmetered area aggregation": building_unmetered_area_dd,
        "Building residuals": building_allocation_dd,
        "Area allocation": unmetered_allocated_dd,
        "Space consumption": space_consumption_dd,
        "Account consumption": account_consumption_dd,
        "Tariff join": tariff_join_dd,
        "Tariff pricing": account_priced_dd,
        "Ledger aggregation": ledger_totals_dd,
        "Ledger reconciliation": account_billed_dd,
        "Final bills": bills_dd,
    }

    if return_stages:
        return bills_dd, regional_inputs, stages

    return bills_dd
