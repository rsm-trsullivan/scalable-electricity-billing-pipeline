"""Compare Spark with the Pandas baseline on the full course dataset."""
import os
from pathlib import Path

import pytest

from src.validation import assert_agreement

DATASET = os.environ.get("BILLING_DATASET_ROOT")




@pytest.mark.skipif(not DATASET, reason="Set BILLING_DATASET_ROOT to run dataset integration tests")
def test_spark_agrees_with_pandas():
    from pyspark.sql import DataFrame, SparkSession, functions as F
    from src.pandas_pipeline import compute_bills_pandas
    from src.spark_pipeline import compute_bills_spark

    root = Path(DATASET)
    expected, pandas_stages = compute_bills_pandas(root, return_stages=True)
    spark = (
        SparkSession.builder.master("local[4]")
        .appName("BillingIntegrationTest")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    try:
        lazy_bills, stages = compute_bills_spark(spark, root, return_stages=True)
        assert isinstance(lazy_bills, DataFrame)
        assert all(isinstance(df, DataFrame) for df in stages.values())
        assert lazy_bills.columns == list(expected.columns)

        # Bounded test dataset only; production output should remain distributed.
        bills = lazy_bills.toPandas()
        buildings = stages["building_allocation"].toPandas()
        meters = stages["meter_consumption"].toPandas()

        assert len(bills) == 222_613
        assert len(buildings) == 12_000
        assert len(meters) == 200_717
        assert bills.notna().all().all()
        assert meters["reading_count"].eq(2).all()
        assert bills["consumption_source"].value_counts().to_dict() == {
            "INDIVIDUAL_METER": 188_717, "AREA_ALLOCATION": 33_896,
        }
        assert_agreement(
            meters, pandas_stages["meter_consumption"], "meter_id", (),
            {"consumption_kwh": 1e-7},
        )
        assert_agreement(
            buildings, pandas_stages["building_allocation"], "building_id",
            ("total_unmetered_area_sqft",),
            {col: 1e-6 for col in (
                "master_consumption_kwh", "metered_space_consumption_kwh",
                "residual_for_unmetered_kwh",
            )},
        )
        # Check allocation denominators and conservation independently.
        allocated = stages["unmetered_allocated"]
        assert allocated.filter(
            F.col("total_unmetered_area_sqft").isNull()
            | (F.col("total_unmetered_area_sqft") <= 0)
            | F.col("consumption_kwh").isNull()
        ).count() == 0
        totals = allocated.groupBy("building_id").agg(
            F.sum("consumption_kwh").alias("allocated_kwh")
        ).toPandas()
        expected_residuals = buildings.loc[
            buildings["total_unmetered_area_sqft"] > 0,
            ["building_id", "residual_for_unmetered_kwh"],
        ].rename(columns={"residual_for_unmetered_kwh": "allocated_kwh"})
        assert_agreement(totals, expected_residuals, "building_id", (),
                         {"allocated_kwh": 1e-7})
        assert stages["current_tariffs"].groupBy("region_id", "customer_class").count().filter(
            F.col("count") > 1
        ).count() == 0

        # Spark and NumPy both use half-even rounding, but binary floating
        # point and aggregation order can differ at exact rounding boundaries.
        assert_agreement(
            bills, expected, "account_id",
            ("billing_period", "space_id", "building_id", "region_id",
             "customer_class", "consumption_source", "tariff_id"),
            {
                "consumption_kwh": 0.001 + 1e-9,
                "current_charge": 0.01 + 1e-9,
                "prior_unpaid_balance": 1e-9,
                "advance_payment": 1e-9,
                "overcharge_credit": 1e-9,
                "other_adjustment": 1e-9,
                "amount_due": 0.01 + 1e-9,
            },
        )
    finally:
        spark.stop()
