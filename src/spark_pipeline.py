"""Spark billing pipeline extracted from DSC204 HW3 (cells 7-8, 10, 20-34).

Preserves the September 2026 billing rules, regional CSV layout, SQL
expressions and half-even rounding from the submitted notebook.
The caller owns the SparkSession; computation is not materialized here.
"""
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    DoubleType,
    StringType,
    BooleanType,
)

L = LongType()
D = DoubleType()
S = StringType()
B = BooleanType()


def make_schema(fields):
    return StructType([StructField(name, dtype, True) for name, dtype in fields])


schemas = {
    "buildings": make_schema(
        [
            ("building_id", L),
            ("region_id", L),
            ("building_type", S),
            ("year_built", L),
            ("latitude", D),
            ("longitude", D),
            ("num_spaces", L),
            ("master_meter_id", L),
            ("region_name", S),
            ("county", S),
            ("city", S),
            ("address", S),
        ]
    ),
    "spaces": make_schema(
        [
            ("space_id", L),
            ("building_id", L),
            ("region_id", L),
            ("space_ordinal", L),
            ("space_type", S),
            ("customer_class", S),
            ("area_sqft", L),
            ("occupancy_status", S),
            ("has_individual_meter", B),
        ]
    ),
    "accounts": make_schema(
        [
            ("account_id", L),
            ("space_id", L),
            ("building_id", L),
            ("region_id", L),
            ("account_status", S),
            ("opened_date", S),
        ]
    ),
    "meters": make_schema(
        [
            ("meter_id", L),
            ("meter_type", S),
            ("building_id", L),
            ("space_id", L),
            ("region_id", L),
            ("active_from", S),
            ("active_to", S),
        ]
    ),
    "meter_readings": make_schema(
        [
            ("meter_id", L),
            ("region_id", L),
            ("meter_type", S),
            ("reading_timestamp", S),
            ("reading_kwh", D),
            ("reading_quality", S),
            ("billing_period", S),
        ]
    ),
    "ledger": make_schema(
        [
            ("ledger_event_id", L),
            ("account_id", L),
            ("region_id", L),
            ("event_type", S),
            ("amount", D),
            ("amount_effect_on_due", D),
            ("source_period", S),
            ("billing_period_applied", S),
        ]
    ),
}

INPUT_TABLES = (
    "buildings", "spaces", "accounts", "meters", "meter_readings",
    "tariffs", "ledger",
)
REGIONAL_TABLES = {"spaces", "accounts", "meter_readings", "ledger"}


def read_spark_tables(spark: SparkSession, dataset_root) -> dict[str, DataFrame]:
    """Load local course data, retaining the original regional file layout.

    Use a directory URI for regional files (rather than individually encoded
    filenames containing '='); Spark discovers the gzip files itself.
    Tariff schema inference may read data during construction.
    """
    root = Path(dataset_root).expanduser().resolve()
    raw_dir = root / "data"
    partition_root = root / "partitioned_by_region"
    spark_tables = {}

    for name in INPUT_TABLES:
        reader = spark.read.option("header", True)
        if name in schemas:
            reader = reader.schema(schemas[name])
        else:
            reader = reader.option("inferSchema", True)

        if name in REGIONAL_TABLES:
            directory = partition_root / name
            if not any(directory.glob("*.csv.gz")):
                raise FileNotFoundError(f"No regional gzip files in {directory}")
            source = directory.as_uri()
            reader = reader.option("pathGlobFilter", "*.csv.gz")
        else:
            path = raw_dir / f"{name}.csv.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
            source = path.as_uri()

        spark_tables[name] = reader.csv(source)

    return spark_tables


def compute_bills_spark(spark: SparkSession, dataset_root, return_stages=False):
    """Build the original September 2026 billing DataFrame.

    dataset_root must contain data/ and partitioned_by_region/.
    By default return a Spark DataFrame; if return_stages=True return
    (bills, stages), where stages holds lazy intermediate DataFrames.
    No display, collect, persistence, write, or session changes are performed.
    Spark may read file metadata and infer the tariff schema during setup.
    """
    spark_tables = read_spark_tables(spark, dataset_root)
    # Input tables
    buildings_sdf = spark_tables["buildings"]
    spaces_sdf = spark_tables["spaces"]
    accounts_sdf = spark_tables["accounts"]
    meters_sdf = spark_tables["meters"]
    readings_sdf = spark_tables["meter_readings"]
    tariffs_sdf = spark_tables["tariffs"]
    ledger_sdf = spark_tables["ledger"]

    # Parse reading timestamps
    readings_typed_sdf = readings_sdf.withColumn(
        "reading_ts", F.to_timestamp("reading_timestamp")
    )

    # Aggregate cumulative readings by meter
    meter_consumption_sdf = (
        readings_typed_sdf.groupBy("meter_id")
        .agg(
            F.count("*").alias("reading_count"),
            F.min_by("reading_kwh", "reading_ts").alias("start_reading"),
            F.max_by("reading_kwh", "reading_ts").alias("end_reading"),
        )
        .withColumn("consumption_kwh", F.col("end_reading") - F.col("start_reading"))
    )

    # Join consumption to meter metadata
    meter_details_sdf = meters_sdf.join(
        meter_consumption_sdf.select("meter_id", "consumption_kwh"),
        on="meter_id",
        how="left",
    )

    # Master meters
    master_meters_sdf = meter_details_sdf.filter(F.col("meter_type") == "MASTER").select(
        F.col("meter_id").alias("master_meter_id"),
        "building_id",
        "region_id",
        F.col("consumption_kwh").alias("master_consumption_kwh"),
    )

    # Individual space meters
    space_meters_sdf = meter_details_sdf.filter(F.col("meter_type") == "SPACE").select(
        "space_id", "building_id", "region_id", "consumption_kwh"
    )

    # Occupied spaces with individual meters
    occupied_metered_sdf = spaces_sdf.filter(
        (F.col("occupancy_status") == "OCCUPIED") & (F.col("has_individual_meter") == True)
    ).join(space_meters_sdf, on=["space_id", "building_id", "region_id"], how="left")

    # Occupied spaces without individual meters
    occupied_unmetered_sdf = spaces_sdf.filter(
        (F.col("occupancy_status") == "OCCUPIED") & (F.col("has_individual_meter") == False)
    )

    # Sum occupied individually metered consumption by building
    building_metered_sdf = occupied_metered_sdf.groupBy("building_id", "region_id").agg(
        F.sum("consumption_kwh").alias("metered_space_consumption_kwh")
    )

    # Sum occupied unmetered floor area by building
    building_unmetered_area_sdf = occupied_unmetered_sdf.groupBy(
        "building_id", "region_id"
    ).agg(F.sum("area_sqft").alias("total_unmetered_area_sqft"))

    # Combine master consumption with building-level aggregates
    building_allocation_sdf = (
        buildings_sdf.select("building_id", "region_id", "master_meter_id")
        .join(
            master_meters_sdf,
            on=["building_id", "region_id", "master_meter_id"],
            how="left",
        )
        .join(building_metered_sdf, on=["building_id", "region_id"], how="left")
        .join(building_unmetered_area_sdf, on=["building_id", "region_id"], how="left")
        .fillna(0, subset=["metered_space_consumption_kwh", "total_unmetered_area_sqft"])
        .withColumn(
            "residual_for_unmetered_kwh",
            F.col("master_consumption_kwh") - F.col("metered_space_consumption_kwh"),
        )
    )

    # Select the building-level quantities needed later
    building_allocation_sdf = building_allocation_sdf.select(
        "building_id",
        "region_id",
        "master_consumption_kwh",
        "metered_space_consumption_kwh",
        "residual_for_unmetered_kwh",
        "total_unmetered_area_sqft",
    )

    # Join occupied unmetered spaces with building residuals
    unmetered_allocated_sdf = occupied_unmetered_sdf.join(
        building_allocation_sdf.select(
            "building_id",
            "region_id",
            "residual_for_unmetered_kwh",
            "total_unmetered_area_sqft",
        ),
        on=["building_id", "region_id"],
        how="left",
    )

    # Allocate each building's residual proportionally by floor area
    unmetered_allocated_sdf = unmetered_allocated_sdf.withColumn(
        "consumption_kwh",
        F.when(
            F.col("total_unmetered_area_sqft") > 0,
            F.col("residual_for_unmetered_kwh")
            * F.col("area_sqft")
            / F.col("total_unmetered_area_sqft"),
        ).otherwise(F.lit(0.0)),
    )

    space_columns = [
        "space_id",
        "building_id",
        "region_id",
        "customer_class",
        "consumption_source",
        "consumption_kwh",
    ]

    # Individually metered spaces
    metered_tagged_sdf = occupied_metered_sdf.withColumn(
        "consumption_source", F.lit("INDIVIDUAL_METER")
    ).select(*space_columns)

    # Area-allocated spaces
    unmetered_tagged_sdf = unmetered_allocated_sdf.withColumn(
        "consumption_source", F.lit("AREA_ALLOCATION")
    ).select(*space_columns)

    # Combine both consumption sources
    space_consumption_sdf = metered_tagged_sdf.unionByName(unmetered_tagged_sdf)

    # Only active accounts receive bills
    active_accounts_sdf = accounts_sdf.filter(F.col("account_status") == "ACTIVE")

    # Join each active account to its occupied space
    account_consumption_sdf = active_accounts_sdf.join(
        space_consumption_sdf, on=["space_id", "building_id", "region_id"], how="left"
    )

    billing_date = "2026-09-30"

    # Select tariffs effective on the billing date
    current_tariffs_sdf = (
        tariffs_sdf.withColumn("effective_start", F.to_date("effective_start"))
        .withColumn("effective_end", F.to_date("effective_end"))
        .filter(
            (F.col("effective_start") <= F.lit(billing_date))
            & (F.col("effective_end") >= F.lit(billing_date))
        )
    )

    # Join accounts to their applicable tariffs
    account_tariff_sdf = account_consumption_sdf.join(
        current_tariffs_sdf, on=["region_id", "customer_class"], how="left"
    )

    # Progressive consumption tiers
    c = F.col("consumption_kwh")
    t1 = F.col("tier1_limit_kwh")
    t2 = F.col("tier2_limit_kwh")

    tier1_kwh = F.least(c, t1)
    tier2_kwh = F.least(F.greatest(c - t1, F.lit(0.0)), t2 - t1)
    tier3_kwh = F.greatest(c - t2, F.lit(0.0))

    # Calculate current charges
    account_priced_sdf = account_tariff_sdf.withColumn(
        "current_charge",
        F.bround(
            F.col("base_charge")
            + tier1_kwh * F.col("tier1_rate")
            + tier2_kwh * F.col("tier2_rate")
            + tier3_kwh * F.col("tier3_rate"),
            2,
        ),
    )

    event_types = [
        "UNPAID_BALANCE",
        "ADVANCE_PAYMENT",
        "OVERCHARGE_CREDIT",
        "OTHER_DEBIT",
        "OTHER_CREDIT",
    ]

    # September 2026 ledger events
    ledger_billing_sdf = ledger_sdf.filter(F.col("billing_period_applied") == "2026-09")

    # Conditional aggregation by event type
    ledger_aggregations = [
        F.sum(
            F.when(F.col("event_type") == event, F.col("amount")).otherwise(F.lit(0.0))
        ).alias(event)
        for event in event_types
    ]

    ledger_totals_sdf = ledger_billing_sdf.groupBy("account_id").agg(*ledger_aggregations)

    # Join ledger adjustments to priced accounts
    account_billed_sdf = account_priced_sdf.join(
        ledger_totals_sdf, on="account_id", how="left"
    ).fillna(0.0, subset=event_types)

    # Net other adjustments
    account_billed_sdf = account_billed_sdf.withColumn(
        "other_adjustment", F.col("OTHER_DEBIT") - F.col("OTHER_CREDIT")
    )

    # Final amount due
    account_billed_sdf = account_billed_sdf.withColumn(
        "amount_due",
        F.bround(
            F.col("current_charge")
            + F.col("UNPAID_BALANCE")
            - F.col("ADVANCE_PAYMENT")
            - F.col("OVERCHARGE_CREDIT")
            + F.col("other_adjustment"),
            2,
        ),
    )

    final_bills_sdf = (
        account_billed_sdf.withColumn("billing_period", F.lit("2026-09"))
        .withColumn("consumption_kwh", F.bround("consumption_kwh", 3))
        .withColumnRenamed("UNPAID_BALANCE", "prior_unpaid_balance")
        .withColumnRenamed("ADVANCE_PAYMENT", "advance_payment")
        .withColumnRenamed("OVERCHARGE_CREDIT", "overcharge_credit")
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

    final_bills_sdf = final_bills_sdf.select(*bill_columns)

    if return_stages:
        return final_bills_sdf, {
            "meter_consumption": meter_consumption_sdf,
            "meter_details": meter_details_sdf,
            "master_meters": master_meters_sdf,
            "space_meters": space_meters_sdf,
            "occupied_metered": occupied_metered_sdf,
            "occupied_unmetered": occupied_unmetered_sdf,
            "building_metered": building_metered_sdf,
            "building_unmetered_area": building_unmetered_area_sdf,
            "building_allocation": building_allocation_sdf,
            "unmetered_allocated": unmetered_allocated_sdf,
            "space_consumption": space_consumption_sdf,
            "account_consumption": account_consumption_sdf,
            "current_tariffs": current_tariffs_sdf,
            "account_priced": account_priced_sdf,
            "ledger_billing": ledger_billing_sdf,
            "ledger_totals": ledger_totals_sdf,
            "account_billed": account_billed_sdf,
        }
    return final_bills_sdf
