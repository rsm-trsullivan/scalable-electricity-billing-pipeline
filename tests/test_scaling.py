import csv
import gzip

import pandas as pd

from src.generate_scaled_dataset import generate_scaled_dataset
from src.verify_scaled_bills import verify_replication


def write_gzip_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def create_minimal_source(root):
    data = root / "data"
    write_gzip_csv(
        data / "regions.csv.gz",
        ["region_id", "region_name"],
        [{"region_id": "1", "region_name": "North"}],
    )
    write_gzip_csv(
        data / "tariffs.csv.gz",
        ["tariff_id", "region_id", "customer_class"],
        [{"tariff_id": "70", "region_id": "1", "customer_class": "OFFICE"}],
    )
    write_gzip_csv(
        data / "buildings.csv.gz",
        ["building_id", "region_id", "master_meter_id", "building_type"],
        [{
            "building_id": "10",
            "region_id": "1",
            "master_meter_id": "500",
            "building_type": "OFFICE",
        }],
    )
    write_gzip_csv(
        data / "spaces.csv.gz",
        ["space_id", "building_id", "region_id", "space_type"],
        [{
            "space_id": "200",
            "building_id": "10",
            "region_id": "1",
            "space_type": "SUITE",
        }],
    )
    write_gzip_csv(
        data / "accounts.csv.gz",
        ["account_id", "space_id", "building_id", "region_id", "account_status"],
        [{
            "account_id": "1000",
            "space_id": "200",
            "building_id": "10",
            "region_id": "1",
            "account_status": "ACTIVE",
        }],
    )
    write_gzip_csv(
        data / "meters.csv.gz",
        ["meter_id", "building_id", "space_id", "region_id", "meter_type"],
        [
            {
                "meter_id": "500",
                "building_id": "10",
                "space_id": "",
                "region_id": "1",
                "meter_type": "MASTER",
            },
            {
                "meter_id": "600",
                "building_id": "10",
                "space_id": "200",
                "region_id": "1",
                "meter_type": "SPACE",
            },
        ],
    )
    write_gzip_csv(
        data / "meter_readings.csv.gz",
        ["meter_id", "region_id", "reading_kwh"],
        [
            {"meter_id": "500", "region_id": "1", "reading_kwh": "0"},
            {"meter_id": "600", "region_id": "1", "reading_kwh": "0"},
        ],
    )
    write_gzip_csv(
        data / "ledger.csv.gz",
        ["ledger_event_id", "account_id", "region_id", "event_type"],
        [{
            "ledger_event_id": "9000",
            "account_id": "1000",
            "region_id": "1",
            "event_type": "UNPAID_BALANCE",
        }],
    )


def read_gzip_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_scaler_reads_once_and_preserves_id_relationships(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "scaled"
    create_minimal_source(source)

    manifest = generate_scaled_dataset(source, output, scale=2, compresslevel=1)

    assert manifest["expected_active_accounts"] == 2
    assert manifest["row_order"].startswith("row-major")
    assert read_gzip_rows(source / "data/accounts.csv.gz")[0]["account_id"] == "1000"

    expected_rows = {
        "regions": 1,
        "tariffs": 1,
        "buildings": 2,
        "spaces": 2,
        "accounts": 2,
        "meters": 4,
        "meter_readings": 4,
        "ledger": 2,
    }
    for table, expected in expected_rows.items():
        rows = read_gzip_rows(output / "data" / f"{table}.csv.gz")
        assert len(rows) == expected
        assert manifest["tables"][table]["rows"] == expected

    buildings = read_gzip_rows(output / "data/buildings.csv.gz")
    assert [row["building_id"] for row in buildings] == ["10", "11"]
    assert [row["master_meter_id"] for row in buildings] == ["500", "601"]

    meters = read_gzip_rows(output / "data/meters.csv.gz")
    assert [row["meter_id"] for row in meters] == ["500", "601", "600", "701"]
    assert [row["space_id"] for row in meters] == ["", "", "200", "201"]

    account_partitions = list(
        (output / "partitioned_by_region/accounts").glob("*.csv.gz")
    )
    assert len(account_partitions) == 1
    assert len(read_gzip_rows(account_partitions[0])) == 2


def test_invalid_foreign_key_does_not_publish_output(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "scaled"
    create_minimal_source(source)
    write_gzip_csv(
        source / "data/accounts.csv.gz",
        ["account_id", "space_id", "building_id", "region_id", "account_status"],
        [{
            "account_id": "1000",
            "space_id": "999",
            "building_id": "10",
            "region_id": "1",
            "account_status": "ACTIVE",
        }],
    )

    try:
        generate_scaled_dataset(source, output, scale=2, compresslevel=1)
    except ValueError as exc:
        assert "Invalid space relationship" in str(exc)
    else:
        raise AssertionError("Invalid source unexpectedly generated output")

    assert not output.exists()


def test_scaled_bill_verifier_does_not_depend_on_row_order():
    from src.billing_contract import BILL_COLUMNS

    base = pd.DataFrame([
        {
            "billing_period": "2026-09",
            "account_id": 10,
            "space_id": 100,
            "building_id": 1,
            "region_id": 1,
            "customer_class": "OFFICE",
            "consumption_source": "INDIVIDUAL_METER",
            "consumption_kwh": 10.0,
            "tariff_id": 70,
            "current_charge": 20.0,
            "prior_unpaid_balance": 0.0,
            "advance_payment": 0.0,
            "overcharge_credit": 0.0,
            "other_adjustment": 0.0,
            "amount_due": 20.0,
        },
        {
            "billing_period": "2026-09",
            "account_id": 20,
            "space_id": 200,
            "building_id": 2,
            "region_id": 1,
            "customer_class": "RETAIL",
            "consumption_source": "AREA_ALLOCATION",
            "consumption_kwh": 12.0,
            "tariff_id": 70,
            "current_charge": 24.0,
            "prior_unpaid_balance": 0.0,
            "advance_payment": 0.0,
            "overcharge_credit": 0.0,
            "other_adjustment": 0.0,
            "amount_due": 24.0,
        },
    ])
    replica = base.copy()
    replica["account_id"] += 11
    replica["space_id"] += 200
    replica["building_id"] += 2
    scaled = pd.concat([base, replica], ignore_index=True).sample(
        frac=1,
        random_state=7,
    )
    scaled = scaled[list(BILL_COLUMNS)]

    verify_replication(
        base,
        scaled,
        {
            "scale": 2,
            "id_strides": {
                "account_id": 11,
                "space_id": 200,
                "building_id": 2,
            },
            "expected_active_accounts": 4,
        },
    )
