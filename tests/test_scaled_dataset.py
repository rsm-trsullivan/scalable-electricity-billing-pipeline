import csv
import gzip
import json
from pathlib import Path

import pytest

from src.generate_scaled_dataset import generate_scaled_dataset, inspect_source


def put(raw, name, rows):
    with gzip.open(raw / f"{name}.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def get(path):
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "original"
    raw = root / "data"
    raw.mkdir(parents=True)
    put(raw, "regions", [dict(region_id=1), dict(region_id=2)])
    put(raw, "tariffs", [dict(tariff_id=11, region_id=1), dict(tariff_id=21, region_id=2)])
    put(raw, "buildings", [dict(building_id=10, region_id=1, master_meter_id=100), dict(building_id=12, region_id=2, master_meter_id=200)])
    put(raw, "spaces", [dict(space_id=1001, building_id=10, region_id=1), dict(space_id=1201, building_id=12, region_id=2)])
    put(raw, "accounts", [dict(account_id=10000000001, space_id=1001, building_id=10, region_id=1, account_status="ACTIVE"), dict(account_id=10000000002, space_id=1201, building_id=12, region_id=2, account_status="ACTIVE")])
    put(raw, "meters", [dict(meter_id=100, building_id=10, region_id=1, space_id="", meter_type="MASTER"), dict(meter_id=101, building_id=10, region_id=1, space_id="1001.0", meter_type="SPACE"), dict(meter_id=200, building_id=12, region_id=2, space_id="", meter_type="MASTER")])
    put(raw, "meter_readings", [dict(meter_id=m, region_id=r, reading_kwh=v) for m,r in [(100,1),(101,1),(200,2)] for v in ["12.340", "56.789"]])
    put(raw, "ledger", [dict(ledger_event_id=7, account_id=10000000001, region_id=1, amount="2.50"), dict(ledger_event_id=9, account_id=10000000002, region_id=2, amount="3.00")])
    return root


def test_scaled_keys_and_regional_layout(source, tmp_path):
    out = tmp_path / "scaled"
    manifest = generate_scaled_dataset(source, out, 3)
    counts, _, _, _, active = inspect_source(out / "data")
    assert active == 6
    assert counts == dict(regions=2, tariffs=2, buildings=6, spaces=6, accounts=6, meters=9, meter_readings=18, ledger=6)
    assert manifest["id_strides"]["meter_id"] == 101
    assert manifest["expected_active_accounts"] == 6
    for name in ("regions", "tariffs"):
        assert (source / "data" / f"{name}.csv.gz").read_bytes() == (out / "data" / f"{name}.csv.gz").read_bytes()
    for name in ("spaces", "accounts", "meter_readings", "ledger"):
        rows = get(out / "data" / f"{name}.csv.gz")
        for region in (1, 2):
            part = get(out / "partitioned_by_region" / name / f"region_id={region}.csv.gz")
            assert part == [r for r in rows if r["region_id"] == str(region)]
    meters = get(out / "data/meters.csv.gz")
    assert sum(r["space_id"] == "" for r in meters) == 6
    readings = get(out / "data/meter_readings.csv.gz")
    assert sorted(r["reading_kwh"] for r in readings) == sorted(["12.340", "56.789"] * 9)
    assert json.loads((out / "manifest.json").read_text())['scale'] == 3
    assert not list((out / "data").glob("expected*"))


def test_reject_existing_destination(source):
    with pytest.raises(ValueError, match="new directory"):
        generate_scaled_dataset(source, source, 2)


def test_reject_broken_foreign_key(source, tmp_path):
    put(source / "data", "ledger", [dict(ledger_event_id=7, account_id=123, region_id=1, amount="2.50")])
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Invalid accounts relationship"):
        generate_scaled_dataset(source, out, 2)
    assert not out.exists()


def test_reject_duplicate_key(source, tmp_path):
    rows = get(source / "data/buildings.csv.gz")
    put(source / "data", "buildings", rows + rows[:1])
    with pytest.raises(ValueError, match="Duplicate primary key"):
        generate_scaled_dataset(source, tmp_path / "invalid", 2)


def test_verify_replication():
    import pandas as pd
    from src.verify_scaled_bills import verify_replication

    base = pd.DataFrame({'account_id': [10001, 10002], 'space_id': [11, 12], 'building_id': [1, 1], 'amount_due': [2.50, 3.00]})
    second = base.assign(account_id=lambda x: x.account_id+2, space_id=lambda x: x.space_id+2, building_id=lambda x: x.building_id+1)
    scaled = pd.concat([second, base], ignore_index=True)
    manifest = {'scale': 2, 'id_strides': {'account_id': 2, 'space_id': 2, 'building_id': 1}, 'expected_active_accounts': 4}
    verify_replication(base, scaled, manifest)
    scaled.loc[0, 'amount_due'] += 0.01
    with pytest.raises(AssertionError):
        verify_replication(base, scaled, manifest)
