import json

import pytest

from src.manifest import load_manifest


def write_manifest(root, **overrides):
    manifest = {
        "scale": 3,
        "expected_active_accounts": 6,
        "id_strides": {
            "account_id": 10,
            "space_id": 20,
            "building_id": 30,
        },
    }
    manifest.update(overrides)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_load_manifest_validates_stored_scale_and_count(tmp_path):
    expected = write_manifest(tmp_path)
    assert load_manifest(tmp_path, base_count=2) == expected


def test_load_manifest_rejects_requested_scale_mismatch(tmp_path):
    write_manifest(tmp_path)
    with pytest.raises(ValueError, match="Inconsistent"):
        load_manifest(tmp_path, scale=2, base_count=2)


def test_load_manifest_rejects_invalid_stride(tmp_path):
    write_manifest(tmp_path, id_strides={"account_id": 0, "space_id": 20, "building_id": 30})
    with pytest.raises(ValueError, match="Invalid stride"):
        load_manifest(tmp_path, base_count=2)
