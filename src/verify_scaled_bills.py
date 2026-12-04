"""Check that every synthetic replica produces the original bills with remapped IDs.

This is a correctness check, not a timed benchmark. Use on bounded datasets
that can fit in the driver's memory (start with 2x).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def verify_replication(base, scaled, manifest):
    """Compare all bill fields after reversing each replica's key offsets."""
    scale = manifest["scale"]
    strides = manifest["id_strides"]
    base = base.sort_values("account_id").reset_index(drop=True)
    scaled = scaled.sort_values("account_id").reset_index(drop=True)
    if list(base.columns) != list(scaled.columns):
        raise AssertionError("Billing schema mismatch")
    if len(scaled) != scale * len(base) or len(scaled) != manifest["expected_active_accounts"]:
        raise AssertionError("Unexpected number of scaled bills")
    for frame in (base, scaled):
        if frame["account_id"].isna().any() or not frame["account_id"].is_unique:
            raise AssertionError("Missing or duplicate account ID")
        if frame.isna().any().any():
            raise AssertionError("Unexpected missing billing field")
    for replica in range(scale):
        # Account namespace blocks cannot overlap, so sorted bills occur in
        # replica order, even when some source accounts are inactive.
        part = scaled.iloc[replica * len(base):(replica + 1) * len(base)].copy()
        for col in ("account_id", "space_id", "building_id"):
            part[col] = part[col] - replica * strides[col]
        pd.testing.assert_frame_equal(
            part.reset_index(drop=True), base,
            check_dtype=False, check_exact=False, rtol=0, atol=1e-8,
        )
        print(f"Replica {replica + 1}/{scale}: {len(part):,} bills match", flush=True)


def main(argv=None):
    from src.pandas_pipeline import compute_bills_pandas

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("NY_Electricity_Billing_Dataset"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads((args.dataset_root / "manifest.json").read_text())
    base = compute_bills_pandas(args.source)
    scaled = compute_bills_pandas(args.dataset_root)
    verify_replication(base, scaled, manifest)
    print(f"PASS: {len(scaled):,} scaled bills match the original after reversing ID offsets")


if __name__ == "__main__":
    main()
