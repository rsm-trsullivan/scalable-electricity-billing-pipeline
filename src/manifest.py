"""Validation for generated-dataset manifests."""

import json
from pathlib import Path
from typing import Any


def load_manifest(
    root: str | Path,
    scale: int | None = None,
    base_count: int | None = None,
) -> dict[str, Any]:
    """Load and validate the replica counts and ID strides for ``root``."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    actual_scale = manifest.get("scale")
    if type(actual_scale) is not int or actual_scale < 1:
        raise ValueError(f"Invalid scale in manifest: {root}")
    if scale is not None and actual_scale != scale:
        raise ValueError(f"Inconsistent manifest: {root}")
    if base_count is not None and manifest.get("expected_active_accounts") != actual_scale * base_count:
        raise ValueError(f"Inconsistent manifest: {root}")
    for key in ("account_id", "space_id", "building_id"):
        stride = manifest["id_strides"].get(key)
        if not isinstance(stride, int) or stride <= 0:
            raise ValueError(f"Invalid stride: {key}")
    return manifest


__all__ = ["load_manifest"]
