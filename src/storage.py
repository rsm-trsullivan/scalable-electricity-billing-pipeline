"""Storage and reference-validation adapters for the billing application."""
from pathlib import Path

from .manifest import load_manifest
from .pandas_pipeline import compute_bills_pandas
from .parquet_compaction import compact, verify_exact
from .parquet_output import parquet_runner, validate_parquet
from .validation import validate_reference


def disjoint_output(root, source, destination):
    """Reject existing destinations and paths overlapping input data."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Output already exists: {destination}')
    for path in (Path(root).resolve(), Path(source).resolve()):
        if destination == path or destination.is_relative_to(path) or path.is_relative_to(destination):
            raise ValueError(f'Output must be separate from input: {path}')
    return destination


def reference(root, source):
    """Use the original Pandas bills and a replica manifest, never a scaled reference."""
    root, source = Path(root).resolve(), Path(source).resolve()
    manifest_path = root / 'manifest.json'
    if root != source and not manifest_path.is_file():
        raise ValueError('Generated datasets require manifest.json and the original --source')
    if not (source / 'data').is_dir() or not (root / 'data').is_dir():
        raise ValueError('Source and dataset root must contain data/ directories')
    base = compute_bills_pandas(source)
    validate_reference(base)
    if manifest_path.is_file():
        if root == source:
            raise ValueError('--source must be the original, unreplicated dataset')
        manifest = load_manifest(root, base_count=len(base))
    else:
        manifest = dict(scale=1, expected_active_accounts=len(base), id_strides={
            col: int(base[col].max()) - int(base[col].min()) + 1
            for col in ('account_id', 'space_id', 'building_id')})
    return base, manifest


__all__ = ['disjoint_output', 'reference', 'parquet_runner', 'validate_parquet', 'compact', 'verify_exact']
