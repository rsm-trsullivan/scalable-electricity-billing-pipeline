"""Storage and reference-validation adapters for the billing application."""
from pathlib import Path
import json

from benchmarks.benchmark_end_to_end import validate_result
from benchmarks.benchmark_data_scaling import load_manifest
from benchmarks.benchmark_parquet_output import parquet_runner, validate_parquet
from benchmarks.benchmark_parquet_compaction import compact, verify_exact
from src.pandas_pipeline import compute_bills_pandas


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
    if base.empty or len(base.columns) != 15:
        raise ValueError('Expected nonempty 15-column billing reference')
    validate_result(base, base, 'pandas')
    if manifest_path.is_file():
        if root == source:
            raise ValueError('--source must be the original, unreplicated dataset')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        scale = manifest.get('scale')
        if type(scale) is not int or scale < 1:
            raise ValueError('Invalid scale in manifest')
        manifest = load_manifest(root, scale, len(base))
    else:
        manifest = dict(scale=1, expected_active_accounts=len(base), id_strides={
            col: int(base[col].max()) - int(base[col].min()) + 1
            for col in ('account_id', 'space_id', 'building_id')})
    return base, manifest


__all__ = ['disjoint_output', 'reference', 'parquet_runner', 'validate_parquet', 'compact', 'verify_exact']
