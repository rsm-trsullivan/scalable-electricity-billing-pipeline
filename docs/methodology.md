# Experimental methodology and reproduction

This document distinguishes published measurements from instructions for generating new observations. The curated evidence identifies historical run directories; do not overwrite those results with a rerun. New runs produce timestamped directories under `results/` (excluded from Git).

## Environment and measurement contracts

The tested environment was Linux ARM64, Python 3.12.16, Pandas 3.1.1, NumPy 2.5.5, PyArrow 26.0.1, Dask/distributed 2026.11.0, PySpark 4.3.0, DuckDB 2.0.1 and psutil 7.2.2. The exact installed Python packages are in `requirements-lock.txt`; Java 17 was used for Spark. Review actual metadata for each experiment. The packages and host are not claimed to be portable across all systems. The tested Spark/Pandas combination emitted compatibility warnings; all reported regression tests passed. `pip check` reported no broken requirements in the isolated project environment.

| Experiment | Timed contract | Repetitions |
|---|---|---|
| Original collection baseline | Read inputs, compute complete bills, return Pandas DataFrame | 2 warm-ups, 5 timed per engine |
| Data-size collection scaling | Same collection contract on normalized replicas | 2 warm-ups, 5 timed per configuration |
| Collection diagnosis | Original or explicitly changed collection strategy | 2 warm-ups, 5 intended timed; failures retained |
| Native Parquet output | Read inputs, compute bills, finish writing region-partitioned files | 2 warm-ups, 5 timed; smoke tests separate |
| Strong scaling | Native Parquet write at fixed 10x workload | 2 warm-ups, 5 timed per parallelism setting |
| DuckDB analytics | SQL execution and fetching small aggregate results | 2 warm-ups, 10 timed per layout/query |
| Compaction | Rewrite original Dask dataset; verify equality outside rewrite timer | 3 rewrites; 2 warm-ups, 20 timed queries per layout/query |
| Integrated application | Startup, computation, writing, validation, rewrite, verification, reports | One flagship execution |

Engine startup, reference preparation and validation are outside the timed benchmark computation/write contracts. Native writing also excludes subsequent compaction, and ordinary local file completion is not a durable distributed transaction. Timed runs use `perf_counter`; reported central tendency is the median. The scaled benchmarks isolate each engine/workload in a fresh subprocess; within a configuration, repetitions share the runtime. Query layouts are compared in a local DuckDB session with randomized execution order within rounds. The original baseline uses randomized engine-block order rather than process isolation. The fixed seed used by benchmark defaults is 42.

### Resource configuration

Native-write comparisons use four Dask workers with one thread each and four Spark local execution slots (`local[4]`). Dask normally uses a 1 GiB memory limit per worker; at 20x the 2 GiB intervention is explicitly marked. Spark native writing uses a 2 GiB maximum driver heap, eight shuffle partitions and adaptive query execution. DuckDB query/compaction runs use four threads. Check recorded metadata for original collection heap and actual settings. Dask worker limits, Spark JVM heap, and DuckDB memory settings are different resource controls, not identical total process memory caps. Pandas has no equivalent configured cap. The input layouts also differ: Pandas reads consolidated gzip files; Dask and Spark use regional files for selected tables. No OS CPU quotas are imposed by the experiment.

Memory sampling in the scaled and native-write benchmarks sums RSS for the driver and descendant processes at a nominal 50 ms interval. It may double-count shared pages, miss transient peaks, and reflect retained allocations. A median of per-run peaks describes typical observed peaks; the maximum observed peak is not an upper bound. The integrated application's memory record covers compute/write only.

### Correctness

The base reference is the Pandas implementation on the original course dataset. The generator preserves ID relationships and produces a manifest containing expected account counts and ID strides. The native-write validator scans PyArrow batches (target 65,536 records), reverses replica offsets, compares every output field and tracks global account coverage using a bitmap. The checks enforce uniqueness, non-null account IDs, matching categorical and identifier fields, finite numerical values and declared absolute tolerances. The numeric tolerances in the shared benchmark validator are 1e-7 kWh for Pandas/Dask and 0.001 + 1e-9 kWh for Spark; current charge and amount due use 0.01 + 1e-9; ledger components use 1e-9. Query results are compared across layouts using aggregate tolerances. Compaction uses per-region exact bidirectional SQL multiset comparison rather than an aggregate checksum alone. These checks establish agreement with the implemented reference, not independent real-world billing accuracy.

## Reproduce the figures without raw data

Install the dependencies from the repository root, then run:

```bash
python scripts/prepare_publication.py --figures-only
```

The script reads the selected CSVs and integrated metadata under `evidence/`. It regenerates six figures in `assets/`; the historical baseline chart is separate. No engine runtime or course data is required for figure regeneration. See [provenance](../evidence/provenance.json) for the selected source runs. Evidence is curated from local output; raw data, bulk Parquet outputs and execution logs are not included. Failure status tables and diagnostic settings/runs are retained where available.

## Re-run the experiments with authorized course data

Run from the project root in the isolated Python environment. All commands below assume the original dataset is at `NY_Electricity_Billing_Dataset/` and the environment is activated. Use `env -u SPARK_HOME -u PYTHONPATH` to avoid inherited system Spark paths. Check disk space and host/container memory before generating larger data or configuring worker budgets. Stop other notebook runtimes first.

```bash
# Create missing workload sizes only; existing destinations are rejected.
for scale in 1 2 5 10 20; do
  env -u SPARK_HOME -u PYTHONPATH python -m src.generate_scaled_dataset --scale "$scale" || break
done

# Verify the 2x generation independently with the existing Pandas reference.
env -u SPARK_HOME -u PYTHONPATH python -m src.verify_scaled_bills --dataset-root datasets/scale_2x

# Original collection baseline.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_end_to_end

# Collection scaling. Preserve any 10x failures; do not infer their cause from status alone.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_data_scaling --scales 1 2 5 10
```

For native writes:

```bash
# Original complete comparison used for downstream query and compaction runs.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output --scales 1 5 10

# Documented repeat of anomalous Pandas 5x configuration.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output --scales 5 --engines pandas

# Largest workload: original configuration smoke test.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output --scales 20 --warmups 1 --runs 1

# Resource-adjusted Dask run, then Pandas/Spark separately.
env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output --scales 20 --engines dask --cores 4 --dask-memory-limit 2GiB

env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output --scales 20 --engines pandas spark --cores 4 --spark-driver-memory 2g --shuffle-partitions 8
```

Run the formal 20x configurations only after a smoke test succeeds with adequate resource headroom. The historical 1 GiB Dask 20x failure and 5x Pandas anomaly remain separate evidence. Do not cherry-pick individual runs within a session; use the recorded full-session medians and explicitly document any replacement experiment. `evidence/benchmarks/parquet_selected.csv` selects the Pandas repeat and resource-adjusted Dask result. Use the original complete native-write run for the analytics experiments, not the Pandas-only rerun.

```bash
# Fixed 10x workload, varying local parallelism.
for cores in 1 2 4; do
  env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_output \
    --scales 10 --engines dask spark --cores "$cores" \
    --dask-memory-limit "$((4 / cores))GiB" --spark-driver-memory 2g \
    --shuffle-partitions 8 --output-dir "results/strong_scaling/cores_${cores}"
done
```

For downstream analysis, set `PARQUET_RUN` to the actual timestamped complete 1x/5x/10x output directory generated above. It must contain the retained validated Parquet files for all three engines, not only the curated CSV evidence.

```bash
PARQUET_RUN="results/parquet_output/REPLACE_WITH_COMPLETE_RUN_ID"

env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_duckdb_queries \
  --parquet-run "$PARQUET_RUN" --scales 1 5 10

env -u SPARK_HOME -u PYTHONPATH python -m benchmarks.benchmark_parquet_compaction \
  --parquet-run "$PARQUET_RUN" --scale 10
```

Run the flagship integrated CLI as described in the [README](../README.md). The scripts provide `--help` for additional arguments. The collection diagnostic experiments used environment-configurable collection strategies in the local end-to-end runner; the historical settings are preserved in the diagnostic evidence. Consult the actual runner before attempting to reproduce those interventions.

## Interpretation and evidence selection

- A failed or incomplete configuration does not receive a formal median. Smoke-test observations remain preliminary.
- Native output and collection have different output contracts. Their differences cannot isolate write or transfer costs.
- The 20x Dask intervention changes a resource budget; it is not a fixed-configuration scaling point. The Pandas 5x repeat replaces an anomalous session for the selected figure, not the underlying original evidence.
- All analytical latency comparisons use DuckDB, independent of the engine that produced the files. File count, row groups, types, ordering and encoding vary; compaction changes several together.
- The break-even calculation uses a ratio of observed medians (sum of individual medians for the four-query batch), excludes validation and other operational costs, and is not a financial ROI or service-level guarantee.
- Workloads replicate the original records and preserve skew. This does not measure a diverse population of utilities, distributed network costs, or scalability beyond 20x.
- The CLI's staged directory rename is a local single-writer publication pattern, not a cloud or multi-writer commit protocol.

The case study reports observed results from the selected historical experiments. New machines and repetitions may produce different results.
