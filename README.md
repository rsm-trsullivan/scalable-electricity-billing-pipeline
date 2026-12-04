# Scalable Electricity Billing Pipeline

**Multi-engine data processing, full-record validation, and analytical storage optimization**

A reproducible, local data engineering project that converts eight relational electricity billing tables into validated customer bills, region-partitioned Parquet datasets, and SQL-based reports. The same billing transformation is implemented in Pandas, Dask, and PySpark; DuckDB serves analytical queries and optionally compacts the output.

The project investigates when parallel execution pays off, how memory and output materialization constrain scalability, and how physical storage design affects downstream analytics. It extends a UC San Diego DSC 204 coursework implementation into a configurable command-line application and a reproducible experimental study.

## Results at a glance

| Result | Observed outcome |
|---|---:|
| Largest synthetic workload | **23,419,870 input records** |
| Validated output at 20x | **4,452,260 customer bills** |
| Integrated Dask + DuckDB execution | **27.78 s** before publication (one run) |
| Dask native write vs. Pandas at 20x | **40.1% lower median runtime** |
| Compaction at 20x | **200 to 10 files**, 16.2% smaller output |
| Compaction at 10x | **49.4% lower sum of four query medians** |

All measurements are from local, single-machine execution on replicated course data, not a production cluster. The 20x Dask result uses 2 GiB per worker after the 1 GiB configuration failed. Validation compares bills with the Pandas reference using declared tolerances; compaction is checked for exact record preservation. See the [technical case study](docs/technical_case_study.md) for configurations, failure cases, and limitations.

![System architecture](assets/architecture.png)

## Why the architecture matters

- **Computation:** calculate meter consumption, allocate unmetered usage by occupied floor area, apply progressive tariffs, and reconcile ledger events for active accounts.
- **Reliability:** preserve relational keys when generating synthetic workloads; validate every output bill in bounded batches and check global account coverage.
- **Storage:** write Snappy-compressed Parquet directly from each engine, avoiding mandatory full-result collection for Dask and Spark.
- **Serving:** optionally compact by region using DuckDB, verify exact record equality, and generate four analytical reports.
- **Publication:** stage output locally and publish only after checks and reports succeed; refuse to overwrite an existing destination.

## Performance evidence

![Runtime scaling for native Parquet output](assets/runtime_scaling.png)

| Scale | Bills | Pandas | Dask | Spark |
|---|---:|---:|---:|---:|
| 1x | 222,613 | 0.489 s | 2.051 s | 2.465 s |
| 5x | 1,113,065 | 2.446 s* | 3.531 s | 5.946 s |
| 10x | 2,226,130 | 5.682 s | 5.105 s | 12.145 s |
| 20x | 4,452,260 | 15.774 s | 9.451 s** | 19.193 s |

Median of five timed native compute/write runs per successful configuration. Startup, validation, and compaction are excluded. *Pandas 5x is a documented repeat after an anomalously slow session. **Dask's worker limit increased from 1 to 2 GiB at 20x; its original configuration failed. All original observations are retained in `evidence/`.

![DuckDB query performance after compaction](assets/parquet_compaction.png)

At 10x, rewriting Dask's 200 Parquet files into ten region-partitioned files reduced storage from 78.481 to 60.847 MiB and the sum of four DuckDB query medians from 84.731 to 42.876 ms. The measured median rewrite took 0.495 s, implying an estimated break-even of 12 batches of four queries (excluding validation and operational costs).

## Quick start

### 1. Environment

The measured environment used Python 3.12.16 on Linux ARM64 and Java 17 for Spark. Install from the tested lock file if available on your platform. The unpinned `requirements.txt` is an alternative direct-dependency specification, not an exact reproduction of the benchmark environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
```

For a Conda-managed Python 3.12 environment, use the same `pip install` commands in that environment. Set up Java separately for Spark. The tested PySpark/Pandas pairing emitted compatibility and deprecation warnings, but the regression suite passed. Other platforms and package versions have not been verified.

In environments with a preinstalled Spark distribution, avoid mixing its `SPARK_HOME` or `PYTHONPATH` with the project's PySpark installation. The commands below use `env -u` for that reason (Linux/macOS shell).

### 2. Source data

The pipeline requires the original `NY_Electricity_Billing_Dataset/` from the DSC 204 electricity billing exercise. The large source and generated datasets are intentionally excluded from the repository by default. Obtain the original dataset through an authorized source; this repository does not provide a public dataset download.

Place the original dataset at the project root, with `data/` containing the eight `*.csv.gz` tables and `partitioned_by_region/` containing regional CSV files. See the [data dictionary](docs/data_dictionary.md) for the expected layout. The source is required even for validating generated replicas.

### 3. Run a small pipeline

```bash
env -u SPARK_HOME -u PYTHONPATH python -m src.generate_scaled_dataset --scale 1

env -u SPARK_HOME -u PYTHONPATH python -m src.pipeline \
  --dataset-root datasets/scale_1x --engine pandas --compact \
  --output-dir output/billing_1x
```

Use a new output path each time. `python -m src.pipeline --help` lists all parameters.

### 4. Reproduce the flagship configuration (optional)

Check available RAM, container limits, and disk space first. Four 2 GiB workers have a combined configured worker limit of 8 GiB, excluding driver and other processes. The measured RSS is not a maximum resource guarantee.

```bash
env -u SPARK_HOME -u PYTHONPATH python -m src.generate_scaled_dataset --scale 20

env -u SPARK_HOME -u PYTHONPATH python -m src.pipeline \
  --dataset-root datasets/scale_20x --engine dask --cores 4 \
  --dask-memory-limit 2GiB --compact --output-dir output/billing_20x
```

For Spark, select `--engine spark --cores 4 --spark-driver-memory 2g --shuffle-partitions 8`. Omit `--compact` to retain native file organization. The CLI does not automatically switch engines or retry with larger memory allocations.

### 5. Explore the output

```text
output/billing_20x/
  parquet/region_id=1/part-000.parquet
  ...
  parquet/region_id=10/part-000.parquet
  reports/billing_summary.csv
  reports/regional_summary.csv
  reports/customer_segmentation.csv
  reports/high_consumption.csv
  validation.json
  run_metadata.json
```

Query the curated dataset directly with DuckDB:

```python
import duckdb

with duckdb.connect() as con:
    print(con.execute("""
        SELECT region_id, customer_class, COUNT(*) AS bills,
               SUM(consumption_kwh) AS usage_kwh,
               SUM(amount_due) AS total_amount_due
        FROM read_parquet('output/billing_20x/parquet/*/*.parquet',
                          hive_partitioning = true)
        GROUP BY region_id, customer_class
        ORDER BY region_id, customer_class
    """).df())
```

`amount_due` is billed amount due, not cash receipts or realized revenue.

## Tests and reproducibility

The full pre-publication suite recorded **41 passing tests** (33 PySpark/Pandas warnings); the three subsequently added publication tests also passed separately. Re-run the complete suite after installing the dependencies and source data:

```bash
env -u SPARK_HOME -u PYTHONPATH \
  PYSPARK_PYTHON="$PWD/.venv/bin/python" \
  PYSPARK_DRIVER_PYTHON="$PWD/.venv/bin/python" \
  BILLING_DATASET_ROOT="$PWD/NY_Electricity_Billing_Dataset" \
  python -m pytest -q -rs
```

**No billing data is needed to regenerate the publication figures** from the included curated evidence (after installing Pandas and Matplotlib):

```bash
python scripts/prepare_publication.py --figures-only
```

- [Experimental methodology and reproduction commands](docs/methodology.md)
- [Technical case study and results](docs/technical_case_study.md)
- [Evidence provenance](evidence/provenance.json)
- [Flagship execution metadata](evidence/pipeline_run/run_metadata.json)
- [Flagship validation record](evidence/pipeline_run/validation.json)

## Repository guide

| Path | Purpose |
|---|---|
| `src/` | Billing engines, workload generator, validation, storage, reporting, CLI |
| `benchmarks/` | Collection, data scaling, native writing, SQL queries, compaction |
| `tests/` | Unit, integration, correctness and publication tests |
| `scripts/prepare_publication.py` | Evidence curation and figure regeneration |
| `evidence/` | Selected CSV measurements, metadata, and execution plans |
| `assets/` | Reproducible figures |
| `docs/` | Case study, methodology and data dictionary |

## Scope and attribution

This is a production-style educational demonstration, not a production utility billing service. It assumes the September 2026 course billing period and source schema, replicated workload distributions, and single-writer local publication. No multi-node, cloud-cost, concurrent-query or independent real-world tariff validation claims are made.

Origin: UC San Diego DSC 204, Scalable Data Systems, electricity billing exercises (HW2 and HW3). The course problem and source dataset originate from the course; the standalone implementations, experiments, orchestration and reporting extend that work. Dataset redistribution and third-party material are subject to their applicable permissions. No license for the course dataset is implied by this repository.
