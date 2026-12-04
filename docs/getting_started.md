# Getting started

[Back to project overview](../README.md)

There are two ways to explore this project. If you just want to inspect the results, the figures and saved measurements are already in the repository. To calculate new bills or rerun benchmarks, you need the authorized source dataset. All commands below run from the repository root.

## Explore the results without the billing dataset

The figures can be regenerated from the included evidence alone, without Spark, Dask or the original billing data. In a Python environment with Pandas and Matplotlib installed, run:

```bash
python -m pip install pandas matplotlib
python scripts/prepare_publication.py --figures-only
```

This recreates the six publication figures in `assets/`. It does not run the billing pipeline or new benchmarks. See the [evidence guide](../evidence/README.md) for the source measurements.

## Run the billing application


## 1. Set up your environment

The measured environment used Python 3.12.16 on Linux ARM64 and Java 17 for Spark. Install from the tested lock file if available on your platform. The unpinned `requirements.txt` is an alternative direct-dependency specification, not an exact reproduction of the benchmark environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
```

For a Conda-managed Python 3.12 environment, use the same `pip install` commands in that environment. Set up Java separately for Spark. The tested PySpark/Pandas pairing emitted compatibility and deprecation warnings, but the regression suite passed. Other platforms and package versions have not been verified.

In environments with a preinstalled Spark distribution, avoid mixing its `SPARK_HOME` or `PYTHONPATH` with the project's PySpark installation. The commands below use `env -u` for that reason (Linux/macOS shell).

## 2. Obtain the source data

The pipeline requires the original `NY_Electricity_Billing_Dataset/` from the DSC 204 electricity billing exercise. The large source and generated datasets are intentionally excluded from the repository by default. Obtain the original dataset through an authorized source; this repository does not provide a public dataset download.

Place the original dataset at the project root, with `data/` containing the eight `*.csv.gz` tables and `partitioned_by_region/` containing regional CSV files. See the [data dictionary](data_dictionary.md) for the expected layout. The source is required even for validating generated replicas.

## 3. Run a small pipeline

```bash
env -u SPARK_HOME -u PYTHONPATH python -m src.generate_scaled_dataset --scale 1

env -u SPARK_HOME -u PYTHONPATH python -m src.pipeline \
  --dataset-root datasets/scale_1x --engine pandas --compact \
  --output-dir output/billing_1x
```

Use a new output path each time. `python -m src.pipeline --help` lists all parameters.

## 4. Run the largest workload (optional)

Check available RAM, container limits, and disk space first. Four 2 GiB workers have a combined configured worker limit of 8 GiB, excluding driver and other processes. The measured RSS is not a maximum resource guarantee.

```bash
env -u SPARK_HOME -u PYTHONPATH python -m src.generate_scaled_dataset --scale 20

env -u SPARK_HOME -u PYTHONPATH python -m src.pipeline \
  --dataset-root datasets/scale_20x --engine dask --cores 4 \
  --dask-memory-limit 2GiB --compact --output-dir output/billing_20x
```

For Spark, select `--engine spark --cores 4 --spark-driver-memory 2g --shuffle-partitions 8`. Omit `--compact` to retain native file organization. The CLI does not automatically switch engines or retry with larger memory allocations.

## 5. Explore the output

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

## Run the tests

The full pre-publication suite recorded **41 passing tests** (33 PySpark/Pandas warnings); the three subsequently added publication tests also passed separately. Re-run the complete suite after installing the dependencies and source data:

```bash
env -u SPARK_HOME -u PYTHONPATH \
  PYSPARK_PYTHON="$PWD/.venv/bin/python" \
  PYSPARK_DRIVER_PYTHON="$PWD/.venv/bin/python" \
  BILLING_DATASET_ROOT="$PWD/NY_Electricity_Billing_Dataset" \
  python -m pytest -q -rs
```

- [Experimental methodology and reproduction commands](methodology.md)
- [Technical case study and results](technical_case_study.md)
- [Evidence provenance](../evidence/provenance.json)
- [Flagship execution metadata](../evidence/pipeline_run/run_metadata.json)
- [Flagship validation record](../evidence/pipeline_run/validation.json)

