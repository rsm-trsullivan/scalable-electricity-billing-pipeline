# Scalable Electricity Billing Pipeline

**Turning millions of electricity records into accurate, analysis-ready customer bills.**

How can an electricity provider process millions of meter readings, customer accounts, and pricing records without slowing down or running out of memory?

This Python project builds a monthly billing workflow, compares three ways of processing the same data, and creates a compact dataset for reporting. It began as coursework in UC San Diego's Scalable Data Systems course (DSC 204) and grew into a standalone application and performance engineering study.

## Results at a glance

| Achievement | Result |
| --- | ---: |
| Input records in the largest test | **23.42 million** |
| Customer bills validated | **4.45 million** |
| Complete processing, validation and reporting | **27.78 seconds** |
| Faster billing computation and file writing with Dask vs. Pandas | **40.1% lower median runtime** |
| Fewer output files after storage optimization | **95% reduction** |
| Faster downstream analytics | **49.4% lower sum of four query medians** |

The complete pipeline time is from one 20x run, measured before publication. The compute/write comparison is based on five timed runs per engine at 20x; the query result is from a separate 10x experiment. All workloads are synthetic replicas of course data, processed on one machine. [See the evidence and experiment settings.](evidence/README.md)

## What the application does

1. **Read the data:** combine eight related tables covering customers, buildings, meters, usage, electricity rates and account adjustments.
2. **Calculate bills:** measure electricity use, allocate shared usage for spaces without individual meters, apply pricing tiers and include balances or credits.
3. **Check the results:** compare every bill with a reference implementation and check that each expected account appears exactly once.
4. **Organize the output:** save the bills in compressed Parquet files, grouped by region. Optionally combine smaller files into fewer files and verify that no records change.
5. **Generate reports:** summarize billing amounts, regional activity, customer classes and high electricity usage. Publish the output only after the checks succeed.

![Pipeline architecture showing billing computation, validation, storage and reporting](assets/architecture.png)

## What I learned

### 1. The best processing tool depends on the workload

Pandas is fastest on small datasets because it has less setup and coordination overhead. Dask divides work across parallel workers, which paid off as the dataset grew. Spark produced the smallest native output files in our tests.

![Median billing computation and Parquet writing time across workload sizes](assets/runtime_scaling.png)

At the largest workload, Dask completed computation and writing in a median of **9.45 seconds**, compared with **15.77 seconds for Pandas** and **19.19 seconds for Spark**.

Dask initially failed with a 1 GiB memory limit per worker. Increasing that limit to 2 GiB restored successful execution. This is a resource-adjusted comparison, not a comparison under identical memory limits. The original failure and the unusually slow Pandas 5x session are retained in the evidence.

### 2. How data is stored matters just as much as how it is processed

Writing hundreds of small files can make analytical queries less efficient. I used DuckDB to combine Dask's output into one Parquet file per region while checking that every record was preserved.

![DuckDB query times before and after Parquet compaction](assets/parquet_compaction.png)

At 10x (2.23 million bills), this reduced the sum of median runtimes for four analytical queries from 84.73 to 42.88 milliseconds. At 20x, the same storage strategy reduced 200 files to 10 and saved 16.2% of disk space compared with the native Dask output.

### 3. Fast results still need to be correct

The complete 20x pipeline took 27.78 seconds before publication. More than half of that time was spent checking billing results and verifying that the storage rewrite preserved them. This is an intentional trade-off: reliable billing matters more than a fast but unverified result.

## Explore the project

| If you want to... | Start here |
| --- | --- |
| Run the application or regenerate the figures | [Getting started](docs/getting_started.md) |
| Understand the engineering decisions, including failures and fixes | [Technical case study](docs/technical_case_study.md) |
| See how performance was measured and reproduce the experiments | [Benchmark methodology](docs/methodology.md) |
| Understand the input tables, bill calculations and reports | [Data dictionary](docs/data_dictionary.md) |
| Inspect the actual measurements and validation records | [Experimental evidence](evidence/README.md) |

**Try it without the original dataset:** the included measurement files let you regenerate the publication figures using Pandas and Matplotlib. Running the billing application itself requires access to the original course dataset. See [getting started](docs/getting_started.md) for both options.

## Tools and repository layout

| Tool | Role in this project |
| --- | --- |
| Python / Pandas | Billing logic and reference implementation |
| Dask / PySpark | Parallel billing computation |
| PyArrow / Parquet | Efficient column-based file storage and batch validation |
| DuckDB / SQL | File compaction and analytical queries |
| pytest / Matplotlib | Automated tests and performance figures |

```text
src/          Application, billing engines, validation and reporting
benchmarks/   Scripts for measuring performance
tests/        Automated correctness and integration checks
scripts/      Rebuild figures and curate experimental evidence
docs/         Setup instructions, technical write-up and data guide
assets/       Charts and architecture diagram
evidence/     Saved measurements, execution plans and validation results
```

The project recorded 41 passing regression tests and three additional passing publication tests. [Test instructions](docs/getting_started.md#run-the-tests) are available in the setup guide.

## Scope and attribution

This is a local, educational data engineering project, not a production billing service. The scaled datasets repeat course records rather than represent independent real customers. Billing checks establish agreement with the Pandas reference within specified tolerances, not independent certification of real-world tariff accuracy. The original course dataset is excluded; obtain it through an authorized source. The course problem and dataset originate from UC San Diego DSC 204 (HW2 and HW3); this project extends that work with reusable implementations, experiments, validation, orchestration and reporting.
