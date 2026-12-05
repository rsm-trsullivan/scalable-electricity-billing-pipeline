# Technical case study

## Engineering a scalable electricity billing pipeline

**Question:** How should an analytical billing pipeline change as its workload grows, and how do computation, resource limits, and persistent storage interact?

### Executive summary

A common billing transformation was implemented using Pandas, Dask, and Spark, then tested on relationally consistent synthetic workloads from 222,613 to 4,452,260 bills. The project progressed from in-memory result collection to native Parquet output, DuckDB analytics, physical compaction, and a validated end-to-end application. The primary outcome was not a universal framework winner: local Pandas excelled at small workloads, Dask delivered the fastest observed native writes at 10x and resource-adjusted 20x, and Spark produced the smallest native Parquet datasets.

The final Dask–DuckDB application processed 23,419,870 input records into 4,452,260 validated bills in 27.78 seconds before publication. This single run included startup, compute/write, full-record validation, compaction, exact compaction verification, and reports. It is distinct from repeated compute/write benchmark medians.

## 1. Billing transformation and workload design

The source contains eight related tables representing buildings, spaces, accounts, meters, readings, tariffs, ledger events and regions. The computation subtracts first from last cumulative meter readings, allocates the residual master-meter usage among occupied unmetered spaces by floor area, joins active accounts and applicable tariffs, calculates tiered charges, and applies signed ledger adjustments. The result is one 15-field bill per active account for September 2026.

The synthetic generator replicates the six transactional/entity tables with non-overlapping ID offsets, preserving all foreign-key relationships, values and region assignments. Tariffs and regions remain shared. It writes consolidated gzip CSVs and region-partitioned files, with a manifest for expected counts and offset mappings. This controls workload size without introducing new demand distributions or business scenarios.

| Scale | Input records | Active accounts / bills |
|---|---:|---:|
| 1x | 1,171,022 | 222,613 |
| 2x | 2,342,014 | 445,226 |
| 5x | 5,854,990 | 1,113,065 |
| 10x | 11,709,950 | 2,226,130 |
| 20x | 23,419,870 | 4,452,260 |

At 20x, region 1 alone contains 1,969,160 bills (44.2%); region 10 contains 119,600. Fixed regional partitions therefore preserve substantial skew. Repetition can also make compression unusually favorable relative to diverse real-world records.

## 2. Baseline and data-size scaling

The initial benchmark used the original dataset and returned a local Pandas DataFrame for every engine, including Dask `.compute()` and Spark `.toPandas()`. Runtime covered input reading, billing and materialization, excluding runtime startup and correctness checks. All engines were validated against the Pandas reference.

| Engine | Original 1x median | Normalized 1x | 2x | 5x |
|---|---:|---:|---:|---:|
| Pandas | 0.402 s | 0.416 s | 0.773 s | 1.960 s |
| Dask | 1.753 s | 1.737 s | 2.032 s | 2.953 s |
| Spark | 2.763 s | 2.631 s | 4.550 s | 9.665 s |

Pandas initially wins because the workload fits in memory and does not justify much scheduling or process overhead. From normalized 1x to 5x, Dask runtime grew only 1.70x versus 4.71x for Pandas. This is consistent with amortizing fixed scheduling overhead, although the experiment did not isolate individual overhead components.

At 10x, Pandas completed five runs (4.448 s median); Dask and Spark failed under the original resource and collection configurations. The failures demonstrate that a distributed-capable computation can still encounter centralized result-materialization limits.

Evidence: [original baseline](../evidence/benchmarks/baseline/summary.csv), [collection scaling](../evidence/benchmarks/collection_scaling/summary.csv), [10x failure status](../evidence/benchmarks/collection_10x_failure/status.csv).

## 3. Failure diagnosis and architectural interventions

### Dask

The initial 10x collection failed with worker termination during `repartitiontofewer`. The reported nanny memory warnings indicated worker-local pressure under a 1 GiB limit. Raising the limit to 2 GiB restored reliability. An alternative gathered individual delayed partitions and concatenated on the client, avoiding single-worker consolidation; this also restored reliability at the original 1 GiB limit.

| Collection configuration | Timed completions | Median runtime | Median peak RSS |
|---|---:|---:|---:|
| Standard, 1 GiB/worker | 0/5 | Failed | -- |
| Standard, 2 GiB/worker | 5/5 | 4.178 s | 2,784 MiB |
| Partition-wise, 1 GiB/worker | 5/5 | 3.815 s | 2,735 MiB |

Partition-wise collection changes where memory is required; the client still holds the complete result. Relative to standard collection at 2 GiB, the adjusted path had an 8.7% lower median runtime and half the configured per-worker limit. It does not halve actual RAM consumption.

### Spark

The original collection failed with `java.lang.OutOfMemoryError: Java heap space` inside `executeCollect`, after two timed runs. A 2 GiB driver heap allowed five runs. Enabling Arrow alone produced a faster first warm-up but then `TaskResultLost` during Arrow collection. Explicitly repartitioning the final output into 32 partitions restored reliability while preserving the 2 GiB heap and eight upstream shuffle partitions.

| Collection configuration | Timed completions | Median runtime | Median peak RSS |
|---|---:|---:|---:|
| Original heap, row-based | 2/5 | Failed | -- |
| 2 GiB, row-based | 5/5 | 18.601 s | 5,689 MiB |
| 2 GiB, Arrow only | 0/5 | Failed | -- |
| 2 GiB, Arrow + 32 output partitions | 5/5 | 9.815 s | 3,639 MiB |

The combined Arrow/repartition strategy reduced median runtime by 47.2% and median peak sampled RSS by 36.0% relative to the successful row-based configuration. The additional shuffle is included in timing. Arrow alone did not complete a timed experiment, so its individual contribution cannot be quantified. Smaller result partitions are a plausible explanation for restored reliability, not proof of why the block-manager result was lost.

Evidence: diagnostic `runs.csv` and `settings.json` in [benchmark evidence](../evidence/benchmarks/). Raw exception logs were not copied into the public evidence; the failure descriptions summarize the observed diagnostics.

## 4. Native Parquet output and large-workload scaling

For persistent analytics, collecting the full result into Python is unnecessary. The next experiment timed each engine's native Snappy Parquet writer with Hive directories partitioned by `region_id`. It preserved the same logical billing contract, but allowed each engine its own file and row-group organization. Dask and Spark no longer collected all bills into one client DataFrame.

![Native writing runtime](../assets/runtime_scaling.png)

| Scale | Pandas median | Dask median | Spark median |
|---|---:|---:|---:|
| 1x | 0.489 s | 2.051 s | 2.465 s |
| 5x | 2.446 s* | 3.531 s | 5.946 s |
| 10x | 5.682 s | 5.105 s | 12.145 s |
| 20x | 15.774 s | 9.451 s** | 19.193 s |

*The original Pandas 5x median was 10.474 s with substantial variability. A separate repeat gave 2.446 s; both are retained and the cause of the original slowdown remains unknown. **Dask 20x with 1 GiB per worker failed on `read-csv`; increasing to 2 GiB restored successful execution. This is a different failure from the 10x final collection failure. The failing CSV task and fixed large regional files support a worker-local input bottleneck hypothesis; the precise partition and peak allocation are not isolated here.

At 20x, Dask's runtime was 40.1% lower than Pandas (1.67x speedup) and 50.8% lower than Spark. These comparisons use separate sessions and unequal resource configurations. All five timed runs per successful configuration validated. Dask's slowest run (9.529 s) was faster than Pandas' fastest (15.315 s) in these sessions.

![Native writing memory](../assets/memory_scaling.png)

| 20x metric | Pandas | Dask (2 GiB/worker) | Spark |
|---|---:|---:|---:|
| Median peak RSS (MiB) | 5,728.570 | 3,388.902 | 3,274.387 |
| Maximum sampled RSS (MiB) | 5,785.422 | 3,525.457 | 6,114.094 |
| Bills/s | 282,257 | 471,084 | 231,968 |
| Output (MiB) | 149.769 | 145.101 | 100.711 |
| Parquet files | 10 | 200 | 60 |

Dask had 40.8% lower median peak RSS than Pandas. Spark's median was slightly lower than Dask's, but one observed peak exceeded 6,100 MiB. The measurements are sampled sums of process RSS, not exact RAM or worst-case guarantees. Dask's 20x point is a resource-adjusted observation, not an unmodified scaling curve. Spark's compact representation is an independent benefit, not evidence that its computation is always faster.

Evidence: [selected results](../evidence/benchmarks/parquet_selected.csv), [original complete native-write run](../evidence/benchmarks/parquet_main/summary.csv), [Pandas repeat](../evidence/benchmarks/parquet_pandas_5x_repeat/summary.csv), [20x smoke test](../evidence/benchmarks/parquet_20x_smoke/status.csv), [Dask adjusted](../evidence/benchmarks/parquet_20x_dask_adjusted/summary.csv), [Pandas/Spark 20x](../evidence/benchmarks/parquet_20x_pandas_spark/summary.csv).

## 5. Strong scaling with a fixed workload

At 10x, the native-write workload was held fixed while Dask worker count and Spark local execution slots varied. Dask kept the aggregate configured worker limit at 4 GiB (4, 2, or 1 GiB per worker); Spark used a fixed 2 GiB heap and eight shuffle partitions.

![Strong scaling](../assets/strong_scaling.png)

| Workers / slots | Dask time | Dask speedup | Dask efficiency | Spark time | Spark speedup | Spark efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.445 s | 1.000x | 100% | 25.878 s | 1.000x | 100% |
| 2 | 7.061 s | 1.762x | 88.1% | 17.906 s | 1.445x | 72.3% |
| 4 | 5.314 s | 2.342x | 58.5% | 11.506 s | 2.249x | 56.2% |

Speedup is T(1)/T(p); efficiency is speedup/p. The four-worker configuration reduces Dask runtime by 57.3% and Spark by 55.5%, but gains are sublinear. An Amdahl-style effective serial fraction derived from four slots is about 24% for Dask and 26% for Spark; this is a descriptive model of observed overhead, not a measured fraction of sequential code. Workers/slots are not operating-system CPU quotas. Changing Dask's per-worker budget also affects execution behavior.

Evidence: [strong scaling summary](../evidence/benchmarks/strong_scaling_selected.csv).

## 6. Analytical storage: physical layout matters

The same DuckDB engine executed four small-result SQL queries over each native Parquet layout. At 10x, Spark's layout had the lowest median latency across all four queries in the initial comparison. That finding concerns the persisted layout, not Spark SQL performance.

The Dask global aggregation scanned 200 files and 2,226,130 rows while projecting `amount_due`. The region-3 query read 20 files and 205,170 rows, projecting `consumption_kwh` and `amount_due`. Its plan explicitly reports `File Filters: region_id = 3` and `Scanning Files: 20/200`. This directly establishes 90% file pruning. The queries differ in projected columns and aggregation, so their latency difference is not a pure estimate of the pruning effect.

Evidence: [global plan](../evidence/execution_plans/duckdb/10x_dask_q1_total.txt), [regional plan](../evidence/execution_plans/duckdb/10x_dask_q2_region.txt), [query summary](../evidence/benchmarks/duckdb/summary.csv).

### Compaction

DuckDB rewrote Dask's native output region by region, preserving Snappy compression and targeting 65,536 rows per row group. Exact multiset equality was checked before comparing analytical performance. The rewrite achieved ten files at 10x; no explicit sort was applied.

| 10x layout | Files | Row groups | Size (MiB) |
|---|---:|---:|---:|
| Dask original | 200 | 200 | 78.481 |
| Dask compacted | 10 | 39 | 60.847 |
| Pandas | 10 | 680 | 74.908 |
| Spark | 50 | 50 | 52.763 |

![Compaction performance](../assets/parquet_compaction.png)

| Query | Original Dask | Compacted Dask | Reduction | Break-even executions |
|---|---:|---:|---:|---:|
| Q1 global | 20.580 ms | 9.190 ms | 55.3% | 44 |
| Q2 region | 7.588 ms | 5.115 ms | 32.6% | 201 |
| Q3 grouped | 32.324 ms | 18.547 ms | 42.6% | 36 |
| Q4 high usage | 24.239 ms | 10.025 ms | 58.6% | 35 |
| Sum of medians | 84.731 ms | 42.876 ms | 49.4% | 12 four-query batches |

The rewrite took a median of 0.495 s over three runs and reduced storage by 22.5%. A computational payback estimate divides compaction milliseconds by saved milliseconds per query (rounding up). For the four-query mix, the estimated break-even is 12 batches. This excludes compaction validation, refresh costs, concurrent usage and storage costs, and assumes the observed latency savings persist.

Compacted Dask also had the lowest observed query medians among the four layouts in this session, although some gaps relative to Spark were small. The different row-group counts in Pandas and compacted Dask demonstrate that file count alone does not describe scan granularity. The rewrite changes row groups, encoding, and potentially ordering; the speedup cannot be attributed exclusively to fewer files. Query timing is local and repeated, not a cold-storage or concurrent-service benchmark.

Evidence: [compaction comparison](../evidence/benchmarks/compaction/comparison.csv), [layout inventory](../evidence/benchmarks/compaction/layout_inventory.csv), [compaction runs](../evidence/benchmarks/compaction/compaction_runs.csv).

## 7. Final integrated pipeline

The configurable CLI reuses the validated billing engines and storage routines, writes to a temporary directory, checks full bill coverage and values against the remapped original reference, optionally compacts and verifies exact record equality, generates reports, then publishes the staged directory. It refuses to overwrite existing outputs.

![Pipeline architecture](../assets/architecture.png)

The flagship run used four Dask workers, 2 GiB per worker, four DuckDB threads, a 2 GiB DuckDB memory setting, 65,536-row validation batches and the same row-group target. It produced 4,452,260 bills; all ten regional compaction comparisons reported zero missing and zero extra records. The native layout contained 200 files (145.101 MiB); the curated layout contained ten (121.562 MiB), a 95% file-count reduction and a 16.2% storage reduction.

![Integrated runtime by stage](../assets/pipeline_stage_runtime.png)

| Stage | Seconds |
|---|---:|
| Reference preparation | 0.919 |
| Engine startup | 1.866 |
| Compute and native write | 8.359 |
| Engine shutdown | 0.205 |
| Full-record billing validation | 12.261 |
| Compaction | 0.887 |
| Exact compaction validation | 2.952 |
| Reports | 0.106 |
| Total elapsed before publication (includes other overhead) | 27.783 |

Validation alone accounted for 54.8% of elapsed time. The computation and native write took 8.359 s with sampled peak process-tree RSS of 3,047.391 MiB. Memory was monitored only during that stage, not during the entire application. These are single-run observations, not repeated integrated pipeline medians. The four SQL reports took 0.106 s combined including report generation; that is not a 20x controlled query-latency or compaction-payback benchmark.

Evidence: [metadata](../evidence/pipeline_run/run_metadata.json), [validation](../evidence/pipeline_run/validation.json).

## 8. Engineering decisions and remaining limitations

| Requirement | Decision supported by this study |
|---|---|
| Small, memory-resident workload | Pandas for simplicity and low latency |
| Larger native-write workload | Dask with appropriate worker memory; monitor input partition size |
| Most compact native layout | Spark in the tested configurations |
| Repeated local analytical scans | Consider DuckDB compaction based on measured query mix and rewrite cost |
| Reliable publication | Full-record quality checks and exact rewrite verification before staged publication |

The final application is configurable rather than hardcoded to one engine. The evidence supports Dask + DuckDB for the flagship configuration, not a universal recommendation. Main limitations are single-machine execution, synthetic ID-offset replication, unequal engine budgets, distinct input layouts, fixed regional skew, approximate memory sampling, repeated/warm-cache query timings, and limited repetition counts. Validation against an existing implementation is not independent certification of real-world billing accuracy. The original course reference shows small rounding differences; the project does not claim exact agreement with that external reference. The course period and schema are fixed. Publication assumes a single writer and local filesystem; abrupt termination can leave staged files.

Future work: size-aware input partitioning that preserves meter/building locality; profile and optimize validation without weakening checks; tune region-aware file sizes; and test diverse workloads, constrained resources and multi-node deployments. These are potential enhancements, not claimed results. The current package layout keeps reusable runtime utilities under `src` and benchmark orchestration under `benchmarks`.

For exact experiment selection and reproducibility, see [methodology](methodology.md) and [provenance](../evidence/provenance.json).
