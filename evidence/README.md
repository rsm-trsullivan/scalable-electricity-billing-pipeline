# Experimental evidence

[Back to project overview](../README.md) · [Benchmark methodology](../docs/methodology.md)

These files are the saved results behind the charts and performance claims. You do not need the original billing dataset to read them or recreate the publication figures.

## Start here

| Question | File |
| --- | --- |
| How fast is each processing engine at different data sizes? | [Selected native-write results](benchmarks/parquet_selected.csv) |
| How much faster is parallel processing with more workers? | [Strong-scaling results](benchmarks/strong_scaling_selected.csv) |
| How does file organization affect SQL performance? | [Compaction comparison](benchmarks/compaction/comparison.csv) |
| What did the complete 20x application actually do? | [Execution metadata](pipeline_run/run_metadata.json) |
| Did the output pass validation? | [Validation record](pipeline_run/validation.json) |
| Where did these measurements come from? | [Experiment provenance](provenance.json) |

## How the evidence is organized

- `benchmarks/` contains individual repetitions, summary statistics, settings and outcome records. It also preserves failed configurations and follow-up experiments.
- `execution_plans/` contains DuckDB execution plans showing how queries read files and process data. These are useful for understanding why a query became faster.
- `pipeline_run/` contains the audit records from the single flagship 20x integrated run.

## How to interpret the numbers

- **Scale:** 20x means the original course records were replicated twenty times with adjusted identifiers. It is not a new independent customer population.
- **Median runtime:** the middle measured duration across repeated runs. Native-write benchmarks measure input reading, billing computation and file writing, not the complete application.
- **Peak RSS:** an approximate sampled sum of resident memory across the driver and its child processes; it may count shared memory more than once and miss brief spikes.
- **Compaction:** rewriting many small Parquet files into fewer files. The 49.4% query improvement is the reduction in the sum of four query medians at 10x, not a guarantee for every query or workload.

The 5x Pandas selected result comes from a documented repeat experiment. The 20x Dask selected result uses 2 GiB per worker, after a 1 GiB configuration failed. Original observations remain in the evidence, including the failed 20x smoke test. The full 27.78-second application run is a single measurement before publication, separate from the repeated benchmark medians.

See the [technical case study](../docs/technical_case_study.md) for interpretation and the [methodology](../docs/methodology.md) for exact settings and reproduction commands.
