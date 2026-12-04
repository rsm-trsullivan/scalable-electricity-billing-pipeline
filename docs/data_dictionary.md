# Billing dataset and output dictionary

This project implements the schema and billing rules from the DSC 204 electricity billing exercise. The period is fixed to September 2026. The original data must be obtained through an authorized source; generated replicas are not independent observations of customers.

## Source layout

```text
NY_Electricity_Billing_Dataset/
  data/
    buildings.csv.gz
    spaces.csv.gz
    accounts.csv.gz
    meters.csv.gz
    meter_readings.csv.gz
    tariffs.csv.gz
    ledger.csv.gz
    regions.csv.gz
  partitioned_by_region/
    spaces/region_id=1.csv.gz ...
    accounts/region_id=1.csv.gz ...
    meter_readings/region_id=1.csv.gz ...
    ledger/region_id=1.csv.gz ...
```

Generated workloads use the same layout plus `manifest.json`. Original course reference outputs may be required by the original integration tests; they are not copied to generated datasets or used by the integrated CLI's validation. This is a logical field guide rather than a replacement for the course's full schema specification.

| Input table | Original rows | Logical role |
|---|---:|---|
| Buildings | 12,000 | Building ID, region, master-meter relationship |
| Spaces | 231,891 | Space/building IDs, occupancy, customer class, floor area, individual-meter indicator |
| Accounts | 222,613 | Account-to-space/building/region mapping and account status |
| Meters | 200,717 | Meter ID, building and optional space association, master/space type |
| Meter readings | 401,434 | Meter ID, timestamp, cumulative kWh reading and region |
| Ledger | 102,337 | Event ID, account, applied billing period, event type and amount |
| Tariffs | 20 | Tariff ID, region/class, effective dates, base charge, three usage rates and tier thresholds |
| Regions | 10 | Shared region identifiers |
| **Total** | **1,171,022** | |

The generator repeats all except tariffs and regions. A replica's ID offset is the original key range width times the replica index. Foreign keys receive the same offset as the corresponding primary-key namespace. Blank meter space IDs remain blank; region and tariff IDs remain shared. All readings for a meter stay together in the regional layout. The manifest identifies scale, key strides and expected counts.

## Bill output: one record per active account

| Field | Meaning |
|---|---|
| `billing_period` | Billing month (`2026-09`) |
| `account_id` | Unique customer account key for this billing period |
| `space_id` | Space associated with the account |
| `building_id` | Parent building key |
| `region_id` | Region key; Hive partition directory in Parquet |
| `customer_class` | Customer tariff class (commercial or residential) |
| `consumption_source` | `INDIVIDUAL_METER` or `AREA_ALLOCATION` |
| `consumption_kwh` | Calculated usage in kWh, rounded to three decimals in the output |
| `tariff_id` | Applicable tariff key |
| `current_charge` | Base charge plus progressive tier charges, rounded to cents |
| `prior_unpaid_balance` | Unpaid balance from applied ledger events |
| `advance_payment` | Advance payment amount, subtracted from the bill |
| `overcharge_credit` | Credit amount, subtracted from the bill |
| `other_adjustment` | Other debits minus other credits |
| `amount_due` | Current charge plus prior balance minus advance payments and overcharge credits plus other adjustment, rounded to cents |

For individually metered occupied spaces, consumption is the difference between the first and last cumulative readings for the space meter. For occupied unmetered spaces, the master-meter residual after subtracting occupied metered usage is allocated proportionally by unmetered floor area within the building. Tariff selection uses region, customer class and the billing date. Ledger events are aggregated at account level. The code is the authoritative implementation of edge-case and rounding behavior.

## Analytical reports

| File | Rows at the 20x flagship run | Description |
|---|---:|---|
| `billing_summary.csv` | 1 | Overall bill count and total amount due |
| `regional_summary.csv` | 1 | Selected region's bill count, consumption and amount due; default region 3 |
| `customer_segmentation.csv` | 20 | Counts, consumption and amount due by region and class |
| `high_consumption.csv` | 1 | Count and total consumption of bills above the configured usage threshold; default 1,000 kWh |

Report amounts are billed obligations, not cash receipts or realized revenue. The 20x values reflect synthetic replicas and should not be interpreted as utility market totals.

## Audit outputs

- `validation.json`: expected and actual bills, reference provenance, full-record validation status, and (when compacted) per-region missing/extra row counts.
- `run_metadata.json`: workload and engine parameters, software versions, stage timings, compute/write memory samples, source/final storage inventory, report counts and elapsed time before publication.

The curated audit copies in `evidence/pipeline_run/` remove local paths. Review any newly generated metadata before sharing publicly.
