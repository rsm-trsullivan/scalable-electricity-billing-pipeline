"""Small, portable CSV analytical reports over the published Parquet layout."""
from pathlib import Path
import csv

from benchmarks.benchmark_duckdb_queries import QUERIES, parameters

REPORTS = {
    'q1_total': 'billing_summary.csv',
    'q2_region': 'regional_summary.csv',
    'q3_grouped': 'customer_segmentation.csv',
    'q4_high_usage': 'high_consumption.csv',
}


def write_reports(conn, parquet, destination, region, threshold, expected_bills):
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    counts = {}
    results = {}
    for name, sql in QUERIES.items():
        cursor = conn.execute(sql, parameters(name, {'path': str(parquet)}, region, threshold))
        columns = [col[0] for col in cursor.description]
        rows = cursor.fetchall()
        with (destination / REPORTS[name]).open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        counts[name] = len(rows)
        results[name] = sum(int(row[columns.index('bills')]) for row in rows)
    if results['q1_total'] != expected_bills or results['q3_grouped'] != expected_bills:
        raise AssertionError('Report totals do not cover expected bills')
    if not all(0 <= n <= expected_bills for n in results.values()):
        raise AssertionError('Invalid report bill counts')
    return dict(report_rows=counts, report_bill_counts=results, region=region,
                high_consumption_threshold_kwh=threshold)
