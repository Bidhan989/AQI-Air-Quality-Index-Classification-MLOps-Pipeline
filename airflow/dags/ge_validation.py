"""
ge_validation.py — Great Expectations data validation for AQI pipeline
CMP6230 | Bidhan K.C

Runs a suite of expectations against the raw dataset and saves an HTML
Data Docs report to /app/monitoring/reports/ge_report_<timestamp>.html
"""
from __future__ import annotations
import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REPORTS_DIR = os.environ.get("REPORTS_DIR", "/app/monitoring/reports")


def run_ge_validation(data_path: str) -> dict:
    import great_expectations as gx
    from great_expectations.data_context import EphemeralDataContext
    from great_expectations.data_context.types.base import (
        DataContextConfig,
        InMemoryStoreBackendDefaults,
    )

    Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)

    context = gx.get_context(
        context_root_dir=None,
        cloud_mode=False,
        project_config=DataContextConfig(
            store_backend_defaults=InMemoryStoreBackendDefaults()
        ),
    )

    df = pd.read_csv(data_path)

    datasource = context.sources.add_pandas("aqi_datasource")
    asset = datasource.add_dataframe_asset("aqi_asset")
    batch_request = asset.build_batch_request(dataframe=df)

    suite_name = "aqi_data_quality_suite"
    suite = context.add_or_update_expectation_suite(suite_name)
    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite=suite,
    )

    # ── 1. Required columns must exist (CRITICAL) ───────────────────────────
    required_cols = [
        "Country", "City", "AQI Value", "AQI Category",
        "CO AQI Value", "Ozone AQI Value", "NO2 AQI Value", "PM2.5 AQI Value",
    ]
    for col in required_cols:
        validator.expect_column_to_exist(col)

    # ── 2. Nulls allowed in Country/City (pipeline drops them downstream)
    #        but we check the null % stays below 50% ─────────────────────────
    for col in ["Country", "City"]:
        validator.expect_column_values_to_not_be_null(col, mostly=0.5)

    # ── 3. AQI Category must not be null ────────────────────────────────────
    validator.expect_column_values_to_not_be_null("AQI Category")

    # ── 4. AQI numeric columns must be non-negative ─────────────────────────
    for col in ["AQI Value", "CO AQI Value", "Ozone AQI Value",
                "NO2 AQI Value", "PM2.5 AQI Value"]:
        validator.expect_column_values_to_not_be_null(col)
        validator.expect_column_values_to_be_between(col, min_value=0)

    # ── 5. AQI Value reasonable upper bound ─────────────────────────────────
    validator.expect_column_values_to_be_between("AQI Value", min_value=0, max_value=2000)

    # ── 6. AQI Category must be one of known values ──────────────────────────
    validator.expect_column_values_to_be_in_set(
        "AQI Category",
        ["Good", "Moderate", "Unhealthy for Sensitive Groups",
         "Unhealthy", "Very Unhealthy", "Hazardous"],
    )

    # ── 7. Dataset must not be empty ─────────────────────────────────────────
    validator.expect_table_row_count_to_be_between(min_value=100)

    # ── 8. Column count sanity check ─────────────────────────────────────────
    validator.expect_table_column_count_to_be_between(min_value=8)

    # ── 9. Country column — reasonable string lengths ────────────────────────
    validator.expect_column_value_lengths_to_be_between("Country", min_value=2, max_value=80, mostly=0.95)

    validation_result = validator.validate()

    results = validation_result["results"]
    evaluated = len(results)
    failed_expectations = [
        r["expectation_config"]["expectation_type"]
        + f"({r['expectation_config']['kwargs']})"
        for r in results
        if not r["success"]
    ]
    passed = evaluated - len(failed_expectations)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_path = f"{REPORTS_DIR}/ge_report_{ts}.html"
    _write_html_report(
        report_path=report_path,
        ts=ts,
        results=results,
        passed=passed,
        failed=len(failed_expectations),
        overall_success=bool(validation_result["success"]),
    )
    log.info("GE HTML report saved to %s", report_path)

    summary = {
        "success": bool(validation_result["success"]),
        "evaluated": evaluated,
        "passed": passed,
        "failed": len(failed_expectations),
        "failed_expectations": failed_expectations,
        "report_path": report_path,
    }
    log.info("GE validation complete: %s", summary)
    return summary


def _write_html_report(report_path, ts, results, passed, failed, overall_success):
    status_color = "#d4edda" if overall_success else "#f8d7da"
    status_label = "PASSED ✓" if overall_success else "FAILED ✗"

    rows = ""
    for r in results:
        exp_type = r["expectation_config"]["expectation_type"]
        kwargs   = r["expectation_config"]["kwargs"]
        col      = kwargs.get("column", "table-level")
        success  = r["success"]
        icon     = "✓" if success else "✗"
        color    = "green" if success else "red"
        rows += (
            f"<tr>"
            f"<td>{col}</td>"
            f"<td>{exp_type}</td>"
            f"<td style='color:{color};font-weight:bold'>{icon}</td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html>
<head>
  <title>Great Expectations — AQI Data Quality Report {ts}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f8ff; }}
    h1   {{ color: #1F3864; }}
    .summary {{ padding: 15px; border-radius: 6px; font-size: 17px;
                background: {status_color}; margin-bottom: 20px; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 800px; }}
    th, td {{ border: 1px solid #ccc; padding: 10px; text-align: left; }}
    th {{ background: #2E75B6; color: white; }}
    tr:nth-child(even) {{ background: #eef3fb; }}
  </style>
</head>
<body>
  <h1>Great Expectations — AQI Data Quality Report</h1>
  <p>Generated: {datetime.utcnow().isoformat()} UTC</p>
  <div class="summary">
    <b>Overall Status:</b> {status_label} &nbsp;|&nbsp;
    <b>Passed:</b> {passed} &nbsp;|&nbsp;
    <b>Failed:</b> {failed}
  </div>
  <table>
    <tr><th>Column / Scope</th><th>Expectation</th><th>Result</th></tr>
    {rows}
  </table>
  <p style="margin-top:20px;color:#666;font-size:13px;">
    Powered by Great Expectations | CMP6230 Bidhan K.C
  </p>
</body>
</html>"""

    with open(report_path, "w") as f:
        f.write(html)
