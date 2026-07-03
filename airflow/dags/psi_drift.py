"""
psi_drift.py — Population Stability Index drift calculation
CMP6230 | Bidhan K.C

PSI < 0.1  -> no significant drift
0.1-0.25   -> moderate drift
> 0.25     -> significant drift (retrain)
"""
import numpy as np
import pandas as pd

def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna().values
    cur = current.dropna().values
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    breakpoints = np.percentile(ref, np.linspace(0, 100, bins + 1))
    breakpoints[0] -= 1e-6
    breakpoints[-1] += 1e-6

    ref_counts, _ = np.histogram(ref, bins=breakpoints)
    cur_counts, _ = np.histogram(cur, bins=breakpoints)

    ref_pct = ref_counts / max(len(ref), 1)
    cur_pct = cur_counts / max(len(cur), 1)

    ref_pct = np.where(ref_pct == 0, 1e-4, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-4, cur_pct)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def psi_report(reference_df: pd.DataFrame, current_df: pd.DataFrame, columns: list) -> dict:
    result = {}
    for col in columns:
        if col in reference_df.columns and col in current_df.columns:
            result[col] = round(calculate_psi(reference_df[col], current_df[col]), 4)
    max_psi = max(result.values()) if result else 0.0
    if max_psi < 0.1:
        status = "no_drift"
    elif max_psi < 0.25:
        status = "moderate_drift"
    else:
        status = "significant_drift"
    return {"per_feature_psi": result, "max_psi": max_psi, "status": status}
