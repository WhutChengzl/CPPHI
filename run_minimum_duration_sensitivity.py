"""Minimum-duration sensitivity under the corrected unified CPPHI protocol."""

from pathlib import Path

import numpy as np
import pandas as pd

from supplement_experiments import (
    DT_H,
    LOWER_Q,
    active_mask,
    reconstruct_reference_mask,
    segments_to_mask,
    true_segments,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE
DATA = ROOT / "work" / "full_year_cpphi_results_existing.csv"
OUT = ROOT / "outputs"

OUT.mkdir(parents=True, exist_ok=True)


def screened_segments(data, threshold, minimum_points):
    score = data["CPPHI"].to_numpy()
    initial = true_segments(
        active_mask(data) & (score < threshold), minimum_points=minimum_points
    )
    return [
        (start, end)
        for start, end in initial
        if (
            data.iloc[start : end + 1]["power_mw"]
            - data.iloc[start : end + 1]["p_hat_h"]
        ).mean()
        < 0
    ]


def event_retention(reference_segments, candidate_mask):
    return np.mean([
        candidate_mask[start : end + 1].any()
        for start, end in reference_segments
    ])


def main():
    data = pd.read_csv(DATA)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values("time").reset_index(drop=True)
    data["_sample_id"] = np.arange(len(data), dtype=np.int64)

    reference_mask, _ = reconstruct_reference_mask(data)
    reference_active = reference_mask & active_mask(data)
    threshold = float(data.loc[reference_active, "CPPHI"].quantile(LOWER_Q))

    baseline_segments = screened_segments(data, threshold, minimum_points=4)
    baseline_mask = segments_to_mask(len(data), baseline_segments)

    rows = []
    for duration_h in (0.5, 1.0, 1.5, 2.0):
        minimum_points = int(round(duration_h / DT_H))
        segments = screened_segments(data, threshold, minimum_points)
        mask = segments_to_mask(len(data), segments)
        intersection = int((mask & baseline_mask).sum())
        union = int((mask | baseline_mask).sum())
        rows.append({
            "minimum_duration_h": duration_h,
            "minimum_points": minimum_points,
            "cpphi_threshold": threshold,
            "n_windows": len(segments),
            "screened_samples": int(mask.sum()),
            "duration_h": float(mask.sum() * DT_H),
            "shortfall_proxy_mwh": float(data.loc[mask, "delta_e_proxy_mwh"].sum()),
            "pointwise_jaccard_vs_1h": intersection / union if union else np.nan,
            "baseline_event_retention": event_retention(baseline_segments, mask),
        })

    out = pd.DataFrame(rows)
    out.to_csv(
        OUT / "cpphi_minimum_duration_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
