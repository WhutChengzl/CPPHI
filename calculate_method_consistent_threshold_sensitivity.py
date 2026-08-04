from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "work" / "full_year_cpphi_results_existing.csv"
OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
THRESHOLDS = {
    0.03: 0.22816694291258377,
    0.05: 0.2605998112474699,
    0.07: 0.28932202672958895,
}
DT_H = 0.25


def segments(mask):
    padded = np.r_[False, np.asarray(mask, bool), False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start + 1 >= 4
    ]


def main():
    data = pd.read_csv(DATA_FILE)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values("time").reset_index(drop=True)
    active = (
        data["ws_hub"].ge(4.5)
        & data["p_hat_h"].ge(5)
        & data["power_mw"].ge(5)
    )

    rows, window_rows = [], []
    for quantile, threshold in THRESHOLDS.items():
        raw = segments(active & data["CPPHI"].lt(threshold))
        accepted = []
        for start, end in raw:
            sub = data.iloc[start : end + 1]
            if (sub["power_mw"] - sub["p_hat_h"]).mean() < 0:
                accepted.append((start, end))
        for window_id, (start, end) in enumerate(accepted, 1):
            sub = data.iloc[start : end + 1]
            window_rows.append(
                {
                    "quantile": quantile,
                    "threshold": threshold,
                    "window_id": window_id,
                    "start_time": sub["time"].iloc[0],
                    "end_time": sub["time"].iloc[-1],
                    "n_points": len(sub),
                    "duration_h": len(sub) * DT_H,
                    "mean_cpphi": sub["CPPHI"].mean(),
                    "mean_power_deviation_mw": (
                        sub["power_mw"] - sub["p_hat_h"]
                    ).mean(),
                    "energy_shortfall_proxy_mwh": sub[
                        "delta_e_proxy_mwh"
                    ].sum(),
                }
            )
        selected = [
            data.iloc[start : end + 1] for start, end in accepted
        ]
        rows.append(
            {
                "lower_tail_quantile": quantile,
                "cpphi_threshold": threshold,
                "n_windows": len(accepted),
                "total_duration_h": sum(len(sub) for sub in selected) * DT_H,
                "energy_shortfall_proxy_mwh": sum(
                    sub["delta_e_proxy_mwh"].sum() for sub in selected
                ),
                "accepted_samples": sum(len(sub) for sub in selected),
            }
        )
    pd.DataFrame(rows).to_csv(
        OUT / "cpphi_method_consistent_threshold_sensitivity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(window_rows).to_csv(
        OUT / "cpphi_method_consistent_threshold_sensitivity_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
