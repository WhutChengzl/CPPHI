from __future__ import annotations

# Reproducible supplement analysis and publication-figure generator.

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "outputs"
FULL_FILE = WORK / "full_year_cpphi_results_existing.csv"

OUT.mkdir(parents=True, exist_ok=True)

DT_H = 0.25
MIN_POINTS = 4
LOWER_Q = 0.05
EPS = 1e-9
RANDOM_SEED = 20260729


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "neutral": "#B8B8B8",
    "blue": "#4C72B0",
    "orange": "#DD8452",
    "green": "#55A868",
    "purple": "#8172B2",
    "red": "#C44E52",
    "dark": "#333333",
}


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")


def true_segments(mask: np.ndarray, minimum_points: int = 1):
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if end - start + 1 >= minimum_points
    ]


def segments_to_mask(n: int, segments) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for start, end in segments:
        mask[start : end + 1] = True
    return mask


def active_mask(data: pd.DataFrame) -> np.ndarray:
    return (
        data["ws_hub"].ge(4.5)
        & data["p_hat_h"].ge(5.0)
        & data["power_mw"].ge(5.0)
    ).to_numpy()


def reconstruct_reference_mask(data: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Reconstruct the exact stage-1 and 85% residual-refined reference set."""
    context = [
        "ws_hub",
        "rho",
        "alpha",
        "abs_alpha",
        "veer_70_10",
        "abs_veer",
        "wd_hub_sin",
        "wd_hub_cos",
        "ti_star",
        "ws_diff_70_10",
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
    ]
    stage1_mask = (
        data["ws_hub"].between(4.0, 18.0)
        & data["power_mw"].gt(0.1)
        & data["rho"].between(data["rho"].quantile(0.01), data["rho"].quantile(0.99))
        & data["alpha"].between(
            data["alpha"].quantile(0.01), data["alpha"].quantile(0.99)
        )
        & data["veer_70_10"].between(-45.0, 45.0)
        & data["c_star"].notna()
    ).to_numpy()
    stage1 = data.loc[stage1_mask].copy()
    X = stage1[context].replace([np.inf, -np.inf], np.nan)
    fill = X.median().fillna(0.0)
    X = X.fillna(fill)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_depth=6,
        max_iter=100,
        min_samples_leaf=50,
        random_state=42,
    )
    model.fit(X, stage1["power_mw"])
    pred = model.predict(X)
    resid_norm = np.abs(stage1["power_mw"].to_numpy() - pred) / (
        np.abs(pred) + 1e-6
    )
    refinement_cutoff = float(np.quantile(resid_norm, 0.85))
    reference_ids = stage1.loc[resid_norm <= refinement_cutoff, "_sample_id"]
    reference_mask = data["_sample_id"].isin(reference_ids).to_numpy()
    audit = {
        "n_total": int(len(data)),
        "n_stage1": int(stage1_mask.sum()),
        "n_reference": int(reference_mask.sum()),
        "refinement_cutoff": refinement_cutoff,
    }
    return reference_mask, audit


def candidate_segments(
    data: pd.DataFrame, score: np.ndarray, threshold: float
) -> tuple[list[tuple[int, int]], np.ndarray]:
    active = active_mask(data)
    segments = true_segments(active & (score < threshold), MIN_POINTS)
    segments = [
        (start, end)
        for start, end in segments
        if (
            data.iloc[start : end + 1]["power_mw"]
            - data.iloc[start : end + 1]["p_hat_h"]
        ).mean()
        < 0
    ]
    return segments, segments_to_mask(len(data), segments)


def hedges_g(normal: np.ndarray, low: np.ndarray) -> float:
    normal = np.asarray(normal, dtype=float)
    low = np.asarray(low, dtype=float)
    normal = normal[np.isfinite(normal)]
    low = low[np.isfinite(low)]
    n1, n2 = len(normal), len(low)
    if n1 < 2 or n2 < 2:
        return np.nan
    pooled = np.sqrt(
        ((n1 - 1) * np.var(normal, ddof=1) + (n2 - 1) * np.var(low, ddof=1))
        / (n1 + n2 - 2)
    )
    d = (np.mean(normal) - np.mean(low)) / (pooled + EPS)
    correction = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return float(d * correction)


def event_retention(reference_segments, candidate_mask: np.ndarray) -> float:
    if not reference_segments:
        return np.nan
    retained = sum(candidate_mask[start : end + 1].any() for start, end in reference_segments)
    return retained / len(reference_segments)


def summarize_method(
    data: pd.DataFrame,
    label: str,
    score: np.ndarray,
    reference_active: np.ndarray,
    cpphi_segments,
    cpphi_mask: np.ndarray,
) -> tuple[dict, np.ndarray, list]:
    threshold = float(np.quantile(score[reference_active], LOWER_Q))
    segments, mask = candidate_segments(data, score, threshold)
    active = active_mask(data)
    normal = active & ~mask
    intersection = int((mask & cpphi_mask).sum())
    union = int((mask | cpphi_mask).sum())
    shortfall = float(data.loc[mask, "delta_e_proxy_mwh"].sum())
    return (
        {
            "method": label,
            "reference_quantile": LOWER_Q,
            "threshold": threshold,
            "n_windows": len(segments),
            "duration_h": float(mask.sum() * DT_H),
            "screened_samples": int(mask.sum()),
            "screened_active_share_pct": float(mask.sum() / active.sum() * 100),
            "mean_power_deviation_mw": float(
                (data.loc[mask, "power_mw"] - data.loc[mask, "p_hat_h"]).mean()
            ),
            "energy_shortfall_proxy_mwh": shortfall,
            "mean_shortfall_rate_mw": float(data.loc[mask, "delta_p_proxy"].mean()),
            "separation_hedges_g": hedges_g(score[normal], score[mask]),
            "point_jaccard_vs_cpphi": intersection / union if union else np.nan,
            "cpphi_event_retention": event_retention(cpphi_segments, mask),
        },
        mask,
        segments,
    )


def unified_comparison(data: pd.DataFrame, reference_mask: np.ndarray):
    reference_active = reference_mask & active_mask(data)
    scores = {
        "HI_B": data["HI_B"].to_numpy(),
        "HI_E": data["HI_E"].to_numpy(),
        "HI_I": data["HI_I"].to_numpy(),
        "Without HI_I": (
            (0.55 * data["HI_B"] + 0.30 * data["HI_E"]) / 0.85
        ).to_numpy(),
        "Without HI_E": (
            (0.55 * data["HI_B"] + 0.15 * data["HI_I"]) / 0.70
        ).to_numpy(),
        "Without HI_B": (
            (0.30 * data["HI_E"] + 0.15 * data["HI_I"]) / 0.45
        ).to_numpy(),
        "Full CPPHI": data["CPPHI"].to_numpy(),
    }

    # Multivariate unsupervised comparator trained only on refined reference data.
    iso_features = data[["HI_B", "HI_E", "HI_I"]].replace(
        [np.inf, -np.inf], np.nan
    )
    fill = iso_features.loc[reference_active].median().fillna(0.5)
    iso_features = iso_features.fillna(fill)
    iso = IsolationForest(
        n_estimators=500,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    iso.fit(iso_features.loc[reference_active])
    # Higher score_samples means more normal, matching the health-score direction.
    scores["Isolation Forest"] = iso.score_samples(iso_features)

    full_threshold = float(np.quantile(scores["Full CPPHI"][reference_active], LOWER_Q))
    cpphi_segments, cpphi_mask = candidate_segments(
        data, scores["Full CPPHI"], full_threshold
    )
    rows, masks = [], {}
    for label, score in scores.items():
        row, mask, _ = summarize_method(
            data,
            label,
            np.asarray(score),
            reference_active,
            cpphi_segments,
            cpphi_mask,
        )
        rows.append(row)
        masks[label] = mask
    result = pd.DataFrame(rows)
    return result, masks, cpphi_segments, cpphi_mask, reference_active


def reference_contamination_audit(
    data: pd.DataFrame,
    reference_mask: np.ndarray,
    reference_active: np.ndarray,
    cpphi_segments,
    cpphi_mask: np.ndarray,
) -> pd.DataFrame:
    active = active_mask(data)
    threshold = float(data.loc[reference_active, "CPPHI"].quantile(LOWER_Q))
    ref_below = reference_active & data["CPPHI"].lt(threshold).to_numpy()
    rows = [
        ("All prepared samples", int(len(data)), 100.0),
        (
            "Stage-2 refined reference",
            int(reference_mask.sum()),
            reference_mask.mean() * 100,
        ),
        (
            "Active refined reference",
            int(reference_active.sum()),
            reference_active.sum() / active.sum() * 100,
        ),
        (
            "Active reference below calibrated threshold",
            int(ref_below.sum()),
            ref_below.sum() / reference_active.sum() * 100,
        ),
        (
            "Reference samples inside accepted CPPHI windows",
            int((reference_mask & cpphi_mask).sum()),
            (reference_mask & cpphi_mask).sum() / max(reference_mask.sum(), 1) * 100,
        ),
        (
            "Accepted CPPHI samples originating from reference set",
            int((reference_mask & cpphi_mask).sum()),
            (reference_mask & cpphi_mask).sum() / max(cpphi_mask.sum(), 1) * 100,
        ),
    ]
    out = pd.DataFrame(rows, columns=["audit_item", "n_samples", "percentage"])
    out["cpphi_threshold"] = threshold
    out["n_cpphi_windows"] = len(cpphi_segments)
    return out


def circular_moving_block_indices(n: int, block: int, rng: np.random.Generator):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.concatenate([(np.arange(block) + start) % n for start in starts])
    return idx[:n]


def block_bootstrap(
    data: pd.DataFrame, cpphi_mask: np.ndarray, block_days=7, n_boot=2000
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = (
        pd.DataFrame(
            {
                "date": data["time"].dt.floor("D"),
                "duration_h": cpphi_mask.astype(float) * DT_H,
                "shortfall_mwh": np.where(
                    cpphi_mask, data["delta_e_proxy_mwh"].to_numpy(), 0.0
                ),
                "window_start": (
                    cpphi_mask & ~np.r_[False, cpphi_mask[:-1]]
                ).astype(int),
            }
        )
        .groupby("date", as_index=False)
        .agg(
            duration_h=("duration_h", "sum"),
            shortfall_mwh=("shortfall_mwh", "sum"),
            n_windows=("window_start", "sum"),
        )
    )
    rng = np.random.default_rng(RANDOM_SEED)
    records = []
    for rep in range(n_boot):
        idx = circular_moving_block_indices(len(daily), block_days, rng)
        sample = daily.iloc[idx]
        records.append(
            {
                "replicate": rep + 1,
                "n_windows": int(sample["n_windows"].sum()),
                "duration_h": float(sample["duration_h"].sum()),
                "shortfall_mwh": float(sample["shortfall_mwh"].sum()),
            }
        )
    reps = pd.DataFrame(records)
    observed = {
        "n_windows": float(daily["n_windows"].sum()),
        "duration_h": float(daily["duration_h"].sum()),
        "shortfall_mwh": float(daily["shortfall_mwh"].sum()),
    }
    summary = []
    for metric, value in observed.items():
        summary.append(
            {
                "metric": metric,
                "observed": value,
                "bootstrap_mean": float(reps[metric].mean()),
                "ci_2_5": float(reps[metric].quantile(0.025)),
                "ci_97_5": float(reps[metric].quantile(0.975)),
                "block_days": block_days,
                "n_bootstrap": n_boot,
                "scope": "sampling uncertainty conditional on fixed model and threshold",
            }
        )
    return pd.DataFrame(summary), reps


def plot_unified_comparison(result: pd.DataFrame) -> None:
    order = [
        "HI_B",
        "HI_E",
        "HI_I",
        "Without HI_I",
        "Without HI_E",
        "Without HI_B",
        "Isolation Forest",
        "Full CPPHI",
    ]
    d = result.set_index("method").loc[order].reset_index()
    x = np.arange(len(d))
    colors = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        "#8FB1CE",
        "#9BC18C",
        "#C6A6D8",
        COLORS["neutral"],
        COLORS["red"],
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    panels = [
        ("n_windows", "Detected windows"),
        ("duration_h", "Screened duration (h)"),
        ("separation_hedges_g", "Separation (Hedges' $g$)"),
        ("point_jaccard_vs_cpphi", "Point Jaccard vs full CPPHI"),
    ]
    short = [
        r"$HI_B$",
        r"$HI_E$",
        r"$HI_I$",
        r"$-HI_I$",
        r"$-HI_E$",
        r"$-HI_B$",
        "IF",
        "Full",
    ]
    for panel, (ax, (col, ylabel)) in enumerate(zip(axes.flat, panels)):
        bars = ax.bar(x, d[col], color=colors, width=0.68, edgecolor="white")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, short, rotation=25, ha="right")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(97 + panel)})", loc="left", fontweight="bold")
        if col == "point_jaccard_vs_cpphi":
            ax.set_ylim(0, 1.08)
        for bar, value in zip(bars, d[col]):
            if np.isfinite(value):
                fmt = f"{value:.2f}" if not float(value).is_integer() else f"{value:.0f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                )
    fig.suptitle(
        "Unified-protocol comparison of CPPHI components and ablations",
        y=1.01,
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, "Fig_CPPHI_unified_protocol_comparison")
    plt.close(fig)


def plot_bootstrap(summary: pd.DataFrame, reps: pd.DataFrame) -> None:
    metrics = [
        ("n_windows", "Number of windows"),
        ("duration_h", "Duration (h)"),
        ("shortfall_mwh", "Shortfall proxy (MWh)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    for panel, (ax, (metric, xlabel)) in enumerate(zip(axes, metrics)):
        ax.hist(
            reps[metric],
            bins=35,
            color=COLORS["blue"],
            alpha=0.80,
            edgecolor="white",
        )
        row = summary.loc[summary["metric"] == metric].iloc[0]
        ax.axvline(row["observed"], color=COLORS["red"], lw=1.4, label="Observed")
        ax.axvspan(
            row["ci_2_5"],
            row["ci_97_5"],
            color=COLORS["orange"],
            alpha=0.18,
            label="95% block-bootstrap CI",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Replicates" if panel == 0 else "")
        ax.set_title(f"({chr(97 + panel)})", loc="left", fontweight="bold")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(
        "Seven-day circular block-bootstrap uncertainty",
        y=1.02,
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, "Fig_CPPHI_block_bootstrap_uncertainty")
    plt.close(fig)


def main():
    if not FULL_FILE.exists():
        raise FileNotFoundError(
            f"Method-consistent full-year result is missing: {FULL_FILE}"
        )
    data = pd.read_csv(FULL_FILE)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values("time").reset_index(drop=True)
    if "_sample_id" not in data:
        # The prepared 2019 result retains every chronologically sorted raw row.
        # Recreate the permanent identity only after asserting unique time/order.
        if data["time"].duplicated().any() or not data["time"].is_monotonic_increasing:
            raise KeyError(
                "Cannot safely reconstruct _sample_id from a non-unique or unsorted result."
            )
        data["_sample_id"] = np.arange(len(data), dtype=np.int64)

    reference_mask, base_audit = reconstruct_reference_mask(data)
    comparison, masks, cpphi_segments, cpphi_mask, reference_active = (
        unified_comparison(data, reference_mask)
    )
    comparison.to_csv(
        OUT / "cpphi_unified_protocol_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    contamination = reference_contamination_audit(
        data,
        reference_mask,
        reference_active,
        cpphi_segments,
        cpphi_mask,
    )
    contamination.to_csv(
        OUT / "cpphi_reference_set_contamination_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    bootstrap_summary, bootstrap_reps = block_bootstrap(data, cpphi_mask)
    bootstrap_summary.to_csv(
        OUT / "cpphi_block_bootstrap_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bootstrap_reps.to_csv(
        OUT / "cpphi_block_bootstrap_replicates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    source_data = pd.DataFrame(
        {
            "time": data["time"],
            "cpphi_window": cpphi_mask.astype(int),
            "delta_e_proxy_mwh": data["delta_e_proxy_mwh"],
            "reference_sample": reference_mask.astype(int),
            "active_reference_sample": reference_active.astype(int),
        }
    )
    source_data.to_csv(
        OUT / "SourceData_CPPHI_supplement_experiments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with open(OUT / "cpphi_supplement_experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **base_audit,
                "lower_tail_quantile": LOWER_Q,
                "minimum_points": MIN_POINTS,
                "sample_interval_h": DT_H,
                "bootstrap_block_days": 7,
                "bootstrap_replicates": 2000,
                "random_seed": RANDOM_SEED,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    plot_unified_comparison(comparison)
    plot_bootstrap(bootstrap_summary, bootstrap_reps)

    print("\nUnified-protocol comparison")
    print(comparison.to_string(index=False))
    print("\nReference-set contamination audit")
    print(contamination.to_string(index=False))
    print("\nBlock-bootstrap summary")
    print(bootstrap_summary.to_string(index=False))


if __name__ == "__main__":
    main()
