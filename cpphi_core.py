"""Core CPPHI implementation for wind-farm SCADA performance screening.

This module keeps the paper-aligned calculation path in a compact form:
feature engineering, healthy-reference construction, three health indices,
weighted CPPHI, and continuous low-performance window identification.
It does not read a file on import or create figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

EPS = 1e-6
DT_HOURS = 0.25
WINDOW = 4
CONTEXT_FEATURES = [
    "ws_hub", "rho", "alpha", "abs_alpha", "veer_70_10", "abs_veer",
    "wd_hub_sin", "wd_hub_cos", "ti_star", "ws_diff_70_10",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
RESIDUAL_FEATURES = [
    *CONTEXT_FEATURES, "veer_70_50", "veer_50_30", "veer_30_10",
    "ws_diff_70_50", "ws_diff_50_30", "ws_diff_30_10",
    "alpha_x_ti", "veer_x_ti", "alpha_x_ws", "veer_x_ws",
    "inflow_score", "ws_bin", "p_hat_h", "c_hat_h",
]

RENAME_MAP = {
    "时间": "time", "轮毂高度风速(m/s)": "ws_hub", "轮毂高度风向(°)": "wd_hub",
    "测风塔10m风速(m/s)": "ws_10", "测风塔30m风速(m/s)": "ws_30",
    "测风塔50m风速(m/s)": "ws_50", "测风塔70m风速(m/s)": "ws_70",
    "测风塔10m风向(°)": "wd_10", "测风塔30m风向(°)": "wd_30",
    "测风塔50m风向(°)": "wd_50", "测风塔70m风向(°)": "wd_70",
    "温度(°)": "temp_c", "气压(hPa)": "pressure_hpa", "湿度(%)": "rh",
    "实际发电功率（mw）": "power_mw", "实际发电功率(mw)": "power_mw",
    "实际发电功率（MW）": "power_mw", "实际发电功率(MW)": "power_mw",
}


def load_scada(path: str) -> pd.DataFrame:
    """Load a CSV using UTF-8 and fall back to GBK for legacy exports."""
    try:
        frame = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        frame = pd.read_csv(path, encoding="gbk")
    return frame.rename(columns=RENAME_MAP)


def _angle_diff(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a - b + 180.0) % 360.0 - 180.0


def _air_density(temp_c: pd.Series, pressure_hpa: pd.Series) -> pd.Series:
    return pressure_hpa * 100.0 / (287.05 * (temp_c + 273.15))


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the environmental, temporal and inflow features used by CPPHI."""
    df = frame.copy()
    required = {"time", "ws_hub", "wd_hub", "ws_10", "ws_30", "ws_50", "ws_70",
                "wd_10", "wd_30", "wd_50", "wd_70", "temp_c", "pressure_hpa", "power_mw"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required SCADA columns: {missing}")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df["quarter"] = df["time"].dt.quarter
    hour = df["time"].dt.hour
    doy = df["time"].dt.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    df["doy_sin"], df["doy_cos"] = np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365)
    df["rho"] = _air_density(df["temp_c"], df["pressure_hpa"])
    z = np.array([10., 30., 50., 70.])
    speeds = df[["ws_10", "ws_30", "ws_50", "ws_70"]].to_numpy(float)
    alpha = np.full(len(df), np.nan)
    for i, row in enumerate(speeds):
        mask = row > 0.1
        if mask.sum() >= 2:
            alpha[i] = np.polyfit(np.log(z[mask]), np.log(row[mask]), 1)[0]
    alpha_series = pd.Series(alpha, index=df.index)
    df["alpha"] = alpha_series.clip(alpha_series.quantile(.01), alpha_series.quantile(.99)).rolling(WINDOW, min_periods=1).median()
    df["veer_70_10"] = _angle_diff(df["wd_70"], df["wd_10"]).clip(-60, 60).rolling(WINDOW, min_periods=1).median()
    df["veer_70_50"] = _angle_diff(df["wd_70"], df["wd_50"]).clip(-60, 60).rolling(WINDOW, min_periods=1).median()
    df["veer_50_30"] = _angle_diff(df["wd_50"], df["wd_30"]).clip(-60, 60).rolling(WINDOW, min_periods=1).median()
    df["veer_30_10"] = _angle_diff(df["wd_30"], df["wd_10"]).clip(-60, 60).rolling(WINDOW, min_periods=1).median()
    radians = np.deg2rad(df["wd_hub"] % 360)
    df["wd_hub_sin"], df["wd_hub_cos"] = np.sin(radians), np.cos(radians)
    df["abs_alpha"], df["abs_veer"] = df["alpha"].abs(), df["veer_70_10"].abs()
    mean_ws = df["ws_hub"].rolling(WINDOW, min_periods=1).mean()
    df["ti_star"] = df["ws_hub"].rolling(WINDOW, min_periods=1).std().fillna(0) / (mean_ws + EPS)
    for hi, lo, name in [("ws_70", "ws_10", "ws_diff_70_10"), ("ws_70", "ws_50", "ws_diff_70_50"),
                         ("ws_50", "ws_30", "ws_diff_50_30"), ("ws_30", "ws_10", "ws_diff_30_10")]:
        df[name] = df[hi] - df[lo]
    df["alpha_x_ti"] = df["abs_alpha"] * df["ti_star"]
    df["veer_x_ti"] = df["abs_veer"] * df["ti_star"]
    df["alpha_x_ws"] = df["abs_alpha"] * df["ws_hub"]
    df["veer_x_ws"] = df["abs_veer"] * df["ws_hub"]
    df["inflow_score"] = 1.5*df["abs_alpha"] + .04*df["abs_veer"] + 2.5*df["ti_star"] + .5*df["ws_diff_70_10"].abs()
    df["c_star"] = df["power_mw"] / (df["rho"] * df["ws_hub"].clip(lower=0).pow(3) + EPS)
    df.loc[df["ws_hub"] < 4, "c_star"] = np.nan
    df["ws_bin"] = pd.cut(df["ws_hub"], [0, 4, 6, 8, 10, 12, 15, 20, 40], labels=False, include_lowest=True)
    return df


def _fit(x: pd.DataFrame, y: pd.Series, residual: bool = False) -> dict:
    x = x.replace([np.inf, -np.inf], np.nan)
    fill = x.median(numeric_only=True).fillna(0).to_dict()
    x = x.fillna(fill)
    model = (ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4, min_samples_split=8,
                                 max_features=.6, random_state=42, n_jobs=-1)
             if residual else HistGradientBoostingRegressor(learning_rate=.05, max_depth=6,
                 max_iter=300, min_samples_leaf=50, random_state=42))
    model.fit(x, y)
    return {"model": model, "fill": fill, "features": list(x.columns)}


def _predict(bundle: dict, x: pd.DataFrame) -> np.ndarray:
    z = x[bundle["features"]].replace([np.inf, -np.inf], np.nan).fillna(bundle["fill"])
    return bundle["model"].predict(z)


def select_healthy_reference(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the two-stage healthy-reference rule used by the paper workflow."""
    mask = (df["ws_hub"].between(4, 18) & (df["power_mw"] > .1) &
            df["rho"].between(df["rho"].quantile(.01), df["rho"].quantile(.99)) &
            df["alpha"].between(df["alpha"].quantile(.01), df["alpha"].quantile(.99)) &
            df["veer_70_10"].between(-45, 45) & df["c_star"].notna())
    stage1 = df.loc[mask].copy()
    first = _fit(stage1[CONTEXT_FEATURES], stage1["power_mw"])
    stage1["p_hat_stage1"] = _predict(first, stage1)
    stage1["resid_norm"] = (stage1["power_mw"] - stage1["p_hat_stage1"]).abs() / (stage1["p_hat_stage1"].abs() + EPS)
    refined = stage1.loc[stage1["resid_norm"] <= stage1["resid_norm"].quantile(.85)].copy()
    return stage1, refined


def _quarter_predict(df: pd.DataFrame, quarter_models: dict, fallback: dict, features: Sequence[str]) -> np.ndarray:
    out = np.empty(len(df), float)
    for q in (1, 2, 3, 4):
        idx = df["quarter"].to_numpy() == q
        if idx.any():
            out[idx] = _predict(quarter_models.get(q, fallback), df.loc[idx, features])
    return out


def build_reference_models(reference: pd.DataFrame) -> dict:
    """Fit quarter-aware healthy power, conversion and residual references."""
    p_global = _fit(reference[CONTEXT_FEATURES], reference["power_mw"])
    p_quarter = {q: _fit(g[CONTEXT_FEATURES], g["power_mw"])
                 for q, g in reference.groupby("quarter") if len(g) >= 500}
    c_ref = reference.dropna(subset=["c_star"])
    c_global = _fit(c_ref[CONTEXT_FEATURES], c_ref["c_star"])
    c_quarter = {q: _fit(g[CONTEXT_FEATURES], g["c_star"])
                 for q, g in c_ref.groupby("quarter") if len(g) >= 500}
    work = reference.copy()
    work["p_hat_h"] = _quarter_predict(work, p_quarter, p_global, CONTEXT_FEATURES)
    work["c_hat_h"] = _quarter_predict(work, c_quarter, c_global, CONTEXT_FEATURES)
    work["r_base"] = (work["power_mw"] - work["p_hat_h"]).abs() / (work["p_hat_h"].abs() + EPS)
    active = work["ws_hub"].between(4.5, 16) & (work["p_hat_h"] >= 5)
    work = work.loc[active].copy()
    threshold = work["inflow_score"].quantile(.60)
    complex_ref = work.loc[(work["inflow_score"] >= threshold) | (work["abs_veer"] >= 12) | (work["abs_alpha"] >= .08)].copy()
    if len(complex_ref) < 1500: complex_ref = work
    complex_ref["y_sqrt"] = np.sqrt(complex_ref["r_base"].clip(upper=complex_ref["r_base"].quantile(.995)))
    residual = _fit(complex_ref[RESIDUAL_FEATURES], complex_ref["y_sqrt"], residual=True)
    return {"power_global": p_global, "power_quarter": p_quarter, "c_global": c_global,
            "c_quarter": c_quarter, "residual": residual}


def compute_cpphi(df: pd.DataFrame, models: dict, weights=(.55, .30, .15), sensitivities=(5., 4., 2.)) -> pd.DataFrame:
    """Compute HI_B, HI_E, HI_I and the weighted CPPHI score."""
    x = df.copy()
    x["p_hat_h"] = _quarter_predict(x, models["power_quarter"], models["power_global"], CONTEXT_FEATURES)
    x["c_hat_h"] = _quarter_predict(x, models["c_quarter"], models["c_global"], CONTEXT_FEATURES)
    x["e_b"] = (x["power_mw"] - x["p_hat_h"]).abs() / (x["p_hat_h"].abs() + EPS)
    x["e_e"] = (x["c_star"] - x["c_hat_h"]).abs() / (x["c_hat_h"].abs() + EPS)
    x["e_e"] = x["e_e"].fillna(x["e_e"].median())
    x["r_actual"] = x["e_b"]
    x["r_hat_h"] = np.square(np.clip(_predict(models["residual"], x[RESIDUAL_FEATURES]), 0, None)).clip(.01)
    x["e_i"] = (x["r_actual"] - x["r_hat_h"]).abs() / (x["r_hat_h"] + EPS)
    x["e_i"] = x["e_i"].clip(upper=x["e_i"].quantile(.99))
    lb, le, li = sensitivities
    x["HI_B"], x["HI_E"], x["HI_I"] = np.exp(-lb*x["e_b"]), np.exp(-le*x["e_e"]), np.exp(-li*x["e_i"])
    wb, we, wi = weights
    x["CPPHI"] = (wb*x["HI_B"] + we*x["HI_E"] + wi*x["HI_I"]).clip(0, 1)
    return x


def find_segments(mask: Iterable[bool], min_points: int = 4) -> List[Tuple[int, int]]:
    values = np.asarray(list(mask), dtype=bool)
    segments, start = [], None
    for i, value in enumerate(values):
        if value and start is None: start = i
        elif not value and start is not None:
            if i - start >= min_points: segments.append((start, i - 1))
            start = None
    if start is not None and len(values) - start >= min_points: segments.append((start, len(values) - 1))
    return segments


def identify_low_performance(df: pd.DataFrame, reference_index: Iterable[int], quantile=.05,
                             min_points=4, require_negative_mean_dev=True) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Apply valid-domain, lower-tail threshold, duration and mean-deviation rules."""
    x = df.sort_values("time").reset_index(drop=False).rename(columns={"index": "original_index"})
    valid = (x["ws_hub"].between(4, 18) & (x["power_mw"] > .1) & (x["p_hat_h"] > 5) & x["CPPHI"].notna())
    base = valid & x["original_index"].isin(set(reference_index))
    if base.sum() < 100: base = valid
    tau = float(x.loc[base, "CPPHI"].quantile(quantile))
    candidate = valid & (x["CPPHI"] < tau)
    accepted = []
    for s, e in find_segments(candidate, min_points):
        if not require_negative_mean_dev or (x.iloc[s:e+1]["power_mw"] - x.iloc[s:e+1]["p_hat_h"]).mean() < 0: accepted.append((s, e))
    x["is_low_performance_window"] = 0
    rows = []
    for wid, (s, e) in enumerate(accepted, 1):
        sub = x.iloc[s:e+1]; x.loc[s:e, "is_low_performance_window"] = 1
        shortfall = np.maximum(sub["p_hat_h"] - sub["power_mw"], 0).sum() * DT_HOURS
        rows.append({"window_id": wid, "start_time": sub["time"].iloc[0], "end_time": sub["time"].iloc[-1],
                     "n_points": len(sub), "duration_hours": len(sub)*DT_HOURS, "cpphi_mean": sub["CPPHI"].mean(),
                     "power_deviation_mean": (sub["power_mw"]-sub["p_hat_h"]).mean(), "energy_shortfall_proxy_mwh": shortfall})
    return x.drop(columns=["original_index"]), pd.DataFrame(rows), tau
