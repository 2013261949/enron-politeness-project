#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
discussion_experiments_v2_full.py

Inputs (ONLY):
  - messages_R_with_politeness.csv
  - node_metrics.csv
  - dyadic_metrics.csv

Outputs (in --out_dir):
  - figure_data.xlsx
  - figure_data_csv/*.csv 
  - model_summaries/*.csv
  - logs/run_info.json
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import statsmodels.api as sm


# ---------------------------
# IO helpers
# ---------------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def save_fig(fig, out_png: Path, out_pdf: Path):
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=600, bbox_inches="tight")
    plt.close(fig)

def parse_month(date_series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(date_series, errors="coerce", utc=True)
    return dt.dt.to_period("M").astype(str)

def infer_separator(series_sample: pd.Series) -> str:
    s = series_sample.dropna().astype(str).head(2000)
    if len(s) == 0:
        return ","
    semi = s.str.contains(";").mean()
    comma = s.str.contains(",").mean()
    return ";" if semi >= comma else ","

def map_R(total: int) -> int:
    # total 0..10 -> R 1..5
    if total <= 1:
        return 1
    if total <= 3:
        return 2
    if total <= 5:
        return 3
    if total <= 7:
        return 4
    return 5

def zscore_series(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    mu = x.mean(skipna=True)
    sd = x.std(skipna=True)
    if sd and sd > 0:
        return (x - mu) / sd
    return pd.Series(np.zeros(len(x)), index=x.index)

def quantile_bins(series: pd.Series, q: int, labels: Optional[List[str]] = None) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if labels is None:
        labels = list(range(q))
    try:
        return pd.qcut(s, q=q, labels=labels, duplicates="drop")
    except Exception:
        uniq = max(2, int(s.nunique()))
        bins = min(q, uniq)
        return pd.cut(s, bins=bins, labels=labels[:bins])

def set_pub_style():
    """
    Enforce Arial 24pt.
    Under WSL/Linux, attempt to register Arial from Windows fonts.
    """
    from matplotlib import font_manager

    candidates = [
        "/mnt/c/Windows/Fonts/arial.ttf",
        "/mnt/c/Windows/Fonts/Arial.ttf",
        "/mnt/c/Windows/Fonts/ARIAL.TTF",
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "/mnt/c/Windows/Fonts/Arialbd.ttf",
    ]
    for fp in candidates:
        try:
            if Path(fp).exists():
                font_manager.fontManager.addfont(fp)
        except Exception:
            pass

    try:
        font_manager._rebuild()
    except Exception:
        pass

    matplotlib.rcParams.update({
        "font.family": "Arial",
        "font.size": 24,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 24,
        "figure.titlesize": 24,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.constrained_layout.use": True,
    })


# ---------------------------
# Weighted proportion with Wilson CI using effective n
# ---------------------------

def effective_n_kish(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    sw = np.sum(w)
    s2 = np.sum(w * w)
    if s2 <= 0:
        return 0.0
    return (sw * sw) / s2

def wilson_ci(p: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (lo, hi)

def weighted_rate_ci(df: pd.DataFrame, y: str, w: str) -> Tuple[float, float, float, float]:
    yy = pd.to_numeric(df[y], errors="coerce").fillna(0).to_numpy(dtype=float)
    ww = pd.to_numeric(df[w], errors="coerce").fillna(0).to_numpy(dtype=float)
    sw = ww.sum()
    if sw <= 0:
        return (np.nan, np.nan, np.nan, 0.0)
    p = float((ww * yy).sum() / sw)
    n_eff = float(effective_n_kish(ww))
    lo, hi = wilson_ci(p, n_eff)
    return (p, lo, hi, n_eff)


# ---------------------------
# Load node and dyad metrics
# ---------------------------

def load_nodes(nodes_path: str) -> pd.DataFrame:
    nodes = pd.read_csv(nodes_path)
    if "node" not in nodes.columns:
        raise ValueError("node_metrics.csv missing 'node'")
    keep_candidates = [
        "node", "power_index", "degree", "betweenness", "closeness",
        "pagerank", "eigenvector", "core_number", "reciprocity", "community"
    ]
    keep = [c for c in keep_candidates if c in nodes.columns]
    nodes = nodes[keep].copy().drop_duplicates(subset=["node"])
    return nodes

def load_dyads(dyads_path: str) -> pd.DataFrame:
    dyads = pd.read_csv(dyads_path)
    for c in ["source", "target"]:
        if c not in dyads.columns:
            raise ValueError(f"dyadic_metrics.csv missing '{c}'")
    keep_candidates = [
        "source", "target", "tie_strength", "P_relative", "same_community", "Distance_index",
        "community_s", "community_t"
    ]
    keep = [c for c in keep_candidates if c in dyads.columns]
    dyads = dyads[keep].copy().drop_duplicates(subset=["source", "target"])
    dyads = dyads.set_index(["source", "target"])
    return dyads


# ---------------------------
# Build dyad-rows with weights
# ---------------------------

def build_dyad_rows(messages_path: str,
                    dyads: pd.DataFrame,
                    nodes: pd.DataFrame,
                    chunksize: int,
                    sample_frac: float,
                    seed: int,
                    max_rows: Optional[int] = None) -> pd.DataFrame:

    header = pd.read_csv(messages_path, nrows=0)
    cols = header.columns.tolist()

    need = ["message_id", "from_email", "to_emails"]
    for c in need:
        if c not in cols:
            raise ValueError(f"messages csv missing '{c}'")

    usecols_candidates = [
        "message_id", "date", "from_email", "to_emails", "is_request",
        "cost_effort", "urgency", "risk_accountability", "autonomy_constraint", "dependency_blocking",
        "bald_on_record", "off_record", "negative_politeness", "positive_politeness"
    ]
    usecols = [c for c in usecols_candidates if c in cols]

    preview = pd.read_csv(messages_path, usecols=["to_emails"], nrows=2000)
    sep = infer_separator(preview["to_emails"])

    nodes_idx = nodes.set_index("node")
    rng = np.random.default_rng(seed)

    pieces = []
    total_out = 0

    for chunk in pd.read_csv(messages_path, usecols=usecols, chunksize=chunksize):
        chunk = chunk.dropna(subset=["from_email", "to_emails"])
        if len(chunk) == 0:
            continue

        if 0 < sample_frac < 1.0:
            m = rng.random(len(chunk)) < sample_frac
            chunk = chunk.loc[m]
            if len(chunk) == 0:
                continue

        r_dims = ["cost_effort", "urgency", "risk_accountability", "autonomy_constraint", "dependency_blocking"]
        if all(c in chunk.columns for c in r_dims):
            total = chunk[r_dims].fillna(0).astype(int).sum(axis=1)
            chunk["R_total_0_10"] = total.astype(int)
            chunk["R_calc"] = total.map(map_R).astype(int)
        else:
            chunk["R_total_0_10"] = np.nan
            chunk["R_calc"] = np.nan

        chunk["to_emails"] = chunk["to_emails"].astype(str)
        chunk["to_list"] = chunk["to_emails"].str.split(sep)
        chunk["n_recipients"] = chunk["to_list"].apply(lambda x: len(x) if isinstance(x, list) else 1)
        chunk = chunk.explode("to_list")

        chunk = chunk.rename(columns={"from_email": "source", "to_list": "target"})
        chunk["target"] = chunk["target"].astype(str).str.strip()
        chunk = chunk[chunk["target"].ne("")]

        keys = pd.MultiIndex.from_frame(chunk[["source", "target"]])
        dy = dyads.reindex(keys)
        for c in dy.columns:
            chunk[c] = dy[c].to_numpy()

        for c in nodes_idx.columns:
            if c == "node":
                continue
            chunk[f"{c}_s"] = nodes_idx.reindex(chunk["source"])[c].to_numpy()
            chunk[f"{c}_t"] = nodes_idx.reindex(chunk["target"])[c].to_numpy()

        if "date" in chunk.columns:
            chunk["month"] = parse_month(chunk["date"])
        else:
            chunk["month"] = ""

        if "Distance_index" in chunk.columns:
            chunk = chunk.dropna(subset=["Distance_index"])

        pieces.append(chunk)
        total_out += len(chunk)
        if max_rows is not None and total_out >= max_rows:
            break

    if not pieces:
        raise ValueError("No dyad-rows produced")

    df = pd.concat(pieces, ignore_index=True)

    strat_cols0 = ["bald_on_record", "off_record", "negative_politeness", "positive_politeness"]
    for c in strat_cols0:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int).clip(0, 1)

    if "is_request" in df.columns:
        df["is_request"] = pd.to_numeric(df["is_request"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    else:
        df["is_request"] = 1

    for c in ["tie_strength", "P_relative", "same_community", "Distance_index"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["n_recipients"] = pd.to_numeric(df.get("n_recipients", 1), errors="coerce").fillna(1).clip(lower=1)
    df["w_msg"] = 1.0 / df["n_recipients"]

    if "tie_strength" in df.columns:
        ts = df["tie_strength"].fillna(0)
        lo, hi = ts.quantile(0.01), ts.quantile(0.99)
        df["tie_strength_w"] = ts.clip(lo, hi)
        df["log_tie_strength"] = np.log1p(df["tie_strength_w"])
    else:
        df["log_tie_strength"] = 0.0

    df["z_Distance_index"] = zscore_series(df["Distance_index"]) if "Distance_index" in df.columns else 0.0
    df["z_P_relative"] = zscore_series(df["P_relative"]) if "P_relative" in df.columns else 0.0
    df["z_log_tie_strength"] = zscore_series(df["log_tie_strength"])
    df["z_power_s"] = zscore_series(df["power_index_s"]) if "power_index_s" in df.columns else 0.0

    if "same_community" not in df.columns:
        df["same_community"] = 0
    df["same_community"] = pd.to_numeric(df["same_community"], errors="coerce").fillna(0).astype(int).clip(0, 1)

    df["R_calc"] = pd.to_numeric(df["R_calc"], errors="coerce").fillna(0).astype(float)

    return df


# ---------------------------
# Modeling
# ---------------------------

def fit_logit_cluster(df: pd.DataFrame,
                      y_col: str,
                      x_cols: List[str],
                      cluster_col: str,
                      add_interaction: bool = False) -> object:

    X = df[x_cols].copy().fillna(0)
    if add_interaction:
        if "R_calc" in X.columns and "z_Distance_index" in X.columns:
            X["R_x_D"] = X["R_calc"] * X["z_Distance_index"]
        else:
            X["R_x_D"] = 0.0

    X = sm.add_constant(X, has_constant="add")
    y = df[y_col].astype(float)
    groups = df[cluster_col]

    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
        return res
    except Exception:
        pass

    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200)
        if hasattr(res, "get_robustcov_results"):
            return res.get_robustcov_results(cov_type="cluster", groups=groups)
        return res
    except Exception:
        res = sm.Logit(y, X).fit_regularized(disp=0, maxiter=500, alpha=0.1, L1_wt=0.0)
        return res

def extract_coef_table(res, strategy_name: str) -> pd.DataFrame:
    params = getattr(res, "params", None)
    if params is None:
        raise RuntimeError(f"Model result for {strategy_name} has no params")
    params = pd.Series(params)

    bse = getattr(res, "bse", None)
    pvals = getattr(res, "pvalues", None)

    cov_ok = 0
    try:
        _ = res.cov_params()
        cov_ok = 1
    except Exception:
        cov_ok = 0

    if bse is None or pvals is None:
        return pd.DataFrame({
            "strategy": strategy_name,
            "term": params.index,
            "coef": params.values,
            "se": np.nan,
            "p": np.nan,
            "odds_ratio": np.exp(params.values),
            "or_ci_low": np.nan,
            "or_ci_high": np.nan,
            "has_cov": cov_ok
        })

    bse = pd.Series(bse, index=params.index)
    pvals = pd.Series(pvals, index=params.index)
    ci_low = params - 1.96 * bse
    ci_high = params + 1.96 * bse

    def sig(p):
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    return pd.DataFrame({
        "strategy": strategy_name,
        "term": params.index,
        "coef": params.values,
        "se": bse.values,
        "p": pvals.values,
        "odds_ratio": np.exp(params.values),
        "or_ci_low": np.exp(ci_low.values),
        "or_ci_high": np.exp(ci_high.values),
        "sig": [sig(v) for v in pvals.values],
        "has_cov": cov_ok
    })


# ---------------------------
# Margins with CI by parameter simulation
# ---------------------------

def simulate_margins(res,
                     X_base_row: Dict[str, float],
                     x_cols_full: List[str],
                     var_name: str,
                     grid: np.ndarray,
                     nsim: int = 800,
                     alpha: float = 0.05) -> pd.DataFrame:

    rows = []
    for v in grid:
        r = dict(X_base_row)
        r[var_name] = float(v)
        rows.append(r)

    Xg = pd.DataFrame(rows)[x_cols_full].copy().fillna(0)
    Xg = sm.add_constant(Xg, has_constant="add")

    try:
        p_hat = np.asarray(res.predict(Xg))
    except Exception:
        p_hat = np.full(len(grid), np.nan)

    cov = None
    params = None
    try:
        cov = np.asarray(res.cov_params())
        params = np.asarray(res.params)
    except Exception:
        cov = None
        params = None

    lo = np.full(len(grid), np.nan, dtype=float)
    hi = np.full(len(grid), np.nan, dtype=float)

    if cov is not None and params is not None and cov.shape[0] == cov.shape[1]:
        rng = np.random.default_rng(42)
        draws = rng.multivariate_normal(mean=params, cov=cov, size=nsim)
        logits = draws @ Xg.to_numpy(dtype=float).T
        probs = 1.0 / (1.0 + np.exp(-logits))
        lo = np.quantile(probs, alpha / 2.0, axis=0)
        hi = np.quantile(probs, 1.0 - alpha / 2.0, axis=0)

    return pd.DataFrame({
        var_name: grid,
        "pred": p_hat,
        "lo": lo,
        "hi": hi
    })


# ---------------------------
# Robust plotting (1D coercion + varied markers)
# ---------------------------

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

def _take_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([], dtype=float)
    v = df.loc[:, col]
    if isinstance(v, pd.DataFrame):
        v = v.iloc[:, 0]
    return v

def _to_1d_float(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim > 1:
        a = a.reshape(-1)
    return pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float)

def plot_lines_with_ci(series_list: List[Tuple[str, pd.DataFrame]],
                       x_col: str,
                       title: str,
                       xlabel: str,
                       ylabel: str,
                       out_png: Path,
                       out_pdf: Path):

    fig, ax = plt.subplots(figsize=(11.5, 7.0), constrained_layout=True)

    for i, (label, d) in enumerate(series_list):
        if not isinstance(d, pd.DataFrame):
            d = pd.DataFrame(d)

        d = d.loc[:, ~d.columns.duplicated()].copy()

        for req in [x_col, "pred", "lo", "hi"]:
            if req not in d.columns:
                d[req] = np.nan

        x_s = pd.to_numeric(_take_series(d, x_col), errors="coerce")
        pred_s = pd.to_numeric(_take_series(d, "pred"), errors="coerce")
        lo_s = pd.to_numeric(_take_series(d, "lo"), errors="coerce")
        hi_s = pd.to_numeric(_take_series(d, "hi"), errors="coerce")

        dd = pd.DataFrame({x_col: x_s, "pred": pred_s, "lo": lo_s, "hi": hi_s})
        dd = dd.dropna(subset=[x_col, "pred"]).sort_values(x_col)

        x = _to_1d_float(dd[x_col])
        y = _to_1d_float(dd["pred"])
        lo = _to_1d_float(dd["lo"])
        hi = _to_1d_float(dd["hi"])

        mk = MARKERS[i % len(MARKERS)]
        ax.plot(x, y, linewidth=3, marker=mk, markersize=9, label=label)

        if np.isfinite(lo).any() and np.isfinite(hi).any() and len(lo) == len(x) and len(hi) == len(x):
            ax.fill_between(x, lo, hi, alpha=0.18)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="best")
    save_fig(fig, out_png, out_pdf)

def plot_interaction_lines(df: pd.DataFrame,
                           x: str,
                           group: str,
                           title: str,
                           xlabel: str,
                           ylabel: str,
                           out_png: Path,
                           out_pdf: Path):

    fig, ax = plt.subplots(figsize=(11.5, 7.0), constrained_layout=True)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    for i, (g, sub) in enumerate(df.groupby(group)):
        sub = sub.sort_values(x)
        xx = _to_1d_float(pd.to_numeric(_take_series(sub, x), errors="coerce"))
        yy = _to_1d_float(pd.to_numeric(_take_series(sub, "pred"), errors="coerce"))
        lo = _to_1d_float(pd.to_numeric(_take_series(sub, "lo"), errors="coerce"))
        hi = _to_1d_float(pd.to_numeric(_take_series(sub, "hi"), errors="coerce"))

        mk = MARKERS[i % len(MARKERS)]
        ax.plot(xx, yy, linewidth=3, marker=mk, markersize=9, label=f"{group}={g}")

        if np.isfinite(lo).any() and np.isfinite(hi).any() and len(lo) == len(xx) and len(hi) == len(xx):
            ax.fill_between(xx, lo, hi, alpha=0.18)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="best")
    save_fig(fig, out_png, out_pdf)

def plot_grouped_bars_with_ci(df: pd.DataFrame,
                              x: str,
                              series: List[str],
                              title: str,
                              xlabel: str,
                              ylabel: str,
                              out_png: Path,
                              out_pdf: Path):

    fig, ax = plt.subplots(figsize=(13.0, 7.0), constrained_layout=True)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    x_labels = df[x].astype(str).tolist()
    idx = np.arange(len(x_labels))

    width = 0.18 if len(series) >= 4 else 0.25
    offset = -(len(series) - 1) / 2.0 * width

    for i, s in enumerate(series):
        y = pd.to_numeric(df[f"{s}_p"], errors="coerce").to_numpy(dtype=float)
        lo = pd.to_numeric(df[f"{s}_lo"], errors="coerce").to_numpy(dtype=float)
        hi = pd.to_numeric(df[f"{s}_hi"], errors="coerce").to_numpy(dtype=float)

        xpos = idx + offset + i * width
        ax.bar(xpos, y, width=width, label=s.replace("_", " ").title())

        err_low = y - lo
        err_high = hi - y
        ax.errorbar(xpos, y, yerr=[err_low, err_high], fmt="none", capsize=6)

    ax.set_xticks(idx)
    ax.set_xticklabels(x_labels)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="best", ncol=2)
    save_fig(fig, out_png, out_pdf)

def plot_heatmap(mat: pd.DataFrame,
                 title: str,
                 out_png: Path,
                 out_pdf: Path,
                 cbar_label: str,
                 note: str = ""):
    """
    Heatmap that renders NaN as 'masked' (not zero).
    """
    fig, ax = plt.subplots(figsize=(11.5, 10.0), constrained_layout=True)

    data = mat.to_numpy(dtype=float)
    mdata = np.ma.masked_invalid(data)  # mask NaN/inf

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="lightgrey")     # masked cells

    if np.ma.is_masked(mdata):
        valid = mdata.compressed()
        if valid.size > 0:
            vmin = float(np.nanmin(valid))
            vmax = float(np.nanmax(valid))
        else:
            vmin, vmax = 0.0, 1.0
    else:
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))

    im = ax.imshow(mdata, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_title(title)
    ax.set_xlabel("Recipient community")
    ax.set_ylabel("Sender community")

    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_xticklabels(mat.columns.astype(str), rotation=90)
    ax.set_yticklabels(mat.index.astype(str))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    if note:
        ax.text(0.01, 0.01, note, transform=ax.transAxes, ha="left", va="bottom")

    save_fig(fig, out_png, out_pdf)

def coefplot_odds_ratio(coef_df: pd.DataFrame, out_png: Path, out_pdf: Path):
    coef_df = coef_df.loc[:, ~coef_df.columns.duplicated()].copy()
    plot_df = coef_df[coef_df["term"].ne("const")].copy()
    strategies = plot_df["strategy"].unique().tolist()
    n = len(strategies)

    fig, axes = plt.subplots(1, n, figsize=(7.0 * n, 7.0), constrained_layout=True, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, strat in zip(axes, strategies):
        sub = plot_df[plot_df["strategy"] == strat].copy()
        sub = sub.sort_values("odds_ratio", ascending=True)

        y = np.arange(len(sub))
        x = sub["odds_ratio"].to_numpy(dtype=float)

        lo = sub.get("or_ci_low", pd.Series(x)).to_numpy(dtype=float)
        hi = sub.get("or_ci_high", pd.Series(x)).to_numpy(dtype=float)
        lo = np.where(np.isfinite(lo), lo, x)
        hi = np.where(np.isfinite(hi), hi, x)

        ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt="o", capsize=6)
        ax.axvline(1.0, linestyle=":", linewidth=2)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["term"].astype(str))
        ax.set_title(strat.replace("_", " ").title())
        ax.set_xlabel("Odds ratio (log scale)")

    axes[0].set_ylabel("Predictor")
    save_fig(fig, out_png, out_pdf)


# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", required=True)
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--dyads", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--chunksize", type=int, default=80000)
    ap.add_argument("--sample_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--top_communities", type=int, default=20)
    ap.add_argument("--min_comm_pair_n", type=int, default=80)
    ap.add_argument("--min_bin_n_eff", type=int, default=120)
    ap.add_argument("--rolling_months", type=int, default=3)
    ap.add_argument("--quiet_time_warnings", action="store_true")
    args = ap.parse_args()

    if args.quiet_time_warnings:
        warnings.filterwarnings("ignore", message="Converting to PeriodArray/Index representation will drop timezone information.")
        warnings.filterwarnings("ignore", message="Could not infer format, so each element will be parsed individually")

    set_pub_style()

    out_dir = Path(args.out_dir)
    figs_dir = out_dir / "figures"
    csv_dir = out_dir / "figure_data_csv"
    model_dir = out_dir / "model_summaries"
    logs_dir = out_dir / "logs"
    ensure_dir(figs_dir)
    ensure_dir(csv_dir)
    ensure_dir(model_dir)
    ensure_dir(logs_dir)

    nodes = load_nodes(args.nodes)
    dyads = load_dyads(args.dyads)

    max_rows = args.max_rows if args.max_rows and args.max_rows > 0 else None

    df = build_dyad_rows(
        messages_path=args.messages,
        dyads=dyads,
        nodes=nodes,
        chunksize=args.chunksize,
        sample_frac=args.sample_frac,
        seed=args.seed,
        max_rows=max_rows
    )

    # strategies (keep canonical order)
    strat_cols = [c for c in ["bald_on_record", "positive_politeness", "negative_politeness", "off_record"] if c in df.columns]
    if len(strat_cols) < 4:
        strat_cols = [c for c in ["bald_on_record", "off_record", "negative_politeness", "positive_politeness"] if c in df.columns]
    if len(strat_cols) == 0:
        raise ValueError("No strategy columns found")

    # predictors
    x_cols = [
        "R_calc",
        "z_Distance_index",
        "z_P_relative",
        "z_log_tie_strength",
        "same_community",
        "z_power_s",
        "is_request"
    ]
    for c in x_cols:
        if c not in df.columns:
            df[c] = 0.0

    # main models
    results = {}
    coef_tables = []
    for y in strat_cols:
        res = fit_logit_cluster(df, y, x_cols, "message_id", add_interaction=False)
        results[y] = res
        coef_tables.append(extract_coef_table(res, y))

    coef_df = pd.concat(coef_tables, ignore_index=True)
    coef_df.to_csv(model_dir / "coefficients_all_strategies.csv", index=False)

    # explicit interaction model
    inter_target = "negative_politeness" if "negative_politeness" in strat_cols else strat_cols[0]
    res_inter = fit_logit_cluster(df, inter_target, x_cols, "message_id", add_interaction=True)
    inter_coef = extract_coef_table(res_inter, f"{inter_target}_interaction")
    inter_coef.to_csv(model_dir / f"model_{inter_target}_interaction.csv", index=False)

    # base covariates for margins
    base_row = df[x_cols].mean(numeric_only=True).to_dict()

    xlsx_path = out_dir / "figure_data.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:

        # Fig1 coefficients
        sheet = "Fig1_Coefficients_OR"
        coef_df.to_excel(writer, sheet_name=sheet, index=False)
        coef_df.to_csv(csv_dir / f"{sheet}.csv", index=False)
        coefplot_odds_ratio(coef_df, figs_dir / "Fig1_Coefficients_OR.png", figs_dir / "Fig1_Coefficients_OR.pdf")

        # Fig2 marginal R with CI
        grid_R = np.arange(1, 6, 1)
        fig2_rows = []
        fig2_series = []
        for y, res in results.items():
            d = simulate_margins(res, base_row, x_cols, "R_calc", grid_R, nsim=800).rename(columns={"R_calc": "R"})
            d["strategy"] = y
            fig2_rows.append(d)
            fig2_series.append((y.replace("_", " ").title(), d[["R", "pred", "lo", "hi"]].copy()))
        fig2_df = pd.concat(fig2_rows, ignore_index=True)
        sheet = "Fig2_Marginal_R_CI"
        fig2_df.to_excel(writer, sheet_name=sheet, index=False)
        fig2_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        plot_lines_with_ci(
            series_list=fig2_series,
            x_col="R",
            title="Marginal effect of imposition (R) on strategy probability",
            xlabel="R level (1–5)",
            ylabel="Predicted probability",
            out_png=figs_dir / "Fig2_Marginal_R_CI.png",
            out_pdf=figs_dir / "Fig2_Marginal_R_CI.pdf"
        )

        # Fig3 marginal D with CI
        grid_D = np.linspace(-2.0, 2.0, 9)
        fig3_rows = []
        fig3_series = []
        for y, res in results.items():
            d = simulate_margins(res, base_row, x_cols, "z_Distance_index", grid_D, nsim=800).rename(columns={"z_Distance_index": "z_D"})
            d["strategy"] = y
            fig3_rows.append(d)
            fig3_series.append((y.replace("_", " ").title(), d[["z_D", "pred", "lo", "hi"]].copy()))
        fig3_df = pd.concat(fig3_rows, ignore_index=True)
        sheet = "Fig3_Marginal_D_CI"
        fig3_df.to_excel(writer, sheet_name=sheet, index=False)
        fig3_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        plot_lines_with_ci(
            series_list=fig3_series,
            x_col="z_D",
            title="Marginal effect of social distance (D) on strategy probability",
            xlabel="Standardized Distance_index (z)",
            ylabel="Predicted probability",
            out_png=figs_dir / "Fig3_Marginal_D_CI.png",
            out_pdf=figs_dir / "Fig3_Marginal_D_CI.pdf"
        )

        # Fig4 interaction R x D (explicit interaction model)
        R_levels = [1, 3, 5]
        grid_D2 = np.linspace(-2.0, 2.0, 9)
        x_cols_inter = x_cols + ["R_x_D"]

        rows = []
        for Rv in R_levels:
            for Dv in grid_D2:
                r = dict(base_row)
                r["R_calc"] = float(Rv)
                r["z_Distance_index"] = float(Dv)
                r["R_x_D"] = float(Rv) * float(Dv)
                rows.append(r)
        Xg = pd.DataFrame(rows)[x_cols_inter].fillna(0)
        Xg_const = sm.add_constant(Xg, has_constant="add")

        p_hat = np.asarray(res_inter.predict(Xg_const))

        cov = None
        params = None
        try:
            cov = np.asarray(res_inter.cov_params())
            params = np.asarray(res_inter.params)
        except Exception:
            cov = None
            params = None

        lo = np.full_like(p_hat, np.nan, dtype=float)
        hi = np.full_like(p_hat, np.nan, dtype=float)

        if cov is not None and params is not None and cov.shape[0] == cov.shape[1]:
            rng = np.random.default_rng(42)
            draws = rng.multivariate_normal(mean=params, cov=cov, size=800)
            logits = draws @ Xg_const.to_numpy(dtype=float).T
            probs = 1.0 / (1.0 + np.exp(-logits))
            lo = np.quantile(probs, 0.025, axis=0)
            hi = np.quantile(probs, 0.975, axis=0)

        fig4_df = pd.DataFrame({
            "R": np.repeat(R_levels, len(grid_D2)),
            "z_D": np.tile(grid_D2, len(R_levels)),
            "pred": p_hat,
            "lo": lo,
            "hi": hi
        })
        sheet = "Fig4_Interaction_RxD_CI"
        fig4_df.to_excel(writer, sheet_name=sheet, index=False)
        fig4_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        plot_interaction_lines(
            fig4_df,
            x="z_D",
            group="R",
            title="Interaction of R and D on Negative Politeness (explicit R×D model)",
            xlabel="Standardized Distance_index (z)",
            ylabel="Predicted probability",
            out_png=figs_dir / "Fig4_Interaction_RxD_CI.png",
            out_pdf=figs_dir / "Fig4_Interaction_RxD_CI.pdf"
        )

        # Fig5 within vs cross community (weighted)
        fig5_rows = []
        for g in [0, 1]:
            sub = df[df["same_community"] == g]
            label = "within-community" if g == 1 else "cross-community"
            row = {"group": label}
            for s in strat_cols:
                p, lo_, hi_, n_eff = weighted_rate_ci(sub, s, "w_msg")
                row[f"{s}_p"] = p
                row[f"{s}_lo"] = lo_
                row[f"{s}_hi"] = hi_
                row[f"{s}_n_eff"] = n_eff
            fig5_rows.append(row)
        fig5_df = pd.DataFrame(fig5_rows)
        sheet = "Fig5_WithinCross_Weighted_CI"
        fig5_df.to_excel(writer, sheet_name=sheet, index=False)
        fig5_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        plot_grouped_bars_with_ci(
            fig5_df,
            x="group",
            series=strat_cols,
            title="Weighted strategy rates: within-community vs cross-community",
            xlabel="",
            ylabel="Weighted rate",
            out_png=figs_dir / "Fig5_WithinCross_Weighted_CI.png",
            out_pdf=figs_dir / "Fig5_WithinCross_Weighted_CI.pdf"
        )

        # Fig6 community heatmaps
        if ("community_s" in df.columns) and ("community_t" in df.columns):
            cs, ct = "community_s", "community_t"
            w = "w_msg"

            # Top communities by total appearance (sender + recipient)
            comm_counts = (
                df[cs].value_counts(dropna=True)
                .add(df[ct].value_counts(dropna=True), fill_value=0)
                .sort_values(ascending=False)
            )
            top_comm = comm_counts.head(args.top_communities).index.tolist()

            sub = df[df[cs].isin(top_comm) & df[ct].isin(top_comm)].copy()

            # (0) dyad-row counts matrix (shared base for masking + diagnostic)
            cnt_mat = (
                sub.groupby([cs, ct], sort=False)
                .size()
                .unstack(fill_value=0)
                .reindex(index=top_comm, columns=top_comm)
                .fillna(0)
                .astype(int)
            )

            # Export/plot total counts (strategy-agnostic)
            sheet_counts = "Fig6_CommHeat_Counts"
            out_cnt = cnt_mat.reset_index().rename(columns={cs: "sender_community"})
            out_cnt.to_excel(writer, sheet_name=sheet_counts, index=False)
            out_cnt.to_csv(csv_dir / f"{sheet_counts}.csv", index=False)

            plot_heatmap(
                cnt_mat,
                title=f"Community-to-community counts (top {args.top_communities} communities)",
                out_png=figs_dir / "Fig6_CommHeat_Counts.png",
                out_pdf=figs_dir / "Fig6_CommHeat_Counts.pdf",
                cbar_label="Count"
            )

            # Helper: weighted mean rate matrix for one strategy
            def _weighted_mean_rate_matrix(sub_df: pd.DataFrame, strat: str) -> pd.DataFrame:
                gkey = [cs, ct]
                sum_w = sub_df.groupby(gkey, sort=False)[w].sum()
                sum_wx = (sub_df[w] * sub_df[strat]).groupby([sub_df[cs], sub_df[ct]], sort=False).sum()
                mean_ser = sum_wx / sum_w.replace(0, np.nan)
                mean_mat = (
                    mean_ser.unstack()
                    .reindex(index=top_comm, columns=top_comm)
                    .astype(float)
                )
                return mean_mat

            # For each strategy: (1) weighted counts, (2) weighted mean rate masked
            for strat in strat_cols:
                if strat not in sub.columns:
                    continue

                nice = strat.replace("_", " ")

                # (1) Strategy "counts" (weighted by w_msg): sum(w_msg * strat)
                strat_cnt = (
                    (sub[w] * sub[strat])
                    .groupby([sub[cs], sub[ct]], sort=False)
                    .sum()
                    .unstack(fill_value=0.0)
                    .reindex(index=top_comm, columns=top_comm)
                    .fillna(0.0)
                )

                sheet_sc = f"Fig6_CommHeat_Counts_{strat}_Weighted"
                out_sc = strat_cnt.reset_index().rename(columns={cs: "sender_community"})
                out_sc.to_excel(writer, sheet_name=sheet_sc, index=False)
                out_sc.to_csv(csv_dir / f"{sheet_sc}.csv", index=False)

                plot_heatmap(
                    strat_cnt,
                    title=f"Community-to-community {nice} counts (weighted by w_msg)",
                    out_png=figs_dir / f"Fig6_CommHeat_Counts_{strat}_Weighted.png",
                    out_pdf=figs_dir / f"Fig6_CommHeat_Counts_{strat}_Weighted.pdf",
                    cbar_label="Weighted count"
                )

                # (2) Weighted mean rate, masked by min pair count (uses dyad-row counts as mask)
                mean_rate = _weighted_mean_rate_matrix(sub, strat)
                masked = mean_rate.copy()
                masked[cnt_mat < args.min_comm_pair_n] = np.nan

                sheet_rate = f"Fig6_CommHeat_{strat}_Weighted_Masked"
                out_rate = masked.reset_index().rename(columns={cs: "sender_community"})
                out_rate.to_excel(writer, sheet_name=sheet_rate, index=False)
                out_rate.to_csv(csv_dir / f"{sheet_rate}.csv", index=False)

                plot_heatmap(
                    masked,
                    title=f"Community-to-community mean {nice} (masked by count ≥ {args.min_comm_pair_n})",
                    out_png=figs_dir / f"Fig6_CommHeat_{strat}_Weighted_Masked.png",
                    out_pdf=figs_dir / f"Fig6_CommHeat_{strat}_Weighted_Masked.pdf",
                    cbar_label="Weighted mean rate",
                    note=f"Masked cells: dyad-row count < {args.min_comm_pair_n}"
                )

        else:
            note = pd.DataFrame({"note": ["community_s/community_t not available"]})

            sheet_counts = "Fig6_CommHeat_Counts"
            note.to_excel(writer, sheet_name=sheet_counts, index=False)
            note.to_csv(csv_dir / f"{sheet_counts}.csv", index=False)

            for strat in strat_cols:
                sheet_sc = f"Fig6_CommHeat_Counts_{strat}_Weighted"
                note.to_excel(writer, sheet_name=sheet_sc, index=False)
                note.to_csv(csv_dir / f"{sheet_sc}.csv", index=False)

                sheet_rate = f"Fig6_CommHeat_{strat}_Weighted_Masked"
                note.to_excel(writer, sheet_name=sheet_rate, index=False)
                note.to_csv(csv_dir / f"{sheet_rate}.csv", index=False)

        # Fig7 sender-level power deciles with CI (ordered Q1..Q10)
        sender_grp = df.groupby("source", dropna=False)
        sender_tbl = sender_grp.apply(lambda g: pd.Series({
            "z_power_s": float(g["z_power_s"].iloc[0]) if "z_power_s" in g.columns else 0.0,
            "sender_weight": float(g["w_msg"].sum()),
            **{f"{s}_p": float((g["w_msg"] * g[s]).sum() / g["w_msg"].sum()) if g["w_msg"].sum() > 0 else np.nan for s in strat_cols}
        })).reset_index()

        dec_labels = [f"Q{i}" for i in range(1, 11)]
        sender_tbl["power_decile"] = quantile_bins(sender_tbl["z_power_s"], q=10, labels=dec_labels)
        sender_tbl["power_decile"] = pd.Categorical(sender_tbl["power_decile"], categories=dec_labels, ordered=True)

        fig7_rows = []
        for dec, g in sender_tbl.groupby("power_decile", observed=True):
            row = {"power_decile": str(dec)}
            w_sender = pd.to_numeric(g["sender_weight"], errors="coerce").fillna(0).to_numpy(dtype=float)

            for s in strat_cols:
                yv = pd.to_numeric(g[f"{s}_p"], errors="coerce")
                mdf = pd.DataFrame({s: yv, "w": w_sender}).dropna()

                if len(mdf) == 0 or mdf["w"].sum() <= 0:
                    row[f"{s}_p"] = np.nan
                    row[f"{s}_lo"] = np.nan
                    row[f"{s}_hi"] = np.nan
                    row[f"{s}_n_eff"] = 0.0
                else:
                    p = float((mdf["w"] * mdf[s]).sum() / mdf["w"].sum())
                    n_eff = float(effective_n_kish(mdf["w"].to_numpy(dtype=float)))
                    lo_, hi_ = wilson_ci(p, n_eff)
                    row[f"{s}_p"] = p
                    row[f"{s}_lo"] = lo_
                    row[f"{s}_hi"] = hi_
                    row[f"{s}_n_eff"] = n_eff

            fig7_rows.append(row)

        fig7_df = pd.DataFrame(fig7_rows)
        fig7_df["power_decile"] = pd.Categorical(fig7_df["power_decile"], categories=dec_labels, ordered=True)
        fig7_df = fig7_df.sort_values("power_decile")

        sheet = "Fig7_PowerDeciles_SenderLevel_CI"
        fig7_df.to_excel(writer, sheet_name=sheet, index=False)
        fig7_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        plot_grouped_bars_with_ci(
            fig7_df,
            x="power_decile",
            series=strat_cols,
            title="Sender-level strategy rates by structural power deciles",
            xlabel="Sender power decile",
            ylabel="Rate",
            out_png=figs_dir / "Fig7_PowerDeciles_SenderLevel_CI.png",
            out_pdf=figs_dir / "Fig7_PowerDeciles_SenderLevel_CI.pdf"
        )

        # Fig8 P_relative binned weighted with CI (show ALL 4 strategies)
        tmp = df[["z_P_relative", "w_msg"] + strat_cols].dropna().copy()
        nbins = 12
        tmp["P_bin"] = quantile_bins(tmp["z_P_relative"], q=nbins, labels=[f"B{i}" for i in range(1, nbins + 1)])

        rows = []
        for b, g in tmp.groupby("P_bin"):
            row = {
                "P_bin": str(b),
                "z_P_relative_mean": float(np.average(g["z_P_relative"], weights=g["w_msg"]))
            }
            for s in strat_cols:
                p, lo_, hi_, n_eff = weighted_rate_ci(g, s, "w_msg")
                row[f"{s}_p"] = (np.nan if n_eff < args.min_bin_n_eff else p)
                row[f"{s}_lo"] = (np.nan if n_eff < args.min_bin_n_eff else lo_)
                row[f"{s}_hi"] = (np.nan if n_eff < args.min_bin_n_eff else hi_)
                row[f"{s}_n_eff"] = n_eff
            rows.append(row)

        fig8_df = pd.DataFrame(rows).sort_values("z_P_relative_mean")
        sheet = "Fig8_Prelative_Weighted_CI"
        fig8_df.to_excel(writer, sheet_name=sheet, index=False)
        fig8_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        fig, ax = plt.subplots(figsize=(11.5, 7.0), constrained_layout=True)
        for i, s in enumerate(strat_cols):
            d = fig8_df.dropna(subset=[f"{s}_p"]).copy()
            mk = MARKERS[i % len(MARKERS)]
            ax.plot(
                d["z_P_relative_mean"],
                d[f"{s}_p"],
                linewidth=3,
                marker=mk,
                markersize=9,
                label=s.replace("_", " ").title()
            )
            ax.fill_between(d["z_P_relative_mean"], d[f"{s}_lo"], d[f"{s}_hi"], alpha=0.18)

        ax.axvline(0.0, linestyle=":", linewidth=2)
        ax.set_title("Strategy rates across relative power direction (weighted, CI)")
        ax.set_xlabel("Standardized P_relative (sender minus receiver)")
        ax.set_ylabel("Weighted rate")
        ax.legend(frameon=False, loc="best", ncol=2)
        save_fig(fig, figs_dir / "Fig8_Prelative_Weighted_CI.png", figs_dir / "Fig8_Prelative_Weighted_CI.pdf")

        # Fig9 tie strength binned weighted with CI (show ALL 4 strategies)
        tmp2 = df[["z_log_tie_strength", "w_msg"] + strat_cols].dropna().copy()
        tmp2["T_bin"] = quantile_bins(tmp2["z_log_tie_strength"], q=20, labels=[f"B{i}" for i in range(1, 21)])

        rows = []
        for b, g in tmp2.groupby("T_bin"):
            row = {"T_bin": str(b), "z_log_tie_strength_mean": float(np.average(g["z_log_tie_strength"], weights=g["w_msg"]))}
            for s in strat_cols:
                p, lo_, hi_, n_eff = weighted_rate_ci(g, s, "w_msg")
                row[f"{s}_p"] = (np.nan if n_eff < args.min_bin_n_eff else p)
                row[f"{s}_lo"] = (np.nan if n_eff < args.min_bin_n_eff else lo_)
                row[f"{s}_hi"] = (np.nan if n_eff < args.min_bin_n_eff else hi_)
                row[f"{s}_n_eff"] = n_eff
            rows.append(row)

        fig9_df = pd.DataFrame(rows).sort_values("z_log_tie_strength_mean")
        sheet = "Fig9_TieStrength_Weighted_CI"
        fig9_df.to_excel(writer, sheet_name=sheet, index=False)
        fig9_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

        fig, ax = plt.subplots(figsize=(11.5, 7.0), constrained_layout=True)
        for i, s in enumerate(strat_cols):
            d = fig9_df.dropna(subset=[f"{s}_p"]).copy()
            mk = MARKERS[i % len(MARKERS)]
            ax.plot(
                d["z_log_tie_strength_mean"],
                d[f"{s}_p"],
                linewidth=3,
                marker=mk,
                markersize=9,
                label=s.replace("_", " ").title()
            )
            ax.fill_between(d["z_log_tie_strength_mean"], d[f"{s}_lo"], d[f"{s}_hi"], alpha=0.18)

        ax.set_title("Strategy rates across tie strength (weighted, CI)")
        ax.set_xlabel("Standardized log(1+tie_strength)")
        ax.set_ylabel("Weighted rate")
        ax.legend(frameon=False, loc="best", ncol=2)
        save_fig(fig, figs_dir / "Fig9_TieStrength_Weighted_CI.png", figs_dir / "Fig9_TieStrength_Weighted_CI.pdf")

        # Fig10 monthly trend weighted rolling mean (export all strategies, plot all with varied markers)
        if "month" in df.columns and df["month"].astype(str).str.len().gt(0).any():
            rows = []
            for m, g in df.groupby("month"):
                row = {"month": m, "n_rows": int(len(g)), "n_eff": float(effective_n_kish(g["w_msg"].to_numpy(dtype=float)))}
                for s in strat_cols:
                    p, lo_, hi_, n_eff = weighted_rate_ci(g, s, "w_msg")
                    row[f"{s}_p"] = p
                    row[f"{s}_lo"] = lo_
                    row[f"{s}_hi"] = hi_
                    row[f"{s}_n_eff"] = n_eff
                rows.append(row)

            fig10_df = pd.DataFrame(rows).sort_values("month")
            roll = int(args.rolling_months)
            for s in strat_cols:
                fig10_df[f"{s}_roll"] = fig10_df[f"{s}_p"].rolling(window=roll, min_periods=1).mean()

            sheet = "Fig10_TimeTrend_Weighted"
            fig10_df.to_excel(writer, sheet_name=sheet, index=False)
            fig10_df.to_csv(csv_dir / f"{sheet}.csv", index=False)

            fig, ax = plt.subplots(figsize=(16.0, 7.0), constrained_layout=True)
            for i, s in enumerate(strat_cols):
                mk = MARKERS[i % len(MARKERS)]
                ax.plot(fig10_df["month"], fig10_df[f"{s}_roll"], linewidth=3, marker=mk, markersize=7, label=s.replace("_", " ").title())
            ax.set_title(f"Monthly strategy rates (weighted), {roll}-month rolling mean")
            ax.set_xlabel("Month")
            ax.set_ylabel("Weighted rate (rolling mean)")
            ax.tick_params(axis="x", rotation=90)
            ax.legend(frameon=False, loc="best", ncol=2)
            save_fig(fig, figs_dir / "Fig10_TimeTrend_Weighted.png", figs_dir / "Fig10_TimeTrend_Weighted.pdf")
        else:
            note = pd.DataFrame({"note": ["date/month not available"]})
            note.to_excel(writer, sheet_name="Fig10_TimeTrend_Weighted", index=False)
            note.to_csv(csv_dir / "Fig10_TimeTrend_Weighted.csv", index=False)

    # per-model exports
    for y, res in results.items():
        extract_coef_table(res, y).to_csv(model_dir / f"model_{y}.csv", index=False)

    run_info = {
        "messages": args.messages,
        "nodes": args.nodes,
        "dyads": args.dyads,
        "chunksize": args.chunksize,
        "sample_frac": args.sample_frac,
        "seed": args.seed,
        "max_rows": args.max_rows,
        "dyad_rows": int(len(df)),
        "unique_messages": int(df["message_id"].nunique()),
        "strategies": strat_cols,
        "x_cols": x_cols,
        "weight": "w_msg = 1 / n_recipients(message_id)",
        "top_communities": args.top_communities,
        "min_comm_pair_n": args.min_comm_pair_n,
        "min_bin_n_eff": args.min_bin_n_eff,
        "rolling_months": args.rolling_months
    }
    with open(logs_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    print("DONE")
    print(f"Output dir: {out_dir}")
    print(f"Figures: {figs_dir}")
    print(f"Workbook: {xlsx_path}")
    print(f"Per-sheet CSV: {csv_dir}")
    print(f"Models: {model_dir}")


if __name__ == "__main__":
    main()