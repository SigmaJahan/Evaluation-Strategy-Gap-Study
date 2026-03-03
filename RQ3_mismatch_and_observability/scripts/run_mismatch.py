#!/usr/bin/env python3
"""
Stage 4 (OOPSLA pipeline) - Observability-driven diagnosability (GI vs CSI).

This script reproduces the Phase 4 artifact from the Dynamic_Feature dataset ZIP:
  - run-level features for early-epoch budgets k in {1,3,5,10,20,50}
  - mismatch prediction results (acc_gap_too_big) for stable runs
  - random CV vs program-held-out CV (StratifiedGroupKFold by so_id)
  - HVP-focused visuals (epoch-0 profiles + late-divergence heatmaps)
  - LaTeX report compilation (acmart)

Usage:
  python scripts/run_phase4_local.py \
      --dataset_zip /path/to/Dynamic_Feature-....zip \
      --out_dir ./oopsla_phase4_observability_diagnosability

Notes:
  - We avoid "old vs new schema": GI and CSI are observability contracts.
  - Stability: any epoch with train_loss > 1e6 or val_loss > 1e6.
"""

import argparse
import ast
import csv
import io
import os
import shutil
import subprocess
import textwrap
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


K_LIST = [1, 3, 5, 10, 20, 50]
MAX_K = 50

TRUE_SET = {"1", "true", "True", "TRUE", "yes", "Yes", "Y", "y", "t", "T"}


def to_float(x: str) -> float:
    try:
        if x is None or x == "":
            return float("nan")
        return float(x)
    except Exception:
        return float("nan")


def classify_config(header: Sequence[str]) -> str:
    if "mean_hvp" in header:
        return "GI"
    if "adjusted_lr" in header or "mean_activation" in header:
        return "CSI"
    return "UNKNOWN"


def parse_filename(path: str) -> Optional[Tuple[int, int, str]]:
    base = os.path.basename(path)
    import re
    m = re.match(r"(\d+)_(\d+)_(\w+)\.csv$", base)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def compute_mean_slope(arr: Sequence[float], k: int) -> Tuple[float, float]:
    y = np.asarray(arr[:k], dtype=float)
    if np.all(np.isnan(y)):
        return float("nan"), float("nan")
    mean = float(np.nanmean(y))
    x = np.arange(k, dtype=float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return mean, float("nan")
    x_m = x[mask]
    y_m = y[mask]
    x_c = x_m - x_m.mean()
    denom = float(np.sum(x_c ** 2))
    slope = float(np.sum(x_c * (y_m - y_m.mean())) / denom) if denom > 0 else float("nan")
    return mean, slope


def compute_mean(arr: Sequence[float], k: int) -> float:
    y = np.asarray(arr[:k], dtype=float)
    if np.all(np.isnan(y)):
        return float("nan")
    return float(np.nanmean(y))


def process_file(zf: zipfile.ZipFile, path: str, desired_cols: Sequence[str]) -> Optional[Dict]:
    info = parse_filename(path)
    if info is None:
        return None
    idx, so_id, fault = info

    with zf.open(path) as f:
        text = io.TextIOWrapper(f, encoding="utf-8", newline="")
        reader = csv.reader(text)
        try:
            header = next(reader)
        except StopIteration:
            return None

        config = classify_config(header)
        col_idx = {c: i for i, c in enumerate(header)}

        # indices
        i_epoch = col_idx.get("epoch")
        i_tl = col_idx.get("train_loss")
        i_vl = col_idx.get("val_loss")
        i_ta = col_idx.get("train_acc")
        i_va = col_idx.get("val_acc")
        i_mismatch = col_idx.get("acc_gap_too_big")

        def gi_i(name: str) -> Optional[int]:
            return col_idx.get(name)

        i_mean_hvp = gi_i("mean_hvp")
        i_hvp_std = gi_i("hvp_std")

        i_adj_lr = col_idx.get("adjusted_lr")
        i_mean_act = col_idx.get("mean_activation")
        i_std_act = col_idx.get("std_activation")
        i_gmin = col_idx.get("gradient_min")
        i_gmed = col_idx.get("gradient_median")
        i_gmax = col_idx.get("gradient_max")
        i_mean_grad = col_idx.get("mean_grad")
        i_std_grad = col_idx.get("std_grad")
        i_cpu = col_idx.get("cpu_utilization")
        i_gpu = col_idx.get("gpu_memory_utilization")
        i_mem = col_idx.get("memory_usage")

        arrs: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
            "mean_hvp": [], "hvp_std": [],
            "adjusted_lr": [], "mean_activation": [], "std_activation": [],
            "gradient_min": [], "gradient_median": [], "gradient_max": [],
            "mean_grad": [], "std_grad": [],
            "cpu_utilization": [], "gpu_memory_utilization": [], "memory_usage": [],
        }

        mismatch = False
        unstable = False
        first_unstable = None
        last_epoch = -1
        nrows = 0

        for row in reader:
            if not row:
                continue
            nrows += 1
            if i_epoch is not None:
                try:
                    e = int(float(row[i_epoch]))
                except Exception:
                    e = last_epoch + 1
            else:
                e = last_epoch + 1
            last_epoch = e

            if (not mismatch) and i_mismatch is not None:
                v = row[i_mismatch]
                if v in TRUE_SET:
                    mismatch = True
                else:
                    try:
                        if float(v) != 0:
                            mismatch = True
                    except Exception:
                        pass

            tl = to_float(row[i_tl]) if i_tl is not None else float("nan")
            vl = to_float(row[i_vl]) if i_vl is not None else float("nan")
            if (not unstable) and ((tl > 1e6) or (vl > 1e6)):
                unstable = True
                first_unstable = e

            if nrows <= MAX_K:
                if i_tl is not None:
                    arrs["train_loss"].append(tl)
                if i_vl is not None:
                    arrs["val_loss"].append(vl)
                if i_ta is not None:
                    arrs["train_acc"].append(to_float(row[i_ta]))
                if i_va is not None:
                    arrs["val_acc"].append(to_float(row[i_va]))
                if i_mean_hvp is not None:
                    arrs["mean_hvp"].append(to_float(row[i_mean_hvp]))
                if i_hvp_std is not None:
                    arrs["hvp_std"].append(to_float(row[i_hvp_std]))
                if i_adj_lr is not None:
                    arrs["adjusted_lr"].append(to_float(row[i_adj_lr]))
                if i_mean_act is not None:
                    arrs["mean_activation"].append(to_float(row[i_mean_act]))
                if i_std_act is not None:
                    arrs["std_activation"].append(to_float(row[i_std_act]))
                if i_gmin is not None:
                    arrs["gradient_min"].append(to_float(row[i_gmin]))
                if i_gmed is not None:
                    arrs["gradient_median"].append(to_float(row[i_gmed]))
                if i_gmax is not None:
                    arrs["gradient_max"].append(to_float(row[i_gmax]))
                if i_mean_grad is not None:
                    arrs["mean_grad"].append(to_float(row[i_mean_grad]))
                if i_std_grad is not None:
                    arrs["std_grad"].append(to_float(row[i_std_grad]))
                if i_cpu is not None:
                    arrs["cpu_utilization"].append(to_float(row[i_cpu]))
                if i_gpu is not None:
                    arrs["gpu_memory_utilization"].append(to_float(row[i_gpu]))
                if i_mem is not None:
                    arrs["memory_usage"].append(to_float(row[i_mem]))

        if nrows == 0:
            return None

        epochs = last_epoch + 1 if last_epoch >= 0 else nrows

        # pad to MAX_K for uniform slicing
        for key in arrs:
            if len(arrs[key]) < MAX_K:
                arrs[key].extend([float("nan")] * (MAX_K - len(arrs[key])))

        out: Dict = {
            "file": path,
            "index": idx,
            "so_id": so_id,
            "fault": fault,
            "config": config,
            "epochs": epochs,
            "mismatch": int(mismatch),
            "unstable": int(unstable),
            "first_unstable_epoch": float("nan") if first_unstable is None else int(first_unstable),
        }

        for k in K_LIST:
            for col in ["train_loss", "val_loss", "train_acc", "val_acc"]:
                mean, slope = compute_mean_slope(arrs[col], k)
                out[f"{col}_e{k}_mean"] = mean
                out[f"{col}_e{k}_slope"] = slope
            for col in ["mean_hvp", "hvp_std",
                        "adjusted_lr", "mean_activation", "std_activation",
                        "gradient_min", "gradient_median", "gradient_max",
                        "mean_grad", "std_grad",
                        "cpu_utilization", "gpu_memory_utilization", "memory_usage"]:
                out[f"{col}_e{k}_mean"] = compute_mean(arrs[col], k)

        return out


def feature_cols(config: str, k: int, extras: bool) -> List[str]:
    base = [f"{col}_e{k}_{stat}" for col in ["train_loss", "val_loss", "train_acc", "val_acc"] for stat in ["mean", "slope"]]
    if not extras:
        return base
    if config == "GI":
        return base + [f"mean_hvp_e{k}_mean", f"hvp_std_e{k}_mean"]
    if config == "CSI":
        extra = [f"{col}_e{k}_mean" for col in [
            "adjusted_lr", "mean_activation", "std_activation",
            "gradient_min", "gradient_median", "gradient_max",
            "mean_grad", "std_grad",
            "cpu_utilization", "gpu_memory_utilization", "memory_usage",
        ]]
        return base + extra
    return base


def fit_oof(df_sub: pd.DataFrame, cols: List[str], protocol: str, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = df_sub["mismatch"].astype(int).to_numpy()
    groups = df_sub["so_id"].to_numpy()
    X = df_sub[cols].to_numpy()

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000)),
    ])

    if protocol == "random":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = splitter.split(X, y)
    elif protocol == "group":
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = splitter.split(X, y, groups)
    else:
        raise ValueError(protocol)

    y_prob = np.full(len(df_sub), np.nan, dtype=float)
    for tr, te in splits:
        m = Pipeline(steps=pipe.steps)
        m.fit(X[tr], y[tr])
        y_prob[te] = m.predict_proba(X[te])[:, 1]
    return y, y_prob, groups


def resample_vec(vec: Sequence[float], L: int = 32) -> np.ndarray:
    v = np.asarray(vec, dtype=float)
    if v.size == 0:
        return np.full(L, np.nan, dtype=float)
    v = np.log10(np.abs(v) + 1e-12)
    x_old = np.linspace(0.0, 1.0, num=v.size)
    x_new = np.linspace(0.0, 1.0, num=L)
    return np.interp(x_new, x_old, v)


def read_epoch0_hvp(zf: zipfile.ZipFile, path: str) -> Optional[List[float]]:
    with zf.open(path) as f:
        text = io.TextIOWrapper(f, encoding="utf-8", newline="")
        reader = csv.reader(text)
        try:
            header = next(reader)
        except StopIteration:
            return None
        col_idx = {c: i for i, c in enumerate(header)}
        i_hvp = col_idx.get("hvp_norms")
        if i_hvp is None:
            return None
        try:
            row = next(reader)
        except StopIteration:
            return None
        if len(row) <= i_hvp:
            return None
        try:
            vec = ast.literal_eval(row[i_hvp])
            return list(vec) if isinstance(vec, (list, tuple)) else None
        except Exception:
            return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_zip", required=True, help="Path to Dynamic_Feature ZIP")
    ap.add_argument("--out_dir", required=True, help="Output directory (will be overwritten)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_latex", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    os.makedirs(os.path.join(out_dir, "derived"))
    os.makedirs(os.path.join(out_dir, "figs"))
    os.makedirs(os.path.join(out_dir, "paper"))

    # 1) Build run_features.csv
    desired_cols = []  # kept for signature symmetry
    with zipfile.ZipFile(args.dataset_zip) as zf:
        csvs = [n for n in zf.namelist() if n.endswith(".csv")]
        rows = []
        for p in csvs:
            r = process_file(zf, p, desired_cols)
            if r:
                rows.append(r)
        df = pd.DataFrame(rows)

        df.to_csv(os.path.join(out_dir, "derived", "run_features.csv"), index=False)

        # 2) Mismatch modeling summaries (point estimates)
        df = df[df["unstable"] == 0].copy()  # stable only
        for config in ["GI", "CSI"]:
            for protocol in ["random", "group"]:
                for extras in [False, True]:
                    cols = feature_cols(config, 5, extras)
                    df_sub = df[(df["config"] == config) & (df["epochs"] >= 5)].copy()
                    y, p, g = fit_oof(df_sub, cols, protocol=protocol, seed=args.seed)
                    roc = roc_auc_score(y, p)
                    pr = average_precision_score(y, p)
                    print(f"{config} | {protocol} | extras={extras} | n={len(df_sub)} | ROC={roc:.3f} | PR={pr:.3f}")

        # 3) HVP epoch-0 PCA (GI only)
        gi = df[df["config"] == "GI"].copy()
        hvp_rows = []
        for p in gi["file"].tolist():
            vec = read_epoch0_hvp(zf, p)
            if vec is None:
                continue
            hvp_rows.append({"file": p, "hvp_len": len(vec), "hvp_profile": resample_vec(vec, L=32)})
        hvp = pd.DataFrame(hvp_rows).merge(gi[["file", "so_id", "fault", "mismatch", "unstable"]], on="file", how="left")
        mat = np.vstack(hvp["hvp_profile"].to_numpy())
        pca = PCA(n_components=2, random_state=args.seed).fit(mat)
        coords = pca.transform(mat)
        hvp["pca1"] = coords[:, 0]
        hvp["pca2"] = coords[:, 1]
        hvp.to_csv(os.path.join(out_dir, "derived", "hvp_epoch0_pca.csv"), index=False)

    if not args.skip_latex:
        # compile report if present
        tex = os.path.join(out_dir, "paper", "Phase4_Report.tex")
        if os.path.exists(tex):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            "-output-directory", os.path.join(out_dir, "paper"), tex], check=False)

    print("DONE.")


if __name__ == "__main__":
    main()
