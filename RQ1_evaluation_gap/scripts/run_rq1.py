#!/usr/bin/env python3
"""
Phase 2 (Leakage & Generalization) end-to-end runner.

Usage:
  python run_phase2_local.py --dataset_zip /path/to/Dynamic_Feature.zip --out_dir /path/to/phase2_out

Notes:
  - The dataset zip must contain CSVs named like: <index>_<so_id>_<FaultCategory>.csv
  - This script reads only the first 50 epochs (or fewer if run shorter).
  - If pdflatex is installed AND Phase2_Report.tex exists in out_dir, it will compile Phase2_Report.pdf.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score


K_LIST = [1, 3, 5, 10, 20, 50]
MAX_K = max(K_LIST)

# Scalar columns union across schemas (vector/list columns intentionally excluded)
COLS = [
    "train_loss","train_acc","val_loss","val_acc",
    "large_weight_count","acc_gap_too_big","loss_oscillation","dying_relu",
    "gradient_vanish","gradient_explode","decrease_acc_count","increase_loss_count",
    "cons_mean_weight_count","cons_std_weight_count","nan_weight_count","nan_gradients_count",
    "saturated_activation","mean_hvp","hvp_std","mean_gradient","gradient_std",
    "gradient_max","gradient_min","gradient_median","adjusted_lr",
    "mean_activation","std_activation","mean_grad","std_grad",
    "cpu_utilization","gpu_memory_utilization","memory_usage",
]
COL_IDX = {c: i for i, c in enumerate(COLS)}
PRIMARY_SLOPE_COLS = ["train_loss", "val_loss", "train_acc", "val_acc"]

CORE_SET = set(["Layer", "Hyperparameter", "Loss", "Optimization"])
FAMILY_MAP = {
    "Layer": "Architecture",
    "Activation": "Architecture",
    "Loss": "Objective",
    "Regularization": "Objective",
    "Hyperparameter": "Optimization",
    "Optimization": "Optimization",
}

FNAME_RE = re.compile(r".*/(\d+)_(\d+)_([A-Za-z]+)\.csv$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bool_to_float(x) -> float:
    s = str(x).strip().lower()
    if s == "true":
        return 1.0
    if s == "false":
        return 0.0
    try:
        return float(x)
    except Exception:
        return np.nan


def slope_from_arr(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    x = np.arange(len(y), dtype=float)[mask]
    yv = y[mask]
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return np.nan
    return float(((x - x_mean) * (yv - yv.mean())).sum() / denom)


def make_model(clip_val: float, seed: int) -> Pipeline:
    return Pipeline([
        ("clip", FunctionTransformer(lambda X: np.clip(X, -clip_val, clip_val), feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="liblinear",
            multi_class="ovr",
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )),
    ])


@dataclass
class Extracted:
    meta: pd.DataFrame
    features_by_k: Dict[int, pd.DataFrame]  # joined meta + features


def extract_rich_features(dataset_zip: Path, out_dir: Path) -> Extracted:
    """Extract rich features for all k, write CSVs, and return in-memory tables."""
    t0 = time.time()
    meta_rows: List[dict] = []
    feats_by_k: Dict[int, List[dict]] = {k: [] for k in K_LIST}

    with zipfile.ZipFile(dataset_zip, "r") as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        names.sort()

        for run_id, n in enumerate(names):
            m = FNAME_RE.match(n)
            if not m:
                continue
            idx, so_id, fault = int(m.group(1)), int(m.group(2)), m.group(3)

            with z.open(n) as f:
                df = pd.read_csv(f, nrows=MAX_K, low_memory=False)
            if len(df) == 0:
                continue  # crash: skip in phase 2

            if "saturated_activation" in df.columns:
                df["saturated_activation"] = df["saturated_activation"].map(bool_to_float)

            L = len(df)
            mat = np.full((L, len(COLS)), np.nan, dtype=float)
            for c in df.columns:
                if c in COL_IDX:
                    j = COL_IDX[c]
                    if c == "saturated_activation":
                        arr = df[c].to_numpy(dtype=float, copy=False)
                    else:
                        arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float, copy=False)
                    mat[:len(arr), j] = arr

            unstable = bool(((mat[:, COL_IDX["train_loss"]] > 1e6) | (mat[:, COL_IDX["val_loss"]] > 1e6)).any())
            meta_rows.append({
                "run_id": run_id,
                "file": n,
                "index": idx,
                "so_id": so_id,
                "fault_category": fault,
                "unstable_early": unstable,
            })

            mat0 = np.nan_to_num(mat, nan=0.0)
            ps = np.cumsum(mat0, axis=0)
            pc = np.cumsum(~np.isnan(mat), axis=0).astype(float)

            for k in K_LIST:
                k_eff = min(k, L)
                idx_k = k_eff - 1
                mean_vec = np.divide(ps[idx_k], pc[idx_k], out=np.full(len(COLS), np.nan), where=pc[idx_k] != 0)

                feat = {"run_id": run_id}
                for j, col in enumerate(COLS):
                    feat[f"{col}_e{k}_mean"] = float(mean_vec[j]) if not np.isnan(mean_vec[j]) else np.nan
                for col in PRIMARY_SLOPE_COLS:
                    j = COL_IDX[col]
                    feat[f"{col}_e{k}_slope"] = slope_from_arr(mat[:k_eff, j])

                feats_by_k[k].append(feat)

    meta = pd.DataFrame(meta_rows).set_index("run_id")
    meta.to_csv(out_dir / "rich_run_metadata.csv")

    joined_by_k: Dict[int, pd.DataFrame] = {}
    for k in K_LIST:
        fdf = pd.DataFrame(feats_by_k[k]).set_index("run_id")
        joined = meta.join(fdf, how="inner")
        joined.to_csv(out_dir / f"rich_features_k{k}.csv")
        joined_by_k[k] = joined

    print(f"[extract] non-empty runs: {len(meta)} | elapsed: {time.time()-t0:.1f}s")
    return Extracted(meta=meta, features_by_k=joined_by_k)


def feat_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.endswith("_mean") or c.endswith("_slope")]


def cv_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    protocol: str,
    clip_val: float,
    seed: int,
) -> np.ndarray:
    n = len(y)
    y_pred = np.empty(n, dtype=object)

    if protocol == "random":
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = cv.split(X, y)
    elif protocol == "group":
        cv = GroupKFold(n_splits=5)
        splits = cv.split(X, y, groups=groups)
    else:
        raise ValueError(protocol)

    for tr, te in splits:
        model = make_model(clip_val=clip_val, seed=seed)
        model.fit(X[tr], y[tr])
        y_pred[te] = model.predict(X[te])

    return y_pred


def balanced_accuracy_int(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    support = np.bincount(y_true, minlength=n_classes)
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
    return float(np.nanmean(recall))


def bootstrap_ci(
    y_true_int: np.ndarray,
    y_pred_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    B: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in unique}
    stats = np.empty(B)
    for i in range(B):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([idx_by[g] for g in sampled])
        stats[i] = balanced_accuracy_int(y_true_int[idx], y_pred_int[idx], n_classes)
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def compute_task_ci(pred_df: pd.DataFrame, n_classes: int, B: int) -> pd.DataFrame:
    rows = []
    for k in sorted(pred_df["k"].unique()):
        dfk = pred_df[pred_df["k"] == k]
        rand = dfk[dfk["protocol"] == "random"][["run_id", "so_id", "y_true", "y_pred"]].rename(columns={"y_pred": "y_pred_random"})
        grp = dfk[dfk["protocol"] == "group"][["run_id", "y_pred"]].rename(columns={"y_pred": "y_pred_group"})
        merged = rand.merge(grp, on="run_id", how="inner")

        labels = sorted(merged["y_true"].unique())
        label_to_int = {lab: i for i, lab in enumerate(labels)}
        y_true = merged["y_true"].map(label_to_int).to_numpy(dtype=int)
        y_pred_rand = merged["y_pred_random"].map(label_to_int).to_numpy(dtype=int)
        y_pred_grp = merged["y_pred_group"].map(label_to_int).to_numpy(dtype=int)
        groups = merged["so_id"].to_numpy()

        obs_rand = balanced_accuracy_int(y_true, y_pred_rand, n_classes)
        obs_grp = balanced_accuracy_int(y_true, y_pred_grp, n_classes)
        obs_gap = obs_rand - obs_grp

        lo_r, hi_r = bootstrap_ci(y_true, y_pred_rand, groups, n_classes, B=B, seed=0)
        lo_g, hi_g = bootstrap_ci(y_true, y_pred_grp, groups, n_classes, B=B, seed=1)

        # correlated bootstrap for gap
        rng = np.random.default_rng(2)
        unique = np.unique(groups)
        idx_by = {g: np.where(groups == g)[0] for g in unique}
        gap_stats = np.empty(B)
        for i in range(B):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([idx_by[g] for g in sampled])
            gap_stats[i] = balanced_accuracy_int(y_true[idx], y_pred_rand[idx], n_classes) - balanced_accuracy_int(y_true[idx], y_pred_grp[idx], n_classes)
        lo_gap, hi_gap = float(np.quantile(gap_stats, 0.025)), float(np.quantile(gap_stats, 0.975))

        rows.append({
            "k": int(k),
            "random_obs": obs_rand, "random_ci_low": lo_r, "random_ci_high": hi_r,
            "group_obs": obs_grp, "group_ci_low": lo_g, "group_ci_high": hi_g,
            "gap_obs": obs_gap, "gap_ci_low": lo_gap, "gap_ci_high": hi_gap,
            "n": len(merged), "n_groups": len(unique),
        })
    return pd.DataFrame(rows)


def plot_k_sweep(ci_df: pd.DataFrame, title: str, baseline: float, out_path: Path) -> None:
    ks = ci_df["k"].to_numpy()
    plt.figure(figsize=(5.5, 3.2))
    plt.plot(ks, ci_df["random_obs"], marker="o", label="Random CV")
    plt.fill_between(ks, ci_df["random_ci_low"], ci_df["random_ci_high"], alpha=0.2)
    plt.plot(ks, ci_df["group_obs"], marker="s", label="Group CV (by so_id)")
    plt.fill_between(ks, ci_df["group_ci_low"], ci_df["group_ci_high"], alpha=0.2)
    plt.axhline(baseline, linestyle="--", linewidth=1, label=f"Chance (1/{int(1/baseline)})")
    plt.xlabel("Epoch budget k (first k epochs)")
    plt.ylabel("Balanced accuracy")
    plt.title(title)
    plt.xticks(ks, ks)
    plt.ylim(0, 1)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_soid(summary_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(5.5, 3.2))
    plt.plot(summary_df["k"], summary_df["accuracy"], marker="o", label="Top-1 accuracy")
    plt.plot(summary_df["k"], summary_df["balanced_accuracy"], marker="s", label="Balanced accuracy")
    plt.xlabel("Epoch budget k (first k epochs)")
    plt.ylabel("Score")
    plt.title("Program fingerprinting: predicting so_id from early dynamics")
    plt.xticks(summary_df["k"], summary_df["k"])
    plt.ylim(0, 1)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_permutation_ecdf(perm_df: pd.DataFrame, obs_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(5.5, 3.2))
    for protocol, dfp in perm_df.groupby("protocol"):
        xs = np.sort(dfp["balanced_accuracy"].to_numpy())
        ys = np.arange(1, len(xs) + 1) / len(xs)
        plt.step(xs, ys, where="post", label=f"Permuted within so_id ({protocol} CV)")
    for _, row in obs_df.iterrows():
        plt.axvline(row["balanced_accuracy"], linestyle="--", linewidth=1, label=f"Observed ({row['protocol']} CV)")
    plt.axvline(1/6, linestyle=":", linewidth=1, label="Chance (1/6)")
    plt.xlabel("Balanced accuracy (k=5)")
    plt.ylabel("ECDF")
    plt.title("Within-program label permutation: random CV remains inflated")
    plt.ylim(0, 1)
    plt.legend(frameon=False, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def build_report_if_possible(out_dir: Path) -> None:
    if not (out_dir / "Phase2_Report.tex").exists():
        return
    if shutil.which("pdflatex") is None:
        print("[report] pdflatex not found; skipping PDF report compilation.")
        return
    cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "Phase2_Report.tex"]
    res = subprocess.run(cmd, cwd=out_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        print(res.stdout.decode("utf-8", "ignore")[-2000:])
        raise RuntimeError("pdflatex failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_zip", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--boot", default=400, type=int, help="Bootstrap replicates (cluster resample by so_id)")
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--clip", default=1e12, type=float, help="Clip features to +/- this value before scaling")
    ap.add_argument("--perm_random", default=25, type=int, help="Permutations (random CV) for permutation test")
    ap.add_argument("--perm_group", default=10, type=int, help="Permutations (group CV) for permutation test")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    extracted = extract_rich_features(args.dataset_zip, args.out_dir)

    # --- fault6 ---
    pred_rows = []
    for k, df in extracted.features_by_k.items():
        X = df[feat_cols(df)].to_numpy(dtype=float)
        y = df["fault_category"].to_numpy()
        groups = df["so_id"].to_numpy()
        run_ids = df.index.to_numpy()
        for protocol in ["random", "group"]:
            y_pred = cv_oof_predictions(X, y, groups, protocol, clip_val=args.clip, seed=args.seed)
            pred_rows.append(pd.DataFrame({
                "run_id": run_ids, "so_id": groups, "k": k, "protocol": protocol,
                "y_true": y, "y_pred": y_pred,
            }))
    fault6_pred = pd.concat(pred_rows, ignore_index=True)
    fault6_pred.to_csv(args.out_dir / "fault6_rich_oof_predictions.csv", index=False)
    fault6_ci = compute_task_ci(fault6_pred, n_classes=6, B=args.boot)
    fault6_ci.to_csv(args.out_dir / "fault6_rich_balanced_accuracy_ci.csv", index=False)
    plot_k_sweep(fault6_ci, "Fault-type classification (6 classes): leakage vs generalization", baseline=1/6,
                out_path=args.out_dir / "fig_fault6_k_sweep.pdf")

    # --- fault4_core ---
    pred_rows = []
    for k, df in extracted.features_by_k.items():
        d = df[df["fault_category"].isin(CORE_SET)].copy()
        X = d[feat_cols(d)].to_numpy(dtype=float)
        y = d["fault_category"].to_numpy()
        groups = d["so_id"].to_numpy()
        run_ids = d.index.to_numpy()
        for protocol in ["random", "group"]:
            y_pred = cv_oof_predictions(X, y, groups, protocol, clip_val=args.clip, seed=args.seed)
            pred_rows.append(pd.DataFrame({
                "run_id": run_ids, "so_id": groups, "k": k, "protocol": protocol,
                "y_true": y, "y_pred": y_pred,
            }))
    fault4_pred = pd.concat(pred_rows, ignore_index=True)
    fault4_pred.to_csv(args.out_dir / "fault4_rich_oof_predictions.csv", index=False)
    fault4_ci = compute_task_ci(fault4_pred, n_classes=4, B=args.boot)
    fault4_ci.to_csv(args.out_dir / "fault4_rich_balanced_accuracy_ci.csv", index=False)
    plot_k_sweep(fault4_ci, "Fault-type classification (4 core classes): leakage vs generalization", baseline=1/4,
                out_path=args.out_dir / "fig_fault4_k_sweep.pdf")

    # --- family3 ---
    pred_rows = []
    for k, df in extracted.features_by_k.items():
        X = df[feat_cols(df)].to_numpy(dtype=float)
        y = df["fault_category"].map(FAMILY_MAP).to_numpy()
        groups = df["so_id"].to_numpy()
        run_ids = df.index.to_numpy()
        for protocol in ["random", "group"]:
            y_pred = cv_oof_predictions(X, y, groups, protocol, clip_val=args.clip, seed=args.seed)
            pred_rows.append(pd.DataFrame({
                "run_id": run_ids, "so_id": groups, "k": k, "protocol": protocol,
                "y_true": y, "y_pred": y_pred,
            }))
    fam_pred = pd.concat(pred_rows, ignore_index=True)
    fam_pred.to_csv(args.out_dir / "family3_rich_oof_predictions.csv", index=False)
    fam_ci = compute_task_ci(fam_pred, n_classes=3, B=args.boot)
    fam_ci.to_csv(args.out_dir / "family3_rich_balanced_accuracy_ci.csv", index=False)
    plot_k_sweep(fam_ci, "Fault-family classification (3 classes): leakage vs generalization", baseline=1/3,
                out_path=args.out_dir / "fig_family3_k_sweep.pdf")

    # --- stable-only check (fault6, k=5) ---
    df5 = extracted.features_by_k[5]
    stable = df5[df5["unstable_early"] == False].copy()
    X = stable[feat_cols(stable)].to_numpy(dtype=float)
    y = stable["fault_category"].to_numpy()
    groups = stable["so_id"].to_numpy()
    run_ids = stable.index.to_numpy()
    rows = []
    for protocol in ["random", "group"]:
        y_pred = cv_oof_predictions(X, y, groups, protocol, clip_val=args.clip, seed=args.seed)
        rows.append({
            "task": "fault6", "subset": "stable", "k": 5, "protocol": protocol,
            "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
            "accuracy": float(accuracy_score(y, y_pred)),
            "n": int(len(y)), "n_groups": int(len(np.unique(groups))),
        })
        pd.DataFrame({
            "run_id": run_ids, "so_id": groups, "k": 5, "protocol": protocol,
            "y_true": y, "y_pred": y_pred,
        }).to_csv(args.out_dir / f"fault6_stable_k5_{protocol}.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out_dir / "fault6_rich_stable_summary_k5.csv", index=False)

    # --- so_id fingerprinting ---
    soid_rows = []
    soid_pred_rows = []
    for k, df in extracted.features_by_k.items():
        X = df[feat_cols(df)].to_numpy(dtype=float)
        y = df["so_id"].to_numpy(dtype=int)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        y_pred = np.empty(len(y), dtype=int)
        for tr, te in cv.split(X, y):
            model = make_model(clip_val=args.clip, seed=args.seed)
            model.fit(X[tr], y[tr])
            y_pred[te] = model.predict(X[te])
        soid_rows.append({
            "k": k,
            "accuracy": float(accuracy_score(y, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
            "n": int(len(y)),
            "n_classes": int(len(np.unique(y))),
        })
        soid_pred_rows.append(pd.DataFrame({"run_id": df.index.to_numpy(), "k": k, "so_id_true": y, "so_id_pred": y_pred}))
    soid_summary = pd.DataFrame(soid_rows)
    soid_summary.to_csv(args.out_dir / "soid_fingerprinting_summary.csv", index=False)
    pd.concat(soid_pred_rows, ignore_index=True).to_csv(args.out_dir / "soid_fingerprinting_predictions.csv", index=False)
    plot_soid(soid_summary, args.out_dir / "fig_soid_fingerprinting.pdf")

    # --- within-program label permutation (fault6, k=5) ---
    df = extracted.features_by_k[5]
    X = df[feat_cols(df)].to_numpy(dtype=float)
    y_true = df["fault_category"].to_numpy()
    groups = df["so_id"].to_numpy()
    unique_groups = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in unique_groups}
    rng = np.random.default_rng(args.seed)

    def cv_balacc(y_labels: np.ndarray, protocol: str) -> float:
        y_pred = cv_oof_predictions(X, y_labels, groups, protocol, clip_val=args.clip, seed=args.seed)
        return float(balanced_accuracy_score(y_labels, y_pred))

    obs_random = cv_balacc(y_true, "random")
    obs_group = cv_balacc(y_true, "group")
    pd.DataFrame([
        {"protocol": "random", "balanced_accuracy": obs_random, "label": "observed_true_labels"},
        {"protocol": "group", "balanced_accuracy": obs_group, "label": "observed_true_labels"},
    ]).to_csv(args.out_dir / "fault6_k5_observed_balanced_accuracy.csv", index=False)

    perm_rows = []
    for i in range(args.perm_random):
        y_perm = y_true.copy()
        for g, idxs in idx_by.items():
            y_perm[idxs] = rng.permutation(y_perm[idxs])
        perm_rows.append({"perm": i, "protocol": "random", "balanced_accuracy": cv_balacc(y_perm, "random")})
    for i in range(args.perm_group):
        y_perm = y_true.copy()
        for g, idxs in idx_by.items():
            y_perm[idxs] = rng.permutation(y_perm[idxs])
        perm_rows.append({"perm": i, "protocol": "group", "balanced_accuracy": cv_balacc(y_perm, "group")})
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(args.out_dir / "fault6_k5_within_group_permutation.csv", index=False)
    plot_permutation_ecdf(perm_df, pd.read_csv(args.out_dir / "fault6_k5_observed_balanced_accuracy.csv"),
                          args.out_dir / "fig_fault6_k5_permutation_ecdf.pdf")

    # --- report (optional) ---
    build_report_if_possible(args.out_dir)

    # --- manifest ---
    manifest = {
        "dataset_zip": str(args.dataset_zip),
        "dataset_sha256": sha256_file(args.dataset_zip),
        "outputs": {},
    }
    for p in sorted(args.out_dir.glob("*")):
        if p.is_file():
            manifest["outputs"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    (args.out_dir / "phase2_manifest.json").write_text(json.dumps(manifest, indent=2))

    print("[done] outputs written to:", str(args.out_dir))


if __name__ == "__main__":
    main()
