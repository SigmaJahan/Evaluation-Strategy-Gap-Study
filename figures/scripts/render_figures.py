#!/usr/bin/env python3
"""
render_figures.py
Generate all paper figures for the ICSME 2026 submission.
Outputs PDF to figures/pdf/. No plot titles -- captions carry that burden.
Usage:
    python3 figures/scripts/render_figures.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent   # repo root
P2   = ROOT / "RQ1_evaluation_gap" / "derived"          # RQ1 gap metrics
P2b  = ROOT / "RQ1_evaluation_gap" / "derived"          # RQ1 controls/fingerprinting
P3   = ROOT / "RQ2_instability_and_triage" / "derived"  # RQ2 instability/triage
P5   = ROOT / "RQ2_instability_and_triage" / "derived"  # RQ2 phenotype outputs
P4   = ROOT / "RQ3_mismatch_and_observability" / "derived"  # RQ3 mismatch outputs
OUT  = ROOT / "figures" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
BLUE   = "#4C78A8"
RED    = "#E45756"
GREEN  = "#54A24B"
ORANGE = "#F58518"
PURPLE = "#79706E"
TEAL   = "#4CBCBD"
GREY   = "#9E9E9E"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,     # kept for potential future use; no titles are set
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"  saved {name}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def chance(n: int) -> float:
    return 1.0 / n


def k_ticks(ks):
    return [str(k) for k in ks]


# ---------------------------------------------------------------------------
# Fig 1: Instability timing lollipop
# ---------------------------------------------------------------------------
def fig_instability_timing() -> None:
    df = pd.read_csv(P3 / "instability_timing.csv")
    # cols: first_instability_epoch, count
    df = df.sort_values("first_instability_epoch")
    x = df["first_instability_epoch"].to_numpy(dtype=float)
    y = df["count"].to_numpy(dtype=float)
    total = y.sum()
    pct0 = y[x == 0].sum() / total * 100

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.vlines(x, 0, y, color=BLUE, lw=2.5, alpha=0.9, zorder=2)
    ax.scatter(x, y, s=60, color=BLUE, edgecolor="white", lw=0.7, zorder=3)
    for xi, yi in zip(x, y):
        ax.text(xi, yi + 4, f"{int(yi)}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xlabel("First instability epoch")
    ax.set_ylabel("Unstable runs (count)")
    ax.set_xticks(x)
    ax.annotate(
        f"epoch 0: {pct0:.2f}% of {int(total)}",
        xy=(0, y[x == 0][0]),
        xytext=(2, y[x == 0][0] * 0.6),
        arrowprops={"arrowstyle": "->", "lw": 1.0, "color": RED},
        color=RED, fontsize=8,
    )
    save("fig_instability_timing.pdf")
    # lollipop variant is the same figure
    import shutil
    shutil.copy(OUT / "fig_instability_timing.pdf",
                OUT / "fig_instability_timing_lollipop.pdf")
    print("  saved fig_instability_timing_lollipop.pdf (copy)")


# ---------------------------------------------------------------------------
# Fig 2: Leakage k-sweep (fault6)
# ---------------------------------------------------------------------------
def fig_leakage_fault6_k_sweep() -> None:
    df = pd.read_csv(P2 / "fault6_rich_balanced_accuracy_ci.csv")
    ks = df["k"].to_numpy()
    rand = df["random_obs"].to_numpy()
    rand_lo, rand_hi = df["random_ci_low"].to_numpy(), df["random_ci_high"].to_numpy()
    grp  = df["group_obs"].to_numpy()
    grp_lo, grp_hi = df["group_ci_low"].to_numpy(), df["group_ci_high"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(ks, rand, marker="o", lw=1.8, color=GREEN, label="Random CV")
    ax.fill_between(ks, rand_lo, rand_hi, color=GREEN, alpha=0.15)
    ax.plot(ks, grp,  marker="s", lw=1.8, color=RED,   label="Group CV (by so\_id)")
    ax.fill_between(ks, grp_lo, grp_hi, color=RED, alpha=0.15)
    ax.axhline(chance(6), ls=":", lw=1.2, color=GREY, label="Chance (1/6)")
    ax.set_xlabel("Epoch budget $k$ (first $k$ epochs)")
    ax.set_ylabel("Balanced accuracy")
    ax.set_xticks(ks); ax.set_xticklabels(k_ticks(ks))
    ax.legend(frameon=True)
    ax.set_ylim(0.0, 0.55)
    save("fig_leakage_fault6_k_sweep.pdf")


# ---------------------------------------------------------------------------
# Fig 3: Within-program label permutation ECDF (fault6, k=5)
# ---------------------------------------------------------------------------
def fig_leakage_perm_fault6_k5() -> None:
    perm = pd.read_csv(P2b / "fault6_k5_within_group_permutation.csv")
    obs  = pd.read_csv(P2b / "fault6_k5_observed_balanced_accuracy.csv")

    # perm cols: perm, protocol, balanced_accuracy
    # obs  cols: protocol, balanced_accuracy, label
    perm_rand = np.sort(perm[perm["protocol"] == "random"]["balanced_accuracy"].values)
    perm_grp  = np.sort(perm[perm["protocol"] == "group"]["balanced_accuracy"].values)
    obs_rand  = obs[obs["protocol"] == "random"]["balanced_accuracy"].values[0]
    obs_grp   = obs[obs["protocol"] == "group"]["balanced_accuracy"].values[0]

    def ecdf_xy(v):
        s = np.sort(v)
        return s, np.arange(1, len(s) + 1) / len(s)

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xr, yr = ecdf_xy(perm_rand)
    xg, yg = ecdf_xy(perm_grp)
    ax.plot(xr, yr, color=GREEN, lw=1.8, label="Permuted (random CV)")
    ax.plot(xg, yg, color=RED,   lw=1.8, label="Permuted (group CV)")
    ax.axvline(obs_rand, ls="--", lw=1.4, color=GREEN, label=f"Observed random CV ({obs_rand:.3f})")
    ax.axvline(obs_grp,  ls="--", lw=1.4, color=RED,   label=f"Observed group CV  ({obs_grp:.3f})")
    ax.axvline(chance(6), ls=":", lw=1.2, color=GREY,  label="Chance (1/6)")
    ax.set_xlabel("Balanced accuracy ($k=5$)")
    ax.set_ylabel("ECDF")
    ax.legend(frameon=True, fontsize=7.5)
    save("fig_leakage_perm_fault6_k5.pdf")


# ---------------------------------------------------------------------------
# Fig 4: Program fingerprinting k-sweep
# ---------------------------------------------------------------------------
def fig_program_fingerprinting() -> None:
    df = pd.read_csv(P2b / "soid_fingerprinting_summary.csv")
    # cols: k, accuracy, balanced_accuracy, n, n_classes
    ks = df["k"].to_numpy()
    acc = df["accuracy"].to_numpy()
    ba  = df["balanced_accuracy"].to_numpy()

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.plot(ks, acc, marker="o", lw=1.8, color=BLUE,   label="Top-1 accuracy")
    ax.plot(ks, ba,  marker="s", lw=1.8, color=ORANGE, label="Balanced accuracy")
    ax.axhline(1 / df["n_classes"].iloc[0], ls=":", lw=1.2, color=GREY,
               label=f"Chance (1/{df['n_classes'].iloc[0]})")
    ax.set_xlabel("Epoch budget $k$ (first $k$ epochs)")
    ax.set_ylabel("Score")
    ax.set_xticks(ks); ax.set_xticklabels(k_ticks(ks))
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=True)
    save("fig_program_fingerprinting.pdf")


# ---------------------------------------------------------------------------
# Fig 5: Normalization controls bar chart
# ---------------------------------------------------------------------------
def fig_normalization_controls() -> None:
    # Published values: fault6 BA and soid accuracy, raw vs per-program normalized
    # Raw:      fault6_BA=0.468 (random CV k=5), soid_acc=0.617
    # Normed:   fault6_BA=0.158, soid_acc=0.096  (computed in Issue 9)
    labels = ["Fault-type BA\n(random CV, $k=5$)", "Program-ID acc\n(random CV, $k=5$)"]
    raw    = [0.468, 0.617]
    normed = [0.158, 0.096]
    x = np.arange(len(labels))
    w = 0.32

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    b1 = ax.bar(x - w/2, raw,    w, color=BLUE,   alpha=0.85, label="Raw features")
    b2 = ax.bar(x + w/2, normed, w, color=ORANGE, alpha=0.85, label="Per-program normalized")

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=True)
    save("fig_normalization_controls.pdf")


# ---------------------------------------------------------------------------
# Fig 6: Instability timing -- AUC vs k (base vs base+curv)
# ---------------------------------------------------------------------------
def fig_instability_auc_vs_k() -> None:
    df = pd.read_csv(P3 / "instability_model_metrics_groupcv.csv")
    base  = df[df["variant"] == "base"].sort_values("k")
    curv  = df[df["variant"] == "base+curv"].sort_values("k")

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(base["k"], base["roc_auc"], marker="o", lw=1.8, color=BLUE,   label="base")
    ax.fill_between(base["k"], base["roc_auc_lo"], base["roc_auc_hi"],
                    color=BLUE, alpha=0.15)
    ax.plot(curv["k"], curv["roc_auc"], marker="s", lw=1.8, color=RED,    label="base+curv")
    ax.fill_between(curv["k"], curv["roc_auc_lo"], curv["roc_auc_hi"],
                    color=RED, alpha=0.15)
    ax.set_xlabel("Epoch budget $k$ (first $k$ epochs)")
    ax.set_ylabel("ROC-AUC (grouped by so\_id)")
    ks = sorted(df["k"].unique())
    ax.set_xticks(ks); ax.set_xticklabels(k_ticks(ks))
    ax.set_ylim(0.5, 1.02)
    ax.legend(frameon=True)
    save("fig_instability_auc_vs_k.pdf")

    # stage3 variant is same figure (used in a different LaTeX float)
    import shutil
    shutil.copy(OUT / "fig_instability_auc_vs_k.pdf",
                OUT / "fig_instability_auc_vs_k_stage3.pdf")
    print("  saved fig_instability_auc_vs_k_stage3.pdf (copy)")


# ---------------------------------------------------------------------------
# Fig 7: Quintile risk plots (mean HVP and gradient std)
# ---------------------------------------------------------------------------
def _quintile_plot(metric_name: str, ylabel: str, out_name: str) -> None:
    df = pd.read_csv(P3 / "quintile_instability_risk.csv")
    # cols: quintile, instability_rate, ci_lo, ci_hi, metric
    sub = df[df["metric"] == metric_name].sort_values("quintile")
    q   = sub["quintile"].to_numpy(dtype=int)
    p   = sub["instability_rate"].to_numpy()
    lo  = sub["ci_lo"].to_numpy()
    hi  = sub["ci_hi"].to_numpy()

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.plot(q, p, color=PURPLE, lw=1.8, marker="o")
    ax.fill_between(q, lo, hi, color=PURPLE, alpha=0.18)
    ax.set_xticks(q)
    ax.set_xticklabels([f"Q{i}" for i in q])
    ax.set_xlabel("Within-program quintile (Q1=lowest, Q5=highest)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(hi) * 1.25)
    save(out_name)


def fig_quintile_risk() -> None:
    _quintile_plot("mean_hvp_e0",    "Instability rate", "fig_quintile_risk_mean_hvp.pdf")
    _quintile_plot("gradient_std_e0","Instability rate", "fig_quintile_risk_gradient_std.pdf")


# ---------------------------------------------------------------------------
# Fig 8: Phenotypes PCA (K=7 clusters)
# ---------------------------------------------------------------------------
def fig_phenotypes_pca() -> None:
    df = pd.read_csv(P5 / "pca_coords_k7.csv")
    # cols: pc1, pc2, cluster, unstable
    # Also load variance explained from silhouette/pca_meta if available; else label generically

    # Check if pca variance info is stored
    import os
    meta_path = P5 / "pca_variance_k7.csv"
    if meta_path.exists():
        var = pd.read_csv(meta_path)
        pc1_var = var.iloc[0]["variance_ratio"] * 100
        pc2_var = var.iloc[1]["variance_ratio"] * 100
    else:
        pc1_var, pc2_var = None, None

    clusters = sorted(df["cluster"].unique())
    cmap = plt.cm.get_cmap("tab10", len(clusters))
    colors = {c: cmap(i) for i, c in enumerate(clusters)}

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for c in clusters:
        sub = df[df["cluster"] == c]
        stable_sub = sub[sub["unstable"] == 0]
        ax.scatter(stable_sub["pc1"], stable_sub["pc2"],
                   color=colors[c], s=6, alpha=0.45, label=f"C{c}", rasterized=True)
    # unstable on top
    unstable = df[df["unstable"] == 1]
    ax.scatter(unstable["pc1"], unstable["pc2"],
               color="black", s=14, marker="x", alpha=0.7, label="unstable", zorder=5)

    ax.set_xlabel(f"PC1{' (' + f'{pc1_var:.1f}' + '% var)' if pc1_var else ''}")
    ax.set_ylabel(f"PC2{' (' + f'{pc2_var:.1f}' + '% var)' if pc2_var else ''}")
    ax.legend(frameon=True, ncol=2, fontsize=7.5, markerscale=2)
    save("fig_phenotypes_pca.pdf")


# ---------------------------------------------------------------------------
# Fig 9: HVP ECDF -- mismatch vs non-mismatch (stable runs)
# ---------------------------------------------------------------------------
def fig_hvp_ecdf_mismatch_stable() -> None:
    # Use hvp_epoch0_pca.csv which has mismatch and mean_hvp_e1_mean
    df = pd.read_csv(P4 / "hvp_epoch0_pca.csv")
    stable = df[df["unstable"] == 0].copy()
    stable = stable[stable["mean_hvp_e1_mean"].notna()]
    log_hvp = np.log10(np.abs(stable["mean_hvp_e1_mean"]).clip(lower=1e-15))

    mm   = np.sort(log_hvp[stable["mismatch"] == 1].values)
    nomm = np.sort(log_hvp[stable["mismatch"] == 0].values)

    def ecdf(v):
        return v, np.arange(1, len(v)+1) / len(v)

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xm, ym = ecdf(mm)
    xn, yn = ecdf(nomm)
    ax.plot(xn, yn, color=BLUE,  lw=1.8, label=f"No mismatch ($n={len(nomm)}$)")
    ax.plot(xm, ym, color=RED,   lw=1.8, label=f"Mismatch ($n={len(mm)}$)")
    ax.set_xlabel(r"$\log_{10}(|\text{mean HVP}|)$ at epoch 0")
    ax.set_ylabel("ECDF")
    ax.legend(frameon=True)
    save("fig_hvp_ecdf_mismatch_stable.pdf")


# ---------------------------------------------------------------------------
# Fig 10: HVP PCA scatter -- mismatch vs non-mismatch (stable runs)
# ---------------------------------------------------------------------------
def fig_hvp_pca_mismatch() -> None:
    df = pd.read_csv(P4 / "hvp_epoch0_pca.csv")
    stable = df[df["unstable"] == 0]
    mm   = stable[stable["mismatch"] == 1]
    nomm = stable[stable["mismatch"] == 0]

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.scatter(nomm["pca1"], nomm["pca2"], color=BLUE, s=6, alpha=0.35,
               label=f"No mismatch ($n={len(nomm)}$)", rasterized=True)
    ax.scatter(mm["pca1"],   mm["pca2"],   color=RED,  s=6, alpha=0.45,
               label=f"Mismatch ($n={len(mm)}$)", rasterized=True)
    ax.set_xlabel("PCA1")
    ax.set_ylabel("PCA2")
    ax.legend(frameon=True, fontsize=8)
    save("fig_hvp_pca_mismatch.pdf")


# ---------------------------------------------------------------------------
# Fig 11: HVP layer-profile -- mismatch vs non-mismatch (stable runs)
# ---------------------------------------------------------------------------
def fig_hvp_profile_mismatch_overlap() -> None:
    profiles = np.load(P4 / "hvp_profiles_epoch0_resampled.npy")  # (N, 32)
    meta = pd.read_csv(P4 / "hvp_epoch0_pca.csv")
    stable_mask = meta["unstable"] == 0
    meta_s = meta[stable_mask].reset_index(drop=True)
    prof_s = profiles[stable_mask]

    mm_mask   = meta_s["mismatch"] == 1
    nomm_mask = meta_s["mismatch"] == 0
    L = profiles.shape[1]
    depth = np.linspace(0, 1, L)

    mm_mean   = np.mean(np.log10(np.abs(prof_s[mm_mask]).clip(1e-15)),   axis=0)
    nomm_mean = np.mean(np.log10(np.abs(prof_s[nomm_mask]).clip(1e-15)), axis=0)
    mm_std    = np.std( np.log10(np.abs(prof_s[mm_mask]).clip(1e-15)),   axis=0)
    nomm_std  = np.std( np.log10(np.abs(prof_s[nomm_mask]).clip(1e-15)), axis=0)

    n_mm = int(mm_mask.sum()); n_nomm = int(nomm_mask.sum())
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(depth, nomm_mean, color=BLUE, lw=1.8, label=f"No mismatch ($n={n_nomm}$)")
    ax.fill_between(depth, nomm_mean - nomm_std, nomm_mean + nomm_std, color=BLUE, alpha=0.15)
    ax.plot(depth, mm_mean,   color=RED,  lw=1.8, label=f"Mismatch ($n={n_mm}$)")
    ax.fill_between(depth, mm_mean - mm_std, mm_mean + mm_std, color=RED, alpha=0.15)
    ax.set_xlabel("Normalized layer depth")
    ax.set_ylabel(r"$\log_{10}(|\text{HVP norm}|)$ (epoch 0, resampled)")
    ax.legend(frameon=True)
    save("fig_hvp_profile_mismatch_overlap.pdf")


# ---------------------------------------------------------------------------
# Fig 12: HVP layer-profile -- stable vs unstable
# ---------------------------------------------------------------------------
def fig_hvp_profile_stable_vs_unstable() -> None:
    profiles = np.load(P4 / "hvp_profiles_epoch0_resampled.npy")
    meta = pd.read_csv(P4 / "hvp_epoch0_pca.csv")
    stable_mask   = meta["unstable"] == 0
    unstable_mask = meta["unstable"] == 1
    L = profiles.shape[1]
    depth = np.linspace(0, 1, L)

    def log_stats(mask):
        lp = np.log10(np.abs(profiles[mask]).clip(1e-15))
        return lp.mean(0), lp.std(0)

    s_mean, s_std = log_stats(stable_mask)
    u_mean, u_std = log_stats(unstable_mask)
    n_s = int(stable_mask.sum()); n_u = int(unstable_mask.sum())

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(depth, s_mean, color=BLUE, lw=1.8, label=f"Stable ($n={n_s}$)")
    ax.fill_between(depth, s_mean - s_std, s_mean + s_std, color=BLUE, alpha=0.15)
    ax.plot(depth, u_mean, color=RED,  lw=1.8, label=f"Unstable ($n={n_u}$)")
    ax.fill_between(depth, u_mean - u_std, u_mean + u_std, color=RED, alpha=0.15)
    ax.set_xlabel("Normalized layer depth")
    ax.set_ylabel(r"$\log_{10}(|\text{HVP norm}|)$ (epoch 0, resampled)")
    ax.legend(frameon=True)
    save("fig_hvp_profile_stable_vs_unstable.pdf")


# ---------------------------------------------------------------------------
# Fig 13: Mismatch ROC AUC k-sweep -- GI schema
# ---------------------------------------------------------------------------
def fig_mismatch_gi_roc_k_sweep() -> None:
    df = pd.read_csv(P4 / "mismatch_k_sweep_point.csv")
    sub = df[(df["config"] == "GI") & (df["stable_only"] == True) &
             (df["overlap_only"] == False)]
    ks = sorted(sub["k"].unique())

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    styles = {
        ("False",  "random"): (BLUE,  "o", "--", "Base | Random CV"),
        ("False",  "group"):  (BLUE,  "o", "-",  "Base | Program-held-out"),
        ("True",   "random"): (RED,   "s", "--", "+GI | Random CV"),
        ("True",   "group"):  (RED,   "s", "-",  "+GI | Program-held-out"),
    }
    for (extras_str, proto), (col, mk, ls, lbl) in styles.items():
        extras_bool = extras_str == "True"
        row = sub[(sub["extras"] == extras_bool) & (sub["protocol"] == proto)].sort_values("k")
        ax.plot(row["k"], row["roc_auc"], color=col, marker=mk, lw=1.6, ls=ls, label=lbl)

    ax.set_xlabel("Observed epochs $k$ (log scale)")
    ax.set_ylabel("ROC AUC")
    ax.set_xscale("log")
    ax.set_xticks(ks); ax.set_xticklabels(k_ticks(ks))
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=True, fontsize=7.5)
    save("fig_mismatch_gi_roc_k_sweep.pdf")


# ---------------------------------------------------------------------------
# Fig 14: Mismatch ROC AUC k-sweep -- CSI schema
# ---------------------------------------------------------------------------
def fig_mismatch_csi_roc_k_sweep() -> None:
    df = pd.read_csv(P4 / "mismatch_k_sweep_point.csv")
    sub = df[(df["config"] == "CSI") & (df["stable_only"] == True) &
             (df["overlap_only"] == False)]
    ks = sorted(sub["k"].unique())

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    styles = {
        ("False", "random"): (BLUE,  "o", "--", "Base | Random CV"),
        ("False", "group"):  (BLUE,  "o", "-",  "Base | Program-held-out"),
        ("True",  "random"): (TEAL,  "s", "--", "+CSI | Random CV"),
        ("True",  "group"):  (TEAL,  "s", "-",  "+CSI | Program-held-out"),
    }
    for (extras_str, proto), (col, mk, ls, lbl) in styles.items():
        extras_bool = extras_str == "True"
        row = sub[(sub["extras"] == extras_bool) & (sub["protocol"] == proto)].sort_values("k")
        ax.plot(row["k"], row["roc_auc"], color=col, marker=mk, lw=1.6, ls=ls, label=lbl)

    ax.set_xlabel("Observed epochs $k$ (log scale)")
    ax.set_ylabel("ROC AUC")
    ax.set_xscale("log")
    ax.set_xticks(ks); ax.set_xticklabels(k_ticks(ks))
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(0.35, 1.0)
    ax.legend(frameon=True, fontsize=7.5)
    save("fig_mismatch_csi_roc_k_sweep.pdf")


# ---------------------------------------------------------------------------
# Fig 15: CSI coefficient stability (horizontal dot plot)
# ---------------------------------------------------------------------------
def fig_csi_coeff_stability() -> None:
    df = pd.read_csv(P4 / "csi_coefficients_k5_random.csv")
    # cols: fold, feature, coef
    df = df[df["feature"] != "__intercept__"]
    order = (df.groupby("feature")["coef"]
               .apply(lambda x: np.abs(x).mean())
               .sort_values(ascending=True)
               .index.tolist())

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ys = {f: i for i, f in enumerate(order)}
    for feat, grp in df.groupby("feature"):
        y = ys[feat]
        vals = grp["coef"].values
        ax.scatter(vals, [y] * len(vals), s=18, color=BLUE, alpha=0.55, zorder=3)
        ax.plot([vals.min(), vals.max()], [y, y], color=BLUE, lw=0.8, alpha=0.4)
    ax.axvline(0, color=GREY, lw=0.9, ls="--")
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([f.replace("_e5_", " ").replace("_", " ") for f in order], fontsize=7)
    ax.set_xlabel("Logistic regression coefficient (5-fold random CV, $k=5$)")
    save("fig_csi_coeff_stability.pdf")


# ---------------------------------------------------------------------------
# Fig 16: Study overview diagram  (text-based schematic, no data)
# ---------------------------------------------------------------------------
def fig_study_overview() -> None:
    """Schematic overview -- rebuild as a clean matplotlib figure."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EBF5FB", ec=BLUE, fontsize=8):
        rect = plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.0, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, wrap=True, zorder=3,
                multialignment="center")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#555"})

    box(0.2, 4.0, 2.0, 1.6, "Training runs\n(mutated DL\nprograms)")
    box(0.2, 1.8, 2.0, 1.6, "Telemetry schema\nGI (curvature)\nCSI (control-state)")
    box(3.0, 4.0, 2.2, 1.6, "Tasks:\nFault type\nInstability\nMismatch", fc="#FEF9E7", ec=ORANGE)
    box(3.0, 1.8, 2.2, 1.6, "Early-trace features\n$k \\in \\{1,3,5,10,20,50\\}$",
        fc="#FEF9E7", ec=ORANGE)
    box(6.2, 4.0, 2.2, 1.6, "Evaluation regimes\nWithin-program\nCross-program (LOPO)",
        fc="#EAFAF1", ec=GREEN)
    box(6.2, 1.8, 2.2, 1.6, "Findings:\nProgram confounding\nEpoch-0 instability\nObs.-portability trade-off",
        fc="#EAFAF1", ec=GREEN)

    for y in [4.8, 2.6]:
        arrow(2.2, y, 3.0, y)
        arrow(5.2, y, 6.2, y)

    save("fig_study_overview.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Generating paper figures...")
    fig_instability_timing()
    fig_leakage_fault6_k_sweep()
    fig_leakage_perm_fault6_k5()
    fig_program_fingerprinting()
    fig_normalization_controls()
    fig_instability_auc_vs_k()
    fig_quintile_risk()
    fig_phenotypes_pca()
    fig_hvp_ecdf_mismatch_stable()
    fig_hvp_pca_mismatch()
    fig_hvp_profile_mismatch_overlap()
    fig_hvp_profile_stable_vs_unstable()
    fig_mismatch_gi_roc_k_sweep()
    fig_mismatch_csi_roc_k_sweep()
    fig_csi_coeff_stability()
    fig_study_overview()
    print(f"\nAll figures written to {OUT}")


if __name__ == "__main__":
    main()
