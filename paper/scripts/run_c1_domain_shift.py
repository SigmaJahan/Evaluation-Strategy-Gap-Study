#!/usr/bin/env python3
"""
C1: Cross-program domain-shift quantification.

Computes pairwise Maximum Mean Discrepancy (MMD) between program-level
feature distributions at k=5, and reports a separability metric.
Outputs:
  - domain_shift_mmd_matrix.csv   (program x program MMD)
  - domain_shift_summary.csv      (aggregate stats)
  - fig_domain_shift_heatmap.pdf  (heatmap figure)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── paths ──
REPO = Path(__file__).resolve().parents[2]
FEATURES_CSV = REPO / "RQ3_mismatch_and_observability" / "derived" / "run_features.csv"
OUT_DIR = REPO / "RQ1_evaluation_gap" / "derived"
FIG_DIR = REPO / "figures" / "pdf"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

K = 5  # epoch budget

# ── feature columns for k=5 (base performance channels, shared across configs) ──
BASE_COLS = [
    f"{c}_e{K}_{s}"
    for c in ["train_loss", "val_loss", "train_acc", "val_acc"]
    for s in ["mean", "slope"]
]

def rbf_kernel(X, Y, gamma):
    """Compute RBF kernel matrix between X and Y."""
    XX = np.sum(X ** 2, axis=1, keepdims=True)
    YY = np.sum(Y ** 2, axis=1, keepdims=True)
    dists = XX + YY.T - 2.0 * X @ Y.T
    return np.exp(-gamma * dists)

def mmd_rbf(X, Y, gamma=1.0):
    """Unbiased MMD^2 estimator with RBF kernel."""
    m, n = len(X), len(Y)
    if m < 2 or n < 2:
        return np.nan
    Kxx = rbf_kernel(X, X, gamma)
    Kyy = rbf_kernel(Y, Y, gamma)
    Kxy = rbf_kernel(X, Y, gamma)
    # unbiased: exclude diagonal
    np.fill_diagonal(Kxx, 0)
    np.fill_diagonal(Kyy, 0)
    mmd2 = (Kxx.sum() / (m * (m - 1))
            + Kyy.sum() / (n * (n - 1))
            - 2.0 * Kxy.sum() / (m * n))
    return max(mmd2, 0.0)  # numerical guard

def main():
    print("Loading features...")
    df = pd.read_csv(FEATURES_CSV)
    # restrict to non-empty runs with k>=5 epochs
    df = df[df["epochs"] >= K].copy()

    # impute + scale base features
    X_raw = df[BASE_COLS].replace([np.inf, -np.inf], np.nan).values
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X = scl.fit_transform(imp.fit_transform(X_raw))
    df["__idx"] = np.arange(len(df))

    programs = sorted(df["so_id"].unique())
    n_prog = len(programs)
    prog_to_idx = {p: i for i, p in enumerate(programs)}

    # median heuristic for gamma
    from sklearn.metrics.pairwise import euclidean_distances
    subset = X[np.random.RandomState(42).choice(len(X), min(2000, len(X)), replace=False)]
    dists = euclidean_distances(subset, subset)
    median_dist = np.median(dists[dists > 0])
    gamma = 1.0 / (median_dist ** 2)
    print(f"Median heuristic gamma = {gamma:.6f}  (median_dist = {median_dist:.3f})")

    # pairwise MMD
    print(f"Computing pairwise MMD for {n_prog} programs...")
    mmd_matrix = np.zeros((n_prog, n_prog))
    prog_indices = {}
    for p in programs:
        mask = df["so_id"] == p
        prog_indices[p] = df.loc[mask, "__idx"].values

    for i, p1 in enumerate(programs):
        for j, p2 in enumerate(programs):
            if i >= j:
                continue
            Xi = X[prog_indices[p1]]
            Xj = X[prog_indices[p2]]
            m = mmd_rbf(Xi, Xj, gamma)
            mmd_matrix[i, j] = m
            mmd_matrix[j, i] = m

    # save matrix
    mmd_df = pd.DataFrame(mmd_matrix, index=programs, columns=programs)
    mmd_df.to_csv(OUT_DIR / "domain_shift_mmd_matrix.csv")

    # summary statistics
    upper = mmd_matrix[np.triu_indices(n_prog, k=1)]
    summary = {
        "n_programs": n_prog,
        "n_runs": len(df),
        "n_pairs": len(upper),
        "mmd_mean": np.nanmean(upper),
        "mmd_median": np.nanmedian(upper),
        "mmd_std": np.nanstd(upper),
        "mmd_min": np.nanmin(upper),
        "mmd_max": np.nanmax(upper),
        "mmd_q25": np.nanpercentile(upper, 25),
        "mmd_q75": np.nanpercentile(upper, 75),
        "gamma": gamma,
        "k": K,
        "features": ", ".join(BASE_COLS),
    }
    pd.DataFrame([summary]).to_csv(
        OUT_DIR / "domain_shift_summary.csv", index=False
    )
    print(f"MMD summary: mean={summary['mmd_mean']:.4f}, "
          f"median={summary['mmd_median']:.4f}, "
          f"max={summary['mmd_max']:.4f}")

    # ── heatmap figure ──
    fig, ax = plt.subplots(figsize=(7, 6))
    # sort programs by mean MMD to other programs (high-shift programs together)
    mean_mmd = np.nanmean(mmd_matrix, axis=1)
    order = np.argsort(mean_mmd)
    sorted_matrix = mmd_matrix[order][:, order]
    sorted_labels = [str(programs[i]) for i in order]

    im = ax.imshow(sorted_matrix, cmap="YlOrRd", aspect="equal",
                   interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("MMD$^2$ (RBF kernel)", fontsize=9)

    ax.set_xticks(range(n_prog))
    ax.set_yticks(range(n_prog))
    ax.set_xticklabels(sorted_labels, rotation=90, fontsize=5)
    ax.set_yticklabels(sorted_labels, fontsize=5)
    ax.set_xlabel("Program (so_id)", fontsize=9)
    ax.set_ylabel("Program (so_id)", fontsize=9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_domain_shift_heatmap.pdf",
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved heatmap to {FIG_DIR / 'fig_domain_shift_heatmap.pdf'}")

    print("Done.")

if __name__ == "__main__":
    main()
