#!/usr/bin/env python3
"""
C3: Operating-point analysis for the curvature triage rule.

Produces precision-recall curves at different probability thresholds
under program-held-out evaluation for instability detection,
contextualizing the LOPO zero-FP result as one end of a PR trade-off.

Uses run_features.csv (GI config = curvature-feature runs) for the
classifier-based PR curves, and c1_cross_program_eval.csv for the
cluster-based LOPO operating point.

Outputs:
  - operating_points_instability.csv
  - fig_operating_points_pr.pdf
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── paths ──
REPO = Path(__file__).resolve().parents[2]
FEATURES_CSV = REPO / "RQ3_mismatch_and_observability" / "derived" / "run_features.csv"
CLUSTER_CSV = REPO / "RQ2_instability_and_triage" / "derived" / "cluster_assignments_k7.csv"
C1_EVAL_CSV = REPO / "RQ2_instability_and_triage" / "derived" / "c1_cross_program_eval.csv"
OUT_DIR = REPO / "RQ2_instability_and_triage" / "derived"
FIG_DIR = REPO / "figures" / "pdf"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# ── feature columns available in run_features.csv for GI (CF) config ──
BASE_PERF = ["train_loss", "val_loss", "train_acc", "val_acc"]
CURV = ["mean_hvp", "hvp_std"]


def feature_cols_base(k):
    """Base performance features at epoch budget k."""
    cols = []
    for c in BASE_PERF:
        cols.append(f"{c}_e{k}_mean")
        cols.append(f"{c}_e{k}_slope")
    return cols


def feature_cols_curv(k):
    """Curvature features at epoch budget k (mean only, no slope)."""
    return [f"{c}_e{k}_mean" for c in CURV]


def get_oof_proba(df, feat_cols, seed=SEED):
    """Program-held-out OOF probabilities using grouped 5-fold."""
    feat_cols = [c for c in feat_cols if c in df.columns]
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).values
    y = df["unstable"].astype(int).values
    groups = df["so_id"].values

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clip", FunctionTransformer(lambda X: np.clip(X, -1e12, 1e12))),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        )),
    ])

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = np.zeros(len(y))
    for train_idx, test_idx in splitter.split(X, y, groups):
        pipe.fit(X[train_idx], y[train_idx])
        proba[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]

    return y, proba, len(feat_cols)


def main():
    print("Loading data...")
    df = pd.read_csv(FEATURES_CSV)
    # GI config = curvature-feature runs
    df_gi = df[df["config"] == "GI"].copy()
    print(f"GI (CF) runs: {len(df_gi)}, programs: {df_gi['so_id'].nunique()}, "
          f"unstable: {df_gi['unstable'].sum()}")

    results = []
    pr_curves = {}

    for k in [1, 5]:
        df_k = df_gi[df_gi["epochs"] >= k].copy()
        print(f"\nk={k}: {len(df_k)} runs, {df_k['unstable'].sum()} unstable")

        for variant_name, feat_cols in [
            ("Baseline", feature_cols_base(k)),
            ("Baseline + CF", feature_cols_base(k) + feature_cols_curv(k)),
        ]:
            # at k=1, slope is undefined; filter out slope columns
            if k == 1:
                feat_cols = [c for c in feat_cols if "_slope" not in c]

            y_true, proba, n_feat = get_oof_proba(df_k, feat_cols)
            precision, recall, thresholds = precision_recall_curve(y_true, proba)
            roc = roc_auc_score(y_true, proba)

            key = f"{variant_name}, k={k}"
            pr_curves[key] = (precision, recall, thresholds)
            print(f"  {key}: ROC-AUC={roc:.3f}, n_feat={n_feat}")

            # sample operating points at specific precision targets
            for target_prec in [0.50, 0.75, 0.90, 0.95, 1.00]:
                mask = precision >= target_prec
                if mask.any():
                    idx = np.where(mask)[0]
                    best = idx[np.argmax(recall[idx])]
                    results.append({
                        "variant": variant_name,
                        "k": k,
                        "target_precision": target_prec,
                        "achieved_precision": float(precision[best]),
                        "recall": float(recall[best]),
                        "threshold": float(thresholds[best]) if best < len(thresholds) else 1.0,
                        "roc_auc": roc,
                        "n_features": n_feat,
                        "source": "classifier",
                    })

    # ── LOPO cluster-based operating point ──
    c1_eval = pd.read_csv(C1_EVAL_CSV)
    tp_total = c1_eval["TP"].sum()
    fp_total = c1_eval["FP"].sum()
    fn_total = c1_eval["FN"].sum()
    n_unstable = tp_total + fn_total

    prec_lopo = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else np.nan
    rec_lopo = tp_total / n_unstable if n_unstable > 0 else np.nan
    print(f"\nLOPO triage: precision={prec_lopo:.3f}, recall={rec_lopo:.3f}")

    results.append({
        "variant": "LOPO triage (C1 cluster)",
        "k": 0,
        "target_precision": 1.0,
        "achieved_precision": prec_lopo,
        "recall": rec_lopo,
        "threshold": np.nan,
        "roc_auc": np.nan,
        "n_features": np.nan,
        "source": "cluster_lopo",
    })

    # In-sample C1 cluster result
    clusters = pd.read_csv(CLUSTER_CSV)
    c1_runs = clusters[clusters["cluster"] == 1]
    n_c1 = len(c1_runs)
    c1_unstable = c1_runs["unstable"].sum()
    total_unstable_cf = clusters["unstable"].sum()
    prec_insample = c1_unstable / n_c1 if n_c1 > 0 else np.nan
    rec_insample = c1_unstable / total_unstable_cf if total_unstable_cf > 0 else np.nan
    print(f"In-sample triage: precision={prec_insample:.3f}, recall={rec_insample:.3f}")

    results.append({
        "variant": "In-sample triage (C1 cluster)",
        "k": 0,
        "target_precision": 1.0,
        "achieved_precision": prec_insample,
        "recall": rec_insample,
        "threshold": np.nan,
        "roc_auc": np.nan,
        "n_features": np.nan,
        "source": "cluster_insample",
    })

    # Save results
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "operating_points_instability.csv", index=False)

    # ── Figure: PR curves with operating points ──
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    colors = {
        "Baseline, k=1": "#1f77b4",
        "Baseline + CF, k=1": "#d62728",
        "Baseline, k=5": "#aec7e8",
        "Baseline + CF, k=5": "#ff9896",
    }
    linestyles = {
        "Baseline, k=1": "--",
        "Baseline + CF, k=1": "-",
        "Baseline, k=5": ":",
        "Baseline + CF, k=5": "-.",
    }

    for key, (prec, rec, _) in pr_curves.items():
        ax.plot(rec, prec, label=key,
                color=colors.get(key, "gray"),
                linestyle=linestyles.get(key, "-"),
                linewidth=1.5)

    # plot LOPO and in-sample points
    ax.scatter([rec_lopo], [prec_lopo], marker="*", s=200, c="black",
               zorder=5, label=f"LOPO triage (P={prec_lopo:.2f}, R={rec_lopo:.3f})")
    ax.scatter([rec_insample], [prec_insample], marker="D", s=80, c="green",
               zorder=5, label=f"In-sample triage (P={prec_insample:.2f}, R={rec_insample:.2f})")

    # prevalence baseline
    prev = df_gi["unstable"].mean()
    ax.axhline(prev, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(0.72, prev + 0.015, f"prevalence = {prev:.3f}",
            fontsize=7, color="gray")

    ax.set_xlabel("Recall", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_operating_points_pr.pdf",
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"\nSaved PR figure to {FIG_DIR / 'fig_operating_points_pr.pdf'}")

    # print summary
    print("\n=== Operating Points Summary ===")
    clf_rows = res_df[res_df["source"] == "classifier"]
    print(clf_rows[["variant", "k", "target_precision", "achieved_precision",
                     "recall"]].to_string(index=False))
    print(f"\nLOPO cluster: P={prec_lopo:.3f}, R={rec_lopo:.3f}")
    print(f"In-sample cluster: P={prec_insample:.3f}, R={rec_insample:.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
