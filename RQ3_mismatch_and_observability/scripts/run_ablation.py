#!/usr/bin/env python3
"""
C2: Feature-group ablation under program-held-out evaluation.

For the mismatch detection task (RQ3), ablates feature groups from the
OF configuration to identify which groups drive the cross-program collapse.

Feature groups ablated:
  - System resources (cpu_utilization, gpu_memory_utilization, memory_usage)
  - Gradient stats (mean_grad, std_grad, gradient_min, gradient_median, gradient_max)
  - Activation stats (mean_activation, std_activation)
  - Learning rate (adjusted_lr)

Outputs:
  - ablation_mismatch_k5.csv  (ablation results table)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

# ── paths ──
REPO = Path(__file__).resolve().parents[2]
FEATURES_CSV = REPO / "RQ3_mismatch_and_observability" / "derived" / "run_features.csv"
OUT_DIR = REPO / "RQ3_mismatch_and_observability" / "derived"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 5
SEED = 42
N_SPLITS = 5

# ── define feature groups ──
BASE_PERF = ["train_loss", "val_loss", "train_acc", "val_acc"]
OF_GRADIENT = ["mean_grad", "std_grad", "gradient_min", "gradient_median", "gradient_max"]
OF_ACTIVATION = ["mean_activation", "std_activation"]
OF_LR = ["adjusted_lr"]
OF_SYSTEM = ["cpu_utilization", "gpu_memory_utilization", "memory_usage"]

ALL_OF = OF_GRADIENT + OF_ACTIVATION + OF_LR + OF_SYSTEM

def feature_cols(channels, k):
    """Build feature column names for given channels at epoch budget k."""
    cols = []
    for c in channels:
        cols.append(f"{c}_e{k}_mean")
        if c in BASE_PERF:
            cols.append(f"{c}_e{k}_slope")
    return cols

def evaluate(df, feature_channels, k, seed=SEED):
    """Run within-program and program-held-out evaluation, return metrics."""
    cols = feature_cols(feature_channels, k)
    # filter to columns that exist
    cols = [c for c in cols if c in df.columns]

    X = df[cols].replace([np.inf, -np.inf], np.nan).values
    y = df["mismatch"].astype(int).values
    groups = df["so_id"].values

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=2000
        )),
    ])

    results = {}
    for protocol, label in [("within", "within"), ("cross", "cross")]:
        if protocol == "within":
            splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y))
        else:
            splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y, groups))

        proba = np.zeros(len(y))
        for train_idx, test_idx in splits:
            pipe.fit(X[train_idx], y[train_idx])
            proba[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]

        roc = roc_auc_score(y, proba)
        pr = average_precision_score(y, proba)
        results[f"roc_auc_{label}"] = roc
        results[f"pr_auc_{label}"] = pr

    results["n_features"] = len(cols)
    results["n_runs"] = len(df)
    results["prevalence"] = y.mean()
    return results


def main():
    print("Loading features...")
    df = pd.read_csv(FEATURES_CSV)

    # OF (CSI) config, stable runs only, k>=5 epochs
    df_of = df[(df["config"] == "CSI") & (df["unstable"] == 0) & (df["epochs"] >= K)].copy()
    print(f"OF stable runs with k>={K}: {len(df_of)} runs, "
          f"{df_of['so_id'].nunique()} programs")

    # define ablation conditions
    ablations = {
        "All OF channels": BASE_PERF + ALL_OF,
        "Remove system resources": BASE_PERF + OF_GRADIENT + OF_ACTIVATION + OF_LR,
        "Remove gradient stats": BASE_PERF + OF_ACTIVATION + OF_LR + OF_SYSTEM,
        "Remove activation stats": BASE_PERF + OF_GRADIENT + OF_LR + OF_SYSTEM,
        "Remove learning rate": BASE_PERF + OF_GRADIENT + OF_ACTIVATION + OF_SYSTEM,
        "Baseline only (no OF)": BASE_PERF,
    }

    rows = []
    for name, channels in ablations.items():
        print(f"  Evaluating: {name} ({len(channels)} channels)...")
        res = evaluate(df_of, channels, K)
        res["condition"] = name
        res["gap"] = res["roc_auc_within"] - res["roc_auc_cross"]
        rows.append(res)
        print(f"    within={res['roc_auc_within']:.3f}  "
              f"cross={res['roc_auc_cross']:.3f}  "
              f"gap={res['gap']:.3f}")

    out_df = pd.DataFrame(rows)
    col_order = ["condition", "n_features", "n_runs", "prevalence",
                 "roc_auc_within", "roc_auc_cross", "gap",
                 "pr_auc_within", "pr_auc_cross"]
    out_df = out_df[col_order]
    out_df.to_csv(OUT_DIR / "ablation_mismatch_k5.csv", index=False)
    print(f"\nSaved to {OUT_DIR / 'ablation_mismatch_k5.csv'}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
