#!/usr/bin/env python3
"""
Cross-program leave-program-out evaluation of the C1 (high-HVP) triage rule.

For each program (so_id) in the GI cohort:
  1. Fit k-means(K=7) on epoch-0 features from all OTHER programs.
  2. Identify the C1-equivalent cluster as the one with highest mean epoch-0 HVP
     among clusters whose centroid HVP exceeds a separation threshold.
  3. Assign held-out runs to their nearest cluster.
  4. Compute precision and recall for the held-out runs assigned to C1-equivalent.

Reports: cross-program aggregate precision, recall, F1, and per-program breakdown.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

METADATA = str(Path(__file__).resolve().parents[1] / "derived" / "run_metadata_stage3.csv")
OUT = str(Path(__file__).resolve().parents[1] / "derived" / "c1_cross_program_eval.csv")

# Features used for clustering (epoch-0 only)
FEAT_COLS = ["mean_hvp_e0", "hvp_std_e0", "hvp_cv_e0", "gradient_std_e0",
             "mean_gradient_e0", "train_loss_e0", "val_loss_e0",
             "train_acc_e0", "val_acc_e0", "hvp_norms_len_e0",
             "gradient_norms_len_e0"]

df = pd.read_csv(METADATA)

# Restrict to GI schema (has mean_hvp_e0) and non-empty runs
gi = df[df["mean_hvp_e0"].notna()].copy()
print(f"GI runs with HVP features: {len(gi)}, programs: {gi['so_id'].nunique()}")
print(f"Unstable in GI: {gi['unstable'].sum()}")

programs = gi["so_id"].unique()
K = 7

# We'll track: for each held-out program, TP/FP/FN for C1 rule
rows = []

for prog in programs:
    train = gi[gi["so_id"] != prog]
    test = gi[gi["so_id"] == prog]

    X_train = train[FEAT_COLS].values.astype(float)
    X_test  = test[FEAT_COLS].values.astype(float)

    # Impute and scale
    imp = SimpleImputer(strategy="median")
    X_train_i = imp.fit_transform(X_train)
    X_test_i  = imp.transform(X_test)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_i)
    X_test_s  = scaler.transform(X_test_i)

    km = KMeans(n_clusters=K, random_state=42, n_init=10)
    km.fit(X_train_s)

    # Identify C1-equivalent: cluster with highest mean epoch-0 HVP among training runs
    train_labels = km.labels_
    # Use raw (unscaled but imputed) mean_hvp to identify the C1 cluster
    hvp_col_idx = FEAT_COLS.index("mean_hvp_e0")
    cluster_hvp = {}
    for c in range(K):
        mask = train_labels == c
        if mask.sum() > 0:
            cluster_hvp[c] = np.nanmean(X_train_i[mask, hvp_col_idx])
        else:
            cluster_hvp[c] = 0.0
    c1_equiv = max(cluster_hvp, key=cluster_hvp.get)
    c1_hvp = cluster_hvp[c1_equiv]

    # Assign test runs
    test_labels = km.predict(X_test_s)
    test_unstable = test["unstable"].astype(bool).values

    assigned_c1 = test_labels == c1_equiv
    TP = int((assigned_c1 & test_unstable).sum())
    FP = int((assigned_c1 & ~test_unstable).sum())
    FN = int((~assigned_c1 & test_unstable).sum())
    TN = int((~assigned_c1 & ~test_unstable).sum())

    n_test = len(test)
    n_unstable_test = int(test_unstable.sum())
    prec = TP / (TP + FP) if (TP + FP) > 0 else float("nan")
    rec  = TP / (TP + FN) if (TP + FN) > 0 else float("nan")
    f1   = 2*TP / (2*TP + FP + FN) if (2*TP + FP + FN) > 0 else float("nan")

    rows.append({
        "so_id": prog,
        "n_test": n_test,
        "n_unstable_test": n_unstable_test,
        "c1_equiv_cluster": c1_equiv,
        "c1_mean_hvp_train": round(c1_hvp, 2),
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision": round(prec, 4) if not np.isnan(prec) else "nan",
        "recall": round(rec, 4) if not np.isnan(rec) else "nan",
        "f1": round(f1, 4) if not np.isnan(f1) else "nan",
    })

result_df = pd.DataFrame(rows)
result_df.to_csv(OUT, index=False)
print(result_df.to_string(index=False))

# Aggregate: pool all TP/FP/FN across programs
total_TP = result_df["TP"].sum()
total_FP = result_df["FP"].sum()
total_FN = result_df["FN"].sum()
agg_prec = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else float("nan")
agg_rec  = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else float("nan")
agg_f1   = 2*total_TP / (2*total_TP + total_FP + total_FN) if (2*total_TP + total_FP + total_FN) > 0 else float("nan")

print(f"\n=== AGGREGATE (pooled) ===")
print(f"TP={total_TP}, FP={total_FP}, FN={total_FN}")
print(f"Precision: {agg_prec:.4f}")
print(f"Recall:    {agg_rec:.4f}")
print(f"F1:        {agg_f1:.4f}")

# Programs with any unstable runs in test
has_unstable = result_df[result_df["n_unstable_test"] > 0]
print(f"\nPrograms with >=1 unstable test run: {len(has_unstable)}")
h_tp = has_unstable["TP"].sum()
h_fp = has_unstable["FP"].sum()
h_fn = has_unstable["FN"].sum()
h_prec = h_tp / (h_tp + h_fp) if (h_tp + h_fp) > 0 else float("nan")
h_rec  = h_tp / (h_tp + h_fn) if (h_tp + h_fn) > 0 else float("nan")
print(f"Precision (unstable-program subset): {h_prec:.4f}")
print(f"Recall    (unstable-program subset): {h_rec:.4f}")
