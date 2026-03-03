#!/usr/bin/env python3

import argparse, csv, io, os, re, json, hashlib, math
from collections import Counter
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score, roc_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

import matplotlib.pyplot as plt

# -------------------------
# Utilities
# -------------------------
def sha256_file(path, chunk=1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def parse_num(x):
    if x is None:
        return np.nan
    x = x.strip()
    if x == "":
        return np.nan
    lx = x.lower()
    if lx == "true":
        return 1.0
    if lx == "false":
        return 0.0
    try:
        return float(x)
    except Exception:
        return np.nan

def vector_len(s):
    if s is None:
        return np.nan
    s = s.strip()
    if len(s) < 2:
        return 0
    if s[0] == "[" and s[-1] == "]":
        inner = s[1:-1].strip()
    else:
        inner = s.strip()
    if inner == "":
        return 0
    return inner.count(",") + 1

def slope(y):
    y = np.array(y, dtype=float)
    y[~np.isfinite(y)] = np.nan
    x = np.arange(len(y), dtype=float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    x = x[mask]
    y = y[mask]
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return ((x - x_mean) * (y - y_mean)).sum() / denom

def cluster_bootstrap_metric(y, p, groups, metric_fn, B=400, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    group_to_idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(B):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled])
        y_b = y[idx]
        p_b = p[idx]
        if len(np.unique(y_b)) < 2:
            continue
        vals.append(metric_fn(y_b, p_b))
    arr = np.array(vals, dtype=float)
    return float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))

def compute_metrics(y, p):
    out = {}
    out["roc_auc"] = roc_auc_score(y, p)
    out["pr_auc"] = average_precision_score(y, p)
    out["brier"] = brier_score_loss(y, p)
    out["bal_acc@0.5"] = balanced_accuracy_score(y, (p >= 0.5).astype(int))
    return out

# -------------------------
# Parsing (end-to-end from zip)
# -------------------------
def parse_runs(zip_path, k_list=(1,3,5,10,20,50), instability_threshold=1e6):
    import zipfile
    k_list = list(k_list)
    max_k = max(k_list)
    pattern = re.compile(r".*/(\d+)_(\d+)_([A-Za-z]+)\.csv$")
    run_records = []

    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".csv"):
                continue
            m = pattern.match(name)
            if not m:
                continue
            idx = int(m.group(1))
            so_id = int(m.group(2))
            fault = m.group(3)

            # schema check (read header only)
            with zf.open(name) as f:
                wrapper = io.TextIOWrapper(f, encoding="utf-8", newline="")
                reader = csv.reader(wrapper)
                try:
                    header = next(reader)
                except StopIteration:
                    header = []
            if not header:
                schema = "unknown"
            else:
                schema = "old" if "mean_hvp" in header else ("new" if "gradient_max" in header else "unknown")

            with zf.open(name) as f:
                wrapper = io.TextIOWrapper(f, encoding="utf-8", newline="")
                reader = csv.reader(wrapper)
                header = next(reader, [])
                col_idx = {c: i for i, c in enumerate(header)}

                epoch_i = col_idx.get("epoch", None)
                train_loss_i = col_idx.get("train_loss", None)
                val_loss_i = col_idx.get("val_loss", None)
                mismatch_i = col_idx.get("acc_gap_too_big", None)

                base_cols = [
                    "train_loss","val_loss","train_acc","val_acc",
                    "mean_gradient","gradient_std",
                    "large_weight_count","acc_gap_too_big","loss_oscillation","dying_relu",
                    "gradient_vanish","gradient_explode",
                    "decrease_acc_count","increase_loss_count",
                    "cons_mean_weight_count","cons_std_weight_count",
                    "nan_weight_count","nan_gradients_count","saturated_activation"
                ]
                if schema == "new":
                    base_cols += ["gradient_max","gradient_min","gradient_median","adjusted_lr","mean_activation","std_activation","mean_grad","std_grad"]
                if schema == "old":
                    base_cols += ["mean_hvp","hvp_std"]
                    hvp_norms_i = col_idx.get("hvp_norms", None)
                    grad_norms_i = col_idx.get("gradient_norms", None)
                else:
                    hvp_norms_i = None
                    grad_norms_i = None

                cols_present = [c for c in base_cols if c in col_idx]
                idxs = {c: col_idx[c] for c in cols_present}
                vals = {c: [] for c in cols_present}

                n_epochs = 0
                unstable = False
                first_instab = np.nan
                mismatch = False
                hvp_len = np.nan
                gradnorm_len = np.nan

                for row in reader:
                    if row is None or len(row) == 0:
                        continue
                    n_epochs += 1
                    ep = int(float(row[epoch_i])) if epoch_i is not None and row[epoch_i] != "" else (n_epochs - 1)

                    tl = parse_num(row[train_loss_i]) if train_loss_i is not None and train_loss_i < len(row) else np.nan
                    vl = parse_num(row[val_loss_i]) if val_loss_i is not None and val_loss_i < len(row) else np.nan
                    if (not unstable) and ((tl > instability_threshold) or (vl > instability_threshold) or (np.isinf(tl)) or (np.isinf(vl))):
                        unstable = True
                        first_instab = ep

                    if mismatch_i is not None and mismatch_i < len(row):
                        mv = parse_num(row[mismatch_i])
                        if mv == 1.0:
                            mismatch = True

                    if n_epochs <= max_k:
                        for c, i in idxs.items():
                            vals[c].append(parse_num(row[i]) if i < len(row) else np.nan)
                        if n_epochs == 1:
                            if hvp_norms_i is not None and hvp_norms_i < len(row):
                                hvp_len = vector_len(row[hvp_norms_i])
                            if grad_norms_i is not None and grad_norms_i < len(row):
                                gradnorm_len = vector_len(row[grad_norms_i])

                rec = {
                    "file": name, "index": idx, "so_id": so_id, "fault": fault, "schema": schema,
                    "n_epochs": n_epochs, "unstable": unstable, "first_instability_epoch": first_instab, "mismatch": mismatch
                }
                if n_epochs == 0:
                    run_records.append(rec)
                    continue

                # epoch-0 values
                for c in cols_present:
                    rec[f"{c}_e0"] = vals[c][0] if len(vals[c]) else np.nan

                if schema == "old":
                    rec["hvp_norms_len_e0"] = hvp_len
                    rec["gradient_norms_len_e0"] = gradnorm_len
                    mh = rec.get("mean_hvp_e0", np.nan)
                    hs = rec.get("hvp_std_e0", np.nan)
                    rec["hvp_cv_e0"] = hs / (abs(mh) + 1e-12) if np.isfinite(mh) and np.isfinite(hs) else np.nan

                # k aggregates: mean/slope
                for k in k_list:
                    for c in cols_present:
                        y = vals[c][:min(k, len(vals[c]))]
                        y_arr = np.array(y, dtype=float)
                        y_arr[~np.isfinite(y_arr)] = np.nan
                        rec[f"{c}_e{k}_mean"] = float(np.nanmean(y_arr)) if not np.all(np.isnan(y_arr)) else np.nan
                        rec[f"{c}_e{k}_slope"] = float(slope(y_arr))
                    if schema == "old":
                        mh = rec.get(f"mean_hvp_e{k}_mean", np.nan)
                        hs = rec.get(f"hvp_std_e{k}_mean", np.nan)
                        rec[f"hvp_cv_e{k}_mean"] = hs / (abs(mh) + 1e-12) if np.isfinite(mh) and np.isfinite(hs) else np.nan

                run_records.append(rec)

    return pd.DataFrame(run_records)

# -------------------------
# Modeling
# -------------------------
BASE_COLS_OLD = [
    "train_loss","val_loss","train_acc","val_acc",
    "mean_gradient","gradient_std",
    "large_weight_count","acc_gap_too_big","loss_oscillation","dying_relu",
    "gradient_vanish","gradient_explode",
    "decrease_acc_count","increase_loss_count",
    "cons_mean_weight_count","cons_std_weight_count",
    "nan_weight_count","nan_gradients_count","saturated_activation"
]

def feature_names_for_k(cols, k):
    feats = []
    include_slope = k > 1
    for c in cols:
        feats.append(f"{c}_e{k}_mean")
        if include_slope:
            feats.append(f"{c}_e{k}_slope")
    return feats

def get_X(df, k, variant):
    base_cols = BASE_COLS_OLD.copy()
    if "noloss" in variant:
        base_cols = [c for c in base_cols if c not in ("train_loss","val_loss")]
    base_feats = feature_names_for_k(base_cols, k)
    curv_feats = []
    if "curv" in variant:
        curv_feats += feature_names_for_k(["mean_hvp","hvp_std"], k)
        curv_feats += [f"hvp_cv_e{k}_mean"]
    feats = base_feats + curv_feats
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    return X, feats

def oof_predictions_group(X, y, groups, random_state=42, n_splits=5):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    clipper = FunctionTransformer(lambda X: np.clip(X, -1e12, 1e12))
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clip", clipper),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"))
    ])
    p = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in sgkf.split(X, y, groups):
        pipe.fit(X.iloc[train_idx], y[train_idx])
        p[test_idx] = pipe.predict_proba(X.iloc[test_idx])[:,1]
    return p

# -------------------------
# Clustering
# -------------------------
def build_cluster_matrix(df_old):
    # log-scaled epoch-0 features (avoid domination by raw magnitudes)
    feat = pd.DataFrame({
        "log_mean_hvp": np.log10(1 + np.abs(pd.to_numeric(df_old["mean_hvp_e0"], errors="coerce"))),
        "log_hvp_std": np.log10(1 + np.abs(pd.to_numeric(df_old["hvp_std_e0"], errors="coerce"))),
        "log_hvp_cv": np.log10(1 + np.abs(pd.to_numeric(df_old["hvp_cv_e0"], errors="coerce"))),
        "log_grad_std": np.log10(1 + np.abs(pd.to_numeric(df_old["gradient_std_e0"], errors="coerce"))),
        "log_mean_grad": np.log10(1 + np.abs(pd.to_numeric(df_old["mean_gradient_e0"], errors="coerce"))),
        "layer_count": pd.to_numeric(df_old["hvp_norms_len_e0"], errors="coerce")
    }).replace([np.inf, -np.inf], np.nan)

    feat = feat.fillna(feat.median(numeric_only=True))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat.values)
    return feat, X_scaled, scaler

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Path to Dynamic_Feature*.zip")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--no_latex", action="store_true", help="Skip LaTeX PDF build")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    derived = os.path.join(args.outdir, "derived")
    figs = os.path.join(args.outdir, "figs")
    paper = os.path.join(args.outdir, "paper")
    os.makedirs(derived, exist_ok=True)
    os.makedirs(figs, exist_ok=True)
    os.makedirs(paper, exist_ok=True)

    zip_sha = sha256_file(args.zip)
    print(f"[info] zip SHA256 = {zip_sha}")

    df = parse_runs(args.zip)
    df.to_csv(os.path.join(derived, "run_level_full.csv"), index=False)

    nonempty = df[df["n_epochs"] > 0].copy()
    old = nonempty[nonempty["schema"] == "old"].copy()

    # Instability timing
    unstable = nonempty[nonempty["unstable"] == True].copy()
    timing = unstable["first_instability_epoch"].value_counts().sort_index()
    timing_df = timing.reset_index()
    timing_df.columns = ["first_instability_epoch", "count"]
    timing_df.to_csv(os.path.join(derived, "instability_timing.csv"), index=False)

    # Plot timing lollipop
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = timing_df["first_instability_epoch"].values
    ycount = timing_df["count"].values
    ax.vlines(x, 0, ycount, linewidth=2)
    ax.scatter(x, ycount, s=50)
    ax.set_xlabel("First instability epoch")
    ax.set_ylabel("Count")
    ax.set_title("Instability occurs almost always at epoch 0")
    total = int(timing_df["count"].sum())
    pct0 = 100.0 * timing_df.loc[timing_df["first_instability_epoch"] == 0, "count"].iloc[0] / total
    ax.text(0.02, 0.95, f"epoch 0: {pct0:.2f}% of {total}", transform=ax.transAxes, va="top")
    ax.set_xticks(x)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_instability_timing_lollipop.pdf"))
    plt.close(fig)

    # Quintile risk (old schema only)
    old["mean_hvp_e0"] = pd.to_numeric(old["mean_hvp_e0"], errors="coerce")
    old["gradient_std_e0"] = pd.to_numeric(old["gradient_std_e0"], errors="coerce")

    def assign_quintile(group, col):
        x = group[col]
        if x.notna().sum() < 5:
            return pd.Series([np.nan] * len(group), index=group.index)
        try:
            q = pd.qcut(x, 5, labels=[1,2,3,4,5], duplicates="drop")
            return q.astype(float)
        except Exception:
            r = x.rank(method="average")
            q = pd.qcut(r, 5, labels=[1,2,3,4,5], duplicates="drop")
            return q.astype(float)

    old["q_mean_hvp"] = old.groupby("so_id", group_keys=False).apply(lambda g: assign_quintile(g, "mean_hvp_e0"))
    old["q_grad_std"] = old.groupby("so_id", group_keys=False).apply(lambda g: assign_quintile(g, "gradient_std_e0"))

    def precompute_counts(df, q_col):
        d = df.dropna(subset=[q_col]).copy()
        d[q_col] = d[q_col].astype(int)
        grp = d.groupby(["so_id", q_col])["unstable"].agg(["sum","count"]).reset_index()
        by_so = {}
        for so_id, sub in grp.groupby("so_id"):
            by_so[so_id] = {int(r[q_col]): (int(r["sum"]), int(r["count"])) for _, r in sub.iterrows()}
        return by_so

    def bootstrap_quintile_rates(counts_by_so, B=800, seed=0):
        rng = np.random.default_rng(seed)
        so_ids = list(counts_by_so.keys())
        Q = [1,2,3,4,5]
        def aggregate(weight):
            tot = {q:0 for q in Q}
            pos = {q:0 for q in Q}
            for so, w in weight.items():
                qdict = counts_by_so[so]
                for q in Q:
                    if q in qdict:
                        s,c = qdict[q]
                        tot[q] += w*c
                        pos[q] += w*s
            return {q: (pos[q] / tot[q] if tot[q] > 0 else np.nan) for q in Q}

        obs = aggregate({so:1 for so in so_ids})
        boot = {q:[] for q in Q}
        for _ in range(B):
            sample = rng.choice(so_ids, size=len(so_ids), replace=True)
            w = Counter(sample)
            r = aggregate(w)
            for q in Q:
                boot[q].append(r[q])
        ci = {q: (float(np.nanpercentile(boot[q], 2.5)), float(np.nanpercentile(boot[q], 97.5))) for q in Q}
        return obs, ci

    counts_hvp = precompute_counts(old, "q_mean_hvp")
    counts_gstd = precompute_counts(old, "q_grad_std")
    obs_hvp, ci_hvp = bootstrap_quintile_rates(counts_hvp, B=800, seed=1)
    obs_gstd, ci_gstd = bootstrap_quintile_rates(counts_gstd, B=800, seed=2)

    q_hvp = pd.DataFrame({
        "quintile":[1,2,3,4,5],
        "instability_rate":[obs_hvp[q] for q in [1,2,3,4,5]],
        "ci_lo":[ci_hvp[q][0] for q in [1,2,3,4,5]],
        "ci_hi":[ci_hvp[q][1] for q in [1,2,3,4,5]],
        "metric":"mean_hvp_e0"
    })
    q_gstd = pd.DataFrame({
        "quintile":[1,2,3,4,5],
        "instability_rate":[obs_gstd[q] for q in [1,2,3,4,5]],
        "ci_lo":[ci_gstd[q][0] for q in [1,2,3,4,5]],
        "ci_hi":[ci_gstd[q][1] for q in [1,2,3,4,5]],
        "metric":"gradient_std_e0"
    })
    q_table = pd.concat([q_hvp, q_gstd], ignore_index=True)
    q_table.to_csv(os.path.join(derived, "quintile_instability_risk.csv"), index=False)

    # Plot quintiles
    def plot_quintile(tbl, title, outname):
        fig, ax = plt.subplots(figsize=(5.0,3.2))
        q = tbl["quintile"].values
        rate = tbl["instability_rate"].values
        lo = tbl["ci_lo"].values
        hi = tbl["ci_hi"].values
        ax.plot(q, rate, marker="o")
        ax.fill_between(q, lo, hi, alpha=0.2)
        ax.set_xticks(q)
        ax.set_xlabel("Within-program quintile (Q1=lowest, Q5=highest)")
        ax.set_ylabel("Instability rate")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, outname))
        plt.close(fig)

    plot_quintile(q_hvp, "Curvature shock (mean HVP at epoch 0) stratifies instability risk", "fig_quintile_risk_mean_hvp.pdf")
    plot_quintile(q_gstd, "Gradient dispersion at epoch 0 stratifies instability risk", "fig_quintile_risk_gradient_std.pdf")

    # Modeling (old schema, grouped CV)
    old_model = old.copy()
    y = old_model["unstable"].astype(int).values
    groups = old_model["so_id"].values

    variants_main = ["base", "base+curv"]
    variants_extra = ["base_noloss", "base_noloss+curv"]
    k_list = [1,3,5,10,20,50]

    metrics_rows = []
    pred_store = {}

    for k in k_list:
        for variant in variants_main:
            X, feats = get_X(old_model, k, variant)
            p = oof_predictions_group(X, y, groups)
            pred_store[(variant,k)] = p
            m = compute_metrics(y, p)
            roc_lo, roc_hi = cluster_bootstrap_metric(y, p, groups, roc_auc_score, B=400, seed=hash((variant,k)) % (2**32))
            pr_lo, pr_hi = cluster_bootstrap_metric(y, p, groups, average_precision_score, B=400, seed=hash((variant,k,"pr")) % (2**32))
            metrics_rows.append({
                "variant":variant, "k":k, "n_features":len(feats),
                **m,
                "roc_auc_lo":roc_lo, "roc_auc_hi":roc_hi,
                "pr_auc_lo":pr_lo, "pr_auc_hi":pr_hi
            })

    for k in [1,5]:
        for variant in variants_extra:
            X, feats = get_X(old_model, k, variant)
            p = oof_predictions_group(X, y, groups)
            pred_store[(variant,k)] = p
            m = compute_metrics(y, p)
            roc_lo, roc_hi = cluster_bootstrap_metric(y, p, groups, roc_auc_score, B=400, seed=hash((variant,k)) % (2**32))
            pr_lo, pr_hi = cluster_bootstrap_metric(y, p, groups, average_precision_score, B=400, seed=hash((variant,k,"pr")) % (2**32))
            metrics_rows.append({
                "variant":variant, "k":k, "n_features":len(feats),
                **m,
                "roc_auc_lo":roc_lo, "roc_auc_hi":roc_hi,
                "pr_auc_lo":pr_lo, "pr_auc_hi":pr_hi
            })

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["variant","k"])
    metrics_df.to_csv(os.path.join(derived, "instability_model_metrics_groupcv.csv"), index=False)

    # Save key OOF predictions
    for (variant,k) in [("base",1),("base+curv",1),("base",5),("base+curv",5),("base_noloss",1),("base_noloss+curv",1)]:
        p = pred_store[(variant,k)]
        out = pd.DataFrame({"file":old_model["file"].values, "so_id":old_model["so_id"].values, "y_true":y, "p_hat":p})
        out.to_csv(os.path.join(derived, f"oof_{variant}_k{k}.csv"), index=False)

    # AUC vs k plot
    fig, ax = plt.subplots(figsize=(5.2,3.2))
    for variant in ["base","base+curv"]:
        sub = metrics_df[metrics_df["variant"] == variant].sort_values("k")
        ax.plot(sub["k"], sub["roc_auc"], marker="o", label=variant)
        yerr = np.vstack([sub["roc_auc"] - sub["roc_auc_lo"], sub["roc_auc_hi"] - sub["roc_auc"]])
        ax.errorbar(sub["k"], sub["roc_auc"], yerr=yerr, fmt="none", capsize=3)
    ax.set_xlabel("Epoch budget k (use first k epochs)")
    ax.set_ylabel("ROC-AUC (grouped by so_id)")
    ax.set_title("Instability prediction saturates quickly; curvature features improve AUC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_auc_vs_k.pdf"))
    plt.close(fig)

    # ROC curve at k=1
    fig, ax = plt.subplots(figsize=(5.2,3.2))
    for variant in ["base","base+curv"]:
        p = pred_store[(variant,1)]
        fpr, tpr, _ = roc_curve(y, p)
        auc = float(metrics_df[(metrics_df.variant == variant) & (metrics_df.k == 1)]["roc_auc"].iloc[0])
        ax.plot(fpr, tpr, label=f"{variant} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC at k=1 (epoch 0 only), grouped by so_id")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_roc_k1_base_vs_curv.pdf"))
    plt.close(fig)

    # Clustering (old schema)
    feat, X_scaled, _ = build_cluster_matrix(old_model)

    # silhouette K=2..8
    sil_rows = []
    with threadpool_limits(limits=1):
        for K in range(2,9):
            km = KMeans(n_clusters=K, random_state=0, n_init=20, max_iter=300, algorithm="lloyd")
            labels = km.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled, labels, sample_size=1000, random_state=0)
            sil_rows.append({"K":K, "silhouette":float(sil), "inertia":float(km.inertia_)})
    sil_df = pd.DataFrame(sil_rows)
    sil_df.to_csv(os.path.join(derived, "kmeans_selection_silhouette.csv"), index=False)

    # K=7 phenotypes + stability
    def fit_kmeans(K, seed):
        with threadpool_limits(limits=1):
            km = KMeans(n_clusters=K, random_state=seed, n_init=20, max_iter=300, algorithm="lloyd")
            return km.fit_predict(X_scaled)

    labels7 = fit_kmeans(7, 0)
    old_model["cluster_k7"] = labels7
    summ7 = old_model.groupby("cluster_k7").agg(
        n=("unstable","size"),
        unstable_rate=("unstable","mean"),
        mismatch_rate=("mismatch","mean"),
        so_ids=("so_id","nunique"),
        median_mean_hvp=("mean_hvp_e0","median"),
        median_grad_std=("gradient_std_e0","median"),
        median_hvp_cv=("hvp_cv_e0","median"),
        median_layer_count=("hvp_norms_len_e0","median"),
    ).reset_index().rename(columns={"cluster_k7":"cluster"})
    summ7.to_csv(os.path.join(derived, "cluster_summary_k7.csv"), index=False)
    old_model[["file","so_id","cluster_k7","unstable","mismatch"]].to_csv(os.path.join(derived, "cluster_assignments_k7.csv"), index=False)

    baseline = labels7
    ari_rows = []
    for seed in range(1,21):
        labs = fit_kmeans(7, seed)
        ari_rows.append({"seed":seed, "ARI_vs_seed0": adjusted_rand_score(baseline, labs)})
    ari_df = pd.DataFrame(ari_rows)
    ari_df.to_csv(os.path.join(derived, "cluster_stability_k7_ari.csv"), index=False)

    # PCA plot
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(5.2,3.6))
    for c in sorted(np.unique(labels7)):
        mask = labels7 == c
        ax.scatter(coords[mask,0], coords[mask,1], s=10, alpha=0.6, label=f"C{c}")
    unst_mask = old_model["unstable"].values.astype(bool)
    ax.scatter(coords[unst_mask,0], coords[unst_mask,1], s=25, marker="x", label="unstable")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("Geometry phenotypes (K=7) in PCA space")
    ax.legend(frameon=False, bbox_to_anchor=(1.02,1), loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_pca_clusters_k7.pdf"))
    plt.close(fig)

    # Stability ECDF
    vals = np.sort(ari_df["ARI_vs_seed0"].values)
    ecdf = np.arange(1, len(vals) + 1) / len(vals)
    fig, ax = plt.subplots(figsize=(5.0,3.2))
    ax.step(vals, ecdf, where="post")
    ax.set_xlabel("Adjusted Rand Index vs seed 0")
    ax.set_ylabel("ECDF")
    ax.set_title("K=7 clustering stability across random seeds")
    ax.set_xlim(0, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_cluster_stability_ecdf.pdf"))
    plt.close(fig)

    # Silhouette plot
    fig, ax = plt.subplots(figsize=(5.0,3.2))
    ax.plot(sil_df["K"], sil_df["silhouette"], marker="o")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Silhouette (subsample=1000)")
    ax.set_title("Phenotype clustering: silhouette favors coarse split (K=2) and finer phenotypes (K≈7)")
    ax.set_xticks(sil_df["K"])
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_silhouette_vs_k.pdf"))
    plt.close(fig)

    # Scatter mean_hvp vs grad_std with unstable highlighted
    sc = old_model.copy()
    sc["mean_hvp_e0"] = pd.to_numeric(sc["mean_hvp_e0"], errors="coerce")
    sc["gradient_std_e0"] = pd.to_numeric(sc["gradient_std_e0"], errors="coerce")
    sc = sc.replace([np.inf, -np.inf], np.nan).dropna(subset=["mean_hvp_e0","gradient_std_e0"])
    fig, ax = plt.subplots(figsize=(5.2,3.6))
    stable_pts = sc[sc["unstable"] == False]
    unstable_pts = sc[sc["unstable"] == True]
    ax.scatter(stable_pts["mean_hvp_e0"], stable_pts["gradient_std_e0"], s=10, alpha=0.3, label="stable")
    ax.scatter(unstable_pts["mean_hvp_e0"], unstable_pts["gradient_std_e0"], s=20, alpha=0.8, label="unstable")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("mean_hvp at epoch 0 (log scale)")
    ax.set_ylabel("gradient_std at epoch 0 (log scale)")
    ax.set_title("Unstable runs concentrate in high-curvature / high-variance region")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "fig_scatter_meanhvp_gradstd.pdf"))
    plt.close(fig)

    # Minimal manifest
    manifest = {
        "zip_path": os.path.abspath(args.zip),
        "zip_sha256": zip_sha,
        "generated_at": pd.Timestamp.now().isoformat(),
        "counts": {
            "total_files": int(len(df)),
            "nonempty_runs": int((df["n_epochs"] > 0).sum()),
            "unstable_nonempty": int(((df["n_epochs"] > 0) & (df["unstable"] == True)).sum()),
            "old_nonempty": int((df["n_epochs"] > 0 & (df["schema"] == "old")).sum()) if "schema" in df else None
        }
    }
    with open(os.path.join(args.outdir, "phase3_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("[done] stage 3 outputs written to", args.outdir)

if __name__ == "__main__":
    main()
