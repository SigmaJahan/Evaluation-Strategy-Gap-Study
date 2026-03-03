#!/usr/bin/env python3
"""
Phase 5 – Comparison with Existing Techniques
==============================================
Reimplements the feature extraction pipelines of four existing DL fault
diagnosis techniques (DEFault, DeepFD, AutoTrainer, DeepDiagnosis) and
evaluates them on DynFault under both within-program (stratified 5-fold CV)
and cross-program (leave-program-out GroupKFold) evaluation.

Task:   4-class fault-type classification (Layer, Hyperparameter, Loss, Optimization)
Epoch:  k = 5
Metrics: Balanced Accuracy (BA), ROC-AUC (macro, one-vs-rest)

Outputs
-------
derived/comparison_results.csv          – per-technique BA / ROC-AUC
derived/rulebased_coverage.csv          – per-fault-type rule coverage
derived/rulebased_per_program.csv       – per-program detection rates
figs/fig_comparison_ba_gap.pdf          – grouped bar chart (Within vs Cross BA)
"""

import argparse
import os, sys, json, hashlib, warnings
from pathlib import Path
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).resolve().parent
PHASE_DIR   = SCRIPT_DIR.parent                                # comparison/
REPO_ROOT   = PHASE_DIR.parent                                 # repo root
DEFAULT_CORPUS_DIR = Path(os.environ.get("DYNFAULT_CORPUS", REPO_ROOT / "data" / "Dynamic_Feature"))
DEFAULT_DERIVED_DIR = PHASE_DIR / "derived"
DEFAULT_FIGS_DIR = REPO_ROOT / "figures" / "pdf"

CORPUS_DIR = DEFAULT_CORPUS_DIR
DERIVED_DIR = DEFAULT_DERIVED_DIR
FIGS_DIR = DEFAULT_FIGS_DIR
PAPER_FIGS = DEFAULT_FIGS_DIR

# ── Configuration ─────────────────────────────────────────────────────
K_EPOCHS     = 5
N_FOLDS      = 5
VALID_CLASSES = {"Layer", "Hyperparameter", "Loss", "Optimization"}

# ── Feature signal definitions ────────────────────────────────────────
DEFAULT_SIGNALS = [
    "train_loss", "train_acc", "val_loss", "val_acc",
    "large_weight_count", "acc_gap_too_big", "loss_oscillation",
    "dying_relu", "gradient_vanish", "gradient_explode",
    "decrease_acc_count", "increase_loss_count",
    "cons_mean_weight_count", "cons_std_weight_count",
    "nan_weight_count", "nan_gradients_count",
    "saturated_activation", "mean_hvp", "hvp_std",
    "mean_gradient", "gradient_std",
]

DEEPFD_SIGNALS = [
    "train_loss", "train_acc", "val_loss", "val_acc",
    "nan_weight_count", "decrease_acc_count", "increase_loss_count",
    "cons_mean_weight_count", "cons_std_weight_count",
    "acc_gap_too_big", "loss_oscillation", "dying_relu",
    "gradient_vanish", "gradient_explode", "large_weight_count",
    "nan_gradients_count", "mean_gradient", "gradient_std",
    "saturated_activation", "mean_hvp",
]
DEEPFD_STATS = ["max", "min", "median", "mean", "var", "std", "skew", "sem"]

AUTOTRAINER_RULES = [
    "gradient_vanish", "gradient_explode", "dying_relu", "loss_oscillation"
]
DEEPDIAG_RULES = [
    "dying_relu", "saturated_activation", "nan_weight_count",
    "decrease_acc_count", "increase_loss_count",
    "cons_mean_weight_count", "gradient_explode", "gradient_vanish",
]


# ══════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════

def parse_filename(fname):
    parts = fname.replace(".csv", "").split("_", 2)
    if len(parts) != 3:
        return None
    return {"idx": int(parts[0]), "prog_id": parts[1],
            "fault_type": parts[2], "file": fname}


def load_trace(filepath, k_epochs):
    try:
        df = pd.read_csv(filepath)
    except Exception:
        return None
    if len(df) < 1:
        return None
    df = df.head(k_epochs)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map({"True": 1, "False": 0, True: 1, False: 0})
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["hvp_norms", "gradient_norms"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    if "epoch" in df.columns:
        df = df.drop(columns=["epoch"])
    return df


def load_corpus():
    print("Loading DynFault corpus ...")
    records = []
    for f in sorted(os.listdir(CORPUS_DIR)):
        if not f.endswith(".csv"):
            continue
        meta = parse_filename(f)
        if meta and meta["fault_type"] in VALID_CLASSES:
            records.append(meta)
    print(f"  {len(records)} files in 4-class set")

    traces, skipped = {}, 0
    for rec in records:
        df = load_trace(CORPUS_DIR / rec["file"], K_EPOCHS)
        if df is None or len(df) == 0:
            skipped += 1
            continue
        traces[rec["idx"]] = {"meta": rec, "trace": df}
    meta_rows = [{"idx": i, "prog_id": t["meta"]["prog_id"],
                  "fault_type": t["meta"]["fault_type"]}
                 for i, t in traces.items()]
    meta_df = pd.DataFrame(meta_rows)
    print(f"  Loaded {len(traces)} traces ({skipped} skipped)")
    print(f"  Programs: {meta_df['prog_id'].nunique()}")
    for ft, cnt in meta_df["fault_type"].value_counts().items():
        print(f"    {ft}: {cnt}")
    return traces, meta_df


# ══════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════

def _safe(vals):
    return np.nan_to_num(vals, nan=0.0, posinf=1e12, neginf=-1e12)


def extract_default_features(traces, meta_df):
    """DEFault: mean + std of 21 signals = 42 features."""
    feats = []
    for _, row in meta_df.iterrows():
        trace = traces[row["idx"]]["trace"]
        v = []
        for sig in DEFAULT_SIGNALS:
            if sig in trace.columns:
                a = _safe(pd.to_numeric(trace[sig], errors="coerce").values)
                v.extend([np.mean(a), np.std(a)])
            else:
                v.extend([0.0, 0.0])
        feats.append(v)
    return np.clip(_safe(np.array(feats, dtype=np.float64)), -1e12, 1e12)


def extract_deepfd_features(traces, meta_df):
    """DeepFD: 8 stats of 20 signals = 160 features."""
    feats = []
    for _, row in meta_df.iterrows():
        trace = traces[row["idx"]]["trace"]
        v = []
        for sig in DEEPFD_SIGNALS:
            if sig in trace.columns:
                a = _safe(pd.to_numeric(trace[sig], errors="coerce").values)
                v.extend([
                    np.max(a), np.min(a), np.median(a), np.mean(a),
                    np.var(a), np.std(a),
                    sp_stats.skew(a) if len(a) >= 3 else 0.0,
                    sp_stats.sem(a) if len(a) > 1 else 0.0,
                ])
            else:
                v.extend([0.0] * 8)
        feats.append(v)
    return np.clip(_safe(np.array(feats, dtype=np.float64)), -1e12, 1e12)


# ══════════════════════════════════════════════════════════════════════
#  EVALUATION – LEARNED CLASSIFIERS
# ══════════════════════════════════════════════════════════════════════

def _make_clf(clf_type):
    if clf_type == "rf":
        return RandomForestClassifier(
            n_estimators=100, random_state=42,
            class_weight="balanced", n_jobs=-1)
    return LogisticRegression(
        solver="lbfgs", class_weight="balanced",
        random_state=42, max_iter=2000)


def evaluate_learned(X, y, groups, name, clf_type):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_cls = len(le.classes_)

    def _roc(yt, yp):
        yb = label_binarize(yt, classes=range(n_cls))
        if yb.shape[1] == 1:
            yb = np.hstack([1 - yb, yb])
        return roc_auc_score(yb, yp, multi_class="ovr", average="macro")

    # Within-program
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    wp_ba, wp_roc = [], []
    for tr, te in skf.split(X, y_enc):
        clf = _make_clf(clf_type)
        clf.fit(X[tr], y_enc[tr])
        wp_ba.append(balanced_accuracy_score(y_enc[te], clf.predict(X[te])))
        try:
            wp_roc.append(_roc(y_enc[te], clf.predict_proba(X[te])))
        except Exception:
            wp_roc.append(np.nan)

    # Cross-program (GroupKFold)
    gkf = GroupKFold(n_splits=min(N_FOLDS, len(np.unique(groups))))
    lpo_ba, lpo_roc = [], []
    for tr, te in gkf.split(X, y_enc, groups):
        if len(np.unique(y_enc[te])) < 2:
            continue
        clf = _make_clf(clf_type)
        clf.fit(X[tr], y_enc[tr])
        lpo_ba.append(balanced_accuracy_score(y_enc[te], clf.predict(X[te])))
        try:
            lpo_roc.append(_roc(y_enc[te], clf.predict_proba(X[te])))
        except Exception:
            lpo_roc.append(np.nan)

    r = {
        "technique": name, "classifier": clf_type.upper(),
        "within_ba":  np.mean(wp_ba),
        "cross_ba":   np.mean(lpo_ba)  if lpo_ba  else np.nan,
        "gap_ba":     np.mean(wp_ba) - (np.mean(lpo_ba) if lpo_ba else np.nan),
        "within_roc": np.nanmean(wp_roc),
        "cross_roc":  np.nanmean(lpo_roc) if lpo_roc else np.nan,
    }
    print(f"  [{name} ({clf_type.upper()})] "
          f"Within BA={r['within_ba']:.3f}  Cross BA={r['cross_ba']:.3f}  "
          f"Gap={r['gap_ba']:.3f}")
    return r


# ══════════════════════════════════════════════════════════════════════
#  EVALUATION – RULE-BASED (AutoTrainer, DeepDiagnosis)
# ══════════════════════════════════════════════════════════════════════

def evaluate_rules(traces, meta_df, technique, rule_cols):
    results = defaultdict(lambda: {"total": 0, "detected": 0})
    per_program = defaultdict(lambda: {"total": 0, "detected": 0})

    for _, row in meta_df.iterrows():
        ft = row["fault_type"]
        pid = row["prog_id"]
        trace = traces[row["idx"]]["trace"]
        results[ft]["total"] += 1
        per_program[pid]["total"] += 1

        detected = False
        for _, er in trace.iterrows():
            for col in rule_cols:
                if col in trace.columns:
                    val = pd.to_numeric(er.get(col, 0), errors="coerce")
                    if val and val > 0:
                        detected = True
                        break
            if detected:
                break

        # AutoTrainer slow-convergence rule
        if technique == "AutoTrainer" and not detected:
            if "train_acc" in trace.columns and len(trace) >= 3:
                accs = _safe(pd.to_numeric(
                    trace["train_acc"], errors="coerce").values)
                if abs(accs[-1] - accs[0]) < 0.01 and np.max(accs) < 0.6:
                    detected = True

        if detected:
            results[ft]["detected"] += 1
            per_program[pid]["detected"] += 1

    total = sum(v["total"] for v in results.values())
    det   = sum(v["detected"] for v in results.values())
    cov   = det / total if total > 0 else 0
    print(f"  [{technique}] Overall coverage: {cov:.1%} ({det}/{total})")
    return dict(results), dict(per_program), cov


# ══════════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════════

def plot_comparison(learned_rows, at_cov, dd_cov):
    """
    Grouped bar chart: Within-program BA vs Cross-program BA for each
    technique × classifier, with gap arrows and a chance baseline.
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    labels = [f"{r['technique']}\n({r['classifier']})" for r in learned_rows]
    within = [r["within_ba"] for r in learned_rows]
    cross  = [r["cross_ba"]  for r in learned_rows]

    x = np.arange(len(labels))
    w = 0.30

    bars_w = ax.bar(x - w/2, within, w, label="Within-program",
                    color="#4C72B0", edgecolor="white", linewidth=0.5)
    bars_c = ax.bar(x + w/2, cross,  w, label="Cross-program",
                    color="#DD8452", edgecolor="white", linewidth=0.5)

    # Gap annotations (arrows + value)
    for i in range(len(labels)):
        gap = within[i] - cross[i]
        arrow_x = x[i] + w/2 + 0.12
        if gap > 0.02:
            ax.annotate(
                "", xy=(arrow_x, cross[i] + 0.005),
                xytext=(arrow_x, within[i] - 0.005),
                arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.2))
            ax.text(arrow_x + 0.09, (within[i] + cross[i]) / 2,
                    f"$\\Delta$={gap:.2f}",
                    ha="left", va="center", fontsize=7, color="#555555")
        else:
            # For near-zero gaps, place label above the bars
            ax.text(x[i], max(within[i], cross[i]) + 0.03,
                    f"$\\Delta\\approx${0:.0f}",
                    ha="center", va="bottom", fontsize=7, color="#555555")

    # Value labels on bars
    for bar in bars_w:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom",
                fontsize=6.5, color="#333333")
    for i, bar in enumerate(bars_c):
        h = bar.get_height()
        gap = within[i] - cross[i]
        # Shift cross-program label left when a tall arrow is nearby
        if gap > 0.1:
            ax.text(bar.get_x() + bar.get_width() * 0.35, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=6.5, color="#333333")
        else:
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=6.5, color="#333333")

    # Chance line (4-class = 0.25)
    ax.axhline(y=0.25, color="gray", linestyle=":", linewidth=0.8, zorder=0)
    ax.text(-0.45, 0.252, "chance",
            ha="left", va="bottom", fontsize=6.5, color="gray",
            fontstyle="italic")

    ax.set_ylabel("Balanced Accuracy", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.82)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Evaluation-Regime Gap Across Techniques", fontsize=10, pad=8)

    plt.tight_layout()

    out_path = FIGS_DIR / "fig_comparison_ba_gap.pdf"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")

    # Also copy to paper figs directory
    if PAPER_FIGS.exists() and PAPER_FIGS.resolve() != FIGS_DIR.resolve():
        paper_path = PAPER_FIGS / "fig_comparison_ba_gap.pdf"
        import shutil
        shutil.copy2(out_path, paper_path)
        print(f"Plot copied → {paper_path}")

    plt.close(fig)
    return out_path


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    global CORPUS_DIR, DERIVED_DIR, FIGS_DIR, PAPER_FIGS

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", type=Path, default=DEFAULT_CORPUS_DIR,
                    help="Directory containing Dynamic_Feature CSV traces")
    ap.add_argument("--derived_dir", type=Path, default=DEFAULT_DERIVED_DIR,
                    help="Output directory for CSV result tables")
    ap.add_argument("--figs_dir", type=Path, default=DEFAULT_FIGS_DIR,
                    help="Output directory for generated figures")
    args = ap.parse_args()

    CORPUS_DIR = args.corpus_dir.expanduser().resolve()
    DERIVED_DIR = args.derived_dir.expanduser().resolve()
    FIGS_DIR = args.figs_dir.expanduser().resolve()
    PAPER_FIGS = FIGS_DIR

    if not CORPUS_DIR.exists():
        raise FileNotFoundError(f"Corpus directory not found: {CORPUS_DIR}")
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Corpus dir:  {CORPUS_DIR}")
    print(f"Derived dir: {DERIVED_DIR}")
    print(f"Figures dir: {FIGS_DIR}")

    # ── Load ──
    traces, meta_df = load_corpus()
    y      = meta_df["fault_type"].values
    groups = meta_df["prog_id"].values

    # ── Feature extraction ──
    print("\nExtracting features ...")
    X_def = extract_default_features(traces, meta_df)
    X_dfd = extract_deepfd_features(traces, meta_df)
    print(f"  DEFault: {X_def.shape},  DeepFD: {X_dfd.shape}")

    # ── Learned classifiers ──
    print("\n=== LEARNED CLASSIFIERS ===")
    learned_rows = []
    for feat_name, X in [("DEFault", X_def), ("DeepFD", X_dfd)]:
        for ct in ["rf", "lr"]:
            r = evaluate_learned(X, y, groups, feat_name, ct)
            learned_rows.append(r)

    # Save CSV
    pd.DataFrame(learned_rows).to_csv(
        DERIVED_DIR / "comparison_results.csv", index=False)
    print(f"\nSaved → {DERIVED_DIR / 'comparison_results.csv'}")

    # ── Rule-based ──
    print("\n=== RULE-BASED TECHNIQUES ===")
    at_res, at_prog, at_cov = evaluate_rules(
        traces, meta_df, "AutoTrainer", AUTOTRAINER_RULES)
    dd_res, dd_prog, dd_cov = evaluate_rules(
        traces, meta_df, "DeepDiagnosis", DEEPDIAG_RULES)

    # Save rule-based coverage
    cov_rows = []
    for technique, res in [("AutoTrainer", at_res), ("DeepDiagnosis", dd_res)]:
        for ft, d in res.items():
            cov_rows.append({
                "technique": technique, "fault_type": ft,
                "total": d["total"], "detected": d["detected"],
                "coverage": d["detected"] / d["total"] if d["total"] > 0 else 0,
            })
    pd.DataFrame(cov_rows).to_csv(
        DERIVED_DIR / "rulebased_coverage.csv", index=False)

    # Save per-program rates
    prog_rows = []
    for technique, prog in [("AutoTrainer", at_prog),
                            ("DeepDiagnosis", dd_prog)]:
        for pid, d in prog.items():
            prog_rows.append({
                "technique": technique, "prog_id": pid,
                "total": d["total"], "detected": d["detected"],
                "rate": d["detected"] / d["total"] if d["total"] > 0 else 0,
            })
    pd.DataFrame(prog_rows).to_csv(
        DERIVED_DIR / "rulebased_per_program.csv", index=False)
    print(f"Saved → {DERIVED_DIR / 'rulebased_coverage.csv'}")
    print(f"Saved → {DERIVED_DIR / 'rulebased_per_program.csv'}")

    # ── Plot ──
    print("\n=== GENERATING PLOT ===")
    plot_comparison(learned_rows, at_cov, dd_cov)

    # ── Summary table ──
    print("\n" + "=" * 78)
    print("FINAL RESULTS (4-class fault-type, k=5)")
    print("=" * 78)
    print(f"{'Technique':<12} {'Clf':>4} {'Within BA':>10} {'Cross BA':>9} "
          f"{'Gap':>6} {'Within AUC':>10} {'Cross AUC':>9}")
    print("-" * 78)
    for r in learned_rows:
        print(f"{r['technique']:<12} {r['classifier']:>4} "
              f"{r['within_ba']:>10.3f} {r['cross_ba']:>9.3f} "
              f"{r['gap_ba']:>6.3f} {r['within_roc']:>10.3f} "
              f"{r['cross_roc']:>9.3f}")
    print("-" * 78)
    print(f"{'AutoTrainer':<12} {'Rule':>4}   {at_cov:.1%} detection coverage")
    print(f"{'DeepDiag.':<12} {'Rule':>4}   {dd_cov:.1%} detection coverage")
    print("=" * 78)

    return learned_rows, at_cov, dd_cov


if __name__ == "__main__":
    main()
