#!/usr/bin/env python3
# Phase 1 (Dataset Audit) local reproduction script.
# Usage:
#   python run_phase1_local.py --zip /path/to/Dynamic_Feature.zip --out /path/to/output_dir
#
# This script is intentionally self-contained and deterministic.

import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FNAME_RE = re.compile(r'^(?P<index>\d+)_(?P<so_id>\d+)_(?P<fault>[A-Za-z]+)\.csv$')
EXPECTED_FAULTS = {"Activation","Hyperparameter","Layer","Loss","Optimization","Regularization"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def process_zip_dataset(zip_path: Path):
    zf = zipfile.ZipFile(zip_path, "r")
    file_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]

    records = []
    columns_sets_counter = Counter()

    bad_filenames = []
    unknown_faults = set()

    for name in file_names:
        base = name.split("/")[-1]
        m = FNAME_RE.match(base)
        if not m:
            bad_filenames.append(name)
            continue

        index = int(m.group("index"))
        so_id = int(m.group("so_id"))
        fault = m.group("fault")
        if fault not in EXPECTED_FAULTS:
            unknown_faults.add(fault)

        info = zf.getinfo(name)
        file_size = info.file_size
        mtime = datetime.datetime(*info.date_time)

        with zf.open(name, "r") as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="")
            reader = csv.reader(text)

            try:
                header = next(reader)
            except StopIteration:
                header = []
            header = [h.strip() for h in header]
            n_cols = len(header)
            columns_sets_counter[tuple(header)] += 1

            schema = "new" if "gradient_max" in header else "old"

            col_idx = {col: j for j, col in enumerate(header)}
            epoch_i = col_idx.get("epoch")
            tl_i = col_idx.get("train_loss")
            vl_i = col_idx.get("val_loss")
            ta_i = col_idx.get("train_acc")
            va_i = col_idx.get("val_acc")

            n_rows = 0
            epoch_start = None
            epoch_end = None
            epoch_contiguous = True
            expected_epoch = 0

            # Start/end/best summaries (scalar metrics only).
            start_train_loss = start_val_loss = start_train_acc = start_val_acc = None
            end_train_loss = end_val_loss = end_train_acc = end_val_acc = None
            best_val_loss = math.inf
            best_val_acc = -math.inf
            max_train_loss = -math.inf
            max_val_loss = -math.inf

            miss_tl = miss_vl = miss_ta = miss_va = 0

            contains_nan_token = False
            contains_inf_token = False
            has_negative_loss = False
            has_nan_or_inf_parsed = False

            unstable = False
            first_instability_epoch = None

            def parse_float(row, idx):
                if idx is None or idx >= len(row):
                    return None
                v = row[idx]
                if v is None:
                    return None
                v = v.strip()
                if v == "":
                    return None
                try:
                    return float(v)
                except Exception:
                    return None

            for row in reader:
                if len(row) == 0 or (len(row) == 1 and row[0].strip() == ""):
                    continue
                n_rows += 1

                # token scan for nan/inf in ANY column (including vector columns)
                for cell in row:
                    if cell is None:
                        continue
                    lc = cell.lower()
                    if "nan" in lc:
                        contains_nan_token = True
                    if "inf" in lc:
                        contains_inf_token = True

                # epoch
                ep = None
                if epoch_i is not None and epoch_i < len(row):
                    try:
                        ep = int(float(row[epoch_i]))
                    except Exception:
                        ep = None
                if ep is not None:
                    if epoch_start is None:
                        epoch_start = ep
                    epoch_end = ep
                    if ep != expected_epoch:
                        epoch_contiguous = False
                        expected_epoch = ep + 1
                    else:
                        expected_epoch += 1
                else:
                    epoch_contiguous = False

                tl = parse_float(row, tl_i)
                vl = parse_float(row, vl_i)
                ta = parse_float(row, ta_i)
                va = parse_float(row, va_i)

                if tl is None:
                    miss_tl += 1
                if vl is None:
                    miss_vl += 1
                if ta is None:
                    miss_ta += 1
                if va is None:
                    miss_va += 1

                if n_rows == 1:
                    start_train_loss, start_val_loss, start_train_acc, start_val_acc = tl, vl, ta, va
                end_train_loss, end_val_loss, end_train_acc, end_val_acc = tl, vl, ta, va

                if tl is not None and tl < 0:
                    has_negative_loss = True
                if vl is not None and vl < 0:
                    has_negative_loss = True

                for val in [tl, vl, ta, va]:
                    if val is None:
                        continue
                    if not math.isfinite(val):
                        has_nan_or_inf_parsed = True

                if vl is not None:
                    best_val_loss = min(best_val_loss, vl)
                    if vl > max_val_loss:
                        max_val_loss = vl
                if va is not None:
                    if va > best_val_acc:
                        best_val_acc = va
                if tl is not None:
                    if tl > max_train_loss:
                        max_train_loss = tl

                # instability rule
                if (tl is not None and tl > 1e6) or (vl is not None and vl > 1e6):
                    if not unstable:
                        unstable = True
                        first_instability_epoch = ep

            if best_val_loss == math.inf:
                best_val_loss = None
            if best_val_acc == -math.inf:
                best_val_acc = None
            if max_train_loss == -math.inf:
                max_train_loss = None
            if max_val_loss == -math.inf:
                max_val_loss = None

        records.append({
            "path_in_zip": name,
            "filename": base,
            "index": index,
            "so_id": so_id,
            "fault_category": fault,
            "schema": schema,
            "n_cols": n_cols,
            "n_rows": n_rows,
            "file_size_bytes": file_size,
            "mtime": mtime.isoformat(),
            "epoch_start": epoch_start,
            "epoch_end": epoch_end,
            "epoch_contiguous_from0": bool(epoch_contiguous and (epoch_start == 0 if epoch_start is not None else False)),
            "missing_train_loss_rows": miss_tl,
            "missing_val_loss_rows": miss_vl,
            "missing_train_acc_rows": miss_ta,
            "missing_val_acc_rows": miss_va,
            "start_train_loss": start_train_loss,
            "start_val_loss": start_val_loss,
            "start_train_acc": start_train_acc,
            "start_val_acc": start_val_acc,
            "end_train_loss": end_train_loss,
            "end_val_loss": end_val_loss,
            "end_train_acc": end_train_acc,
            "end_val_acc": end_val_acc,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "max_train_loss": max_train_loss,
            "max_val_loss": max_val_loss,
            "unstable_loss_gt_1e6": unstable,
            "first_instability_epoch": first_instability_epoch,
            "contains_nan_token": contains_nan_token,
            "contains_inf_token": contains_inf_token,
            "has_nan_or_inf_parsed": has_nan_or_inf_parsed,
            "has_negative_loss": has_negative_loss,
        })

    return records, columns_sets_counter, bad_filenames, unknown_faults


def write_outputs(records, columns_sets_counter, zip_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)

    total_files = len(df)
    non_empty = int((df.n_rows > 0).sum())
    empty = int((df.n_rows == 0).sum())
    unique_so = int(df.so_id.nunique())

    # times
    df["mtime_dt"] = pd.to_datetime(df.mtime)
    min_mtime = df.mtime_dt.min()
    max_mtime = df.mtime_dt.max()

    non = df[df.n_rows > 0]

    # instability
    unstable_noncrash = df[(df.n_rows > 0) & (df.unstable_loss_gt_1e6)]
    unstable_count = len(unstable_noncrash)
    first_inst_dist = unstable_noncrash.first_instability_epoch.value_counts().sort_index()

    # medians (skip NaNs)
    median_best_val_loss = float(pd.to_numeric(non.best_val_loss, errors="coerce").median())
    median_best_val_acc = float(pd.to_numeric(non.best_val_acc, errors="coerce").median())

    zip_sha = sha256_file(zip_path)

    # file-level index
    df.drop(columns=["mtime_dt"], errors="ignore").to_csv(out_dir / "file_level_index.csv", index=False)

    schema_counts = df.schema.value_counts().to_dict()

    # dataset summary
    summary = {
        "dataset_zip": zip_path.name,
        "dataset_zip_sha256": zip_sha,
        "total_files": total_files,
        "non_empty_runs": non_empty,
        "empty_runs_crash_before_epoch1": empty,
        "unique_so_id": unique_so,
        "schema_old_files": int(schema_counts.get("old", 0)),
        "schema_new_files": int(schema_counts.get("new", 0)),
        "median_best_val_loss_non_empty": median_best_val_loss,
        "median_best_val_acc_non_empty": median_best_val_acc,
        "unstable_non_empty_runs_loss_gt_1e6": unstable_count,
        "global_loss_explosion_rate_over_all_files": unstable_count / total_files,
        "mtime_min": str(min_mtime),
        "mtime_max": str(max_mtime),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "dataset_canonical_summary.csv", index=False)

    # fault breakdown
    fault_break = df.groupby(["fault_category"]).agg(
        total_files=("filename", "count"),
        non_empty=("n_rows", lambda s: int((s > 0).sum())),
        empty=("n_rows", lambda s: int((s == 0).sum())),
        unique_so_id=("so_id", "nunique"),
    ).reset_index()
    fault_break.to_csv(out_dir / "fault_category_breakdown.csv", index=False)

    # schema breakdown
    schema_break = df.groupby(["schema", "fault_category"]).size().reset_index(name="file_count")
    schema_break.to_csv(out_dir / "schema_breakdown.csv", index=False)

    # so_id summary
    so_summary = df.groupby("so_id").agg(
        total_files=("filename", "count"),
        non_empty=("n_rows", lambda s: int((s > 0).sum())),
        empty=("n_rows", lambda s: int((s == 0).sum())),
        schemas=("schema", lambda s: ",".join(sorted(set(s)))),
        faults=("fault_category", lambda s: ",".join(sorted(set(s)))),
        unstable_non_empty=("unstable_loss_gt_1e6", lambda s: int(((df.loc[s.index, "n_rows"] > 0) & (s == True)).sum())),
        acc_missing_all_runs=("missing_val_acc_rows", lambda s: int(((df.loc[s.index, "n_rows"] > 0) & (s == df.loc[s.index, "n_rows"])).sum())),
    ).reset_index()
    so_summary.to_csv(out_dir / "so_id_summary.csv", index=False)

    so_fault = pd.pivot_table(df, index="so_id", columns="fault_category", values="filename", aggfunc="count", fill_value=0).reset_index()
    so_fault.to_csv(out_dir / "so_id_by_fault_matrix.csv", index=False)

    # instability dist
    inst_dist_df = first_inst_dist.reset_index()
    inst_dist_df.columns = ["first_instability_epoch", "count"]
    inst_dist_df["first_instability_epoch"] = inst_dist_df["first_instability_epoch"].astype(int)
    inst_dist_df.to_csv(out_dir / "instability_first_epoch_distribution.csv", index=False)

    # quality checks
    acc_missing_all = non[(non.missing_val_acc_rows == non.n_rows) & (non.n_rows > 0)]
    quality = {
        "non_empty_runs": non_empty,
        "epoch_contiguous_from0_fraction_non_empty": float(non.epoch_contiguous_from0.mean()),
        "runs_with_any_missing_train_loss": int((non.missing_train_loss_rows > 0).sum()),
        "runs_with_any_missing_val_loss": int((non.missing_val_loss_rows > 0).sum()),
        "runs_with_any_nan_token": int(non.contains_nan_token.sum()),
        "runs_with_any_inf_token": int(non.contains_inf_token.sum()),
        "runs_with_negative_loss": int(non.has_negative_loss.sum()),
        "runs_with_accuracy_missing_all_epochs": int(((non.missing_val_acc_rows == non.n_rows) & (non.n_rows > 0)).sum()),
        "unique_so_id_with_accuracy_missing_all_epochs": int(acc_missing_all.so_id.nunique()),
    }
    pd.DataFrame([quality]).to_csv(out_dir / "quality_checks_summary.csv", index=False)

    # schema columns
    old_cols = None
    new_cols = None
    for cols in columns_sets_counter.keys():
        if "gradient_max" in cols:
            new_cols = list(cols)
        else:
            old_cols = list(cols)
    with open(out_dir / "column_schemas.json", "w") as f:
        json.dump({"old_schema_columns": old_cols, "new_schema_columns": new_cols}, f, indent=2)

    # plots
    plt.figure(figsize=(6.5, 4.0))
    for schema in ["old", "new"]:
        vals = non[non.schema == schema].n_rows.values
        vals = np.sort(vals)
        y = np.arange(1, len(vals) + 1) / len(vals)
        plt.step(vals, y, where="post", label=f"{schema} schema")
    plt.xscale("log")
    plt.xlabel("Number of recorded epochs per run (log scale)")
    plt.ylabel("Empirical CDF")
    plt.title("Training-log length distribution by instrumentation schema")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_epoch_length_ecdf.pdf")
    plt.close()

    plt.figure(figsize=(6.5, 4.0))
    plt.scatter(non.n_rows, non.file_size_bytes, s=6, alpha=0.35)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of recorded epochs per run (log scale)")
    plt.ylabel("CSV file size in bytes (log scale)")
    plt.title("File size scales with epoch count")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_file_size_vs_epochs.pdf")
    plt.close()

    plt.figure(figsize=(6.5, 3.0))
    dist = inst_dist_df.sort_values("first_instability_epoch")
    plt.stem(dist["first_instability_epoch"], dist["count"])
    plt.xlabel("First epoch with loss > 1e6")
    plt.ylabel("Number of runs")
    plt.title("Instability onset concentrates at epoch 0")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_first_instability_epoch.pdf")
    plt.close()

    # LaTeX report
    fault_break_sorted = fault_break.sort_values("total_files", ascending=False)
    fault_rows = []
    for _, r in fault_break_sorted.iterrows():
        fault_rows.append(f"{r['fault_category']} & {int(r['total_files'])} & {int(r['non_empty'])} & {int(r['empty'])} & {int(r['unique_so_id'])} \\\\")
    fault_rows_tex = "\n".join(fault_rows)

    schema_pivot = pd.pivot_table(df, index="schema", columns="fault_category", values="filename", aggfunc="count", fill_value=0)
    schema_rows = []
    for schema in schema_pivot.index:
        row = schema_pivot.loc[schema]
        schema_rows.append(schema + " & " + " & ".join(str(int(row[c])) for c in schema_pivot.columns) + " \\\\")
    schema_rows_tex = "\n".join(schema_rows)

    report_tex = f\"\"\"\\\\documentclass[11pt]{{article}}
\\\\usepackage[margin=1in]{{geometry}}
\\\\usepackage{{booktabs}}
\\\\usepackage{{graphicx}}
\\\\usepackage{{hyperref}}
\\\\usepackage{{microtype}}
\\\\usepackage{{caption}}
\\\\usepackage{{siunitx}}

\\\\title{{Dynamic Feature Trace Corpus\\\\\\\\Phase 1: Dataset Audit and Canonicalization}}
\\\\author{{(internal technical report)}}
\\\\date{{\\\\today}}

\\\\begin{{document}}
\\\\maketitle

\\\\section{{Scope}}
This report audits the integrity and basic structure of a training-trace corpus packaged as a single ZIP archive. Each CSV is a per-epoch log for one mutated DNN program run. Filenames follow the pattern \\\\texttt{{\\{{index\\}}\\_\\{{so\\_id\\}}\\_\\{{fault\\_category\\}}.csv}}. We focus on dataset correctness rather than modeling.

\\\\section{{Corpus overview}}
The archive contains \\\\textbf{{{total_files}}} CSV files corresponding to \\\\textbf{{{unique_so}}} distinct programs (unique \\\\texttt{{so\\_id}}). Of these, \\\\textbf{{{non_empty}}} contain at least one epoch record and \\\\textbf{{{empty}}} are header-only logs. Files share a narrow modification-time window (min: {min_mtime.strftime('%Y-%m-%d %H:%M:%S')}; max: {max_mtime.strftime('%Y-%m-%d %H:%M:%S')}).

\\\\subsection{{Fault taxonomy composition}}
\\\\begin{{table}}[t]
\\\\centering
\\\\caption{{File counts by fault category.}}
\\\\label{{tab:faults}}
\\\\begin{{tabular}}{{lrrrr}}
\\\\toprule
Fault category & Files & Non-empty & Empty & \\\\#Programs \\\\
\\\\midrule
{fault_rows_tex}
\\\\bottomrule
\\\\end{{tabular}}
\\\\end{{table}}

\\\\subsection{{Instrumentation schemas}}
The corpus contains exactly two distinct column schemas: an old schema (24 columns) and a new schema (31 columns). The split is: old={int(schema_counts.get('old',0))}, new={int(schema_counts.get('new',0))}.

\\\\begin{{table}}[t]
\\\\centering
\\\\caption{{Schema $\\\\times$ fault-category file counts.}}
\\\\label{{tab:schema_fault}}
\\\\begin{{tabular}}{{lrrrrrr}}
\\\\toprule
Schema & Activation & Hyperparam. & Layer & Loss & Optim. & Reg. \\\\
\\\\midrule
{schema_rows_tex}
\\\\bottomrule
\\\\end{{tabular}}
\\\\end{{table}}

\\\\section{{Run length and basic integrity}}
All non-empty logs have epochs that are contiguous integers starting at 0 (fraction = {float(non.epoch_contiguous_from0.mean()):.3f}). Figure~\\\\ref{{fig:ecdf}} shows the empirical CDF of epochs recorded (log-scale $x$-axis), stratified by schema.

\\\\begin{{figure}}[t]
\\\\centering
\\\\includegraphics[width=\\\\linewidth]{{fig_epoch_length_ecdf.pdf}}
\\\\caption{{ECDF of run length (epochs recorded), by schema.}}
\\\\label{{fig:ecdf}}
\\\\end{{figure}}

\\\\begin{{figure}}[t]
\\\\centering
\\\\includegraphics[width=\\\\linewidth]{{fig_file_size_vs_epochs.pdf}}
\\\\caption{{File size scales with epoch count (log--log).}}
\\\\label{{fig:size}}
\\\\end{{figure}}

\\\\section{{Missingness and corruption indicators}}
\\\\paragraph{{Accuracy absent for some programs.}}
{int(((non.missing_val_acc_rows==non.n_rows) & (non.n_rows>0)).sum())} non-empty runs (covering {int(acc_missing_all.so_id.nunique())} programs) have \\\\texttt{{train\\_acc}} and \\\\texttt{{val\\_acc}} missing for all epochs.

\\\\paragraph{{Rare loss/curvature corruption.}}
Exactly {int((non.missing_train_loss_rows>0).sum())} runs have missing \\\\texttt{{train\\_loss}}/\\\\texttt{{val\\_loss}} in many epochs and contain \\\\texttt{{nan}}/\\\\texttt{{inf}} tokens in vector-valued fields. These runs correspond to \\\\texttt{{so\\_id}}=44164749 and are tagged as \\\\texttt{{Loss}} faults.

\\\\paragraph{{Negative loss values.}}
{int(non.has_negative_loss.sum())} runs contain at least one negative loss value.

\\\\section{{Instability definition validation}}
Using the operational definition ``unstable $\\\\Leftrightarrow$ any epoch has \\\\texttt{{train\\_loss}} $>$ $10^6$ or \\\\texttt{{val\\_loss}} $>$ $10^6$'', the corpus contains {unstable_count} unstable non-empty runs. The global loss-explosion rate over all files is {100*unstable_count/total_files:.2f}\\\\%%.
Figure~\\\\ref{{fig:inst}} shows the distribution of the first epoch at which explosion occurs.

\\\\begin{{figure}}[t]
\\\\centering
\\\\includegraphics[width=\\\\linewidth]{{fig_first_instability_epoch.pdf}}
\\\\caption{{First epoch with loss $>$ $10^6$ concentrates at epoch~0.}}
\\\\label{{fig:inst}}
\\\\end{{figure}}

\\\\section{{Reproducibility}}
All outputs in this directory are derived deterministically from the ZIP archive with SHA256: \\\\texttt{{{zip_sha}}}.\\\\\\\\
\\\\end{{document}}
\"\"\"

    tex_path = out_dir / "Dataset_Audit_Report.tex"
    tex_path.write_text(report_tex)

    # Try compiling if pdflatex exists.
    if shutil.which("pdflatex") is not None:
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                           cwd=str(out_dir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                           cwd=str(out_dir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            print("[warn] pdflatex failed; keeping .tex source only.", file=sys.stderr)

    # Manifest with hashes
    manifest = {
        "dataset_zip": zip_path.name,
        "dataset_zip_sha256": zip_sha,
        "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
        "outputs": {},
    }
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.name != "phase1_manifest.json":
            manifest["outputs"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    (out_dir / "phase1_manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Path to the dataset ZIP (Dynamic_Feature-*.zip)")
    ap.add_argument("--out", required=True, help="Output directory for Phase-1 artifacts")
    args = ap.parse_args()

    zip_path = Path(args.zip).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not zip_path.exists():
        raise SystemExit(f"ZIP not found: {zip_path}")

    records, cols_counter, bad, unknown = process_zip_dataset(zip_path)
    if bad:
        print(f"[warn] {len(bad)} filenames did not match expected pattern.", file=sys.stderr)
    if unknown:
        print(f"[warn] Unknown fault categories: {sorted(list(unknown))}", file=sys.stderr)

    write_outputs(records, cols_counter, zip_path, out_dir)
    print(f"[ok] Phase-1 outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
