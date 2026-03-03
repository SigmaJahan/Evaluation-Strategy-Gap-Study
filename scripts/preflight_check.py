#!/usr/bin/env python3
"""Pre-upload checks for anonymous Zenodo replication package readiness."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    errors: list[str] = []
    warnings: list[str] = []

    required_paths = [
        root / "README.md",
        root / "requirements.txt",
        root / "data" / "Dynamic_Feature",
        root / "RQ1_evaluation_gap" / "scripts" / "run_rq1.py",
        root / "RQ2_instability_and_triage" / "scripts" / "run_instability.py",
        root / "RQ3_mismatch_and_observability" / "scripts" / "run_mismatch.py",
        root / "comparison" / "scripts" / "run_comparison.py",
        root / "figures" / "scripts" / "render_figures.py",
        root / "paper" / "main.tex",
        root / "paper" / "references.bib",
    ]
    for p in required_paths:
        if not p.exists():
            errors.append(f"Missing required path: {p.relative_to(root)}")

    link = root / "paper" / "figs"
    if not link.exists():
        errors.append("Missing paper/figs symlink (or directory)")

    path_leak_patterns = [
        r"/Users/",
        r"~/Desktop/",
        r"Desktop/ICSME",
        r"updated_paper",
    ]
    text_files = []
    for ext in ("*.py", "*.md", "*.tex", "*.txt", "*.json", "*.yml", "*.yaml"):
        text_files.extend(root.rglob(ext))
    for fp in text_files:
        if ".ipynb_checkpoints" in fp.parts:
            continue
        if fp == Path(__file__).resolve():
            continue
        content = fp.read_text(errors="ignore")
        for pat in path_leak_patterns:
            if re.search(pat, content):
                errors.append(f"Absolute/local path leak in {fp.relative_to(root)}: pattern '{pat}'")
                break

    placeholder_hits = list((root / "paper").rglob("*.tex"))
    for fp in placeholder_hits:
        txt = fp.read_text(errors="ignore")
        if "[X]" in txt:
            warnings.append(f"Placeholder [X] still present in {fp.relative_to(root)}")

    required_for_figs = [
        root / "RQ1_evaluation_gap" / "derived" / "fault6_rich_balanced_accuracy_ci.csv",
        root / "RQ1_evaluation_gap" / "derived" / "fault6_k5_within_group_permutation.csv",
        root / "RQ1_evaluation_gap" / "derived" / "soid_fingerprinting_summary.csv",
        root / "RQ2_instability_and_triage" / "derived" / "instability_timing.csv",
        root / "RQ2_instability_and_triage" / "derived" / "pca_coords_k7.csv",
        root / "RQ3_mismatch_and_observability" / "derived" / "mismatch_k_sweep_point.csv",
        root / "RQ3_mismatch_and_observability" / "derived" / "hvp_epoch0_pca.csv",
    ]
    for p in required_for_figs:
        if not p.exists():
            errors.append(f"Missing figure-source artifact: {p.relative_to(root)}")

    print("Preflight check: ICSME replication package")
    print(f"Root: {root}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")
    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
