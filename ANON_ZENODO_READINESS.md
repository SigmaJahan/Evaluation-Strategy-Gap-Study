# Anonymous Zenodo Readiness Report

Date: 2026-03-03

## Status

- Package structure: PASS
- Absolute local-path leakage in scripts/docs: PASS
- Placeholder markers (`[X]`) in paper copy: PASS
- Figure regeneration from packaged derived data: PASS
- Key auxiliary scripts (domain shift, ablation, operating points): PASS
- Comparison script CLI and execution: PASS
- Preflight checker: PASS

## Checks Executed

```bash
python scripts/preflight_check.py
python figures/scripts/render_figures.py
python RQ1_evaluation_gap/scripts/run_domain_shift.py
python RQ3_mismatch_and_observability/scripts/run_ablation.py
python RQ2_instability_and_triage/scripts/run_operating_points.py
python comparison/scripts/run_comparison.py \
  --corpus_dir data/Dynamic_Feature \
  --derived_dir comparison/derived \
  --figs_dir figures/pdf
```

## Paper Link Placeholder

Both paper copies define:

```tex
\newcommand{\artifactlink}{\url{https://doi.org/10.5281/zenodo.XXXXXXX}}
```

Replace `XXXXXXX` with the Zenodo reserved record number before submission.

## Upload Artifact Produced

- `../ICSME-Replication-Package-anon-zenodo.zip` (created from package root parent)

This archive was created with symlink preservation (`zip -r -y`) so `paper/figs` stays a symlink entry.

## Manual Steps Remaining

1. Create the Zenodo record and reserve DOI.
2. Ensure Zenodo metadata is anonymous for review.
3. Replace `\artifactlink` placeholder in paper with the reserved DOI URL.
