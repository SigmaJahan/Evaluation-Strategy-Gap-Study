# Replication Package (ICSME 2026)

This package reproduces the analyses and figures for:
`The Evaluation-Strategy Gap in Fault Diagnosis for Deep Learning Programs`.

The package is organized for anonymous archival upload (e.g., anonymous Zenodo review record).

## Structure

```
ICSME-Replication-Package/
├── data/Dynamic_Feature/                      # 5,542 trace CSV files
├── RQ1_evaluation_gap/
│   ├── scripts/
│   │   ├── run_rq1.py
│   │   └── run_domain_shift.py
│   └── derived/
├── RQ2_instability_and_triage/
│   ├── scripts/
│   │   ├── run_instability.py
│   │   ├── c1_cross_program_eval.py
│   │   └── run_operating_points.py
│   └── derived/
├── RQ3_mismatch_and_observability/
│   ├── scripts/
│   │   ├── run_mismatch.py
│   │   └── run_ablation.py
│   └── derived/
├── comparison/
│   ├── scripts/run_comparison.py
│   └── derived/
├── figures/
│   ├── scripts/render_figures.py
│   └── pdf/
├── paper/                                     # LaTeX source used in package
├── scripts/
│   ├── make_dynamic_feature_zip.py
│   └── preflight_check.py
└── requirements.txt
```

## Canonical Entry Points

Use these scripts as canonical:

- `RQ1_evaluation_gap/scripts/run_rq1.py`
- `RQ2_instability_and_triage/scripts/run_instability.py`
- `RQ3_mismatch_and_observability/scripts/run_mismatch.py`
- `comparison/scripts/run_comparison.py`
- `figures/scripts/render_figures.py`

Legacy aliases exist (`run_rq3.py`, `run_rq4.py`, `paper/scripts/run_c*.py`) for compatibility.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Preflight Validation

Run this before packaging/upload:

```bash
python scripts/preflight_check.py
```

It checks required files, path leaks, placeholder markers, and key figure-source artifacts.

## Full Reproduction

### 1) Build the expected ZIP input from included CSV traces

```bash
python scripts/make_dynamic_feature_zip.py \
  --data_dir data/Dynamic_Feature \
  --out_zip data/Dynamic_Feature.zip
```

### 2) Recompute RQ artifacts

```bash
# RQ1
python RQ1_evaluation_gap/scripts/run_rq1.py \
  --dataset_zip data/Dynamic_Feature.zip \
  --out_dir RQ1_evaluation_gap/derived
python RQ1_evaluation_gap/scripts/run_domain_shift.py

# RQ2
python RQ2_instability_and_triage/scripts/run_instability.py \
  --zip data/Dynamic_Feature.zip \
  --outdir RQ2_instability_and_triage \
  --no_latex
python RQ2_instability_and_triage/scripts/c1_cross_program_eval.py
python RQ2_instability_and_triage/scripts/run_operating_points.py

# RQ3
python RQ3_mismatch_and_observability/scripts/run_mismatch.py \
  --dataset_zip data/Dynamic_Feature.zip \
  --out_dir RQ3_mismatch_and_observability \
  --skip_latex
python RQ3_mismatch_and_observability/scripts/run_ablation.py
```

### 3) Recompute comparison + regenerate final figures

```bash
python comparison/scripts/run_comparison.py \
  --corpus_dir data/Dynamic_Feature \
  --derived_dir comparison/derived \
  --figs_dir figures/pdf

python figures/scripts/render_figures.py
```

## Anonymous Zenodo Checklist

1. Run `python scripts/preflight_check.py` and resolve all errors.
2. Create the upload archive from the package root (preserve symlinks):
   `cd .. && zip -r -y ICSME-Replication-Package-anon.zip ICSME-Replication-Package`
3. Create a Zenodo record and reserve DOI ([Zenodo guide](https://help.zenodo.org/docs/deposit/manage-records/reserve-doi/)).
4. Keep metadata anonymous for review (e.g., creator: `Anonymous Authors`; no personal homepage links).
5. Paste the reserved DOI link into paper placeholders.
6. Verify the paper’s anonymized artifact-access requirement against the venue policy ([ICSME 2026 Open Science Policy](https://conf.researchr.org/info/icsme-2026/open-science-policy)).

## Paper Link Placeholder

In paper text, use a DOI-form link form:

`https://doi.org/10.5281/zenodo.XXXXXXX`

Replace `XXXXXXX` with the reserved record number before submission.
