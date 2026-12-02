# Evaluation-Strategy Gap in Fault Diagnosis of Deep Learning Programs

Replication package for the ICSME 2026 paper (Research Track). DOI: [10.1109/ICSME67971.2026.00047](https://doi.org/10.1109/ICSME67971.2026.00047)

**Author:** Sigma Jahan

This repository reproduces every analysis and numerical result reported in the paper. The study examines how the choice of evaluation strategy, within-program versus cross-program, changes the measured generalizability of fault-diagnosis models for deep learning programs.

<p align="center">
  <img src="assets/study-design.png" alt="Study design. 5,542 traces from 38 programs evaluated with within-program and program-held-out splits">
  <br>
  <em>Study design overview.</em>
</p>

<p align="center">
  <img src="assets/baseline-gap.png" alt="Balanced accuracy of DEFault and DeepFD under within-program and cross-program evaluation" width="45%">
  <img src="assets/feature-ablation.png" alt="ROC-AUC under within-program and cross-program evaluation for each feature-group ablation" width="51%">
  <br>
  <em>Left, DEFault and DeepFD lose up to 0.34 balanced accuracy when the test program is unseen. Right, within-program ROC-AUC stays above cross-program ROC-AUC under every feature-group ablation.</em>
</p>

## Dataset

The corpus lives under [data/Dynamic_Feature/](data/Dynamic_Feature/) and contains 5,542 per-run training-trace CSV files. Each file is named `<index>_<so_id>_<FaultCategory>.csv`, where `so_id` identifies the source program and `FaultCategory` is the injected fault type. After dropping empty and crash traces, 4,980 runs across 38 programs remain. Fault categories span six labels (Layer, Hyperparameter, Loss, Optimization, Activation, Regularization). The four core classes (Layer, Hyperparameter, Loss, Optimization) form the primary classification task, since each appears in at least 14 programs and supports program-held-out evaluation.

Each trace records per-epoch training signals (losses, accuracies, gradient and activation statistics, Hessian-vector-product summaries, and resource counters) for the first 50 epochs.

## Repository layout

```text
ICSME-Replication-Package/
├── data/
│   └── Dynamic_Feature/                 # 5,542 trace CSVs: <index>_<so_id>_<fault>.csv
├── dataset_audit/
│   ├── scripts/run_phase1.py            # schema and integrity audit
│   └── column_schemas.json
├── RQ1_evaluation_gap/
│   ├── scripts/
│   │   ├── run_rq1.py                    # within- vs cross-program gap, k-sweep, controls
│   │   └── run_domain_shift.py           # pairwise MMD between programs
│   └── derived/                          # precomputed result CSVs
├── RQ2_instability_and_triage/
│   ├── scripts/
│   │   ├── run_instability.py            # early-instability detection and phenotypes
│   │   ├── c1_cross_program_eval.py      # leave-program-out triage-rule evaluation
│   │   └── run_operating_points.py       # precision-recall operating points
│   └── derived/
├── RQ3_mismatch_and_observability/
│   ├── scripts/
│   │   ├── run_mismatch.py               # mismatch detection, GI vs CSI observability
│   │   └── run_ablation.py               # feature-group ablation
│   └── derived/
├── comparison/
│   ├── scripts/run_comparison.py         # baselines: DEFault, DeepFD, AutoTrainer, DeepDiagnosis
│   └── derived/
├── scripts/
│   └── make_dynamic_feature_zip.py       # build the dataset archive the runners expect
├── requirements.txt
└── README.md
```

Each `derived/` folder holds the result CSVs reported in the paper, so the tables can be inspected without rerunning the full analyses.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code targets Python 3.10 or newer. Pinned versions used for the published numbers are listed in `RQ2_instability_and_triage/scripts/requirements.txt`.

## Reproduction

### 1. Build the dataset archive

The runners read a single zip built from the trace CSVs.

```bash
python scripts/make_dynamic_feature_zip.py \
  --data_dir data/Dynamic_Feature \
  --out_zip data/Dynamic_Feature.zip
```

### 2. Dataset audit (optional)

```bash
python dataset_audit/scripts/run_phase1.py \
  --zip data/Dynamic_Feature.zip \
  --out dataset_audit
```

### 3. RQ1 — evaluation-strategy gap

```bash
python RQ1_evaluation_gap/scripts/run_rq1.py \
  --dataset_zip data/Dynamic_Feature.zip \
  --out_dir RQ1_evaluation_gap/derived
python RQ1_evaluation_gap/scripts/run_domain_shift.py
```

### 4. RQ2 — instability and triage

```bash
python RQ2_instability_and_triage/scripts/run_instability.py \
  --zip data/Dynamic_Feature.zip \
  --outdir RQ2_instability_and_triage \
  --no_latex
python RQ2_instability_and_triage/scripts/c1_cross_program_eval.py
python RQ2_instability_and_triage/scripts/run_operating_points.py
```

### 5. RQ3 — mismatch detection and observability

```bash
python RQ3_mismatch_and_observability/scripts/run_mismatch.py \
  --dataset_zip data/Dynamic_Feature.zip \
  --out_dir RQ3_mismatch_and_observability \
  --skip_latex
python RQ3_mismatch_and_observability/scripts/run_ablation.py
```

### 6. Comparison with existing techniques

```bash
python comparison/scripts/run_comparison.py \
  --corpus_dir data/Dynamic_Feature \
  --derived_dir comparison/derived
```

## Citation

```bibtex
@inproceedings{jahan2026evaluation,
  author    = {Sigma Jahan},
  title     = {Evaluation-Strategy Gap in Fault Diagnosis of Deep Learning Programs},
  booktitle = {Proceedings of the IEEE International Conference on Software Maintenance and Evolution (ICSME)},
  address   = {Benevento, Italy},
  pages     = {453--464},
  year      = {2026},
  doi       = {10.1109/ICSME67971.2026.00047},
}
```

## License

MIT (see [LICENSE](LICENSE)).
