# Foundation Models as Annotation Auditors

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)

Official reproducibility codebase for the MIDL 2027 manuscript:
> **Foundation Models as Annotation Auditors: Training-Free Ground-Truth Auditing for OCTA FAZ Segmentation**
> *Alberto J. Beltrán Carrero, Adriana Falcão Neves, Danilo Andrade de Jesus, Luisa Sánchez Brea, María J. Ledesma Carbayo, Juan J. Gómez Valverde.*

---

## Overview

Human ground-truth (GT) annotations in medical image segmentation suffer from inter-/intra-rater variability and boundary drift that silently degrade downstream models. This repository implements a **training-free, distribution-free GT auditing framework** built on frozen segmentation foundation models (**SAM 2.1** and **MedSAM 2**):

1. **Permutation-Invariant Multi-Bank In-Context Inference (`src/auditor/sam2_multibank.py`):** Pre-encodes $M = 3$ disjoint, pathology-balanced reference memory banks ($|B_m| = 5$ clean scans each) with neutralized temporal positional encodings (`uniform_tpos_enc=True`), aggregating zero-prompt target predictions via pixel-wise majority vote ($\ge 2$ of $3$).
2. **Composite Surface–Overlap Agreement (`src/metrics/faz_metrics.py`):** Evaluates agreement via $A_{\mathrm{ref}}(M_a, M_b) = 0.5\,\mathrm{DSC} + 0.5\,\mathrm{NSD}_\tau$ ($\tau = 2\,\mathrm{px}$ on OCTA-3M, $\tau = 3\,\mathrm{px}$ on OCTA-6M) following *Metrics Reloaded*.
3. **Distribution-Free Lower-Tail MAD Calibration (`src/calibration/mad_calibrator.py`):** Calibrates an external flagging threshold $\tau_{\mathrm{ref}}(k) = \mathrm{Median}(A_{\mathrm{ref}}^{\mathrm{cal}}) - k\,\mathrm{MAD}_-(A_{\mathrm{ref}}^{\mathrm{cal}})$ (default $k = 3.0$; sensitivity grid $k \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$) and an internal consistency threshold $\tau_{\mathrm{int}}(k_{\mathrm{int}} = 2.0)$ strictly on clean calibration scans.
4. **Blind Downstream Remediation (`src/evaluation/remediation.py`):** Evaluates a 7-stage 2D U-Net (inspired by nnU-Net v2) trained under four protocols on untouched `clean_test` scans:
   - **Scenario A (`A_raw`):** Uncorrupted training pool (0% synthetic noise + unmodified natural tail).
   - **Scenario B (`B_noisy`):** Unaudited corrupted training pool (10%, 20%, 30% nested subtle noise in $A_{\mathrm{ref}} \in [0.65, 0.80]$).
   - **Scenario C (`C_audited_filtered`):** Blindly discards scans flagged with $A_{\mathrm{ref}} < \tau_{\mathrm{ref}}(k)$.
   - **Scenario D (`D_repaired`):** Blindly replaces flagged scans with the auditor consensus mask when $S_{\mathrm{int}}^{A_{\mathrm{ref}}} \ge \tau_{\mathrm{int}}$, discarding uncertain cases otherwise.

---

## Repository Structure

```text
foundation-gt-audit/
├── LICENSE                             # MIT License
├── README.md                           # Project documentation and reproduction guide
├── pyproject.toml                      # Package metadata and pytest configuration
├── requirements.txt                    # Pinned Python dependencies
├── environment.yml                     # Conda environment specification
├── configs/
│   ├── default.yaml                    # Portable experiment, model, and threshold config
│   └── unet2d.yaml                     # 7-stage 2D U-Net & training hyperparameters
├── manifests/
│   ├── splits_3M.json                  # Locked zero-leakage OCTA-3M partition IDs
│   ├── splits_6M.json                  # Locked zero-leakage OCTA-6M partition IDs
│   └── corruptions_{3M,6M}_{10,20,30}.csv  # Path-free synthetic corruption manifests
├── src/
│   ├── auditor/sam2_multibank.py       # Frozen multi-bank SAM 2.1 / MedSAM 2 engine
│   ├── calibration/mad_calibrator.py   # Lower-Tail MAD calibration & invariance checks
│   ├── corruptions/subtle_corruptor.py # Nested 3-operator subtle corruption generator
│   ├── data/                           # OCTA-500 loader, MONAI transforms, partitioner
│   ├── evaluation/                     # Detection, blind remediation, stats, factorial
│   ├── metrics/faz_metrics.py          # DSC, NSD_tau, A_ref, HD95, Lower-Tail MAD
│   ├── models/                         # 7-stage 2D U-Net and Soft Dice + CE DS loss
│   ├── training/                       # SGD+PolyLR, bfloat16 trainer, 4-pass flip TTA
│   └── utils/                          # Portable config, seeding, optional MLflow wrapper
├── scripts/
│   ├── 01_oof_and_partition.py         # 5-fold OOF training & zero-leakage partitioning
│   ├── 02_calibrate_auditor.py         # Multi-bank calibration & invariance verification
│   ├── 03_generate_corruptions.py      # Nested 10%/20%/30% subtle corruption generation
│   ├── 04_audit_flagging.py            # Auxiliary-free 4-foundation flagging benchmark
│   ├── 05_downstream_ablation.py       # Scenarios A/B/C/D ablation (locked k & optimal k*)
│   ├── 06_foundation_factorial.py      # Controlled 4-model zero-shot clean_test factorial
│   └── 07_trainpool_zeroshot.py        # Unmodified train_pool zero-shot vs. OOF U-Net
└── tests/                              # Self-contained pytest unit test suite
```

---

## Installation

### Option 1: Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate foundation-gt-audit
```

### Option 2: Pip / Virtualenv

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git"
```

Pretrained foundation model checkpoints are downloaded automatically from HuggingFace on first run:
- `facebook/sam2.1-hiera-large` (`SAM2.1-L@1024`)
- `facebook/sam2.1-hiera-tiny` (`SAM2.1-T@1024`, `SAM2.1-T@512`)
- `wanglab/MedSAM2` (`MedSAM2_latest.pt` for `MedSAM2-T@512` and `MedSAM2-T@1024`)

Optional MLflow tracking is **disabled by default** (all results are written directly to portable CSV and JSON files under `outputs/`). To enable optional MLflow tracking, install `mlflow` (`pip install mlflow`) and pass `--mlflow` to any script.

---

## Dataset Setup (OCTA-500)

Download the public **OCTA-500** dataset (Li et al., *Medical Image Analysis*, 2024) from its official release and place it under `data/OCTA-500/` (or pass a custom path via `--data-dir`):

```text
data/OCTA-500/
├── OCTA-500_3x3.xlsx
├── OCTA-500_6x6.xlsx
├── OCTA-500_3x3_SUP/          # 200 superficial en-face scans: 10301.bmp .. 10500.bmp (304x304)
├── OCTA-500_6x6_SUP/          # 300 superficial en-face scans: 10001.bmp .. 10300.bmp (400x400)
└── GT_FAZ/                    # 500 binary FAZ ground-truth masks: 10001.bmp .. 10500.bmp
```

---

## Reproducing the Paper Experiments

All scripts accept `--data-dir`, `--output-dir`, `--track {all,3M,6M}`, `--device`, and optional `--mlflow`.

### 1. Cohort Partitioning (`scripts/01_oof_and_partition.py`)

To reproduce the exact splits reported in the manuscript using the bundled locked manifests (`manifests/splits_3M.json`, `manifests/splits_6M.json`):

```bash
python scripts/01_oof_and_partition.py --use-locked-splits --data-dir data/OCTA-500
```

To retrain the 5-fold stratified 2D U-Net out-of-fold (OOF) models from scratch and regenerate partitions:

```bash
python scripts/01_oof_and_partition.py --data-dir data/OCTA-500 --device cuda:0
```

### 2. Distribution-Free Calibration & Invariance Checks (`scripts/02_calibrate_auditor.py`)

Calibrates $\tau_{\mathrm{ref}}(k)$ ($k \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$) and $\tau_{\mathrm{int}}(k_{\mathrm{int}} = 2.0)$ on `clean_cal` (`50` scans in 3M, `75` in 6M) and verifies cache immutability, repeatability, bank-order permutation invariance, and `0–40 px` rigid shift monotonicity (Appendix B):

```bash
python scripts/02_calibrate_auditor.py --data-dir data/OCTA-500 --device cuda:0
```

Outputs: `outputs/calibration/calibration_{3M,6M}.json`, `outputs/calibration/clean_cal_metrics_{3M,6M}.csv`.

### 3. Subtle Nested Corruption Generation (`scripts/03_generate_corruptions.py`)

Synthesizes nested `10% ⊂ 20% ⊂ 30%` subtle 3-operator corruptions (`sector_morph`, `elastic_contour`, `spatial_shift`) bounded in $A_{\mathrm{ref}} \in [0.65, 0.80]$ strictly on non-tail clean training scans, optionally verifying parity with `manifests/corruptions_*.csv`:

```bash
python scripts/03_generate_corruptions.py --data-dir data/OCTA-500 --verify-bundled
```

Outputs: `outputs/corruptions/corruption_manifest_{3M,6M}_{10,20,30}.csv` and binary PNG masks.

### 4. Multi-Foundation Flagging Benchmark (`scripts/04_audit_flagging.py`)

Runs auxiliary-free GT auditing across `SAM2.1-L@1024`, `SAM2.1-T@1024`, `MedSAM2-T@512`, and OOD `MedSAM2-T@1024`, computing thresholded recall/FPR/F1, continuous AUROC/AUPRC ($1 - A_{\mathrm{ref}}$ vs. $1 - \mathrm{DSC}$), blind natural-tail discovery, and cross-model concordance (Table 1 & Appendix A):

```bash
python scripts/04_audit_flagging.py --data-dir data/OCTA-500 --device cuda:0
```

Outputs: `outputs/audit_flagging/{calibration_summary,triage_operating_metrics,discrimination_metrics,natural_tail_summary,flagging_concordance}.csv`.

### 5. Downstream 2D U-Net Remediation Ablation (`scripts/05_downstream_ablation.py`)

Runs Scenarios A, B, C, and D at locked $k = 3.0$ across `10%, 20%, 30%` plus the 20% $k$-sweep (`28` runs across 3M & 6M; Table 2 & Appendix C). Supports parallel multi-GPU dispatch via `--devices`:

```bash
python scripts/05_downstream_ablation.py --mode locked_k --data-dir data/OCTA-500 --devices cuda:0
```

Runs the per-track optimal-$k$ benchmark ($k^* = 2.0$ for 3M, $k^* = 2.5$ for 6M), reusing completed Scenario A/B runs automatically (Appendix C):

```bash
python scripts/05_downstream_ablation.py --mode optimal_k --data-dir data/OCTA-500 --devices cuda:0
```

Outputs: `outputs/downstream_ablation/{ablation_summary,ablation_wilcoxon,scenario_d_posthoc_audit}.csv` (and `optimal_k/optimal_k_vs_locked_k3.csv`).

### 6. Controlled 4-Model Zero-Shot Factorial (`scripts/06_foundation_factorial.py`)

Evaluates `SAM2.1-L@1024`, `SAM2.1-T@1024`, `SAM2.1-T@512`, and `MedSAM2-T@512` on untouched `clean_test` with latency/VRAM tracking and paired Wilcoxon contrasts isolating scale, resolution, and medical fine-tuning (Table 3):

```bash
python scripts/06_foundation_factorial.py --data-dir data/OCTA-500 --device cuda:0
```

Outputs: `outputs/foundation_factorial/foundation_clean_test_{summary,wilcoxon}.csv`.

### 7. Unmodified Training-Pool Zero-Shot vs. Supervised OOF (`scripts/07_trainpool_zeroshot.py`)

Compares cached zero-shot foundation consensus masks against supervised 5-fold 2D U-Net OOF predictions across Clean Pool, Natural Tail, and pathology subgroups (Appendix D):

```bash
python scripts/07_trainpool_zeroshot.py --data-dir data/OCTA-500
```

Outputs: `outputs/trainpool_zeroshot/trainpool_zeroshot_{summary,wilcoxon,pathology,per_scan}.csv`.

---

## Bundled Reproducibility Manifests

- `manifests/splits_3M.json` and `manifests/splits_6M.json`: Exact subject-ID partitions (`memory_banks`, `clean_test`, `clean_cal`, `train_clean_noncal`, `natural_tail`, `train_pool`, and 5-fold CV assignments) enforcing strict zero leakage.
- `manifests/corruptions_{3M,6M}_{10,20,30}.csv`: Path-free corruption schedules recording subject IDs, clinical strata, operators, and realized target metrics (`true_aref_orig`, `true_dsc_orig`, `true_nsd_orig`, `true_hd95_px_orig`).

---

## Testing

Run the self-contained unit test suite (requires no GPU and no external dataset download):

```bash
pytest -v
```

---

## License

This project is released under the **MIT License** (see `LICENSE`).
