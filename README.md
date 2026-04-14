# Heart Disease Prediction — Four Novelties Framework
### Enhancing Heart Disease Prediction Through Attention Mechanisms, Neural Ensemble Stacking, Oversampling, and Explainable AI

> **Published work** | SASTRA Deemed University, School of Computing, Thanjavur, India  
> Extends: Islam et al. (2024) — *Computers in Biology and Medicine, 176, 108432*

---

## Overview

This repository implements a clinically motivated machine learning framework for heart disease prediction across five diverse datasets. The core motivation is a critical flaw in the base paper: on Dataset 4 (10:1 class imbalance), the best baseline model (VEC) achieves only **13.2% recall** — meaning 87 of every 100 diseased patients are misclassified as healthy. This work proposes four targeted novelties that raise recall to **74.4% (TabNet)** and **80.4% (Neural Stacking)** — a **5.6× improvement** — while providing full clinical explainability through SHAP.

---

## Results at a Glance

| Method | Dataset 4 Accuracy | Dataset 4 Recall | AUC-ROC |
|---|---|---|---|
| Base VEC (no FS) | 90.6% | **13.2%** ← critical failure | 0.798 |
| Base SVM (best acc) | 90.8% | 5.6% | 0.657 |
| Base ET (best rec) | 90.0% | 15.1% | 0.786 |
| **Ours: TabNet + SMOTETomek** | 73.1% | **74.4%** | **0.815** |
| **Ours: Neural Stacking + SMOTETomek** | 71.5% | **80.4%** | **0.833** |

Dataset 4 is the critical test: 10:1 class imbalance (45,305 healthy vs 4,695 disease cases). High accuracy is trivially achieved by predicting the majority class — recall is the clinically meaningful metric.

---

## Four Novelties

| ID | Method | Flaw Addressed | Key Result |
|---|---|---|---|
| **N1** | TabNet (Google Brain) with class-weighted loss | No attention; wrong primary metric | +61.2% recall on D4 vs VEC |
| **N2** | Neural Stacking with OOF meta-learner | Fixed equal-weight VEC ignores classifier reliability | +67.2% recall on D4 vs VEC |
| **N4** | SMOTETomek (applied within folds) | No class balancing; 10:1 imbalance causes majority bias | Corrects accuracy paradox |
| **N5** | SHAP explainability | Complete black box; clinicians cannot audit predictions | First per-patient clinical attribution in this study |

---

## Repository Structure

```
hdp/
├── hdp_experiment.py          # Main script — runs all experiments end-to-end
├── README.md                  # This file
│
├── data/                      # Place your CSV files here
│   ├── heart_disease_uci.csv
│   ├── heart_disease_health_indicators_BRFSS2015.csv
│   └── heart_2020_cleaned.csv
│
└── hdp_outputs/               # Auto-created — all figures and tables saved here
    ├── fig01_class_distribution.png
    ├── fig02_preprocessing_workflow.png
    ├── fig03_tabnet_architecture.png
    ├── fig04_neural_stacking_arch.png
    ├── fig05_smotetomek_distribution.png
    ├── fig06_08_roc_all_datasets.png
    ├── fig09_recall_comparison.png
    ├── fig10_accuracy_recall_scatter.png
    ├── fig11_shap_global_importance.png
    ├── fig12_shap_beeswarm_D1.png
    ├── fig13_shap_waterfall_D1.png
    ├── fig_confusion_matrices_D4.png
    ├── fig_d4_recall_improvement.png
    ├── table4_D4_comparison.png
    ├── table5_shap_features.png
    ├── final_summary_all_datasets.png
    └── base_d[1-5]_*_heatmap.png   # Base paper heatmaps (one per dataset)
```

---

## Datasets

Five datasets are used, sourced from UCI Machine Learning Repository, Kaggle, and the CDC BRFSS survey.

| Dataset | Source | Samples | Features | Class Ratio | Challenge |
|---|---|---|---|---|---|
| D1 — Cleveland | UCI | 304 | 13 | 1.2:1 | Balanced, canonical benchmark |
| D2 — Hungarian | UCI | 293 | 13 | 1.8:1 | Mild imbalance |
| D3 — Switzerland | UCI | 123 | 13 | 0.1:1 | Very small sample (n=123) |
| D4 — BRFSS 2015 | Kaggle | 50,000 | 11 | **9.6:1** | **Critical imbalance — primary test** |
| D5 — BRFSS 2020 | CDC | 70,000 | 21 | 10.5:1 | Survey-based features, high dimensionality |

### Download Links

- **D1/D2/D3** (heart_disease_uci.csv): [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **D4** (heart_disease_health_indicators_BRFSS2015.csv): [Kaggle BRFSS 2015](https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset)
- **D5** (heart_2020_cleaned.csv): [Kaggle BRFSS 2020](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/hdp-four-novelties.git
cd hdp-four-novelties
```

### Step 2 — Install dependencies

```bash
pip install pytorch-tabnet imbalanced-learn shap scikit-learn \
            pandas numpy matplotlib seaborn torch
```

Or install from a requirements file if provided:

```bash
pip install -r requirements.txt
```

### Step 3 — Download datasets

Download the three CSV files listed above and place them in a `data/` folder:

```
data/
├── heart_disease_uci.csv
├── heart_disease_health_indicators_BRFSS2015.csv
└── heart_2020_cleaned.csv
```

---

## Usage

### Quick start

Open `hdp_experiment.py` and set `DATA_DIR` to the path of your `data/` folder (line 62):

```python
# Windows
DATA_DIR = r"C:\Users\kumar\hdp\data\\"

# Linux / HPC
DATA_DIR = "/scratch/kumar/hdp/data/"

# Mac
DATA_DIR = "/Users/kumar/hdp/data/"
```

Then run:

```bash
python hdp_experiment.py
```

That's it. The script runs all nine sections automatically and saves every figure to `hdp_outputs/`.

---

### What the script does (section by section)

The script is a single file split into nine clearly labelled sections. You can run it fully end-to-end or comment out sections you don't need.

**Section 1 — Load datasets**  
Reads the three CSV files. Splits `heart_disease_uci.csv` into D1/D2/D3 by the `dataset` column. Samples D4 to 50,000 rows. Constructs the D5 binary target from `HadHeartAttack OR HadAngina`.

**Section 2 — Preprocessing**  
Applies the base paper pipeline: ordinal encoding of string columns → KNN imputation (k=5) → Min-Max scaling to [0, 1]. All five datasets are processed and stored in memory.

**Section 3 — Adaptive resampling utility** (`safe_resample`)  
Defines the fallback resampling logic used by all novelties. SMOTETomek is tried first; if the training fold has fewer than 6 minority samples (e.g. D3 Switzerland after splitting), it falls back to SMOTE with adaptive k, and finally to class-weight-only. This prevents crashes on small datasets.

**Section 4 — Base paper replication**  
Runs all 12 classifiers (LR, LDA, KNN, SVM, GNB, CART, BAG, RF, ET, ADA, GB, VEC) under four feature selection strategies (None, RFE, UVFS, PCA) on all five datasets. Saves a heatmap per dataset showing accuracy and recall.

**Section 5 — Novelty 1+4: TabNet + SMOTETomek**  
Trains a TabNet model with entmax sparse attention and class-weighted BCE loss on all five datasets. SMOTETomek (or fallback) is applied before training.

**Section 6 — Novelty 2+4: Neural Stacking + SMOTETomek**  
Trains a two-level stacking ensemble. Level 0: five base classifiers (RF, ET, GB, SVM, KNN) trained with n-fold OOF predictions. Level 1: a neural meta-learner (FC-32 → BN → ReLU → Dropout → FC-16 → FC-1 → Sigmoid) trained on the OOF stack with class-weighted loss. Adaptive fold count prevents D3 crashes.

**Section 7 — Novelty 5: SHAP**  
Trains a Random Forest on the resampled data and computes SHAP TreeExplainer values for D1–D4. Produces global importance, beeswarm, and per-patient waterfall plots.

**Section 8 — Figures**  
Generates all paper figures as publication-ready PNGs and saves them to `hdp_outputs/`.

**Section 9 — Tables**  
Generates styled comparison tables (Table 4, Table 5, final summary) as PNGs and prints the full results to console.

---

### Expected runtime

| Section | Approximate time |
|---|---|
| Sections 1–3 (load + preprocess) | < 1 minute |
| Section 4 (base paper, all datasets) | 15–40 minutes (D4/D5 are large) |
| Section 5 (TabNet, all datasets) | 5–15 minutes |
| Section 6 (Neural Stacking, all datasets) | 20–45 minutes |
| Section 7 (SHAP, D1–D4) | 3–8 minutes |
| Sections 8–9 (figures + tables) | < 2 minutes |
| **Total** | **~1–2 hours** |

Runtime varies significantly with hardware. On a DGX node with GPU the TabNet and stacking sections are substantially faster.

---

### Running on an HPC server

The script runs entirely in CPU mode by default. TabNet will use a GPU automatically if one is available (PyTorch detects CUDA). No code changes are needed.

```bash
# Example SLURM job
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

module load python/3.10
source activate hdp_env
python hdp_experiment.py
```

For the DGX node specifically, set `DATA_DIR` to your NFS path:

```python
DATA_DIR = "/nfsshare/users/P127156044/hdp/data/"
```

---

### Running on Google Colab

```python
# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Install
!pip install pytorch-tabnet imbalanced-learn shap -q

# Set DATA_DIR in hdp_experiment.py before running:
# DATA_DIR = "/content/drive/MyDrive/hdp/data/"

!python hdp_experiment.py
```

---

## Key Design Decisions

**Why is SMOTETomek applied inside training folds, not before the train/test split?**  
Applying oversampling before splitting leaks synthetic samples into the test set, producing artificially optimistic evaluation. Cawley and Talbot (2010) established this as a fundamental methodological error. The `safe_resample()` function is always called on `X_train` only, never on the full dataset.

**Why use AUC-ROC as the primary metric for D4/D5?**  
On a 10:1 imbalanced dataset, a model that predicts "healthy" for every patient achieves 90.6% accuracy. AUC-ROC evaluates discriminative ability across all decision thresholds independently of class distribution, making it the correct primary metric for imbalanced clinical classification.

**Why SHAP on Random Forest rather than TabNet?**  
SHAP's TreeExplainer computes exact Shapley values in polynomial time for tree ensembles. TabNet provides complementary architectural attribution through its attention masks. Together they form a dual-attribution explainability framework.

**Why is D3 Switzerland so small (n=123)?**  
This is the original dataset size. It tests model robustness under severe data scarcity. TabNet underperforms tree-based methods on D3, consistent with the known requirement for larger samples to learn meaningful attention patterns.

---

## Output Files

After running, `hdp_outputs/` contains:

| File | Description |
|---|---|
| `base_d[1-5]_*_heatmap.png` | 5 heatmaps — accuracy and recall for 12 classifiers × 4 FS methods |
| `fig01_class_distribution.png` | Class counts per dataset (log scale) |
| `fig02_preprocessing_workflow.png` | KNN → encode → scale → FS pipeline diagram |
| `fig03_tabnet_architecture.png` | TabNet sequential attention diagram |
| `fig04_neural_stacking_arch.png` | Two-level OOF meta-learner diagram |
| `fig05_smotetomek_distribution.png` | D4 PCA projection before/after resampling |
| `fig06_08_roc_all_datasets.png` | ROC curves for all 5 datasets |
| `fig09_recall_comparison.png` | Recall bar chart — all datasets, all methods |
| `fig10_accuracy_recall_scatter.png` | Accuracy vs recall trade-off scatter — D4 |
| `fig11_shap_global_importance.png` | SHAP mean |SHAP| bar charts — D1 to D4 |
| `fig12_shap_beeswarm_D1.png` | SHAP beeswarm — D1 Cleveland |
| `fig13_shap_waterfall_D1.png` | SHAP per-patient waterfall — D1 high-risk patient |
| `fig_confusion_matrices_D4.png` | Confusion matrices for TabNet and Neural Stacking on D4 |
| `fig_d4_recall_improvement.png` | D4 recall improvement summary bar chart |
| `table4_D4_comparison.png` | Table 4 — base paper vs novelties on D4 |
| `table5_shap_features.png` | Table 5 — top SHAP features per dataset |
| `final_summary_all_datasets.png` | Full results: 5 datasets × 4 methods |

---

## Citation

If you use this code or build on this work, please cite:

```
@article{hdp_four_novelties_2024,
  title   = {Enhancing Heart Disease Prediction Through Attention Mechanisms,
             Neural Ensemble Stacking, Oversampling, and Explainable Artificial
             Intelligence: A Multi-Dataset Study},
  author  = {[Authors]},
  school  = {School of Computing, SASTRA Deemed University, Thanjavur, India},
  year    = {2024}
}
```

The base paper this work extends:

```
@article{islam2024precision,
  title   = {Precision healthcare: A deep dive into machine learning algorithms
             and feature selection strategies for accurate heart disease prediction},
  author  = {Islam, M.A. and Majumder, M.Z.H. and Miah, M.S. and Jannaty, S.},
  journal = {Computers in Biology and Medicine},
  volume  = {176},
  pages   = {108432},
  year    = {2024},
  doi     = {10.1016/j.compbiomed.2024.108432}
}
```

---

## Acknowledgements

This work was carried out at the School of Computing, SASTRA Deemed University, Thanjavur, India, under the guidance of Dr. Thaventhiran C. Computational resources were provided by the SASTRA DGX node.

Libraries used: scikit-learn, pytorch-tabnet, imbalanced-learn, shap, PyTorch, pandas, numpy, matplotlib, seaborn.

---

## License

This project is released for academic and research use. See `LICENSE` for details.
