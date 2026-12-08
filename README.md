# Explainable Two-Stage Network Intrusion Detection (UNSW-NB15)

An explainable machine learning web application that decides whether a network connection is **normal or an attack**, identifies **which type of attack** it is, and explains **why**, using **SHAP**, **LIME** and a **consensus view** of the two.

- **Live app:** https://unsw-xai-izza-mariam-iml.streamlit.app/
- **Repository:** https://github.com/Izza-7913/unsw-xai
- **Course:** Introduction to Machine Learning, Project 2: Building and Deploying an Explainable ML Application
- **Team:** Izza Sohail Khan, Mariam Deda

---

## Table of contents
1. [How it works](#how-it-works)
2. [Dataset](#dataset)
3. [Data preparation](#data-preparation)
4. [Repository structure](#repository-structure)
5. [Modelling approach](#modelling-approach)
6. [Explainability design](#explainability-design)
7. [Results](#results)
8. [Key findings](#key-findings)
9. [Reproducing the project](#reproducing-the-project)
10. [Running the app](#running-the-app)
11. [Deployment](#deployment)
12. [Artifacts and experiment records](#artifacts-and-experiment-records)
13. [Limitations](#limitations)
14. [Team contributions](#team-contributions)
15. [AI tool declaration](#ai-tool-declaration)
16. [References](#references)

---

## How it works

```
Network connection record
          │
          ▼
┌──────────────────────────┐
│ Stage 1: Normal / Attack │──► explained: "why is this an attack?"
└──────────────────────────┘
          │ if Attack
          ▼
┌──────────────────────────┐
│ Stage 2: Attack type (9) │──► explained: "why this attack type?"
└──────────────────────────┘
```

For a single connection record, the app:
- validates the input (types, ranges, logical consistency)
- shows the predicted class and probabilities for all 10 classes, where
  `P(type) = P(Attack) × P(type | Attack)` and `P(Normal) = 1 − P(Attack)`
- shows, for each stage:
  - a **consensus view** combining SHAP and LIME
  - **SHAP** (baseline, reconstructed output, reconstruction error, output scale)
  - **LIME** (local weighted R², black-box and surrogate predictions)
  - top-3 and directional **agreement** between the two methods
- gives a **plain-language summary** for non-technical users, including the limitations of the explanations

---

## Dataset

**UNSW-NB15** (Moustafa & Slay, 2015) was created at UNSW Canberra's Cyber Range Lab. It mixes real normal traffic with synthetic modern attack traffic.

- **Files used:** `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` (Kaggle dataset `mrwellsdavid/unsw-nb15`): 257,673 records, 45 columns, no missing values. They were merged and re-split as described below.
- **Targets:**
  - `label`: 0 = Normal, 1 = Attack (Stage 1)
  - `attack_cat`: 9 attack types (Stage 2): Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms
- **Features:** 40 inputs: 3 categorical (`proto` with 133 values, `service` with 13, `state` with 11) and 37 numeric (flow, timing, TCP/content and connection-count features).
- **Dropped:**
  - `id` (row identifier)
  - `stcpb` and `dtcpb` (random TCP sequence numbers)
  - `attack_cat` as an input, since it would reveal the label
- **Notable properties:**
  - 36.8% of raw rows are exact duplicates.
  - 16 feature pairs have |Spearman ρ| > 0.9 (e.g. `is_ftp_login`–`ct_ftp_cmd`, ρ = 1.0). Even discounting one feature of each pair, far more than 15 useful features remain.
  - Volume, load and timing features are heavily right-skewed.

The dataset is free for academic use. It is **not** stored in this repository; see [Reproducing the project](#reproducing-the-project).

---

## Data preparation

The official training and testing files share many identical records, so they were merged and re-split in a way that prevents leakage while keeping the test set honest.

1. **Row-level validity checks** on the full data: types, missing values, and consistency between `label` and `attack_cat`. These use no information from other rows. They removed **0** rows, leaving **257,673** valid rows with **153,683** distinct feature vectors.
2. **Group-aware split.** Every distinct feature vector is a group, and an 80/20 split was made by group, stratified by attack category (`StratifiedGroupKFold`). Every copy of a record falls entirely in either train or test, so **0 feature vectors appear in both**; the code checks this.
3. **Training set (206,147 → 130,352 rows):** only exact repeats (same features **and** same label, 75,795 rows) were removed. Records with identical features but different labels (**9,395 rows**) were **kept**, because such ambiguity also occurs in real traffic and lets the model learn honest probabilities.
4. **Test set (51,526 rows):** left **exactly as in the raw data**, including 20,788 duplicate rows and 8,062 rows from groups with conflicting labels, so test performance reflects the true difficulty of the data. Because duplicates are kept, heavily repeated categories (especially Generic) are more frequent in the test set than in the cleaned training set.
5. **Preprocessing inside the pipeline.** Rare-category grouping and encoding are re-fitted in every cross-validation fold. The test set is used only for final reporting.

| Category | Train (cleaned) | Test (raw) |
|---|---|---|
| Normal | 68,512 | 18,728 |
| Exploits | 22,019 | 8,834 |
| Fuzzers | 16,775 | 4,894 |
| Reconnaissance | 8,034 | 2,621 |
| Generic | 6,064 | 11,900 |
| DoS | 4,456 | 3,238 |
| Analysis | 1,652 | 531 |
| Backdoor | 1,523 | 457 |
| Shellcode | 1,175 | 294 |
| Worms | 142 | 29 |
| **Total** | **130,352** | **51,526** |

---

## Repository structure

```
unsw-xai/
├── src/
│   ├── config.py                  # paths, constants, feature lists
│   ├── data.py                    # validity checks, group-aware split, training-set cleaning
│   ├── eda.py                     # exploratory analysis and figures
│   ├── features.py                # leakage-safe preprocessing pipelines
│   ├── train.py                   # tuning, model selection, artifact saving (per stage)
│   ├── build_explainers.py        # saves LIME/SHAP explainer artifacts and app examples
│   ├── explain.py                 # LIME, SHAP and consensus logic shared by app and evaluation
│   ├── descriptions.py            # feature/attack descriptions, limitations and consensus text
│   ├── evaluate_system.py         # end-to-end 10-class evaluation of the two-stage system
│   └── evaluate_explanations.py   # explanation evaluation, case analysis, seed stability
├── artifacts/
│   ├── binary/                    # Stage 1 model + explainer artifacts
│   ├── attack_type/               # Stage 2 model + explainer artifacts
│   └── examples.csv               # held-out test records for the app's example loader
├── experiments/                   # CV results, run records, evaluation outputs
├── reports/                       # EDA summaries and figures
├── notebooks/
│   └── kaggle_pipeline.ipynb      # the Kaggle notebook used for the full run
├── streamlit_app.py               # web application
├── requirements.txt               # pinned package versions (training environment + streamlit 1.68.0)
├── runtime_python.txt             # Python version used for training (3.13)
├── packages.txt                   # system packages for Streamlit Cloud (libgomp1 for LightGBM)
└── README.md
```

---

## Modelling approach

### Models compared (per stage)

| Type | Model | Preprocessing |
|---|---|---|
| Interpretable baseline | Logistic regression | log1p + standardisation for numerics, one-hot for categoricals |
| Black-box | Random Forest, XGBoost, LightGBM | Integer-coded categoricals, raw numerics |

### Tuning and selection

| | Stage 1 (binary) | Stage 2 (attack type) |
|---|---|---|
| Training data | All training rows | Attack rows only |
| Search | Randomized search (20 configurations), 5-fold stratified CV | Same |
| Selection metric | PR-AUC | Macro-F1 |
| Class imbalance | Balanced class weights (baseline) | Balanced sample weights (all models) |
| Selected model | **XGBoost** | **LightGBM** |

**Selected hyperparameters:**

| Stage | Model | Hyperparameters |
|---|---|---|
| Stage 1 | XGBoost | 509 trees, learning rate 0.042, max depth 8, min child weight 4, subsample 0.94, colsample 0.90, λ 0.012 |
| Stage 2 | LightGBM | 214 trees, learning rate 0.026, 59 leaves, min child samples 38, subsample 0.99, colsample 0.84, λ 0.017 |

The final model for each stage is the black-box model with the best **mean CV score**; the test set is never used for selection. Tuning used a stratified subsample of 60,000 training rows, and the best configuration was then refit on the full training set. All configurations tried and the best hyperparameters for every model are in `experiments/<stage>/cv_results_<model>.csv` and `summary.csv`.

An **ablation** retrained every model without the TTL features (`sttl`, `dttl`, `ct_state_ttl`) to test whether the models depend on lab-specific shortcuts.

---

## Explainability design

**Same features for both methods.** The tree models receive one column per original feature, so LIME and SHAP rank the **same 40 original features**.

**Same output for both methods.** LIME and SHAP always explain the identical model output:

| Stage | Explained output | Scale |
|---|---|---|
| Stage 1 (XGBoost) | P(Attack) | Probability |
| Stage 2 (LightGBM) | Score of the predicted (or user-selected) attack type | Raw score (softmax margin / log-odds) |

Exact SHAP values for a multiclass boosted model are additive only on the raw-score scale, so Stage 2 is explained on that scale. Directions and rankings are meaningful, but the magnitudes are not probabilities. The scale is stored in `artifacts/<stage>/metadata.json` and shown in the app.

**SHAP**
- `TreeExplainer` with interventional feature perturbation and a fixed background of **100** training rows.
- Reconstruction is checked as `baseline + Σ SHAP = model output`, and the absolute error is reported.

**LIME**
- `LimeTabularExplainer` in regression mode on the same scalar output.
- 5,000 perturbation samples, quartile discretisation, a fixed 5,000-row reference sample, and a seeded explainer per call.
- Reports the local weighted R² and the black-box and surrogate predictions.

**Agreement between methods**
- **Top-3 agreement:** rank features by absolute importance in each method, count the overlap between the two top-3 lists, and divide by 3.
- **Directional agreement:** the share of shared top-3 features with the same sign in both methods.

**Consensus view (middle ground)**
- Each method's attributions are converted to shares of its total absolute attribution, so the two are comparable.
- **Importance** = equal-weighted average of the **absolute** shares, so opposite directions cannot cancel each other out and hide a disagreement.
- **Direction** is reported only where the methods agree; otherwise the feature is marked **contested**.
- Each feature is labelled Agree / Conflict / SHAP only / LIME only / Negligible.
- A slider lets users change the SHAP/LIME balance to test how sensitive the consensus is.
- LIME's R² is used as a **reliability warning** (High / Medium / Low), not as a weight. Weighting by R² was rejected: LIME's R² is usually modest, so SHAP would dominate almost every consensus, and SHAP's exact reconstruction is guaranteed by its design rather than evidence that its ranking is more meaningful.
- The consensus is a communication aid, not a new attribution method. The original SHAP and LIME explanations are always shown alongside it.

---

## Results

All numbers are on the held-out test set unless marked CV.

### Stage 1: Normal vs Attack (`experiments/binary/summary.csv`)

| Model | CV PR-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.958 ± 0.002 | 0.918 | 0.917 | 0.959 | 0.937 | 0.981 | 0.988 |
| Random Forest | 0.980 ± 0.001 | 0.947 | 0.963 | 0.954 | 0.959 | 0.991 | 0.995 |
| **XGBoost (selected)** | **0.982 ± 0.001** | **0.949** | **0.967** | **0.953** | **0.960** | **0.992** | **0.996** |
| LightGBM | 0.981 ± 0.001 | 0.948 | 0.966 | 0.952 | 0.959 | 0.992 | 0.995 |

**Gain of XGBoost over logistic regression:**
- CV PR-AUC: **+0.023**
- Test F1: **+0.022**
- Test precision: **+0.049**, roughly 60% fewer false alarms
- Test recall: **−0.006**

### Stage 2: Attack type (`experiments/attack_type/summary.csv`)

| Model | CV macro-F1 | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.445 ± 0.003 | 0.625 | 0.593 | 0.380 | 0.672 |
| Random Forest | 0.618 ± 0.008 | 0.737 | 0.697 | 0.581 | 0.776 |
| XGBoost | 0.628 ± 0.007 | 0.732 | 0.709 | 0.584 | 0.773 |
| **LightGBM (selected)** | **0.633 ± 0.005** | **0.731** | **0.708** | **0.585** | **0.772** |

**Gain of LightGBM over logistic regression:**
- CV macro-F1: **+0.188**
- Test macro-F1: **+0.205**
- Test balanced accuracy: **+0.115**
- Test accuracy: **+0.106**

### TTL ablation (models retrained without `sttl`, `dttl`, `ct_state_ttl`)

| Stage | Model | CV score with TTL | CV score without TTL | Test score without TTL |
|---|---|---|---|---|
| Stage 1 | Logistic regression | 0.958 (PR-AUC) | 0.922 | F1 0.921 |
| Stage 1 | XGBoost | 0.982 (PR-AUC) | 0.981 | F1 0.959 |
| Stage 2 | Logistic regression | 0.445 (macro-F1) | 0.442 | macro-F1 0.376 |
| Stage 2 | LightGBM | 0.633 (macro-F1) | 0.606 | macro-F1 0.579 |

Full results are in `experiments/binary_no_ttl/` and `experiments/attack_type_no_ttl/`.

### Full two-stage system, 10 classes (`experiments/system/system_metrics.json`)

| Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| 0.780 | 0.688 | 0.584 | 0.804 |

| Class | Precision | Recall | F1 | Test support |
|---|---|---|---|---|
| Normal | 0.920 | 0.942 | 0.931 | 18,728 |
| Analysis | 0.061 | 0.433 | 0.107 | 531 |
| Backdoor | 0.078 | 0.654 | 0.140 | 457 |
| DoS | 0.453 | 0.141 | 0.215 | 3,238 |
| Exploits | 0.920 | 0.510 | 0.656 | 8,834 |
| Fuzzers | 0.746 | 0.598 | 0.664 | 4,894 |
| Generic | 0.993 | 0.986 | 0.990 | 11,900 |
| Reconnaissance | 0.844 | 0.799 | 0.821 | 2,621 |
| Shellcode | 0.476 | 0.922 | 0.628 | 294 |
| Worms | 0.553 | 0.897 | 0.684 | 29 |

The confusion matrix is in `reports/figures/system_confusion_matrix.png`.

### Explanation quality (`experiments/explanations/<stage>/`)

**Main evaluation:** 30 random test observations per stage (seed 42). Stage 2 observations are drawn from test rows that Stage 1 flags as attacks. An extended sample of 50 observations, whose first 30 are identical, is shown for robustness. Values are mean / median.

| Metric | Stage 1, n = 30 | Stage 1, n = 50 | Stage 2, n = 30 | Stage 2, n = 50 |
|---|---|---|---|---|
| LIME local R² | 0.590 / 0.509 | 0.606 / 0.512 | 0.230 / 0.168 | 0.246 / 0.177 |
| \|Black-box − surrogate\| | 0.158 / 0.111 | 0.151 / 0.104 | 5.714 / 6.525 * | 5.228 / 5.940 * |
| SHAP reconstruction error (max) | 1.5e-7 | 1.5e-7 | 2.1e-7 | 2.1e-7 |
| Top-3 agreement | 0.556 / 0.667 | 0.533 / 0.667 | 0.300 / 0.333 | 0.340 / 0.333 |
| Directional agreement | 1.000 / 1.000 (30 obs.) | 0.980 / 1.000 (50 obs.) | 1.000 / 1.000 (16 obs.) | 1.000 / 1.000 (28 obs.) |

\* Stage 2 gaps are in raw-score units, not probabilities. Directional agreement is only defined when the top-3 lists share at least one feature.

**Consensus reliability (n = 30):**
- Stage 1: High 16 · Medium 14 · Low 0
- Stage 2: High 0 · Medium 15 · Low 15

**LIME seed stability (5 seeds, one observation per stage, taken from the 30):**

| Stage | Observation | LIME samples | Features in top 3 across seeds | Mean pairwise Jaccard | SHAP top 3 (reference) |
|---|---|---|---|---|---|
| Stage 1 | DoS, P(Attack) = 0.975 | 5,000 | `sttl` 5/5, `ct_state_ttl` 5/5, `is_sm_ips_ports` 4/5, `is_ftp_login` 1/5 | 0.80 | `sttl`, `service`, `ct_state_ttl` |
| Stage 1 | same record | 1,000 | `sttl` 5/5, `ct_state_ttl` 5/5, `ct_ftp_cmd` 2/5, `is_ftp_login` 2/5, `dmean` 1/5 | 0.60 | `sttl`, `service`, `ct_state_ttl` |
| Stage 2 | Generic, raw score 3.66 | 5,000 | `ct_srv_dst` 5/5, `response_body_len` 5/5, `dmean` 3/5, `dbytes` 2/5 | 0.70 | `sbytes`, `service`, `smean` |

**Representative cases** (from the 30-observation evaluation; full details in `cases.json` and `reports/figures/case_*.png`):

| Stage | Case | True → predicted | LIME R² | Top-3 agreement | Consensus top 3 | Reliability |
|---|---|---|---|---|---|---|
| 1 | High fidelity + agreement | Normal → Normal | 0.923 | 1.00 | `sttl`, `ct_state_ttl`, `ct_dst_src_ltm` | High |
| 1 | Low fidelity | DoS → Attack | 0.116 | 0.67 | `sttl`, `ct_state_ttl`, `ct_dst_src_ltm` | Medium |
| 1 | Disagreement | Fuzzers → Attack (P = 0.501) | 0.502 | 0.33 | `sttl`, `smean`, `ct_state_ttl` | Medium |
| 2 | Best fidelity + agreement | Fuzzers → Analysis | 0.479 | 1.00 | `dload`, `proto`, `smean` | Medium |
| 2 | Low fidelity | Reconnaissance → Reconnaissance | 0.146 | 0.33 | `sjit`, `sbytes`, `dbytes` | Medium |
| 2 | Disagreement | Generic → Generic | 0.165 | 0.00 | `sbytes`, `ct_srv_dst`, `service` | Low |

---

## Key findings

- **Stage 1: the black box gives a moderate gain.**
  - XGBoost improves F1 by about 2 points and precision by about 5 points over logistic regression, which means roughly 60% fewer false alarms on the test set, at a small cost in recall.
  - Logistic regression is already strong, so the case for giving up built-in interpretability here is moderate.
- **Stage 2: the black box gives a large gain.** LightGBM improves macro-F1 by 0.19 in CV and 0.21 on test, so a black-box model is clearly justified for attack-type classification.
- **TTL features are prominent but not essential.**
  - `sttl` is in LIME's top 3 for all 30 Stage 1 observations and in SHAP's for 29.
  - Yet removing the TTL features barely changes the black-box models (XGBoost CV PR-AUC 0.982 → 0.981), while logistic regression drops much more (0.958 → 0.922).
  - The boosted models recover the same information from other, correlated features.
- **Some attack types remain hard.**
  - Generic, Normal and Reconnaissance are classified well.
  - DoS is usually confused with Exploits (DoS recall 0.14).
  - Balanced weights make the rare classes (Analysis, Backdoor) over-predicted, giving low precision.
- **SHAP is exact; LIME's fidelity depends on the stage.**
  - SHAP reconstructs every prediction (maximum error 2.1e-7).
  - LIME fits Stage 1 moderately (median R² 0.51) but Stage 2 poorly (0.17), where the region scored as a given attack type is narrow and most of LIME's perturbations fall outside it.
- **Disagreements follow identifiable patterns.**
  - In Stage 1, `is_sm_ips_ports` appears in LIME's top 3 for 27 of 30 observations but never in SHAP's. The feature is almost always 0, but rare values of 1 strongly indicate attacks. LIME measures sensitivity to such hypothetical changes, while SHAP measures the contribution of the actual value.
  - In Stage 2, 14 of the 30 observations are near-identical Generic DNS records, all with zero top-3 agreement. On the other 16, mean agreement is 0.56.
  - Whenever the methods share a top feature, they agree on its direction.
- **Stable is not the same as correct.**
  - LIME's Stage 2 ranking was largely stable across seeds (Jaccard 0.70), yet its R² stayed below 0.18 and none of its top features matched SHAP's.
  - In Stage 1, reducing LIME samples from 5,000 to 1,000 lowered stability from 0.80 to 0.60, with LIME alternating between the perfectly correlated `is_ftp_login` and `ct_ftp_cmd`.

---

## Reproducing the project

The heavy computation was run on **Kaggle Notebooks** (CPU, Internet off). The web app only loads the saved artifacts.

### Option A: Kaggle (as used for this project)
1. Download `lime-0.2.0.1.tar.gz` from PyPI.
2. Zip a folder containing `src/` and `offline_pkgs/lime-0.2.0.1.tar.gz`, and upload it as a private Kaggle dataset.
3. Create a notebook with two inputs, that dataset and the UNSW-NB15 dataset (`mrwellsdavid/unsw-nb15`), and Accelerator set to None.
4. Run the cells from `notebooks/kaggle_pipeline.ipynb` with `SMOKE_TEST = False`, using **Save Version → Save & Run All**.
5. Download `outputs.zip` and unzip it into the repository root. This fills `artifacts/`, `experiments/` and `reports/`, and writes `requirements.txt` and `runtime_python.txt`.

### Option B: Local machine
Use the Python version in `runtime_python.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place the two partition CSVs in `data/raw/`, then run:

```bash
python -m src.data
python -m src.eda
python -m src.train --stage binary      --n-iter 20 --cv 5 --tune-sample 60000
python -m src.train --stage attack_type --n-iter 20 --cv 5 --tune-sample 60000
python -m src.build_explainers
python -m src.evaluate_system
python -m src.evaluate_explanations --stage binary      --n 30
python -m src.evaluate_explanations --stage binary      --n 30 --stability-num-samples 1000
python -m src.evaluate_explanations --stage attack_type --n 30
```

The `--n 30` runs produce the reported summaries, cases, seed stability and reliability counts. Running with `--n 50` instead also writes the extended-sample summary (`summary_first50.csv`). Its first 30 observations are identical, but the cases and stability observation are then chosen from all 50.

**Optional: TTL ablation:**

```bash
python -m src.train --stage binary      --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
python -m src.train --stage attack_type --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
```

The random seed is fixed (`SEED = 42` in `src/config.py`).

---

## Running the app

```bash
streamlit run streamlit_app.py
```

1. Load a random test example, or enter values manually.
2. Optionally choose which attack type to explain, or force Stage 2 to run for records predicted Normal.
3. Run the prediction to see the predicted class, all class probabilities, and the explanations for each stage: consensus view, SHAP, LIME and agreement metrics.
4. Use the consensus weight slider to change the SHAP/LIME balance, and read the plain-language summary for a non-technical explanation.

---

## Deployment

```
Kaggle (training) ──► outputs.zip ──► GitHub (code + artifacts) ──► Streamlit Community Cloud (app)
```

- **Main file:** `streamlit_app.py`. **Python:** 3.13, matching `runtime_python.txt`.
- **Inference only:** the app loads `artifacts/` once and caches it. It **never retrains**.
- **Version pinning:** `requirements.txt` was generated in the Kaggle training environment, so the saved models load with exactly the library versions that created them. Streamlit is pinned to 1.68.0.
- **System packages:** `packages.txt` installs `libgomp1` for LightGBM.

**Deployment challenges and fixes:**
- **No Internet access on Kaggle.** It required phone verification, which was not available. The code was uploaded as a private Kaggle dataset instead of cloned from GitHub, and LIME was installed from its source file. Streamlit could not be installed offline, so it was pinned after the first deployment using the version shown in the deployment logs.
- **Library versions.** Saved models must load with the same library versions that created them, so the versions were captured on Kaggle and the matching Python version (3.13) was selected on Streamlit Cloud.
- **SHAP background subsampling.** SHAP silently reduced the configured 200-row background to 100, so the background was set to 100 rows explicitly to keep the documented settings accurate.
- **Test-set design.** The first version of the pipeline removed duplicates and conflicting records before splitting, which made the test set easier than real traffic. It was redesigned with a group-aware split and training-only cleaning, and all models were retrained.
- **Streamlit Cloud itself.** Deployment was straightforward once the artifacts and pinned dependencies were in place.

---

## Artifacts and experiment records

| Path | Contents |
|---|---|
| `artifacts/<stage>/final_model.joblib` | Full preprocessing + model pipeline |
| `artifacts/<stage>/baseline_logreg.joblib` | Interpretable baseline |
| `artifacts/<stage>/metadata.json` | Feature order, categories, input ranges, class names, explanation scale, versions |
| `artifacts/<stage>/lime_train_sample.npy` | LIME reference data |
| `artifacts/<stage>/shap_background.npy` | SHAP background data (100 rows) |
| `artifacts/<stage>/explainer_config.json` | Explainer settings |
| `artifacts/examples.csv` | Held-out test records for the app |
| `experiments/cleaning_stats.json` | Split and cleaning statistics |
| `experiments/<stage>/summary.csv` | CV and test metrics and best hyperparameters for every model |
| `experiments/<stage>/cv_results_<model>.csv` | Every hyperparameter configuration tried |
| `experiments/<stage>/run_record.json` | Settings, selection rule, accuracy-vs-interpretability deltas, versions |
| `experiments/<stage>/test_details_<model>.json` | Confusion matrices and per-class metrics |
| `experiments/<stage>/logreg_coefficients.csv` | Baseline coefficients |
| `experiments/<stage>/importances_<model>.csv` | Built-in feature importances |
| `experiments/<stage>_no_ttl/` | TTL ablation results |
| `experiments/system/system_metrics.json` | Full two-stage evaluation |
| `experiments/explanations/<stage>/` | Explanation evaluation, cases, seed stability, consensus reliability |
| `reports/` | EDA summaries and figures |
| `notebooks/kaggle_pipeline.ipynb` | The notebook used for the full run |

---

## Limitations

- **Explanations describe the model, not the attacker.** The TTL features dominate the explanations even though the ablation shows the black-box models do not depend on them.
- **Errors propagate between stages.** A normal connection misclassified in Stage 1 still receives an attack type.
- **Some attack types are hard to separate.** DoS, Exploits, Analysis and Backdoor overlap heavily, and identical traffic sometimes carries different labels.
- **Rare classes are over-predicted.** Balanced weights raise their recall but make their precision very low.
- **LIME is sampling-based.** It can vary with the random seed and sample size, its fidelity is low for Stage 2, and it reacts strongly to rare binary indicators.
- **SHAP depends on the background data.** With correlated features, credit can be split between them somewhat arbitrarily.
- **Stage 2 explanations use raw scores.** Directions and rankings are meaningful, but the magnitudes are not probabilities.
- **The consensus is a summary.** It is not an attribution method and has no additivity guarantee.
- **Contributions are not causal, and the data is dated.** The data is 2015 lab traffic, so performance on other networks is not guaranteed.

---

## Team contributions

Both members worked together on all parts of the project, including data preparation, modelling, explainability, the application and the report. All design decisions were made jointly.

---

## AI tool declaration

Claude (Anthropic) was used to help draft code and documentation. The team reviewed, ran and tested all code. Both members understand the implementation, the experimental results and the explanations.

---

## References

- Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
- Moustafa, N., & Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD*.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4).