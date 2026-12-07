# Explainable Two-Stage Network Intrusion Detection (UNSW-NB15)

An explainable machine learning web application that decides whether a network connection is **normal or an attack**, identifies **which type of attack** it is, and explains **why**, using **SHAP**, **LIME** and a **consensus view** of the two.

- **Live app:** https://unsw-xai-izza-mariam-iml.streamlit.app/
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
  - **SHAP** (baseline, reconstructed output, reconstruction error)
  - **LIME** (local weighted R², black-box and surrogate predictions)
  - top-3 and directional **agreement** between the two methods
- gives a **plain-language summary** for non-technical users, including the limitations of the explanations

---

## Dataset

**UNSW-NB15** (Moustafa & Slay, 2015) was created at UNSW Canberra's Cyber Range Lab. It mixes real normal traffic with synthetic modern attack traffic.

- **Files used:** `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` (Kaggle dataset `mrwellsdavid/unsw-nb15`), merged and re-split as described below.
- **Targets:**
  - `label`: 0 = Normal, 1 = Attack (Stage 1)
  - `attack_cat`: 9 attack types (Stage 2): Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms
- **Features:** 40 inputs: 3 categorical (`proto`, `service`, `state`) and 37 numeric (flow, timing, TCP/content and connection-count features).
- **Dropped:**
  - `id` (row identifier)
  - `stcpb` and `dtcpb` (random TCP sequence numbers)
  - `attack_cat` as an input, since it would reveal the label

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
├── requirements.txt               # pinned package versions (from the training environment)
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

The final model for each stage is the black-box model with the best **mean CV score**; the test set is never used for selection. Tuning used a stratified subsample of 60,000 training rows, and the best configuration was then refit on the full training set. Full settings and best hyperparameters are in `experiments/<stage>/run_record.json` and `summary.csv`.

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
- 5,000 perturbation samples, quartile discretisation, and a fixed 5,000-row reference sample.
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
| Logistic regression | 0.958 ± 0.002 | 0.919 | 0.917 | 0.959 | 0.937 | 0.981 | 0.988 |
| Random Forest | 0.980 ± 0.001 | 0.947 | 0.963 | 0.954 | 0.959 | 0.991 | 0.995 |
| **XGBoost (selected)** | **0.982 ± 0.001** | **0.949** | **0.967** | **0.953** | **0.960** | **0.992** | **0.996** |
| LightGBM | 0.981 ± 0.001 | 0.948 | 0.966 | 0.952 | 0.959 | 0.992 | 0.995 |

**Gain of XGBoost over logistic regression:**
- CV PR-AUC: **+0.023**
- Test F1: **+0.022**
- Test precision: **+0.049**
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

Values are mean / median.

| Metric | Stage 1, n = 30 | Stage 1, n = 50 | Stage 2, n = 30 | Stage 2, n = 50 |
|---|---|---|---|---|
| LIME local R² | 0.590 / 0.509 | 0.606 / 0.512 | 0.230 / 0.168 | 0.246 / 0.177 |
| \|Black-box − surrogate\| | 0.158 / 0.111 | 0.151 / 0.104 | 5.714 / 6.525 * | 5.228 / 5.940 * |
| SHAP reconstruction error | < 1e-6 | < 1e-6 | < 1e-6 | < 1e-6 |
| Top-3 agreement | 0.556 / 0.667 | 0.533 / 0.667 | 0.300 / 0.333 | 0.340 / 0.333 |
| Directional agreement | 1.000 / 1.000 | 0.980 / 1.000 | 1.000 / 1.000 (16 obs.) | 1.000 / 1.000 (28 obs.) |

\* Stage 2 gaps are in raw-score units, not probabilities. Directional agreement is only defined when the top-3 lists share at least one feature.

**Consensus reliability (n = 50):**
- Stage 1: High 25 · Medium 23 · Low 2
- Stage 2: High 0 · Medium 27 · Low 23

**LIME seed stability (5 seeds, one observation per stage):**

| Stage | LIME samples | Features in top 3 across seeds | Mean pairwise Jaccard | SHAP top 3 (reference) |
|---|---|---|---|---|
| Stage 1 | 5,000 | `sttl` 5/5, `ct_state_ttl` 5/5, `is_sm_ips_ports` 4/5, `is_ftp_login` 1/5 | 0.80 | `sttl`, `service`, `ct_state_ttl` |
| Stage 1 | 1,000 | `sttl` 5/5, `ct_state_ttl` 5/5, `ct_ftp_cmd` 2/5, `is_ftp_login` 2/5, `dmean` 1/5 | 0.60 | `sttl`, `service`, `ct_state_ttl` |
| Stage 2 (Backdoor) | 5,000 | `service`, `sload`, `proto`: 5/5 each | 1.00 | `dmean`, `smean`, `service` |

**Representative cases** (full details in `cases.json` and `reports/figures/case_*.png`):

| Stage | Case | True → predicted | LIME R² | Top-3 agreement | Consensus top 3 | Reliability |
|---|---|---|---|---|---|---|
| 1 | High fidelity + agreement | Normal → Normal | 0.923 | 1.00 | `sttl`, `ct_state_ttl`, `ct_dst_src_ltm` | High |
| 1 | Low fidelity | DoS → Attack | 0.116 | 0.67 | `sttl`, `ct_state_ttl`, `ct_dst_src_ltm` | Medium |
| 1 | Disagreement | Normal → Normal | 0.501 | 0.33 (direction 0.0) | `sttl`, `ct_state_ttl`, `state` | Low |
| 2 | Highest fidelity + agreement | Fuzzers → Analysis | 0.479 | 1.00 | `dload`, `proto`, `smean` | Medium |
| 2 | Low fidelity | Reconnaissance → Reconnaissance | 0.146 | 0.33 | `sjit`, `sbytes`, `dbytes` | Medium |
| 2 | Disagreement | Generic → Generic | 0.165 | 0.00 | `sbytes`, `ct_srv_dst`, `service` | Low |

---

## Key findings

- **Stage 1: the black box gives a modest gain.** XGBoost improves F1 by about 2 points and precision by about 5 points over logistic regression (fewer false alarms), with almost the same recall. Logistic regression is already strong, so the case for giving up interpretability here is moderate.
- **Stage 2: the black box gives a large gain.** LightGBM improves macro-F1 by about 0.19 in CV and 0.21 on test, so a black-box model is much easier to justify for attack-type classification.
- **TTL features are prominent but not essential.** They dominate the Stage 1 explanations, yet removing them barely changes the black-box models (XGBoost CV PR-AUC 0.982 → 0.981). Logistic regression drops much more (0.958 → 0.922). The boosted models can recover the same information from other, correlated features, while the linear baseline relies on TTL more directly.
- **Some attack types remain hard.**
  - Generic, Normal and Reconnaissance are classified well.
  - DoS is usually confused with Exploits (DoS recall 0.14).
  - The balanced weights make the model predict the rare classes (Analysis, Backdoor) often, giving high recall but very low precision.
  - Ambiguous records with conflicting labels are kept in the test set, which also limits the achievable score.
- **SHAP is exact; LIME's fidelity depends on the stage.**
  - SHAP reconstructs every prediction (error < 1e-6).
  - LIME fits Stage 1 moderately (median R² ≈ 0.51) but Stage 2 poorly (≈ 0.17), where the raw-score surface across 9 classes is more complex.
  - When the methods share a top feature, they almost always agree on its direction.
- **Stable is not the same as correct.** LIME's Stage 2 top 3 was identical across all five seeds, yet differed from SHAP's. With 1,000 samples, Stage 1 stability dropped from Jaccard 0.80 to 0.60.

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
python -m src.evaluate_explanations --stage binary      --n 50
python -m src.evaluate_explanations --stage attack_type --n 50
```

**Optional: TTL ablation and LIME stability with fewer samples:**

```bash
python -m src.train --stage binary      --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
python -m src.train --stage attack_type --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
python -m src.evaluate_explanations --stage binary --n 50 --stability-num-samples 1000
```

The random seed is fixed (`SEED = 42` in `src/config.py`).

---

## Running the app

```bash
streamlit run streamlit_app.py
```

1. Click **Load random test example**, or enter values manually.
2. Optionally choose which attack type to explain, or force Step 2 to run for records predicted Normal.
3. Click **Predict and explain**.
4. Each stage tab opens with the consensus view, followed by SHAP, LIME and the agreement metrics. Use the sidebar slider to change the SHAP/LIME balance.

---

## Deployment

```
Kaggle (training) ──► outputs.zip ──► GitHub (code + artifacts) ──► Streamlit Community Cloud (app)
```

- **Main file:** `streamlit_app.py`. **Python:** 3.13, matching `runtime_python.txt`.
- **Inference only:** the app loads `artifacts/` once and caches it. It **never retrains**.
- **Version pinning:** `requirements.txt` was generated in the Kaggle training environment, so the saved models load with exactly the library versions that created them. Streamlit was pinned after the first deployment.
- **System packages:** `packages.txt` installs `libgomp1` for LightGBM.

**Deployment challenges and fixes:**
- **Kaggle Internet access needed phone verification, which was not available.** The code was uploaded as a private Kaggle dataset instead of cloned from GitHub, and LIME was installed from its source file. Streamlit could not be installed on Kaggle, so its version was pinned after deployment.
- **The saved models must load with the same library versions that created them.** The package versions were captured on Kaggle and the matching Python version (3.13) was selected on Streamlit Cloud.
- **SHAP subsampled its background data.** It silently reduced the 200-row background to 100, so the background was set to 100 rows explicitly to keep the documented settings accurate.
- <Add any others you encountered.>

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
| `experiments/<stage>/summary.csv` | CV and test metrics for every model |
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

- **Explanations describe the model, not the attacker.** The model may rely on lab artefacts such as TTL values, although the ablation shows it does not depend on them.
- **Errors propagate between stages.** A normal connection misclassified in Stage 1 still receives an attack type.
- **Some attack types are hard to separate.** DoS, Exploits, Analysis and Backdoor overlap heavily, and identical traffic sometimes carries different labels.
- **Rare classes are over-predicted.** Balanced weights raise their recall but make their precision very low.
- **LIME is sampling-based.** It can vary with the random seed and sample size, and its fidelity is low for Stage 2.
- **SHAP depends on the background data.** With correlated features, credit can be split between them somewhat arbitrarily.
- **Stage 2 explanations use raw scores.** Directions and rankings are meaningful, but the magnitudes are not probabilities.
- **The consensus is a summary.** It is not an attribution method and has no additivity guarantee.
- **Contributions are not causal, and the data is dated.** The data is 2015 lab traffic, so performance on other networks is not guaranteed.

---

## Team contributions
Both members reviewed the full implementation and results.

---

## AI tool declaration
Claude (Anthropic) was used to draft code and documentation. The team reviewed, ran and tested all code. Key design decisions were made through team review, including keeping the test set untouched, keeping records with conflicting labels, and designing the consensus view without a built-in advantage for either method. Both members can explain the implementation, results and explanations.

---

## References

- Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
- Moustafa, N., & Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD*.