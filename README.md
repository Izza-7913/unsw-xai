# Explainable Two-Stage Network Intrusion Detection (UNSW-NB15)

An explainable machine learning web application that decides whether a network connection is **normal or an attack**, identifies **which type of attack** it is, and explains **why** the model made each decision, using both **SHAP** and **LIME**.

- **Live app:** <https://your-app.streamlit.app>
- **Course:** Introduction to Machine Learning, Project 2: Building and Deploying an Explainable ML Application
- **Team:** Izza Sohail Khan, Mariam Deda

---

## Table of contents
1. [How it works](#how-it-works)
2. [Dataset](#dataset)
3. [Repository structure](#repository-structure)
4. [Modelling approach](#modelling-approach)
5. [Explainability design](#explainability-design)
6. [Results](#results)
7. [Reproducing the project](#reproducing-the-project)
8. [Running the app](#running-the-app)
9. [Deployment](#deployment)
10. [Artifacts and experiment records](#artifacts-and-experiment-records)
11. [Limitations](#limitations)
12. [Team contributions](#team-contributions)
13. [AI tool declaration](#ai-tool-declaration)
14. [References](#references)

---

## How it works

```
Network connection record
          │
          ▼
┌──────────────────────────┐
│ Stage 1: Normal / Attack │──► explained with SHAP + LIME ("why is this an attack?")
└──────────────────────────┘
          │ if Attack
          ▼
┌──────────────────────────┐
│ Stage 2: Attack type (9) │──► explained with SHAP + LIME ("why this attack type?")
└──────────────────────────┘
```

For a single connection record, the app:
- validates the input (types, ranges, logical consistency)
- shows the predicted class and probabilities for all 10 classes, where
  `P(type) = P(Attack) × P(type | Attack)` and `P(Normal) = 1 − P(Attack)`
- shows **SHAP** explanations with the baseline, the reconstructed output and the reconstruction error
- shows **LIME** explanations with the local weighted fidelity (R²) and both the black-box and surrogate predictions
- reports **top-3 feature agreement** and **directional agreement** between LIME and SHAP
- gives a **plain-language summary** for non-technical users, including the limitations of the explanations

---

## Dataset

**UNSW-NB15** (Moustafa & Slay, 2015) was created at UNSW Canberra's Cyber Range Lab. It mixes real normal traffic with synthetic modern attack traffic.

- **Files used:** `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`, merged and then re-split.
- **Targets:**
  - `label`: 0 = Normal, 1 = Attack (Stage 1)
  - `attack_cat`: 9 attack types (Stage 2): Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms
- **Features:** 40 input features (3 categorical: `proto`, `service`, `state`; 37 numeric: flow, timing, TCP/content and connection-count features).
- **Dropped:**
  - `id` (row identifier)
  - `stcpb` and `dtcpb` (random TCP sequence numbers)
  - `attack_cat` as an input feature, since it would reveal the label
- **Size after cleaning:** <rows_clean> rows (<train_rows> train / <test_rows> test). See `experiments/cleaning_stats.json`.

The dataset is free for academic use. It is **not** stored in this repository; see [Reproducing the project](#reproducing-the-project).

---

## Repository structure

```
unsw-xai/
├── src/
│   ├── config.py                  # paths, constants, feature lists
│   ├── data.py                    # load, clean, deduplicate, stratified split
│   ├── eda.py                     # exploratory analysis and figures
│   ├── features.py                # leakage-safe preprocessing pipelines
│   ├── train.py                   # tuning, model selection, artifact saving (per stage)
│   ├── build_explainers.py        # saves LIME/SHAP explainer artifacts and app examples
│   ├── explain.py                 # LIME + SHAP logic shared by the app and evaluation
│   ├── descriptions.py            # feature/attack descriptions, limitations text
│   ├── evaluate_system.py         # end-to-end 10-class evaluation of the two-stage system
│   └── evaluate_explanations.py   # explanation evaluation, case analysis, seed stability
├── artifacts/
│   ├── binary/                    # Stage 1 model + explainer artifacts
│   ├── attack_type/               # Stage 2 model + explainer artifacts
│   └── examples.csv               # held-out test records for the app's example loader
├── experiments/                   # CV results, run records, evaluation outputs
├── reports/                       # EDA summaries and figures
├── notebooks/
│   └── kaggle_pipeline.ipynb      # the Kaggle notebook used to run the pipeline
├── streamlit_app.py               # web application
├── requirements.txt               # pinned package versions (from the training environment)
├── runtime_python.txt             # Python version used for training
├── packages.txt                   # system packages for Streamlit Cloud (libgomp1 for LightGBM)
└── README.md
```

---

## Modelling approach

### Preprocessing and leakage prevention
- **Duplicates removed before splitting.** Feature vectors that appear with **conflicting categories** are dropped entirely. Other duplicates are reduced to one copy. This happens **before** splitting, so the same record cannot appear in both train and test.
- **Stratified split.** The data is split 80/20, stratified by `attack_cat`, so rare attack types appear in both sets.
- **Preprocessing inside the pipeline.** Rare-category grouping and encoding are part of the scikit-learn pipeline, so they are re-fitted within every cross-validation fold.
- **Test set used once.** It is used only for final reporting, never for tuning or model selection.

### Models compared (per stage)

| Type | Model | Preprocessing |
|---|---|---|
| Interpretable baseline | Logistic regression | log1p + standardisation for numeric features, one-hot encoding for categoricals |
| Black-box | Random Forest | Integer-coded categoricals, raw numerics |
| Black-box | XGBoost | Same as Random Forest |
| Black-box | LightGBM | Same as Random Forest |

### Tuning and selection

| | Stage 1 (binary) | Stage 2 (attack type) |
|---|---|---|
| Training data | All training rows | Attack rows only |
| Search | Randomized search, stratified k-fold CV | Same |
| Selection metric | PR-AUC | Macro-F1 |
| Class imbalance | Balanced class weights (baseline) | Balanced sample weights (all models) |

The final model for each stage is the black-box model with the best mean CV score. For speed, tuning uses a stratified subsample of the training data; the best configuration is then refit on the full training set. Full settings are recorded in `experiments/<stage>/run_record.json`.

---

## Explainability design

**Same features for both methods.** The tree models receive one column per original feature (categoricals as integer codes, numerics unchanged). LIME and SHAP therefore rank the **same 40 original features**, with no mapping back from encoded columns needed.

**Same output for both methods.** LIME and SHAP always explain the identical model output:

| Stage | Explained output | Scale |
|---|---|---|
| Stage 1 | P(Attack) | Probability |
| Stage 2 | Score of the predicted (or user-selected) attack type | <Probability if Random Forest / raw score (log-odds) if XGBoost or LightGBM> |

Exact SHAP values for a multiclass boosted model only add up on the raw-score scale, so that scale is used whenever a boosted model is selected. The scale for each stage is stored in `artifacts/<stage>/metadata.json` and displayed in the app.

**SHAP settings**
- `TreeExplainer` with interventional feature perturbation and a fixed background sample of 200 training rows.
- Reconstruction is checked as `baseline + Σ SHAP values = model output`, and the absolute error is reported.

**LIME settings**
- `LimeTabularExplainer` explaining the same scalar output.
- 5,000 perturbation samples, quartile discretisation, and a fixed reference sample of 5,000 training rows.
- Reports the local weighted R² and the black-box and surrogate predictions.

**Agreement between methods**
- **Top-3 agreement:** rank features by absolute importance in each method, count the overlap between the two top-3 lists, and divide by 3.
- **Directional agreement:** the share of shared top-3 features whose contribution has the same sign in both methods.

---

## Results

> Fill in from the files listed. All numbers are on the held-out test set unless marked CV.

### Stage 1: Normal vs Attack (`experiments/binary/summary.csv`)

| Model | CV PR-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | | | | | | |
| Random Forest | | | | | | |
| XGBoost | | | | | | |
| LightGBM | | | | | | |

**Selected model:** <model>

### Stage 2: Attack type (`experiments/attack_type/summary.csv`)

| Model | CV macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 | Test weighted F1 |
|---|---|---|---|---|---|
| Logistic regression | | | | | |
| Random Forest | | | | | |
| XGBoost | | | | | |
| LightGBM | | | | | |

**Selected model:** <model>

### Full two-stage system, 10 classes (`experiments/system/system_metrics.json`)

| Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| | | | |

The confusion matrix is in `reports/figures/system_confusion_matrix.png`.

### Explanation quality (`experiments/explanations/<stage>/summary_first30.csv`)

| Metric (mean / median) | Stage 1 | Stage 2 |
|---|---|---|
| LIME local R² | | |
| \|Black-box − surrogate\| | | |
| SHAP reconstruction error | | |
| Top-3 agreement | | |
| Directional agreement | | |

Results for 50 observations are in `summary_first50.csv`. Representative cases are in `cases.json` and `reports/figures/case_*.png`. The seed-stability results are in `seed_stability*.json`.

---

## Reproducing the project

The heavy computation (training and explanation evaluation) was run on **Kaggle Notebooks** (CPU). The web app only loads the saved artifacts.

### Option A: Kaggle (recommended)
1. Create a new Kaggle notebook. Under **Add Input**, add the UNSW-NB15 dataset that contains the two partition CSVs.
2. In **Settings**, set Internet **On** and Accelerator **None**.
3. Copy the cells from `notebooks/kaggle_pipeline.ipynb`, set `SMOKE_TEST = False`, and choose **Save Version → Save & Run All**.
4. Download `outputs.zip` from the notebook's Output section and unzip it into the repository root. This fills `artifacts/`, `experiments/` and `reports/`, and writes `requirements.txt` and `runtime_python.txt`.

### Option B: Local machine
Use the Python version in `runtime_python.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` in `data/raw/`, then run:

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

**Optional: ablation without TTL features** (artifacts are not overwritten):

```bash
python -m src.train --stage binary      --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
python -m src.train --stage attack_type --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
```

**Optional: LIME stability with fewer samples:**

```bash
python -m src.evaluate_explanations --stage binary --n 50 --stability-num-samples 1000
```

The random seed is fixed (`SEED = 42` in `src/config.py`).

---

## Running the app

```bash
streamlit run streamlit_app.py
```

1. Click **Load random test example**, or enter values manually.
2. Optionally choose which attack type to explain in Step 2, or force Step 2 to run for records predicted Normal.
3. Click **Predict and explain**.
4. Read the results across the tabs: **Step 1**, **Step 2**, and **Plain-language summary**.

---

## Deployment

```
Kaggle (training) ──► outputs.zip ──► GitHub (code + artifacts) ──► Streamlit Community Cloud (app)
```

- **Hosting:** Streamlit Community Cloud. Main file: `streamlit_app.py`. Python version: the one in `runtime_python.txt`.
- **Inference only:** the app loads `artifacts/` at startup and caches it. It **never retrains** a model.
- **Version pinning:** `requirements.txt` is generated in the training environment, so the saved models load with exactly the library versions that created them.
- **System packages:** `packages.txt` installs `libgomp1`, which LightGBM needs.


## Artifacts and experiment records

| Path | Contents |
|---|---|
| `artifacts/<stage>/final_model.joblib` | Full preprocessing + model pipeline |
| `artifacts/<stage>/baseline_logreg.joblib` | Interpretable baseline |
| `artifacts/<stage>/metadata.json` | Feature order, categories, input ranges, class names, explanation scale, library versions |
| `artifacts/<stage>/lime_train_sample.npy` | LIME reference data (encoded training sample) |
| `artifacts/<stage>/shap_background.npy` | SHAP background data |
| `artifacts/<stage>/explainer_config.json` | Explainer settings |
| `artifacts/examples.csv` | Held-out test records for the app |
| `experiments/cleaning_stats.json` | Rows removed at each cleaning step |
| `experiments/<stage>/summary.csv` | CV and test metrics for every model |
| `experiments/<stage>/cv_results_<model>.csv` | Every hyperparameter configuration tried |
| `experiments/<stage>/run_record.json` | Settings, selection rule, accuracy-vs-interpretability deltas, versions |
| `experiments/<stage>/test_details_<model>.json` | Confusion matrices and per-class metrics |
| `experiments/<stage>/logreg_coefficients.csv` | Baseline coefficients |
| `experiments/<stage>/importances_<model>.csv` | Built-in feature importances |
| `experiments/<stage>_no_ttl/` | TTL ablation results |
| `experiments/system/system_metrics.json` | Full two-stage, 10-class evaluation |
| `experiments/explanations/<stage>/` | Explanation evaluation, cases, seed stability |
| `reports/` | EDA summaries and all figures |

---

## Limitations

- **Explanations describe the model, not the attacker.** The model may rely on artefacts of the lab where the data was recorded, such as TTL values. See the ablation results.
- **Errors propagate between stages.** A normal connection misclassified in Stage 1 still receives an attack type in Stage 2.
- **Some attack types are hard to separate.** DoS, Exploits, Analysis and Backdoor have very similar traffic features, so Stage 2 is much less certain than Stage 1.
- **LIME is sampling-based.** It can vary with the random seed, and a low R² means the local approximation is poor.
- **SHAP depends on the background data.** With correlated features, credit can be split between them somewhat arbitrarily.
- **Raw-score explanations are harder to read.** If Stage 2 uses raw scores, the directions and rankings are meaningful but the magnitudes are not probabilities.
- **Contributions are not causal, and the data is dated.** The data is 2015 lab traffic, so performance on other networks is not guaranteed.

---

## Team contributions

| Member | Contributions |
|---|
| <Izza Sohail Khan> |
| <Mariam Deda> |

All members reviewed the full implementation and results.

---

## AI tool declaration

<Describe honestly, e.g.: "Claude (Anthropic) was used to help brainstorm the project idea, design the pipeline and draft code and documentation. All code was reviewed, run and tested by the team, and every member can explain the implementation, results and explanations.">

---

## References

- Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
- Moustafa, N., & Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD*.
