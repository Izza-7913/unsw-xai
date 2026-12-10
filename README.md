# Explainable Two-Stage Network Intrusion Detection (UNSW-NB15)

A deployed machine learning app that decides whether a network connection is **normal or an attack**, identifies **which of 9 attack types** it is, and explains **why** using **SHAP**, **LIME** and a **consensus view** of the two.

- **Live app:** https://unsw-xai-izza-mariam-iml.streamlit.app/
- **Repository:** https://github.com/Izza-7913/unsw-xai
- **Course:** Introduction to Machine Learning, Project 2 (Instructor: Dr. Sajjad Haider)
- **Team:** Izza Sohail Khan, Mariam Deda

Full methodology, results and discussion are in the project report.

---

## Overview

```
Connection record ──► Stage 1: Normal / Attack (XGBoost) ──► if Attack ──► Stage 2: Attack type (LightGBM)
                          explained with SHAP + LIME                          explained with SHAP + LIME
```

| | Selected model | Interpretable baseline | Black-box model |
|---|---|---|---|
| Stage 1 (Normal vs Attack) | XGBoost | Test F1 0.937 | Test F1 **0.960** |
| Stage 2 (9 attack types) | LightGBM | Test macro-F1 0.380 | Test macro-F1 **0.585** |
| Full system (10 classes) | – | – | Accuracy **0.780**, macro-F1 **0.584** |

**Key design points:**
- **Leakage-free split.** The data is split by unique feature vector, so no record appears in both train and test.
- **Honest test set.** The test set is left exactly as recorded, including duplicates and records with conflicting labels.
- **Comparable explanations.** SHAP and LIME explain the same model output over the same 40 original features.
- **Full diagnostics.** The app shows the SHAP baseline, reconstructed output, reconstruction error and output scale; LIME's local R² with black-box and surrogate predictions; and top-3 and directional agreement.
- **Inference only.** The app loads saved artifacts and **never retrains**.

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
│   ├── build_explainers.py        # LIME/SHAP explainer artifacts and app examples
│   ├── explain.py                 # LIME, SHAP and consensus logic (shared by app and evaluation)
│   ├── descriptions.py            # feature/attack descriptions and explanation text
│   ├── evaluate_system.py         # 10-class evaluation of the two-stage system
│   └── evaluate_explanations.py   # explanation evaluation, cases, seed stability
├── artifacts/                     # saved models + explainer artifacts (loaded by the app)
├── experiments/                   # experiment records: CV results, metrics, evaluations
├── reports/                       # EDA summaries and figures
├── notebooks/kaggle_pipeline.ipynb  # notebook used for the full run
├── .streamlit/config.toml         # app theme
├── streamlit_app.py               # web application
├── requirements.txt               # pinned dependencies
├── runtime_python.txt             # Python version (3.13)
└── packages.txt                   # system package for LightGBM (libgomp1)
```

---

## Running the app

Use **Python 3.13** (see `runtime_python.txt`). The saved models load correctly only with the pinned package versions.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

In the app:
1. Load a random test example from the sidebar, or enter a connection record.
2. Click **Predict and explain**.
3. Read the **Summary** tab, or open the **Step 1** / **Step 2** tabs for the SHAP, LIME and agreement details.

The trained models and explainer artifacts are already in `artifacts/`, so no training is needed to run the app.

---

## Reproducing the results

**Data:** download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the Kaggle dataset [`mrwellsdavid/unsw-nb15`](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15) and place them in `data/raw/`. The dataset is not stored in this repository.

Run from the repository root. The seed is fixed (`SEED = 42`).

```bash
python -m src.data                                              # split and clean
python -m src.eda                                               # EDA figures
python -m src.train --stage binary      --n-iter 20 --cv 5 --tune-sample 60000
python -m src.train --stage attack_type --n-iter 20 --cv 5 --tune-sample 60000
python -m src.build_explainers                                  # explainer artifacts
python -m src.evaluate_system                                   # 10-class evaluation
python -m src.evaluate_explanations --stage binary      --n 30  # explanation evaluation
python -m src.evaluate_explanations --stage binary      --n 30 --stability-num-samples 1000
python -m src.evaluate_explanations --stage attack_type --n 30
```

**Optional: TTL ablation.** This writes to `experiments/<stage>_no_ttl/` and does not overwrite the artifacts.

```bash
python -m src.train --stage binary      --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
python -m src.train --stage attack_type --tag no_ttl --exclude sttl dttl ct_state_ttl --n-iter 10 --cv 3 --tune-sample 60000
```

**On Kaggle (as used for this project).** The full run was done in a Kaggle CPU notebook with Internet off:
1. Upload `src/` (plus `lime-0.2.0.1.tar.gz` from PyPI) as a private dataset.
2. Add it and the UNSW-NB15 dataset as inputs.
3. Run `notebooks/kaggle_pipeline.ipynb` with `SMOKE_TEST = False`.
4. Unzip the resulting `outputs.zip` into the repository root.

---

## Artifacts and experiment records

| Path | Contents |
|---|---|
| `artifacts/binary/`, `artifacts/attack_type/` | Final model pipeline, baseline, metadata (features, categories, input ranges, explanation scale, versions), SHAP background, LIME reference sample, explainer settings |
| `artifacts/examples.csv` | Held-out test records for the app's example loader |
| `experiments/cleaning_stats.json` | Split and cleaning statistics |
| `experiments/<stage>/` | CV results for every configuration, model comparison (`summary.csv`), run record, test details, baseline coefficients |
| `experiments/<stage>_no_ttl/` | TTL ablation |
| `experiments/system/` | Full two-stage evaluation |
| `experiments/explanations/<stage>/` | Explanation evaluation (30 observations), representative cases, seed stability |

---

## Deployment

```
Kaggle (training) ──► outputs.zip ──► GitHub ──► Streamlit Community Cloud (inference only)
```

- **Streamlit Community Cloud:** main file `streamlit_app.py`, Python 3.13.
- **Pinned dependencies:** `requirements.txt` was generated in the training environment, so the saved models load with the exact library versions that created them. Streamlit is pinned to 1.68.0.
- **System package:** `packages.txt` installs `libgomp1` for LightGBM.

---

## Team

Both members worked together on all parts of the project, including data preparation, modelling, explainability, the application and the report. All design decisions were made jointly.

## AI tool declaration

Claude (Anthropic) was used to help draft code and documentation. The team reviewed, ran and tested all code. Both members understand the implementation, the experimental results and the explanations.

## Dataset

## Dataset

UNSW-NB15, created at UNSW Canberra (free for academic use). As requested by the dataset authors, please cite:

1. Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
2. Moustafa, N., & Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset. *Information Security Journal: A Global Perspective*, 1–14.
3. Moustafa, N., et al. (2017). Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks. *IEEE Transactions on Big Data*.
4. Moustafa, N., et al. (2017). Big data analytics for intrusion detection system: statistical decision-making using finite Dirichlet mixture models. In *Data Analytics and Decision Support for Cybersecurity* (pp. 127–156). Springer, Cham.
5. Sarhan, M., Layeghy, S., Moustafa, N., & Portmann, M. (2020). NetFlow datasets for machine learning-based network intrusion detection systems. In *Big Data Technologies and Applications (BDTA 2020) and Wireless Internet (WiCON 2020)* (p. 117). Springer Nature.