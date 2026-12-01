"""Train/tune one stage: 'binary' (Normal vs Attack) or 'attack_type' (which attack; attacks only)."""
import argparse
import json
import platform
import time
import warnings
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import (ARTIFACTS, ATTACK_COL, BINARY_CLASSES, EXPERIMENTS, SEED, TARGET,
                        feature_lists)
from src.data import load_split
from src.features import make_linear_preprocessor, make_tree_preprocessor

warnings.filterwarnings("ignore", message="X does not have valid feature names")

BLACK_BOX = ["random_forest", "xgboost", "lightgbm"]
SCORING = {
    "binary": {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
    "attack_type": {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy",
                    "f1_weighted": "f1_weighted", "accuracy": "accuracy"},
}
REFIT = {"binary": "pr_auc", "attack_type": "f1_macro"}
TRADEOFF = {
    "binary": ["cv_pr_auc_mean", "cv_f1_mean", "test_pr_auc", "test_f1", "test_recall", "test_precision"],
    "attack_type": ["cv_f1_macro_mean", "cv_balanced_accuracy_mean", "test_f1_macro",
                    "test_balanced_accuracy", "test_accuracy"],
}


def to_json(o):
    return o.item() if hasattr(o, "item") else str(o)


def versions():
    out = {"python": platform.python_version()}
    for p in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "shap", "lime", "streamlit"]:
        try:
            out[p] = version(p)
        except Exception:
            out[p] = "not installed"
    return out


def stage_data(df, stage, class_names=None):
    if stage == "binary":
        return df, df[TARGET].to_numpy(), BINARY_CLASSES
    sub = df[df[TARGET] == 1]
    class_names = class_names or sorted(sub[ATTACK_COL].unique().tolist())
    mapping = {c: i for i, c in enumerate(class_names)}
    sub = sub[sub[ATTACK_COL].isin(mapping)]
    return sub, sub[ATTACK_COL].map(mapping).to_numpy(), class_names


def model_space(cats, nums, stage):
    lin, tree = make_linear_preprocessor, make_tree_preprocessor
    lr_weight = "balanced" if stage == "binary" else None   # multiclass uses sample weights instead
    return {
        "logreg": (
            Pipeline([("prep", lin(cats, nums)),
                      ("model", LogisticRegression(max_iter=3000, class_weight=lr_weight))]),
            {"model__C": loguniform(1e-3, 1e2)},
        ),
        "random_forest": (
            Pipeline([("prep", tree(cats, nums)),
                      ("model", RandomForestClassifier(n_jobs=-1, random_state=SEED))]),
            {"model__n_estimators": randint(100, 400),
             "model__max_depth": [12, 20, 30],
             "model__min_samples_leaf": randint(1, 10),
             "model__max_features": ["sqrt", 0.3, 0.5]},
        ),
        "xgboost": (
            Pipeline([("prep", tree(cats, nums)),
                      ("model", XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED))]),
            {"model__n_estimators": randint(200, 700),
             "model__learning_rate": loguniform(0.01, 0.3),
             "model__max_depth": randint(3, 10),
             "model__min_child_weight": randint(1, 10),
             "model__subsample": uniform(0.6, 0.4),
             "model__colsample_bytree": uniform(0.6, 0.4),
             "model__reg_lambda": loguniform(1e-2, 10)},
        ),
        "lightgbm": (
            Pipeline([("prep", tree(cats, nums)),
                      ("model", LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1))]),
            {"model__n_estimators": randint(200, 700),
             "model__learning_rate": loguniform(0.01, 0.3),
             "model__num_leaves": randint(15, 127),
             "model__min_child_samples": randint(10, 100),
             "model__subsample": uniform(0.6, 0.4),
             "model__subsample_freq": [1],
             "model__colsample_bytree": uniform(0.6, 0.4),
             "model__reg_lambda": loguniform(1e-2, 10)},
        ),
    }


def evaluate(model, X, y, stage, class_names):
    if stage == "binary":
        p = model.predict_proba(X)[:, 1]
        yhat = (p >= 0.5).astype(int)
        scores = {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat),
                  "recall": recall_score(y, yhat), "f1": f1_score(y, yhat),
                  "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    else:
        yhat = model.predict(X)
        scores = {"accuracy": accuracy_score(y, yhat),
                  "balanced_accuracy": balanced_accuracy_score(y, yhat),
                  "f1_macro": f1_score(y, yhat, average="macro"),
                  "f1_weighted": f1_score(y, yhat, average="weighted")}
    labels = list(range(len(class_names)))
    details = {"class_names": class_names,
               "confusion_matrix": confusion_matrix(y, yhat, labels=labels).tolist(),
               "per_class": classification_report(y, yhat, labels=labels, target_names=class_names,
                                                  output_dict=True, zero_division=0)}
    return scores, details


def save_artifacts(final_pipe, final_name, lr_pipe, X_stage, cats, nums, stage, class_names, args):
    d = ARTIFACTS / stage
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, d / "final_model.joblib", compress=3)
    if lr_pipe is not None:
        joblib.dump(lr_pipe, d / "baseline_logreg.joblib", compress=3)

    prep = final_pipe.named_steps["prep"]
    ct = prep.named_steps["ct"]
    expl = [str(f) for f in ct.get_feature_names_out()]
    assert expl == cats + nums, "Explanation feature order mismatch"
    categories = {c: [str(v) for v in cv] for c, cv in zip(cats, ct.named_transformers_["cat"].categories_)}
    grouped = prep.named_steps["group"].transform(X_stage[cats + nums])

    stats = {}
    for c in nums:
        s = X_stage[c].astype(float)
        stats[c] = {"min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
                    "is_int": bool(np.all(np.mod(s, 1) == 0))}
    for c in cats:
        stats[c] = {"mode": str(grouped[c].mode().iloc[0])}

    model_class = type(final_pipe[-1]).__name__
    scale = "probability" if (stage == "binary" or model_class == "RandomForestClassifier") else "raw"
    meta = {"stage": stage, "model_name": final_name, "model_class": model_class,
            "class_names": class_names, "threshold": 0.5, "explain_scale": scale,
            "cat_cols": cats, "num_cols": nums, "raw_features": cats + nums,
            "explanation_features": expl, "categories": categories, "feature_stats": stats,
            "excluded_features": args.exclude, "versions": versions()}
    (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=to_json))

    size_mb = (d / "final_model.joblib").stat().st_size / 1e6
    print(f"Saved {stage} artifacts: '{final_name}', explanations on {scale} scale, model file {size_mb:.1f} MB")
    if size_mb > 95:
        print("WARNING: model file is over 95 MB and GitHub will reject it. "
              "Re-run this stage with --final lightgbm (or xgboost).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["binary", "attack_type"], required=True)
    ap.add_argument("--n-iter", type=int, default=20)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--tune-sample", type=int, default=0, help="rows used for tuning (0 = all)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=["logreg"] + BLACK_BOX)
    ap.add_argument("--no-balance", action="store_true", help="attack_type: disable balanced sample weights")
    ap.add_argument("--tag", default="main", help="artifacts are saved only when tag == main")
    ap.add_argument("--final", default=None, help="force the final model name")
    args = ap.parse_args()
    stage = args.stage

    out = EXPERIMENTS / (stage if args.tag == "main" else f"{stage}_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_split("train"), load_split("test")
    cats, nums = feature_lists(train_df, args.exclude)
    tr, y_tr, class_names = stage_data(train_df, stage)
    te, y_te, _ = stage_data(test_df, stage, class_names)
    X_tr, X_te = tr[cats + nums], te[cats + nums]
    print(f"[{stage}] train {X_tr.shape} | test {X_te.shape} | classes: {class_names}")
    print("Train class counts:", dict(zip(class_names, np.bincount(y_tr, minlength=len(class_names)).tolist())))

    balance = stage == "attack_type" and not args.no_balance

    def fit_params(y):
        return {"model__sample_weight": compute_sample_weight("balanced", y)} if balance else {}

    if args.tune_sample and len(X_tr) > args.tune_sample:
        X_tune, _, y_tune, _ = train_test_split(X_tr, y_tr, train_size=args.tune_sample,
                                                stratify=y_tr, random_state=SEED)
    else:
        X_tune, y_tune = X_tr, y_tr

    scoring, refit = SCORING[stage], REFIT[stage]
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, (pipe, dist) in model_space(cats, nums, stage).items():
        if name not in args.models:
            continue
        print(f"\n=== [{stage}] tuning {name} ===", flush=True)
        search = RandomizedSearchCV(pipe, dist, n_iter=args.n_iter, scoring=scoring, refit=refit,
                                    cv=cv, random_state=SEED, return_train_score=True, verbose=1,
                                    n_jobs=-1 if name == "logreg" else 1)
        t0 = time.time(); search.fit(X_tune, y_tune, **fit_params(y_tune)); tune_s = time.time() - t0
        pd.DataFrame(search.cv_results_).to_csv(out / f"cv_results_{name}.csv", index=False)

        t0 = time.time()
        best = clone(pipe).set_params(**search.best_params_).fit(X_tr, y_tr, **fit_params(y_tr))
        fit_s = time.time() - t0
        fitted[name] = best

        i, cvr = search.best_index_, search.cv_results_
        row = {"model": name, "best_params": json.dumps(search.best_params_, default=to_json),
               "tune_seconds": round(tune_s, 1), "refit_seconds": round(fit_s, 1)}
        for m in scoring:
            row[f"cv_{m}_mean"] = float(cvr[f"mean_test_{m}"][i])
            row[f"cv_{m}_std"] = float(cvr[f"std_test_{m}"][i])
            row[f"train_{m}_mean"] = float(cvr[f"mean_train_{m}"][i])
        scores, details = evaluate(best, X_te, y_te, stage, class_names)
        row.update({f"test_{k}": v for k, v in scores.items()})
        (out / f"test_details_{name}.json").write_text(json.dumps(details, indent=2, default=to_json))
        rows.append(row)
        print(f"CV {refit} {row[f'cv_{refit}_mean']:.4f} ± {row[f'cv_{refit}_std']:.4f} | test "
              + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()), flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    key = f"cv_{refit}_mean"
    bb = summary[summary.model.isin(BLACK_BOX)].sort_values(key, ascending=False)
    final_name = args.final or bb.iloc[0]["model"]
    record = {"stage": stage, "tag": args.tag, "args": vars(args), "class_names": class_names,
              "features": {"categorical": cats, "numeric": nums},
              "selection_rule": f"highest mean CV {refit} among black-box models (test set NOT used)",
              "balanced_sample_weights": balance, "final_model": final_name, "versions": versions()}

    if "logreg" in fitted:
        s = summary.set_index("model")
        record["tradeoff_final_minus_logreg"] = {m: float(s.loc[final_name, m] - s.loc["logreg", m])
                                                 for m in TRADEOFF[stage] if m in s.columns}
        lr = fitted["logreg"]
        names = lr.named_steps["prep"].named_steps["ct"].get_feature_names_out()
        coef = lr.named_steps["model"].coef_
        cls = ["Attack"] if coef.shape[0] == 1 else class_names
        coefs = pd.concat([pd.DataFrame({"class": c, "feature": names, "coef": coef[j]})
                           for j, c in enumerate(cls)])
        coefs.assign(abs_coef=coefs.coef.abs()).sort_values(["class", "abs_coef"], ascending=[True, False]) \
             .drop(columns="abs_coef").to_csv(out / "logreg_coefficients.csv", index=False)

    fm = fitted[final_name]
    pd.DataFrame({"feature": cats + nums, "importance": fm.named_steps["model"].feature_importances_}) \
      .sort_values("importance", ascending=False).to_csv(out / f"importances_{final_name}.csv", index=False)
    (out / "run_record.json").write_text(json.dumps(record, indent=2, default=to_json))

    cols = ["model", key, f"cv_{refit}_std"] + [c for c in summary.columns if c.startswith("test_")]
    print("\n" + summary[cols].round(4).to_string(index=False))
    print(f"\nFinal black-box model for {stage}: {final_name}")
    if args.tag == "main":
        save_artifacts(fm, final_name, fitted.get("logreg"), tr, cats, nums, stage, class_names, args)


if __name__ == "__main__":
    main()