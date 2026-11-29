import json

import joblib
import numpy as np

from src.config import ARTIFACTS, ATTACK_COL, SEED, STAGES, TARGET
from src.data import load_split

LIME_SAMPLE, SHAP_BACKGROUND, LIME_NUM_SAMPLES, EXAMPLES_PER_CATEGORY = 5000, 200, 5000, 40


def main():
    train, test = load_split("train"), load_split("test")
    for stage in STAGES:
        d = ARTIFACTS / stage
        if not (d / "final_model.joblib").exists():
            print(f"[{stage}] no trained model found, skipping")
            continue
        pipe = joblib.load(d / "final_model.joblib")
        meta = json.loads((d / "metadata.json").read_text())
        prep = pipe[:-1]
        pool = train if stage == "binary" else train[train[TARGET] == 1]   # data each model was trained on
        X = pool[meta["raw_features"]]
        lime_rows = X.sample(n=min(LIME_SAMPLE, len(X)), random_state=SEED)
        bg_rows = X.sample(n=min(SHAP_BACKGROUND, len(X)), random_state=SEED + 1)
        np.save(d / "lime_train_sample.npy", np.asarray(prep.transform(lime_rows), dtype=float))
        np.save(d / "shap_background.npy", np.asarray(prep.transform(bg_rows), dtype=float))
        cfg = {"lime": {"mode": "regression on the explained model output", "num_samples": LIME_NUM_SAMPLES,
                        "training_sample_size": len(lime_rows), "discretize_continuous": True,
                        "discretizer": "quartile", "kernel_width": "LIME default (0.75 * sqrt(n_features))"},
               "shap": {"explainer": "TreeExplainer", "feature_perturbation": "interventional",
                        "background_size": len(bg_rows), "output_scale": meta["explain_scale"]}}
        (d / "explainer_config.json").write_text(json.dumps(cfg, indent=2))
        print(f"[{stage}] saved explainer artifacts ({meta['explain_scale']} scale)")

    raw = json.loads((ARTIFACTS / "binary" / "metadata.json").read_text())["raw_features"]
    examples = test.sample(frac=1, random_state=SEED).groupby(ATTACK_COL).head(EXAMPLES_PER_CATEGORY)
    examples[raw + [TARGET, ATTACK_COL]].to_csv(ARTIFACTS / "examples.csv", index=False)
    print(f"Saved {len(examples)} app examples (up to {EXAMPLES_PER_CATEGORY} per category)")


if __name__ == "__main__":
    main()