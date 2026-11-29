import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.config import ARTIFACTS, NORMAL, SEED

SCALE_TEXT = {
    "probability": "probability (0 to 1)",
    "raw": ("raw model score (log-odds / softmax margin). It is not a probability; higher means more "
            "likely. This scale is used because exact SHAP values for a multiclass boosted model are "
            "additive only on the raw scale."),
}


def _first(obj, key=1):
    if isinstance(obj, dict):
        return obj[key] if key in obj else next(iter(obj.values()))
    return obj


def _py(v):
    return v.item() if hasattr(v, "item") else v


def top_k(values, k=3):
    return [int(i) for i in np.argsort(-np.abs(np.asarray(values)), kind="stable")[:k]]


def format_value(v):
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def output_label(r):
    cls = r["target_label"]
    if r["scale"] == "probability":
        return f"P({cls} | Attack)" if r["stage"] == "attack_type" else f"P({cls})"
    return f"raw score for '{cls}'"


class StageBundle:
    """One stage's saved model + explainer artifacts. Never retrains."""

    def __init__(self, stage, art_root=ARTIFACTS):
        d = art_root / stage
        self.stage = stage
        self.pipe = joblib.load(d / "final_model.joblib")
        self.prep, self.model = self.pipe[:-1], self.pipe[-1]
        self.model_class = type(self.model).__name__
        self.meta = json.loads((d / "metadata.json").read_text())
        self.cfg = json.loads((d / "explainer_config.json").read_text())
        self.features = self.meta["explanation_features"]
        self.class_names = self.meta["class_names"]
        self.scale = self.meta["explain_scale"]
        self.threshold = self.meta.get("threshold", 0.5)
        self.cat_idx = [self.features.index(c) for c in self.meta["cat_cols"]]
        self.cat_names = {self.features.index(c): v for c, v in self.meta["categories"].items()}
        self.lime_data = np.load(d / "lime_train_sample.npy")
        self.background = np.load(d / "shap_background.npy")
        self.num_samples = self.cfg["lime"]["num_samples"]
        self.shap_explainer = self._make_shap()

    def _make_shap(self):
        kw = dict(data=self.background, feature_perturbation="interventional")
        if self.model_class in ("XGBClassifier", "LGBMClassifier") and self.scale == "probability":
            kw["model_output"] = "probability"
        return shap.TreeExplainer(self.model, **kw)   # RF: probabilities; boosted multiclass: raw scores

    def encode(self, raw_df):
        df = raw_df[self.meta["raw_features"]].copy()
        for c in self.meta["cat_cols"]:
            df[c] = df[c].astype(str)
        for c in self.meta["num_cols"]:
            df[c] = pd.to_numeric(df[c])
        return np.asarray(self.prep.transform(df), dtype=float)

    def proba(self, Z):
        return self.model.predict_proba(np.asarray(Z, dtype=float))

    def output(self, Z, k):
        """The exact scalar output that BOTH LIME and SHAP explain for class k."""
        Z = np.asarray(Z, dtype=float)
        if self.scale == "probability":
            return self.model.predict_proba(Z)[:, k]
        if self.model_class == "XGBClassifier":
            return np.asarray(self.model.predict(Z, output_margin=True))[:, k]
        if self.model_class == "LGBMClassifier":
            return np.asarray(self.model.predict(Z, raw_score=True))[:, k]
        raise ValueError(f"No raw-score output for {self.model_class}")

    def default_target(self, z):
        return 1 if self.stage == "binary" else int(np.argmax(self.proba(z)[0]))

    def shap_explain(self, z, k):
        sv = self.shap_explainer.shap_values(z)
        ev = self.shap_explainer.expected_value
        if isinstance(sv, list):
            sv, ev = sv[k], np.atleast_1d(ev)[k]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., k]
        ev = np.atleast_1d(ev)
        ev = float(ev[k] if ev.size > 1 else ev[0])
        return sv[0], ev

    def lime(self, z, k, seed=SEED, num_samples=None):
        # fresh explainer per call -> the same seed always gives the same explanation
        explainer = LimeTabularExplainer(
            self.lime_data, mode="regression", feature_names=self.features,
            categorical_features=self.cat_idx, categorical_names=self.cat_names,
            discretize_continuous=True, random_state=seed)
        exp = explainer.explain_instance(np.ravel(z), lambda Z: self.output(Z, k),
                                         num_features=len(self.features),
                                         num_samples=num_samples or self.num_samples)
        pairs = exp.as_map()[1]
        weights = np.zeros(len(self.features))
        for i, w in pairs:
            weights[i] = w
        rules = {int(i): desc for (i, _), (desc, _) in zip(pairs, exp.as_list())}
        return {"weights": weights, "rules": rules,
                "r2": float(_first(exp.score)),
                "surrogate_pred": float(np.ravel(_first(exp.local_pred))[0]),
                "model_pred": float(exp.predicted_value),
                "intercept": float(_first(exp.intercept))}

    def explain(self, raw_df, target=None, seed=SEED, num_samples=None):
        z = self.encode(raw_df)
        probs = self.proba(z)[0]
        k = self.default_target(z) if target is None else int(target)
        out_val = float(self.output(z, k)[0])

        sv, base = self.shap_explain(z, k)
        recon = base + float(sv.sum())
        li = self.lime(z, k, seed, num_samples)

        tl, ts = top_k(li["weights"]), top_k(sv)
        shared = [i for i in ts if i in tl]
        detail = [{"feature": self.features[i], "lime_weight": float(li["weights"][i]),
                   "shap_value": float(sv[i]),
                   "same_direction": bool(np.sign(li["weights"][i]) == np.sign(sv[i]))} for i in shared]
        pred_index = int(probs[1] >= self.threshold) if self.stage == "binary" else int(np.argmax(probs))
        row = raw_df.iloc[0]
        return {
            "stage": self.stage, "features": self.features, "class_names": self.class_names,
            "probs": [float(p) for p in probs], "pred_index": pred_index,
            "pred_label": self.class_names[pred_index], "target_index": k,
            "target_label": self.class_names[k], "scale": self.scale, "threshold": self.threshold,
            "raw_values": {f: _py(row[f]) for f in self.features},
            "shap": {"values": sv, "base": base, "recon": recon, "model_output": out_val,
                     "abs_error": abs(recon - out_val)},
            "lime": li,
            "agreement": {
                "top3_lime": [self.features[i] for i in tl],
                "top3_shap": [self.features[i] for i in ts],
                "shared": [self.features[i] for i in shared],
                "top3_agreement": len(shared) / 3,
                "direction_agreement": float(np.mean([d["same_direction"] for d in detail])) if detail else float("nan"),
                "detail": detail},
        }


class TwoStageExplainer:
    def __init__(self, art_root=ARTIFACTS):
        self.s1 = StageBundle("binary", art_root)
        self.s2 = StageBundle("attack_type", art_root)
        assert self.s1.meta["raw_features"] == self.s2.meta["raw_features"], "Stages use different features"
        self.meta = self.s1.meta

    def predict_labels(self, raw_df):
        p = self.s1.proba(self.s1.encode(raw_df))[:, 1]
        types = np.asarray(self.s2.class_names)[self.s2.proba(self.s2.encode(raw_df)).argmax(axis=1)]
        return np.where(p >= self.s1.threshold, types, NORMAL)

    def explain(self, raw_df, seed=SEED, target2=None, force_stage2=False, num_samples=None):
        r1 = self.s1.explain(raw_df, seed=seed, num_samples=num_samples)
        is_attack = r1["pred_index"] == 1
        r2 = (self.s2.explain(raw_df, target=target2, seed=seed, num_samples=num_samples)
              if is_attack or force_stage2 else None)
        p = r1["probs"][1]
        q = self.s2.proba(self.s2.encode(raw_df))[0]
        type_probs = dict(zip(self.s2.class_names, map(float, q)))
        combined = {NORMAL: 1 - p, **{c: p * v for c, v in type_probs.items()}}
        final = self.s2.class_names[int(np.argmax(q))] if is_attack else NORMAL
        return {"stage1": r1, "stage2": r2, "type_probs": type_probs,
                "combined": combined, "final_label": final}


def plot_contributions(values, labels, title, xlabel, k=10):
    values = np.asarray(values)
    idx = top_k(values, k)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(idx) + 1.2))
    ax.barh([labels[i] for i in idx], values[idx],
            color=["#c0392b" if values[i] > 0 else "#2471a3" for i in idx])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(title); ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


def _drivers(r, desc, up, down, k=3):
    sv = r["shap"]["values"]
    lines = []
    for i in top_k(sv, k):
        f = r["features"][i]
        lines.append(f"- {desc.get(f, f)} (`{f}` = {format_value(r['raw_values'][f])}) "
                     f"{up if sv[i] > 0 else down}.")
    return lines


def _reliability(r):
    out = ["A second method (LIME) points to largely the same details, which makes this explanation more trustworthy."
           if r["agreement"]["top3_agreement"] >= 2 / 3 else
           "A second method (LIME) highlights different details, so treat this explanation with caution."]
    if r["lime"]["r2"] < 0.5:
        out.append("LIME's simple approximation fits poorly here, so its view is less reliable.")
    return out


def plain_language(res, desc, attack_desc):
    r1, r2 = res["stage1"], res["stage2"]
    p = r1["probs"][1]
    conf = max(p, 1 - p)
    certainty = "very confident" if conf >= 0.95 else "fairly confident" if conf >= 0.75 else "not very sure"
    verdict = "an **attack**" if r1["pred_index"] == 1 else "**normal traffic**"
    out = ["**Step 1: Is it an attack?**",
           f"The model classifies this connection as {verdict}, with an estimated attack probability of "
           f"**{p:.1%}**. It is {certainty} about this.", "",
           "The details that influenced this decision most (according to SHAP):"]
    out += _drivers(r1, desc, "pushed towards **attack**", "pushed towards **normal**")
    out += [""] + _reliability(r1)
    if r2:
        top = int(np.argmax(r2["probs"]))
        top_name, q = r2["class_names"][top], r2["probs"][top]
        intro = "Given that it looks like an attack" if r1["pred_index"] == 1 else "If this were an attack"
        out += ["", "**Step 2: What kind of attack?**",
                f"{intro}, the most likely type is **{top_name}** ({q:.0%} of the attack-type probability). "
                f"*{top_name}*: {attack_desc.get(top_name, '')}"]
        tgt = r2["target_label"]
        if tgt != top_name:
            out.append(f"(You chose to explain **{tgt}** rather than the predicted type.)")
        out += ["", f"The details that influenced the score for **{tgt}** most (according to SHAP):"]
        out += _drivers(r2, desc, f"made **{tgt}** more likely", f"made **{tgt}** less likely")
        out += [""] + _reliability(r2)
    return "\n".join(out)