import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.config import ATTACK_COL, EXPERIMENTS, NORMAL, REPORTS
from src.data import load_split
from src.explain import TwoStageExplainer


def main():
    system = TwoStageExplainer()
    test = load_split("test")
    pred = system.predict_labels(test)
    true = test[ATTACK_COL].to_numpy()
    labels = [NORMAL] + system.s2.class_names
    cm = confusion_matrix(true, pred, labels=labels)
    res = {"n_test": int(len(test)), "labels": labels,
           "accuracy": accuracy_score(true, pred),
           "balanced_accuracy": balanced_accuracy_score(true, pred),
           "f1_macro": f1_score(true, pred, labels=labels, average="macro", zero_division=0),
           "f1_weighted": f1_score(true, pred, labels=labels, average="weighted", zero_division=0),
           "per_class": classification_report(true, pred, labels=labels, output_dict=True, zero_division=0),
           "confusion_matrix": cm.tolist()}
    out = EXPERIMENTS / "system"; out.mkdir(parents=True, exist_ok=True)
    (out / "system_metrics.json").write_text(json.dumps(res, indent=2, default=float))

    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Two-stage system: row-normalised confusion matrix (test set)")
    fig.colorbar(im); fig.tight_layout()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures" / "system_confusion_matrix.png", dpi=150); plt.close(fig)
    print(json.dumps({k: res[k] for k in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]}, indent=2))


if __name__ == "__main__":
    main()