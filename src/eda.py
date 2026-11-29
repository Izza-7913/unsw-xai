import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ATTACK_COL, CAT_COLS, REPORTS, TARGET, feature_lists
from src.data import load_raw, load_split


def _counts(s, n=None):
    vc = s.value_counts()
    vc = vc.head(n) if n else vc
    return {str(k): int(v) for k, v in vc.items()}


def main():
    fig_dir = REPORTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    info = {
        "raw_shape": list(raw.shape),
        "missing_values": {k: int(v) for k, v in raw.isna().sum().items() if v > 0},
        "exact_duplicate_rows_excluding_id": int(raw.drop(columns=["id"], errors="ignore").duplicated().sum()),
        "label_counts_raw": _counts(raw[TARGET]),
        "attack_cat_counts_raw": _counts(raw[ATTACK_COL].fillna("Normal").astype(str).str.strip()),
        "categorical_cardinality": {c: int(raw[c].nunique()) for c in CAT_COLS},
        "categorical_top10": {c: _counts(raw[c], 10) for c in CAT_COLS},
    }

    train = load_split("train")
    cats, nums = feature_lists(train)
    desc = train[nums].describe().T
    desc["skew"] = train[nums].skew()
    desc["zero_fraction"] = (train[nums] == 0).mean()
    desc.to_csv(REPORTS / "numeric_summary.csv")

    corr = train[nums].corr(method="spearman")
    info["highly_correlated_pairs_spearman_gt_0.9"] = [
        [a, b, round(float(corr.loc[a, b]), 3)]
        for i, a in enumerate(nums) for b in nums[i + 1:] if abs(corr.loc[a, b]) > 0.9]
    info["constant_features"] = [c for c in nums if train[c].nunique() <= 1]
    (REPORTS / "eda_summary.json").write_text(json.dumps(info, indent=2))

    fig, ax = plt.subplots(figsize=(5, 3))
    train[TARGET].map({0: "Normal", 1: "Attack"}).value_counts().plot.bar(ax=ax)
    ax.set_title("Class balance (train, after cleaning)")
    fig.tight_layout(); fig.savefig(fig_dir / "class_balance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    train[ATTACK_COL].value_counts().plot.barh(ax=ax)
    ax.set_title("Categories (train, after cleaning)")
    fig.tight_layout(); fig.savefig(fig_dir / "attack_categories.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(nums)), nums, rotation=90, fontsize=7)
    ax.set_yticks(range(len(nums)), nums, fontsize=7)
    fig.colorbar(im); ax.set_title("Spearman correlation (numeric features)")
    fig.tight_layout(); fig.savefig(fig_dir / "correlation_heatmap.png", dpi=150); plt.close(fig)

    for f in ["sttl", "ct_state_ttl", "sbytes", "smean", "dur", "sload"]:
        if f not in nums:
            continue
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for lab, name in [(0, "Normal"), (1, "Attack")]:
            ax.hist(np.log1p(train.loc[train[TARGET] == lab, f]), bins=50, alpha=0.6, label=name, density=True)
        ax.set_xlabel(f"log1p({f})"); ax.legend(); ax.set_title(f"{f} by class")
        fig.tight_layout(); fig.savefig(fig_dir / f"dist_{f}.png", dpi=150); plt.close(fig)

    print(json.dumps(info, indent=2)[:3000])


if __name__ == "__main__":
    main()