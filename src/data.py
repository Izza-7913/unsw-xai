"""Load, validate and split UNSW-NB15.

- Row-by-row validity checks on the full data (no cross-row information).
- Group-aware split: identical feature vectors always land on the same side,
  so no record appears in both train and test.
- Training set: only exact repeats (same features AND same label) are removed;
  records with conflicting labels are kept.
- Test set: left exactly as in the raw data.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (ATTACK_COL, CAT_COLS, DATA_PROCESSED, DATA_RAW, DROP_COLS, EXPERIMENTS,
                        NORMAL, SEED, TARGET, feature_lists)

CATEGORY_FIXES = {"Backdoors": "Backdoor", "": NORMAL}
N_FOLDS = 5   # one fold held out as test = 20% of distinct records


def _counts(s):
    return {str(k): int(v) for k, v in s.value_counts().items()}


def load_raw():
    files = [p for p in DATA_RAW.rglob("*.csv")
             if "training-set" in p.name.lower() or "testing-set" in p.name.lower()]
    if len(files) != 2:
        raise FileNotFoundError(f"Expected the 2 UNSW-NB15 partition CSVs under {DATA_RAW}, found {files}")
    df = pd.concat([pd.read_csv(f) for f in sorted(files)], ignore_index=True)
    df.columns = df.columns.str.strip().str.lower()
    return df


def feature_key(df):
    cats, nums = feature_lists(df)
    return pd.util.hash_pandas_object(df[cats + nums], index=False).values


def basic_clean(df):
    """Row-by-row validity checks only."""
    stats = {"rows_raw": len(df)}
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df[ATTACK_COL] = (df[ATTACK_COL].fillna(NORMAL).astype(str).str.strip()
                      .replace(CATEGORY_FIXES))
    cats, nums = feature_lists(df)
    df[nums] = df[nums].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    stats["rows_with_missing_dropped"] = int(df[cats + nums + [TARGET]].isna().any(axis=1).sum())
    df = df.dropna(subset=cats + nums + [TARGET])
    df[TARGET] = df[TARGET].astype(int)
    mismatch = df[ATTACK_COL].eq(NORMAL) != df[TARGET].eq(0)
    stats["rows_label_category_mismatch_dropped"] = int(mismatch.sum())
    df = df[~mismatch].reset_index(drop=True)
    stats["rows_valid"] = len(df)
    return df, stats


def clean_train(train):
    """Training-set-only cleaning: remove exact repeats (same features AND same label).
    Records with identical features but different labels are kept."""
    stats = {"train_rows_before_cleaning": len(train)}
    train = train.assign(_key=feature_key(train))
    before = len(train)
    train = train.drop_duplicates(["_key", ATTACK_COL])
    stats["train_exact_duplicate_rows_dropped"] = int(before - len(train))
    n_cat = train.groupby("_key")[ATTACK_COL].transform("nunique")
    stats["train_rows_in_conflicting_groups_kept"] = int((n_cat > 1).sum())
    train = train.drop(columns="_key").reset_index(drop=True)
    stats["train_rows_clean"] = len(train)
    return train, stats


def load_split(name):
    return pd.read_csv(DATA_PROCESSED / f"{name}.csv",
                       dtype={c: str for c in CAT_COLS}, keep_default_na=False)


def main():
    df, stats = basic_clean(load_raw())

    groups = feature_key(df)
    stats["distinct_feature_vectors"] = int(pd.Series(groups).nunique())
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(df, df[ATTACK_COL], groups))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].reset_index(drop=True)
    stats["feature_vectors_shared_by_train_and_test"] = len(set(groups[train_idx]) & set(groups[test_idx]))
    assert stats["feature_vectors_shared_by_train_and_test"] == 0, "Train/test overlap detected"

    train, train_stats = clean_train(train)
    stats.update(train_stats)
    test_key = feature_key(test)
    stats.update(
        test_rows=len(test),
        test_duplicate_rows_kept=int(pd.Series(test_key).duplicated().sum()),
        test_rows_in_conflicting_groups_kept=int(
            (test.assign(_k=test_key).groupby("_k")[ATTACK_COL].transform("nunique") > 1).sum()),
        train_attack_cat_counts=_counts(train[ATTACK_COL]),
        test_attack_cat_counts=_counts(test[ATTACK_COL]),
    )

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    train.to_csv(DATA_PROCESSED / "train.csv", index=False)
    test.to_csv(DATA_PROCESSED / "test.csv", index=False)
    text = json.dumps(stats, indent=2)
    (DATA_PROCESSED / "cleaning_stats.json").write_text(text)
    (EXPERIMENTS / "cleaning_stats.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()