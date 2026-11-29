import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (ATTACK_COL, CAT_COLS, DATA_PROCESSED, DATA_RAW, DROP_COLS, EXPERIMENTS,
                        NORMAL, SEED, TARGET, TEST_SIZE, feature_lists)

CATEGORY_FIXES = {"Backdoors": "Backdoor", "": NORMAL}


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


def clean(df):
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

    # label and attack_cat must agree (Normal <-> 0)
    mismatch = df[ATTACK_COL].eq(NORMAL) != df[TARGET].eq(0)
    stats["rows_label_category_mismatch_dropped"] = int(mismatch.sum())
    df = df[~mismatch]

    # Identical feature vectors: drop those with conflicting categories, keep one copy of the rest.
    # Done BEFORE splitting so the same record cannot appear in both train and test.
    feats = cats + nums
    df = df.assign(_key=pd.util.hash_pandas_object(df[feats], index=False).values)
    n_cat = df.groupby("_key")[ATTACK_COL].transform("nunique")
    stats["rows_with_conflicting_categories_dropped"] = int((n_cat > 1).sum())
    df = df[n_cat == 1]
    before = len(df)
    df = df.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    stats["duplicate_rows_dropped"] = int(before - len(df))
    stats["rows_clean"] = len(df)
    stats["label_counts_clean"] = _counts(df[TARGET])
    stats["attack_cat_counts_clean"] = _counts(df[ATTACK_COL])
    return df, stats


def load_split(name):
    return pd.read_csv(DATA_PROCESSED / f"{name}.csv",
                       dtype={c: str for c in CAT_COLS}, keep_default_na=False)


def main():
    df, stats = clean(load_raw())
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[ATTACK_COL],
                                   random_state=SEED)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    train.to_csv(DATA_PROCESSED / "train.csv", index=False)
    test.to_csv(DATA_PROCESSED / "test.csv", index=False)
    stats.update(train_rows=len(train), test_rows=len(test),
                 test_attack_cat_counts=_counts(test[ATTACK_COL]))
    text = json.dumps(stats, indent=2)
    (DATA_PROCESSED / "cleaning_stats.json").write_text(text)
    (EXPERIMENTS / "cleaning_stats.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()