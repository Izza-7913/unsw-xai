import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Maps categories rarer than min_frac (learned on the fit data only) to 'other'."""

    def __init__(self, cols, min_frac=0.005, other="other"):
        self.cols = cols
        self.min_frac = min_frac
        self.other = other

    def fit(self, X, y=None):
        self.keep_ = {}
        for c in self.cols:
            freq = X[c].astype(str).value_counts(normalize=True)
            self.keep_[c] = sorted(freq[freq >= self.min_frac].index.tolist())
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            s = X[c].astype(str)
            X[c] = s.where(s.isin(self.keep_[c]), self.other)
        return X


def log1p_clip(X):
    return np.log1p(np.clip(X, 0, None))


def make_linear_preprocessor(cats, nums):
    """Logistic regression: log-transform skewed numerics, scale, one-hot categoricals."""
    ct = ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ])
    return Pipeline([("group", RareCategoryGrouper(cats)), ("ct", ct)])


def make_tree_preprocessor(cats, nums):
    """Tree models: integer-code categoricals, pass numerics through.
    Output columns = cats + nums = one column per ORIGINAL feature (the explanation space)."""
    ct = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
        ("num", "passthrough", nums),
    ], verbose_feature_names_out=False)
    return Pipeline([("group", RareCategoryGrouper(cats)), ("ct", ct)])