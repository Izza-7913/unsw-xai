import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# On Kaggle: UNSW_RAW_DIR=/kaggle/input. Locally the default data/raw is used.
DATA_RAW = Path(os.environ.get("UNSW_RAW_DIR", ROOT / "data" / "raw"))
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"

SEED = 42
TARGET = "label"                      # 0 = normal, 1 = attack
ATTACK_COL = "attack_cat"             # stage-2 target (never used as a feature)
NORMAL = "Normal"
META_COLS = [ATTACK_COL]
DROP_COLS = ["id", "stcpb", "dtcpb"]  # row ID + random TCP base sequence numbers
CAT_COLS = ["proto", "service", "state"]
BINARY_CLASSES = ["Normal", "Attack"]
STAGES = ["binary", "attack_type"]
TEST_SIZE = 0.2


def feature_lists(df, exclude=()):
    """Return (categorical, numeric) feature names present in df."""
    cats = [c for c in CAT_COLS if c in df.columns and c not in exclude]
    nums = [c for c in df.columns
            if c not in CAT_COLS + META_COLS + [TARGET] and c not in exclude]
    return cats, nums