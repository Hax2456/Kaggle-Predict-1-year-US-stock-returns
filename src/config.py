from pathlib import Path
# --- 路径 ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_CSV   = DATA_DIR / "train.csv"
TEST_CSV    = DATA_DIR / "test.csv"
SAMPLE_CSV  = DATA_DIR / "sample_submission.csv"


#列明

TARGET = "return_pct"
ID_COL = "id"

# 数值特征（建模会用的列）—— 排除 id/ticker/日期/target
NON_FEATURE_COLS = [
    "id", "ticker", "start_year",
    "period_start", "period_end",
    "return_pct",
]


# ---- 其它 ----
RANDOM_SEED = 42