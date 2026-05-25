"""数据加载： 把train / test 读成干净的 DataFrame"""

import pandas as pd

from src.config import TRAIN_CSV, TEST_CSV, NON_FEATURE_COLS

def load_train() -> pd.DataFrame: 
    return pd.read_csv(TRAIN_CSV)

def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV)


def get_feature_columns(df: pd.DataFrame) -> list[str]: 
    return [c for c in df.columns if c not in NON_FEATURE_COLS]