"""时间切分的 cross-validation 工具"""

from __future__ import annotations
import numpy as np 
import pandas as pd 

def make_time_folds(
        df: pd.DataFrame, 
        year_col: str = "start_year"
) -> list[tuple[np.ndarray, np.ndarray]]: 
    years = sorted(df[year_col].dropna().unique())
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, len(years)): 
        valid_year = years[i]
        train_mask = df[year_col] < valid_year
        valid_mask = df[year_col] == valid_year

        train_idx = np.where(train_mask.values)[0]
        valid_idx = np.where(valid_mask.values)[0]
        folds.append((train_idx, valid_idx))

    return folds


def describe_folds(
        df: pd.DataFrame, 
        folds: list[tuple[np.ndarray, np.ndarray]], 
        year_col: str = "start_year"
) -> pd.DataFrame: 
    rows = []
    for i, (tr,va) in enumerate(folds, 1):
        rows.append({
            "fold": i, 
            "train_n": len(tr),
            "valid_n": len(va), 
            "train_years": sorted(df.iloc[tr][year_col].dropna().unique().tolist()),
            "valid_years": sorted(df.iloc[va][year_col].dropna().unique().tolist()),
        })
    return pd.DataFrame(rows)
