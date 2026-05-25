"""Step 1: 朴素 baseline : 常熟预测、sector均值、等"""

import numpy as np 
import pandas as pd
from src.config import TARGET

def predict_constant(value:float , n_rows:int) -> np.ndarray: 
    """对所有行预测一个常数"""
    return np.full(n_rows, value, dtype=float)





def fit_sector_mean(df_train: pd.DataFrame, target: str = TARGET) -> pd.Series:
    """学习每个sector的均值， 返回sector_code -> mean的serires"""
    return df_train.groupby("sector_code")[target].mean()



def predict_sector_mean(df_predict: pd.DataFrame, sector_mean_map: pd.Series, fallback: float =0.0) -> np.ndarray: 

    """用学到的 sector 均值给 df_predict 打分。"""
    pred = df_predict["sector_code"].map(sector_mean_map)
    return pred.fillna(fallback).to_numpy()