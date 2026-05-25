import os 
import numpy as np 
import random


def rmse(y_true, y_pred) -> float:
    """Root mean squared error.

    Args:
        y_true: 真实值，1-D 数组或 Series
        y_pred: 预测值，1-D 数组或 Series

    Returns:
        RMSE，越小越好
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def set_seed(seed: int) -> None: 
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)