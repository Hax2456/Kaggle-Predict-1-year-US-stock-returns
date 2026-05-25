"""模型训练 & 预测函数"""

import lightgbm as lgb
import numpy as np 
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler



def fit_ridge(X_train: pd.DataFrame, y_train: pd.Series, alpha: float = 1.0) -> Pipeline:
    """训练 Ridge: 缺失值填中位数 → 标准化 → Ridge 回归.

    Args:
        alpha: L2 正则强度. 越大越保守.
    """
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("ridge",   Ridge(alpha=alpha, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def predict_ridge(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """用训练好的 Ridge pipeline 预测."""
    return model.predict(X)

def fit_lgb(
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        n_estimators: int = 50, 
        learning_rate: float = 0.01, 
        max_depth: int = 4, 
        random_state: int =42,
) -> lgb.LGBMRegressor: 
    """训练一个lightGBM回归模型， 返回一个训练好的模型"""
    model = lgb.LGBMRegressor(
        n_estimators=n_estimators, 
        learning_rate=learning_rate, 
        max_depth=max_depth, 
        random_state=random_state, 
        verbose =-1,
    )
    model.fit(X_train, y_train)

    return model

def predict_lgb(model: lgb.LGBMRegressor, X: pd.DataFrame) -> np.ndarray: 
    """用训练好的模型给X打分"""
    return model.predict(X)


def fit_xgb(
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        n_estimators: int = 50, 
        learning_rate: float = 0.01, 
        max_depth: int = 4, 
        random_state: int = 42, 
) -> xgb.XGBRegressor: 
    """训练一个XGBBoost回归模型， 返回训练好的模型"""
    model = xgb.XGBRegressor(
        n_estimators = n_estimators, 
        learning_rate = learning_rate, 
        max_depth = max_depth, 
        random_state = random_state, 
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model



def predict_xgb(model: xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """用训练好的 XGBoost 模型预测."""
    return model.predict(X)