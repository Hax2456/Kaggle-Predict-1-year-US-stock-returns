"""特征工程: 给原始 Datagram 加工程特征"""

import pandas as pd
import numpy as np



def add_features(df: pd.DataFrame) -> pd.DataFrame: 

    """
    当前加的特征： 
        asset_turnover = revenue_ttm / total_assets
    """
    
    df = df.copy()

    #比率特征
    df["asset_turnover"] = df["revenue_ttm"] / df["total_assets"]

    # 横街面 rank 特征
    df["price_to_sales_rank"] = (
        df.groupby("start_year")["price_to_sales"].rank(pct=True)
    )
    return df