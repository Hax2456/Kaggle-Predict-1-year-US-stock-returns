# Predict 1-Year US Stock Returns from Fundamentals

Kaggle competition — predict 1-year forward stock returns for ~2,000 US-listed companies using **only SEC fundamental features** (PE, market cap, ROA, margins, growth, etc.). Evaluation: **RMSE**.

## Final Result

| Metric | Value |
|---|---|
| **Public Leaderboard** | #89 |
| **Public Score (RMSE)** | 15316.15 |
| Best fake_valid (2022) RMSE | 63.58 (XGBoost + target clip) |

The complete project journal with every experiment, bug, and lesson is in **[LOG.md](LOG.md)**.

## Approach

```
Data (39 features) → LightGBM/XGBoost tuned → Target clip [0.5%, 99.5%] → Submission
```

Key findings (see LOG.md for details):
- Year-effect dominates (2020 mean=+74%, 2021 mean=-10%) — naive baselines limited
- LightGBM default `n_estimators=200` severely overfits on noisy financial data
- Target clipping at [0.5%, 99.5%] beats no-clip on both validation and Public LB
- XGBoost (63.58) slightly outperforms LightGBM (63.67); ensemble didn't help (highly correlated)
- Ridge unusable on this data (outliers destroy StandardScaler, near-zero variance breaks RobustScaler)

## Setup

```bash
pip install -r requirements.txt
```

Download competition data into `data/` (gitignored; get from Kaggle competition page).

Open `stocks.ipynb` in VSCode with the Python + Jupyter extensions. Select interpreter from your conda env.

## Repo Structure

```
├── data/                     Kaggle CSVs (gitignored)
├── outputs/
│   └── submission.csv       Final Kaggle submission
├── src/
│   ├── config.py            paths, column names, constants
│   ├── utils.py             rmse, set_seed
│   ├── data.py              load_train, load_test, get_feature_columns
│   ├── baselines.py         sector mean baseline
│   ├── models.py            fit/predict for LightGBM, XGBoost, Ridge
│   ├── features.py          add_features (experimental, didn't help)
│   └── validation.py        time-based CV (set up but unused)
├── stocks.ipynb             Main notebook (EDA → modeling → submission)
├── requirements.txt
├── LOG.md                   Full project journal
└── README.md
```

## Lessons Learned

This was a first ML project, focused on going through the full pipeline (not optimizing rank). Top takeaways:

1. **Year-regime CV matters**: single-fold validation (2022 only) underestimated test difficulty by 240x
2. **Simpler is often better**: my "deep think" combo (Huber + Bagging + ensemble) scored worse than basic XGBoost+clip
3. **Failed experiments are knowledge**: Ridge, feature engineering, shrinkage all failed but taught me how/why each technique works (or doesn't)
4. **Honest journaling > polished readme**: LOG.md captures the real story including bugs and dead ends

## Future Work

If revisited, I would:
- Implement proper walk-forward CV (train=2019, valid=2020; train=2019-2020, valid=2021; etc.)
- Try log-transformation of the target to handle the extreme tail
- Train one model per sector
- Submit a "predict mean" baseline first to calibrate Public LB expectations
