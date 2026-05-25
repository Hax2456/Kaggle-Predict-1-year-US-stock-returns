# 项目复盘 — 美股 1 年收益预测 (Kaggle)

> **最终结果**: Public LB #89 / Score = **15316.15**
> **学习目标**: ✅ 完整走完 ML pipeline (EDA → Baseline → 调参 → 集成 → 后处理 → 提交)

---

## TL;DR

第一次做 Kaggle 的 ML 小白项目。**目标不是争夺名次, 是体验完整数据科学流程**。

### 最终成绩

```
Public Leaderboard:  #89
Public Score (RMSE): 15316.15
榜首 Score:          10422.88
Gap to 榜首:         4894 分
```

### 学习收获 (远比排名重要)

- 完整经历了一个 ML 项目从 0 到 1
- 学会 pandas / numpy / sklearn / lightgbm / xgboost
- 学会项目结构化 (src/ + notebook 分离)
- 学会用 Git / VSCode / Jupyter 工作流
- 学会**诚实面对失败实验**——大部分尝试不会有效

---

## 项目目标 & 数据

- **评分**: RMSE on `return_pct` (预测美股 1 年 forward return)
- **数据**:
  - `data/train.csv`: 23,070 行 (2019-2022), 真实 ticker (AAPL, NVDA...)
  - `data/test.csv`: 8,520 行 (2024), **匿名 ticker** (stock_0820, stock_0238...)
  - 39 财务特征 (PE、市值、ROA、毛利率等), 1 个 target
- **关键 quirks**:
  - test ticker 完全匿名, 和 train 零重合 → 不能用 ticker 历史
  - test 无 `period_start/end`, 只有 `start_year=2024`
  - test 缺失率系统性比 train 高 5-10pp
  - target `return_pct` 极度重尾: std=138.65, max=+10571%, skew=38

---

## 项目结构

```
predict-1-year-us-stock-returns-from-fundamentals/
├── data/                     原始 CSV
├── outputs/
│   └── submission.csv       生成的提交文件
├── src/
│   ├── __init__.py
│   ├── config.py            路径、列名、随机种子等常量
│   ├── utils.py             rmse(), set_seed()
│   ├── data.py              load_train(), load_test(), get_feature_columns()
│   ├── baselines.py         predict_constant(), fit_sector_mean()
│   ├── models.py            fit_lgb / xgb / ridge + predict_xxx
│   ├── features.py          add_features (asset_turnover + PS_rank, 未使用)
│   ├── validation.py        time-based CV (Step 2 简化后未用)
│   └── evaluation.py        oracle + summarize (Step 2 简化后未用)
├── stocks.ipynb             主 notebook
├── requirements.txt
└── LOG.md                   本文件
```

---

## 完整实验记录 (fake_valid = 2022)

```
方案                                          fake_valid RMSE   Public LB
─────────────────────────────────────────────────────────────────────────
[Baseline]
全预测均值 (B1)                                  65.39             —
全预测中位数 (B2)                                65.35             —
sector 均值 (B3)                                 65.25             —
sector 均值 仅 2021 (B4)                         70.02             —
Oracle 下界 (穷举最佳常数)                       64.77             —

[Step 3 - LightGBM]
LGBM 默认 (n=200, lr=0.05)                       72.13             — (过拟合)
LGBM (n=10, lr=0.05)                             63.78             —
LGBM (n=50, lr=0.01) ★                           63.82             —

[Step 4 - 特征工程, 在树模型上几乎无效]
+ asset_turnover                                 63.86             —
+ price_to_sales_rank (within year)              64.07             —

[Step 5 - Target Clipping]
clip [0.1%, 99.9%]                               63.72             —
clip [0.5%, 99.5%] ★★ 最佳                       63.67             —
clip [1.0%, 99.0%]                               63.74             —
clip [2.0%, 98.0%]                               64.05             —
clip [5.0%, 95.0%]                               64.42             —

[Step 6 - 多模型]
XGBoost (同 config, clip)                        63.58             —
LGB + XGB 50/50 加权 (扫 11 个比例都没改善)      63.62             —
Ridge alpha=1, StandardScaler                    95.72             — (特征 outlier 毁掉 scaler)
Ridge alpha=10000, StandardScaler                65.64             — (退化成预测均值)
Ridge RobustScaler                               1438              — (除以 IQR≈0 矩阵爆炸)

[Step 8 - Shrinkage]
扫 30 个 (anchor, alpha) 组合                    ≥63.58             — (全部 α=1.0 最佳, 即不收缩)

[Step 9 - 最终提交]
XGBoost + clip [0.5%, 99.5%]  ★★★               63.58             15316.15  ← BEST
XGBoost 不 clip                                  ?                 15825.35
Huber XGB + LGB + Bagging × 5 seed (我的"deep think")  ?           15675.82
```

---

## 提交时间线 (3 次)

| # | 改动 | Public Score | 评价 |
|---|---|---|---|
| 1 | XGB + clip [0.5%, 99.5%] (基础版) | **15316.15** | ★ 最佳 |
| 2 | 同上, 但去掉 target clip | 15825.35 | clip 是对的 |
| 3 | + Huber 损失 + Bagging + LGB&XGB 集成 | 15675.82 | 集成多重改动反而变差 |

**核心教训**: **fake_valid 上的最优配置可能不是 test 上的最优配置, 但简单的 + clip 始终是最稳的**。

---

## 完整 bug + 解决方案 (按时间顺序)

### 1. Pylance notebook 无限 Loading
- **症状**: 输 `pd.` 等几秒, 一直 Loading
- **解决**: `Cmd+Shift+P` → `Python: Select Interpreter` → 选 kaggle env, 然后 Reload Window

### 2. `rmse` 函数缺 return
- **症状**: `TypeError: NoneType.__format__`
- **解决**: 加上 `return float(np.sqrt(...))`

### 3. `rmse` 参数名拼错 `t_pred`
- **症状**: `UnboundLocalError: y_pred`
- **解决**: 把签名里的 `t_pred` 改回 `y_pred`

### 4. `predict_sector_mean` 返回 NaN
- **症状**: `B3 RMSE = nan`
- **原因**: fake_valid 有 34 行 sector_code 是 NaN
- **解决**: 加 fallback 参数; 后来重构为 fit-time 计算 fallback

### 5. CV 框架太复杂, 看不懂
- **解决**: 简化为单一切分 fake_train/fake_valid, 推迟时间 CV

### 6. `pip install lightbgm` 打错字 (b/g 颠倒)
- **解决**: `pip install lightgbm` (L-G-B-M 顺序)

### 7. `LightGBMError: scikit-learn is required`
- **原因**: LGBMRegressor 是 sklearn 兼容接口
- **解决**: `pip install scikit-learn`

### 8. for 循环 `best_n` 未定义
- **原因**: 嵌套循环初始化变量没在外层 for 开头
- **解决**: 改为 `min(results, key=lambda r: r[2])` 风格

### 9. autoreload 多次失效 (新增函数没识别)
- **解决**: 改 src/ 里的代码 → 重启 kernel + Run All

### 10. `df.group(...)` 写成 group 而非 groupby
- **解决**: pandas 没有 group 方法, 必须 `groupby`

### 11. LGBM 默认 `n_estimators=200, lr=0.05` 严重过拟合
- **症状**: 第一次跑 RMSE=72, 比 baseline 还差
- **解决**: 扫 grid, 锁定 `n=50, lr=0.01`

### 12. `fit_xgb` 函数名 `fit_xbg` (b/g 颠倒)
- **症状**: `ImportError: cannot import name 'fit_xgb'`
- **解决**: 改回 `fit_xgb`

### 13. `fit_ridge` 重复定义 + 第二份缺逗号
- **症状**: `'tuple' object is not callable`
- **原因**: Pipeline list 里两个 tuple 间缺逗号 → Python 拼成调用
- **解决**: 删掉重复定义

### 14. `RobustScaler` 后 Ridge 出 `LinAlgWarning: ill-conditioned matrix`
- **原因**: 高缺失列 (93% 缺失的 dividends_paid_ttm) 在 imputer + RobustScaler 后 IQR 接近 0, 除以 0 让矩阵奇异
- **解决**: 放弃 Ridge

### 15. 公榜分数 240 倍于 fake_valid
- **原因**: 2024 test 的 outliers 比 2022 更狂野, 单一切分 CV 不足以预测真实泛化
- **教训**: 未来用 multi-fold time CV (purged walk-forward)

---

## 关键 Insight (每条都是踩坑总结出来的)

### 数据相关

1. **target 极度重尾时, 1 行样本能贡献 25% 的总 MSE** (MARA +10571% 一行贡献 4827 MSE, 总 MSE 是 19224)
2. **年份效应远大于 sector 效应** — 不同年份的 mean 差几十倍, sector 之间只差几倍
3. **匿名 ticker 切断了一些常用技巧** (ticker 历史 mean, 外部价格数据)
4. **缺失率 > 60% 的列**, 模型基本忽略 (尝试用它们反而引入噪音)

### 模型相关

5. **LightGBM 默认参数在金融数据上常常严重过拟合** — n=200 给 RMSE 72, n=50 给 63.8
6. **学习率 ↓ + n_estimators ↑ 大致守恒** — lr=0.05 配 n=10, lr=0.01 配 n=50, RMSE 接近
7. **XGB 和 LGB 高度相关, 集成几乎没用** — 它们是同一种思路的两个实现
8. **Ridge 在 outlier-heavy + 高缺失数据上几乎不可用** — StandardScaler 被 outliers 毁, RobustScaler 被零方差列毁
9. **特征工程 (ratio / log / rank) 在树模型上几乎无效** — 树自己能学到这些等价信息

### 实验流程相关

10. **失败的 90% 实验也是知识** — 知道"什么没用"和知道"什么有用"同样重要
11. **fake_valid 单一切分不可靠** — 2022 上的最优配置, 在 2024 上未必最优 (我们的 240x gap)
12. **简单 + 经验过的 > 多重叠加新技术** — 我推荐的 Huber+Bagging+集成 反而比基础 XGB+clip 差
13. **每次提交只改一个变量** — 改一堆东西混在一起, 不知道哪个起作用

### 工程相关

14. **`src/ + notebook` 结构** — notebook 探索 + src/ 模块化, 比一切堆 notebook 强 10 倍
15. **autoreload 不可靠** — 改 src/ 必须重启 kernel + Run All
16. **配置抽离 (config.py)** — 路径、列名、超参数常量化, 改一处全项目跟着改
17. **fit / predict 分开** — 强制纪律, 防数据泄漏

---

## 复盘: 我做对了什么 / 我做错了什么

### 做对了

- ✅ 完整的 EDA, 提早发现年份效应巨大
- ✅ 朴素 baseline 先做, 锚定 RMSE 上限
- ✅ Step 5 的 target clipping 是真正的胜利 (改善 0.146 分 fake_valid, 在 test 上也是最佳)
- ✅ XGBoost 选对了 (比 LGB 略好)
- ✅ 项目结构化 (src/ + notebook), LOG.md, requirements.txt

### 做错了

- ❌ 单一切分 CV (fake_valid=2022) 高估了模型的 test 泛化
  - **应该**: 至少 walk-forward 3 folds
- ❌ 花太多时间在 Ridge 上 (15 行 bug + 2 次 scaler 实验)
  - **应该**: 早早放弃, 接受树模型集成不会大幅改善
- ❌ 最后一次提交把多个改动叠加 (Huber + Bagging + LGB&XGB)
  - **应该**: 单独验证每个改动, 一次只改一处
- ❌ 没对 test 数据做单独的诊断 (比如先提交一个"预测均值"看 baseline 在 LB 上是多少)
  - **应该**: 知道 LB 上的 "predict mean" RMSE 后再制定策略

---

## 如果时间倒流, 我会怎么做

### 0-30 分钟 (EDA, 不变)

走完整 EDA, 看 target, 看年份, 看 sector, 看 missing

### 30-90 分钟 (CV 框架, **变**)

**不简化 CV**! 一次写好 walk-forward 3 folds:
- Fold 1: train=2019, valid=2020
- Fold 2: train=2019-2020, valid=2021
- Fold 3: train=2019-2021, valid=2022

报 3 个 RMSE + mean(fold_2, fold_3) 作为主指标 — 一开始就建立稳健评估口径。

### 90-180 分钟 (LightGBM, 不变)

扫 (n, lr) 网格, 锁定配置

### 180-240 分钟 (Target Clip, 加强)

扫 clip 阈值, **同时在 3 folds 上看一致性** — 如果某个 clip 在 fold_3 (2022, 最像 test) 最佳, 锁定它

### 240-300 分钟 (提交)

**先交一个最简单的 predict-mean 基线**, 看 LB 上的 baseline RMSE 是多少, 校准期望

**然后**交主要模型 (XGB + clip), 看相对 baseline 的改善

### 300+ 分钟 (后处理 / 调优, **慎重**)

每次只改一个东西, 都用 3 folds + LB 双重验证再决定要不要保留

---

## 接下来 (如果回来续做)

| 优先级 | 改动 | 期望 |
|---|---|---|
| ⭐⭐⭐ | 用 multi-fold walk-forward CV 重新评估所有方案 | 找到真正稳健的配置 |
| ⭐⭐⭐ | 尝试 log 变换 target (`y → sign×log(1+|y|)`) | 处理重尾 |
| ⭐⭐ | 单独 Bagging XGB (不混 LGB, 不用 Huber) | 隔离 bagging 的真实效果 |
| ⭐⭐ | 探索 sector-specific 模型 | sector 8 (能源) 在 2024 是否异常 |
| ⭐ | 重新探索 cross-sectional rank 特征 (这次在 test 上验证) | 之前在 fake_valid 上没效, test 上可能不同 |
| ⭐ | 尝试 quantile regression (predict median, 然后看 RMSE) | 不同损失函数 |

---

## 一些"软"反思

### 关于 Kaggle

- 排名挤在一起的比赛 (Public LB 都在 15000-16000) 通常代表**signal 真的很弱**, 多数提升靠"少犯错"
- **第一次提交后才能真正知道差距**, 之前所有的 fake_valid 信心都是估计
- **每天提交次数有限是好事** — 强迫你思考, 不让你乱试

### 关于"小白"做 Kaggle 的目标

- **不是为了拿名次**, 是为了**走完整流程**
- 学习曲线: pandas → sklearn → LightGBM → 集成 → 提交 → 公榜分析
- 这个项目完整覆盖了上面所有, 已经是非常好的起点

### 关于和 AI (我) 配对编程

- **诚实地给反馈** ("看不懂") 比硬撑有用 — 帮我调整节奏
- **AI 也会犯错** (我推荐的 deep think 实际更差) — 用真实数据 (LB 分数) 校准建议, 别盲信
- **保留失败实验的代码** — 它们是知识, 不是垃圾

---

*项目状态: 已完成 (2026-05-25)*
*最终 Public LB: #89 / RMSE 15316.15*
