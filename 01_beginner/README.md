# 🏠 Beginner Project — House Price Prediction

> **ML Projects Portfolio** | ShadowFox Internship

Predict median house values using the **Boston Housing Dataset** through a comprehensive regression pipeline that benchmarks 10+ models and explains predictions with SHAP values.

---

## 📋 Overview

| Property | Detail |
|---|---|
| **Dataset** | Boston Housing (via OpenML / local CSV) |
| **Task** | Regression — Predict Median Home Value (MEDV) |
| **Models** | Linear, Ridge, Lasso, KNN, SVR, MLP, RF, GBM, XGBoost, LightGBM, CatBoost |
| **Best Metric** | RMSE on 20% hold-out test set |
| **Explainability** | SHAP TreeExplainer summary plots |

---

## 🔍 Pipeline Steps

```
Raw Data ──► EDA & Profiling
         ──► Outlier Detection (z-score)
         ──► Preprocessing (Impute → Yeo-Johnson → StandardScale)
         ──► Train / Test Split (80 / 20)
         ──► Model Benchmarking (10+ regressors)
         ──► Residual Analysis
         ──► Feature Importance & SHAP Values
         ──► Save Best Model (.joblib)
```

---

## 📊 Model Results (sample)

| Model | RMSE ↓ | R² ↑ | MAE ↓ |
|---|---|---|---|
| GradientBoosting | ~2.8 | ~0.92 | ~1.9 |
| XGBoost | ~2.9 | ~0.91 | ~2.0 |
| RandomForest | ~3.1 | ~0.90 | ~2.1 |
| Ridge | ~4.5 | ~0.80 | ~3.2 |
| LinearRegression | ~4.6 | ~0.79 | ~3.3 |

> *Results vary based on environment and optional library availability.*

---

## 🚀 Usage

```bash
# Navigate to the project directory
cd 01_beginner

# Run (auto-downloads dataset from OpenML if boston.csv is missing)
python house_price_prediction.py
```

---

## 📦 Key Dependencies

```
pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, scipy
xgboost, lightgbm, catboost, shap  ← optional (gracefully skipped if missing)
```

---

## 📁 Output Files

| File | Description |
|---|---|
| `best_model_<Name>.joblib` | Serialised best-performing pipeline |
| Console plots | Heatmap, MEDV distribution, residuals, feature importances, SHAP |
