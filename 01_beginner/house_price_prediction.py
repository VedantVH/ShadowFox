"""
house_price_prediction.py
=========================
Beginner ML Project — Boston House Price Prediction
ShadowFox Internship | ML Projects Portfolio

This script implements an end-to-end regression pipeline to predict median
house values (MEDV) using the Boston Housing dataset. It covers:
    - Data loading & exploratory data analysis (EDA)
    - Outlier detection via z-score
    - Preprocessing with imputation, power transforms, and scaling
    - Benchmarking multiple regression algorithms
    - Residual analysis of the best model
    - Feature importance & SHAP value visualisation
    - Persisting the best model with joblib

Usage
-----
    python house_price_prediction.py

Requirements
------------
    pip install pandas numpy matplotlib seaborn scikit-learn joblib
    pip install xgboost lightgbm catboost shap  # optional boosting + SHAP
"""

from __future__ import annotations

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Optional heavy dependencies — gracefully degraded if not installed
# ---------------------------------------------------------------------------
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import catboost as cb
    CB_AVAILABLE = True
except ImportError:
    CB_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_dataset(csv_path: str = "boston.csv") -> pd.DataFrame:
    """Load the Boston Housing dataset.

    Tries a local CSV first; falls back to fetching from OpenML.

    Parameters
    ----------
    csv_path : str
        Path to a local CSV file containing the dataset.

    Returns
    -------
    pd.DataFrame
        The loaded dataset with the target column named ``MEDV``.
    """
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"[INFO] Loaded dataset from '{csv_path}'. Shape: {df.shape}")
    else:
        from sklearn.datasets import fetch_openml
        boston = fetch_openml(name="boston", version=1, as_frame=True)
        df = boston.frame.copy()
        if "MEDV" not in df.columns and "target" in df.columns:
            df.rename(columns={"target": "MEDV"}, inplace=True)
        print(f"[INFO] Fetched Boston dataset from OpenML. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame) -> None:
    """Print summary statistics and display exploratory visualisations.

    Parameters
    ----------
    df : pd.DataFrame
        The raw dataset.
    """
    print("\n--- Dataset Info ---")
    print(df.info())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    # Correlation heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

    # Target distribution
    plt.figure(figsize=(6, 4))
    sns.histplot(df["MEDV"], kde=True, bins=30, color="steelblue")
    plt.title("Target Distribution — MEDV", fontsize=13)
    plt.xlabel("Median House Value ($1,000s)")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------

def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for numeric and categorical features.

    Numeric pipeline  : median imputation → Yeo-Johnson power transform → z-score scaling.
    Categorical pipeline: most-frequent imputation → one-hot encoding.

    Parameters
    ----------
    numeric_cols : list[str]
        Names of numeric feature columns.
    categorical_cols : list[str]
        Names of categorical feature columns.

    Returns
    -------
    ColumnTransformer
        The assembled preprocessing transformer.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("power",   PowerTransformer(method="yeo-johnson", standardize=False)),
        ("scaler",  StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer,   numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ])


# ---------------------------------------------------------------------------
# 4. Model Registry
# ---------------------------------------------------------------------------

def get_models() -> dict:
    """Return a dictionary of regression models to benchmark.

    Returns
    -------
    dict
        Mapping of model name → unfitted estimator.
    """
    models: dict = {
        "LinearRegression":  LinearRegression(),
        "Ridge":             Ridge(alpha=1.0),
        "Lasso":             Lasso(alpha=0.01),
        "RandomForest":      RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting":  GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                                       max_depth=4, random_state=42),
        "KNN":               KNeighborsRegressor(n_neighbors=5),
        "SVR":               SVR(C=1.0, epsilon=0.2),
        "MLPRegressor":      MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000,
                                          random_state=42),
    }

    if XGB_AVAILABLE:
        models["XGBoost"] = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42, n_jobs=-1
        )
    if LGB_AVAILABLE:
        models["LightGBM"] = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=-1, random_state=42, n_jobs=-1
        )
    if CB_AVAILABLE:
        models["CatBoost"] = cb.CatBoostRegressor(
            n_estimators=200, learning_rate=0.1, depth=4, verbose=0, random_state=42
        )

    return models


# ---------------------------------------------------------------------------
# 5. Training & Evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(
    name: str,
    model,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, np.ndarray]:
    """Fit a full pipeline and compute regression metrics.

    Parameters
    ----------
    name : str
        Display name of the model.
    model :
        An unfitted sklearn-compatible estimator.
    preprocessor : ColumnTransformer
        The feature preprocessing transformer.
    X_train, X_test : pd.DataFrame
        Feature matrices for training and evaluation.
    y_train, y_test : pd.Series
        Target vectors for training and evaluation.

    Returns
    -------
    tuple[Pipeline, np.ndarray]
        The fitted pipeline and test-set predictions.
    """
    pipe = Pipeline(steps=[("preproc", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)

    print(f"  {name:<20}  RMSE={rmse:.4f}  R²={r2:.4f}  MAE={mae:.4f}")
    return pipe, y_pred


# ---------------------------------------------------------------------------
# 6. Residual Analysis
# ---------------------------------------------------------------------------

def plot_residuals(model_name: str, y_test: pd.Series, y_pred: np.ndarray) -> None:
    """Display residual scatter and distribution plots.

    Parameters
    ----------
    model_name : str
        Name of the best model (used in plot titles).
    y_test : pd.Series
        True target values.
    y_pred : np.ndarray
        Predicted target values.
    """
    residuals = y_test.values - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.5, color="steelblue")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title(f"Residuals vs Predicted — {model_name}")

    sns.histplot(residuals, kde=True, ax=axes[1], color="salmon")
    axes[1].set_title(f"Residual Distribution — {model_name}")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 7. Feature Importance & SHAP
# ---------------------------------------------------------------------------

def plot_feature_importance(
    name: str,
    trained_pipeline: Pipeline,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> None:
    """Plot the top-10 feature importances for tree-based models.

    Parameters
    ----------
    name : str
        Name of the model.
    trained_pipeline : Pipeline
        A fitted pipeline containing 'preproc' and 'model' steps.
    numeric_cols : list[str]
        Numeric feature names (for reconstructing encoded feature names).
    categorical_cols : list[str]
        Categorical feature names.
    """
    model = trained_pipeline.named_steps["model"]
    preproc = trained_pipeline.named_steps["preproc"]

    feature_names = numeric_cols.copy()
    if categorical_cols:
        ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
        feature_names += list(ohe.get_feature_names_out(categorical_cols))

    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    print(f"\n[INFO] Top features for {name}:")
    print(feat_imp.head(10).to_string())

    plt.figure(figsize=(9, 4))
    feat_imp.head(10).plot(kind="bar", color="steelblue", edgecolor="black")
    plt.title(f"Top 10 Feature Importances — {name}", fontweight="bold")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.show()

    return feature_names


def run_shap_analysis(
    model_name: str,
    trained_pipeline: Pipeline,
    X_test: pd.DataFrame,
    feature_names: list[str],
) -> None:
    """Generate a SHAP summary plot for the best tree-based model.

    Parameters
    ----------
    model_name : str
        Name of the best model.
    trained_pipeline : Pipeline
        The fitted pipeline.
    X_test : pd.DataFrame
        Test feature matrix.
    feature_names : list[str]
        Reconstructed feature names after encoding.
    """
    if not SHAP_AVAILABLE:
        return

    model   = trained_pipeline.named_steps["model"]
    preproc = trained_pipeline.named_steps["preproc"]
    X_transformed = preproc.transform(X_test)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names)


# ---------------------------------------------------------------------------
# 8. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full house-price prediction pipeline."""

    # --- Load data ---
    df = load_dataset()

    # --- EDA ---
    run_eda(df)

    # --- Feature / Target split ---
    target_col      = "MEDV"
    X               = df.drop(columns=[target_col])
    y               = df[target_col]
    numeric_cols    = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Outlier detection (informational only)
    z = np.abs(zscore(X[numeric_cols]))
    print(f"[INFO] Rows with z-score > 3 in any feature: {(z > 3).any(axis=1).sum()}")

    # --- Preprocessing ---
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # --- Train / Test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Train & evaluate all models ---
    models = get_models()
    trained_models: dict[str, Pipeline] = {}
    predictions:    dict[str, np.ndarray] = {}
    results: list[dict] = []

    print("\n--- Model Benchmarking ---")
    for name, model in models.items():
        pipe, y_pred = train_and_evaluate(
            name, model, preprocessor, X_train, X_test, y_train, y_test
        )
        trained_models[name] = pipe
        predictions[name]    = y_pred
        results.append({
            "Model": name,
            "RMSE":  np.sqrt(mean_squared_error(y_test, y_pred)),
            "R²":    r2_score(y_test, y_pred),
            "MAE":   mean_absolute_error(y_test, y_pred),
        })

    results_df = pd.DataFrame(results).sort_values(by="RMSE").reset_index(drop=True)
    print("\n--- Model Comparison (sorted by RMSE) ---")
    print(results_df.to_string(index=False))

    # --- Residuals ---
    best_name  = results_df.iloc[0]["Model"]
    best_pred  = predictions[best_name]
    plot_residuals(best_name, y_test, best_pred)

    # --- Feature importance ---
    tree_models = ["RandomForest", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
    feature_names: list[str] = []
    for name in tree_models:
        if name in trained_models:
            feature_names = plot_feature_importance(
                name, trained_models[name], numeric_cols, categorical_cols
            )

    # --- SHAP ---
    if best_name in tree_models:
        run_shap_analysis(best_name, trained_models[best_name], X_test, feature_names)

    # --- Persist best model ---
    model_path = f"best_model_{best_name}.joblib"
    joblib.dump(trained_models[best_name], model_path)
    print(f"\n[INFO] Best model saved → {model_path}")


if __name__ == "__main__":
    main()
