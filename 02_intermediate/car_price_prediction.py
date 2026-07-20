"""
car_price_prediction.py
========================
Intermediate ML Project — Car Selling Price Prediction & REST API
ShadowFox Internship | ML Projects Portfolio

This script implements an end-to-end regression pipeline to predict used car
selling prices, then serves the trained model through a Flask REST API.

Pipeline steps:
    1. Load & inspect the dataset (``car_data.csv``)
    2. Feature engineering (derive Car Age from Year)
    3. Exploratory data analysis — correlation heatmap, pairplot, distributions
    4. Preprocessing — scaling numeric features, one-hot encoding categoricals
    5. Hyperparameter tuning with RandomizedSearchCV on RandomForestRegressor
    6. Model evaluation (RMSE, R²) and feature importance plot
    7. Serve predictions via a Flask POST endpoint at ``/predict``

Usage
-----
    python car_price_prediction.py

API Example (once server is running)
-------------------------------------
    curl -X POST http://127.0.0.1:5000/predict \\
         -H "Content-Type: application/json" \\
         -d '{"Car_Name":"maruti","Year":2017,"Present_Price":5.59,
              "Kilometers_Driven":27000,"Fuel_Type":"Petrol",
              "Seller_Type":"Dealer","Transmission":"Manual","Owner":0}'

Requirements
------------
    pip install pandas numpy matplotlib seaborn scikit-learn flask
"""

from __future__ import annotations

import logging
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from flask import Flask, jsonify, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global pipeline (shared between training and Flask endpoint)
# ---------------------------------------------------------------------------
_pipeline: Pipeline | None = None

# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_data(file_path: str = "car_data.csv") -> pd.DataFrame:
    """Load the car dataset from a CSV file.

    Parameters
    ----------
    file_path : str
        Path to the CSV data file.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with stripped column names.

    Raises
    ------
    FileNotFoundError
        If the specified CSV file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found: '{file_path}'. "
            "Please place 'car_data.csv' in the same directory."
        )

    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    df = df.dropna()

    logger.info("Loaded dataset from '%s'. Shape: %s", file_path, df.shape)
    logger.info("Columns: %s", df.columns.tolist())
    return df


# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, current_year: int = 2025) -> pd.DataFrame:
    """Derive 'Car_Age' from the 'Year' column and drop the original.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe containing a 'Year' column.
    current_year : int
        The reference year for age calculation.

    Returns
    -------
    pd.DataFrame
        Dataframe with 'Car_Age' added and 'Year' removed.
    """
    if "Year" in df.columns:
        df = df.copy()
        df["Car_Age"] = current_year - df["Year"]
        df.drop(columns=["Year"], inplace=True)
        logger.info("Derived 'Car_Age' feature (reference year: %d).", current_year)
    return df


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame, categorical_features: list[str]) -> None:
    """Generate and save EDA plots to the working directory.

    Saves the following PNGs:
        - correlation_heatmap.png
        - pairplot.png
        - selling_price_distribution.png
        - <Category>_vs_selling_price.png  (one per categorical feature)

    Parameters
    ----------
    df : pd.DataFrame
        The engineered dataframe.
    categorical_features : list[str]
        Names of categorical feature columns for box plots.
    """
    logger.info("Generating EDA plots...")

    numeric_df = df.select_dtypes(include=np.number)

    # Correlation heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Numeric Feature Correlation Heatmap", fontweight="bold")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.close()

    # Pairplot
    sns.pairplot(numeric_df)
    plt.savefig("pairplot.png", dpi=100)
    plt.close()

    # Target distribution
    plt.figure(figsize=(7, 4))
    sns.histplot(df["Selling_Price"], kde=True, color="steelblue")
    plt.title("Selling Price Distribution", fontweight="bold")
    plt.xlabel("Selling Price (Lakhs ₹)")
    plt.tight_layout()
    plt.savefig("selling_price_distribution.png", dpi=150)
    plt.close()

    # Categorical box plots
    for cat in categorical_features:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=cat, y="Selling_Price", data=df, palette="Set2")
        plt.title(f"{cat} vs Selling Price", fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{cat}_vs_selling_price.png", dpi=150)
        plt.close()

    logger.info("EDA plots saved to current directory.")


# ---------------------------------------------------------------------------
# 4. Model Training
# ---------------------------------------------------------------------------

def build_pipeline(
    numerical_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build the preprocessing + RandomForest pipeline with RandomizedSearchCV.

    Parameters
    ----------
    numerical_features : list[str]
        Names of numeric feature columns.
    categorical_features : list[str]
        Names of categorical feature columns.

    Returns
    -------
    Pipeline
        Unfitted sklearn Pipeline.
    """
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(),               numerical_features),
        ("cat", OneHotEncoder(drop="first"),    categorical_features),
    ])

    param_distributions = {
        "n_estimators":     [100, 200, 500],
        "max_depth":        [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":     ["sqrt"],
    }

    search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_distributions=param_distributions,
        n_iter=10,
        cv=5,
        scoring="neg_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model",        search),
    ])


def train(
    df: pd.DataFrame,
    numerical_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Train the full pipeline on the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered dataframe.
    numerical_features : list[str]
        Numeric input feature names.
    categorical_features : list[str]
        Categorical input feature names.

    Returns
    -------
    Pipeline
        Fitted sklearn Pipeline.
    """
    X = df.drop(columns=["Selling_Price"])
    y = df["Selling_Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    logger.info("Training RandomForest with RandomizedSearchCV (n_iter=10, cv=5)...")
    pipeline = build_pipeline(numerical_features, categorical_features)
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)
    logger.info("Evaluation  →  RMSE: %.4f  |  R²: %.4f", rmse, r2)

    # Feature importance plot
    best_rf = pipeline.named_steps["model"].best_estimator_
    ohe_names = list(
        pipeline.named_steps["preprocessor"]
        .transformers_[1][1]
        .get_feature_names_out(categorical_features)
    )
    feature_names = numerical_features + ohe_names
    feat_imp = pd.Series(
        best_rf.feature_importances_, index=feature_names
    ).sort_values(ascending=False)

    plt.figure(figsize=(12, 5))
    feat_imp.plot(kind="bar", color="steelblue", edgecolor="black")
    plt.title("Feature Importances — Random Forest", fontweight="bold")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    logger.info("Feature importance plot saved → feature_importance.png")

    return pipeline


# ---------------------------------------------------------------------------
# 5. Flask REST API
# ---------------------------------------------------------------------------

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health() -> dict:
    """Health-check endpoint.

    Returns
    -------
    JSON
        ``{"status": "ok"}``
    """
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    """Predict the selling price of a used car.

    Accepts a JSON body with the following fields::

        {
            "Car_Name":         "maruti",
            "Year":             2017,
            "Present_Price":    5.59,
            "Kilometers_Driven": 27000,
            "Fuel_Type":        "Petrol",
            "Seller_Type":      "Dealer",
            "Transmission":     "Manual",
            "Owner":            0
        }

    Returns
    -------
    JSON
        ``{"Predicted_Selling_Price": <float>}`` or ``{"error": <message>}``.
    """
    if _pipeline is None:
        return jsonify({"error": "Model not loaded. Run main() first."}), 503

    try:
        data     = request.get_json(force=True)
        df_input = pd.DataFrame([data])
        price    = float(_pipeline.predict(df_input)[0])
        logger.info("Prediction request received  →  ₹%.2f Lakh", price)
        return jsonify({"Predicted_Selling_Price": price})
    except Exception as exc:  # noqa: BLE001
        logger.error("Prediction error: %s", exc)
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------------------------------------------
# 6. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Train the model and start the Flask development server."""
    global _pipeline  # noqa: PLW0603

    # Load & prepare data
    df = load_data("car_data.csv")
    df = engineer_features(df)

    # Preview
    logger.info("\n%s", df.head().to_string())
    logger.info("\n%s", df.describe().to_string())

    numerical_features   = [c for c in ["Kilometers_Driven", "Owner", "Present_Price", "Car_Age"]
                             if c in df.columns]
    categorical_features = [c for c in ["Fuel_Type", "Seller_Type", "Transmission"]
                             if c in df.columns]

    # EDA
    run_eda(df, categorical_features)

    # Train
    _pipeline = train(df, numerical_features, categorical_features)

    # Launch API
    logger.info("Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)


if __name__ == "__main__":
    main()
