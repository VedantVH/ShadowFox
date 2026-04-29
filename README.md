# ShadowFox Machine Learning Projects

Welcome to the **ShadowFox** repository! This repository contains a collection of Machine Learning (ML) and Natural Language Processing (NLP) projects categorized into three difficulty levels: Beginner, Intermediate, and Advanced.

## Repository Structure

```
ShadowFox/
├── shadowFox_beginner/      # Beginner-level ML project
├── shadowFox_intermediate/  # Intermediate-level ML project with API deployment
└── ShadowFox_Advanced/      # Advanced-level NLP and LLM project
```

---

## Projects Overview

### 1. Beginner: Boston House Price Prediction
**Path:** `shadowFox_beginner/House.py`

This project focuses on predicting house prices using the Boston Housing dataset. It covers the entire machine learning pipeline, including:
- Loading and profiling data.
- Handling missing values and data preprocessing.
- Training various regression models (Linear Regression, Random Forest, Gradient Boosting, XGBoost, etc.).
- Evaluating model performance using RMSE, R2, and MAE.
- Generating Feature Importance and SHAP values plots.
- Saving the best-performing model locally using `joblib`.

### 2. Intermediate: Car Selling Price Prediction & Flask API
**Path:** `shadowFox_intermediate/Car.py`

An end-to-end ML project that predicts car selling prices based on historical data. Key features include:
- Exploratory Data Analysis (EDA) and saving insights as correlation and distribution plots.
- Feature engineering (e.g., calculating car age).
- Model selection and hyperparameter tuning using `RandomizedSearchCV` on a Random Forest Regressor.
- Model evaluation and saving feature importance plots.
- **Deployment:** Exposes the trained model via a local Flask API allowing REST POST requests for live predictions.

### 3. Advanced: NLP Pipeline with DistilBERT, GPT-2, and LangChain
**Path:** `ShadowFox_Advanced/advanced.py`

A deep learning and advanced NLP pipeline showcasing several powerful concepts:
- **DistilBERT Fine-tuning:** Training a `distilbert-base-uncased` model for sequence classification on the IMDB sentiment dataset.
- **Inference & Evaluation:** Analyzing accuracy, precision, recall, and F1 scores, along with manual inference.
- **Text Generation:** Using GPT-2 to generate creative text based on various prompts.
- **LangChain Integration:** Combining HuggingFace pipelines with LangChain to build an LLM prompt chain.

---

## Prerequisites & Installation

To run these scripts, you'll need Python installed on your system. You can install the required dependencies using `pip`:

```bash
# Core Machine Learning Dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Advanced Modeling & Interpretability (Optional but recommended for the beginner project)
pip install xgboost lightgbm catboost shap

# Flask (Required for intermediate project API)
pip install flask

# Deep Learning and NLP (Required for advanced project)
pip install torch transformers datasets tqdm langchain langchain-community
```

---

## Usage Instructions

### Running the Beginner Project
```bash
cd ShadowFox/shadowFox_beginner
python House.py
```

### Running the Intermediate Project (Model + API)
```bash
cd ShadowFox/shadowFox_intermediate
python Car.py
```
*Note: This will train the model, save EDA plots, and start a Flask server on `http://127.0.0.1:5000/`. You can send POST requests to `/predict` with car features to get price estimates.*

### Running the Advanced Project
```bash
cd ShadowFox/ShadowFox_Advanced
python advanced.py
```
*Note: The advanced NLP project may require significant RAM and compute time. Running it on a CUDA-enabled GPU is highly recommended.*
