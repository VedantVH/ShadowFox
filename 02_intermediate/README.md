# 🚗 Intermediate Project — Car Price Prediction & REST API

> **ML Projects Portfolio** | ShadowFox Internship

Predict used-car selling prices with a tuned **Random Forest** model, then serve real-time predictions through a **Flask REST API**.

---

## 📋 Overview

| Property | Detail |
|---|---|
| **Dataset** | `car_data.csv` — used-car listings with features like fuel type, seller type, and transmission |
| **Task** | Regression — Predict Selling Price (Lakhs ₹) |
| **Model** | RandomForestRegressor + RandomizedSearchCV (10 iter, 5-fold CV) |
| **Deployment** | Flask REST API on `http://127.0.0.1:5000` |

---

## 🔍 Pipeline Steps

```
car_data.csv ──► Load & Clean
             ──► Feature Engineering (derive Car_Age from Year)
             ──► EDA (heatmap, pairplot, distribution plots)
             ──► Preprocessing (StandardScaler + OneHotEncoder)
             ──► RandomizedSearchCV Hyperparameter Tuning
             ──► Evaluation (RMSE, R²)
             ──► Feature Importance Plot
             ──► Flask API Launch
```

---

## 🚀 Usage

```bash
# Navigate to the project directory
cd 02_intermediate

# Train model and start Flask server
python car_price_prediction.py
```

The server starts at `http://127.0.0.1:5000`.

---

## 🌐 API Reference

### `POST /predict`

Predict the selling price of a used car.

**Request Body**

```json
{
  "Car_Name": "maruti",
  "Year": 2017,
  "Present_Price": 5.59,
  "Kilometers_Driven": 27000,
  "Fuel_Type": "Petrol",
  "Seller_Type": "Dealer",
  "Transmission": "Manual",
  "Owner": 0
}
```

**Response**

```json
{
  "Predicted_Selling_Price": 4.23
}
```

**cURL Example**

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"Car_Name":"maruti","Year":2017,"Present_Price":5.59,
          "Kilometers_Driven":27000,"Fuel_Type":"Petrol",
          "Seller_Type":"Dealer","Transmission":"Manual","Owner":0}'
```

### `GET /health`

Returns `{"status": "ok"}` — use for readiness checks.

---

## 📦 Key Dependencies

```
pandas, numpy, matplotlib, seaborn, scikit-learn, flask
```

---

## 📁 Output Files

| File | Description |
|---|---|
| `correlation_heatmap.png` | Numeric feature correlations |
| `pairplot.png` | Pairwise scatter plots |
| `selling_price_distribution.png` | Target variable distribution |
| `<Category>_vs_selling_price.png` | Box plots per categorical feature |
| `feature_importance.png` | Top feature importances from the best RF model |
