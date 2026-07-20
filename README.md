# ML Projects

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Last Commit](https://img.shields.io/github/last-commit/VedantVH/ML-Projects)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

> A curated collection of **Machine Learning** and **NLP** projects spanning beginner to advanced levels, developed during the **ShadowFox Internship** program.

---

## 📁 Repository Structure

```
ML-Projects/
├── 01_beginner/                  # House Price Prediction
│   ├── house_price_prediction.py
│   └── README.md
│
├── 02_intermediate/              # Car Price Prediction & REST API
│   ├── car_price_prediction.py
│   ├── car_data.csv
│   └── README.md
│
├── 03_advanced/                  # NLP Pipeline (DistilBERT + GPT-2 + LangChain)
│   ├── nlp_pipeline.py
│   └── README.md
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Projects at a Glance

| # | Project | Level | Techniques | Key Libraries |
|---|---|---|---|---|
| 01 | [House Price Prediction](./01_beginner/) | 🟢 Beginner | Regression, Feature Engineering, SHAP | scikit-learn, XGBoost, SHAP |
| 02 | [Car Price Prediction & API](./02_intermediate/) | 🟡 Intermediate | Regression, Hyperparameter Tuning, REST API | scikit-learn, Flask |
| 03 | [NLP Pipeline](./03_advanced/) | 🔴 Advanced | NLP, Transformer Fine-tuning, Text Generation, LLM Chaining | PyTorch, HuggingFace, LangChain |

---

## 🧰 Prerequisites & Installation

Ensure you have **Python 3.9+** installed.

```bash
# Clone the repository
git clone https://github.com/VedantVH/ML-Projects.git
cd ML-Projects

# (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows

# Install all dependencies
pip install -r requirements.txt
```

---

## 🏃 Running the Projects

### 01 — House Price Prediction

```bash
cd 01_beginner
python house_price_prediction.py
```

> The dataset is auto-fetched from OpenML if `boston.csv` is not present locally.

---

### 02 — Car Price Prediction & Flask API

```bash
cd 02_intermediate
python car_price_prediction.py
```

Once training completes, the Flask API starts at `http://127.0.0.1:5000`.

**Sample Request**

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"Car_Name":"maruti","Year":2017,"Present_Price":5.59,
          "Kilometers_Driven":27000,"Fuel_Type":"Petrol",
          "Seller_Type":"Dealer","Transmission":"Manual","Owner":0}'
```

---

### 03 — NLP Pipeline

```bash
cd 03_advanced
python nlp_pipeline.py
```

> ⚠️ First run downloads DistilBERT and GPT-2 weights (~500 MB). A CUDA GPU is recommended but not required.

---

## 📦 Dependencies

All project dependencies are listed in [`requirements.txt`](./requirements.txt).

| Category | Packages |
|---|---|
| Core ML | `scikit-learn`, `numpy`, `pandas` |
| Visualisation | `matplotlib`, `seaborn` |
| Boosting | `xgboost`, `lightgbm`, `catboost` |
| Explainability | `shap` |
| Deep Learning | `torch`, `transformers`, `datasets` |
| API | `flask` |
| LLM Chaining | `langchain`, `langchain-community` |
| Utilities | `tqdm`, `joblib`, `scipy` |

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Commit your changes (`git commit -m "feat: add my improvement"`)
4. Push to the branch (`git push origin feature/my-improvement`)
5. Open a Pull Request

Please follow [PEP 8](https://peps.python.org/pep-0008/) style guidelines and include docstrings for all new functions.

---

## 🏅 Acknowledgement

These projects were developed as part of the **ShadowFox Internship** program — a hands-on ML internship focused on applied machine learning, NLP, and model deployment.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/VedantVH">Vedant Honnangi</a>
</p>
