# Customer Conversion Prediction API

## Overview

This project is an **end-to-end machine learning system** that predicts the likelihood of a customer responding positively to a marketing campaign.

The trained machine learning model is deployed as a **FastAPI REST API**, supporting real-time predictions.  
The project demonstrates **real-world ML practices**, including handling imbalanced data, building pipelines, and serving models via an API.

This repository is designed to be **recruiter-friendly**, focusing on correct ML reasoning rather than unrealistic metrics.

---

## Problem Statement

Marketing campaign datasets are typically **highly imbalanced**, where only a small fraction of customers respond positively.

In such cases:
- Accuracy-based models are misleading
- Raw probability values may appear small
- Ranking customers is more important than exact probability calibration

This project addresses these challenges explicitly.

---

## Project Goals

- Handle imbalanced classification problems correctly
- Produce probability-based predictions
- Rank customers by likelihood of conversion
- Build a reproducible ML pipeline
- Deploy the model as a REST API using FastAPI

---

## Dataset

The dataset contains customer demographic and purchasing behavior data used to predict campaign response.

### Example Features

- Income
- Age
- Tenure
- Number of purchases (Web, Catalog, Store)
- Education level
- Marital status

Target variable:
- Customer response (binary: responded / not responded)

---

## Machine Learning Approach

### Key Techniques Used

- **Train-test split with stratification**
- **Imputation** for missing values
- **Feature scaling**
- **One-hot encoding** for categorical variables
- **SMOTE** to handle class imbalance
- **Logistic Regression** as a baseline, interpretable model
- **Pipeline-based training** to avoid data leakage

### Why Logistic Regression?

- Interpretable coefficients
- Works well for ranking problems
- Commonly used in marketing and risk modeling
- Easy to explain to non-technical stakeholders

---

## Model Pipeline

The final pipeline includes:

1. Numerical preprocessing  
   - Median imputation  
   - Standard scaling  

2. Categorical preprocessing  
   - Most frequent imputation  
   - One-hot encoding  

3. SMOTE oversampling (training only)

4. Logistic Regression classifier

All steps are wrapped into a **single pipeline** to ensure consistency during training and inference.

---

## API Implementation (FastAPI)

The trained pipeline is served using **FastAPI**.

### Available Endpoints

#### 1. Health Check

**GET** `/`

**Response:**
```json
{
  "message": "ML API is running"
}
```

---

#### 2. Make Prediction

**POST** `/predict`

**Request Body:**
```json
{
  "Income": 60000,
  "Age": 35,
  "Tenure": 4,
  "NumWebPurchases": 5,
  "NumCatalogPurchases": 2,
  "NumStorePurchases": 3,
  "Education": "Graduation",
  "Marital_Status": "Married"
}
```

---

## Example Response

**JSON:**
```json
{
  "probability": 0.57,
  "prediction": 1
}
```

---
### 3. Batch Prediction

**POST** `\_predict_batch`

**Request body**
```json
[
  {
    "Income": 40000,
    "Age": 40,
    "Tenure": 3,
    "NumWebPurchases": 2,
    "NumCatalogPurchases": 1,
    "NumStorePurchases": 2,
    "Education": "Graduation",
    "Marital_Status": "Married"
  },
  {
    "Income": 120000,
    "Age": 32,
    "Tenure": 6,
    "NumWebPurchases": 10,
    "NumCatalogPurchases": 6,
    "NumStorePurchases": 8,
    "Education": "PhD",
    "Marital_Status": "Single"
  }
]

```

## Example Response

**JSON:**
```json
{
  "probability": [0.0000034, 0.000071],
  "prediction": [0, 0]
}

```
---

## Important Note on Probabilities
Due to class imbalance, predicted probabilities may appear small. This is expected and not a model failure.

### The model is optimized for:
-  Ranking customers
-  Identifying high-likelihood segments
-  Supporting business decision thresholds
-  Thresholds should be chosen based on business goals, not arbitrarily.

## Project Structure

```customer-ml-system/
│
├── data/
│   └── raw/
│       └── marketing_campaign.csv
│
├── notebooks/
│   └── 02_real_data_audit.ipynb
│
├── models/
│   └── customer_response_model.pkl
│
├── api.py
├── app.py
├── requirements.txt
├── README.md
└── venv/
```

---

## How to Run Locally

1. Create Virtual Environment

```
python -m venv venv
```

2. Activate Environment
```
venv\Scripts\activate
```
3. Install Dependencies
```
pip install -r requirements.txt
```
4. Run the API
```
uvicorn api:app --reload
```

Open browser:

http://127.0.0.1:8000/docs

---

### Tools & Technologies

- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- FastAPI
- Uvicorn
- Joblib
---
### Key Learning Outcomes

- Handling imbalanced datasets correctly
- Avoiding data leakage with pipelines
- Serving ML models via REST APIs
- Explaining model behavior realistically
- Writing production-quality ML code
---
### Future Improvements

- Probability calibration
- Model monitoring
- Cloud deployment (AWS / Docker)
- Experiment tracking