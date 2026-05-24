# Bank Account Fraud Detection System

An end-to-end machine learning pipeline that detects fraudulent bank account 
applications using the NeurIPS 2022 Bank Account Fraud Dataset (1 million transactions).

## Results
| Metric | Value |
|--------|-------|
| ROC-AUC Score | 0.8927 |
| Decision Threshold | 0.3 |
| Fraud Recall | 87.8% |
| Dataset Size | 1,000,000 transactions |
| Fraud Rate | 1.1% (heavily imbalanced) |

## Project Structure


fraud-detection/
│
├── data/
│   └── Base.csv              # NeurIPS 2022 BAF dataset (not tracked in git)
│
├── models/
│   ├── fraud_model.pkl       # trained XGBoost classifier
│   ├── scaler.pkl            # fitted StandardScaler
│   └── threshold.json        # decision threshold (0.3)
│
├── fraud-detection.ipynb     # full pipeline notebook (EDA → model → evaluation)
├── api.py                    # FastAPI prediction API
└── README.md


## Pipeline Overview

### 1. Exploratory Data Analysis
- Analyzed class imbalance (98.9% legitimate, 1.1% fraud)
- Compared fraud vs legitimate distributions across key features
- Identified zero-variance features for removal (`device_fraud_count`)
- Key fraud signals found: `proposed_credit_limit`, `customer_age`, `credit_risk_score`

### 2. Feature Engineering
- Removed zero-variance column (`device_fraud_count`)
- One-hot encoded 5 categorical features (`payment_type`, `employment_status`, 
`housing_status`, `source`, `device_os`) using `pd.get_dummies(drop_first=True)`
- Avoided dummy variable trap by dropping baseline category per feature
- SQL equivalent written for each transformation (production-ready)

### 3. Preprocessing
- 80/20 train/test split with `stratify=y` to preserve fraud rate in both splits
- Applied `StandardScaler` to normalize all features to mean=0, std=1
- Fitted scaler on training data only to prevent data leakage

### 4. Model Training
- XGBoost classifier with `scale_pos_weight=90` to handle class imbalance
- 300 estimators, max depth 6, learning rate 0.05

### 5. Evaluation & Threshold Tuning
- Evaluated using ROC-AUC (appropriate for imbalanced classification)
- Tested thresholds from 0.1 to 0.5 to find optimal precision/recall tradeoff
- Selected threshold 0.3: catches 88% of fraudsters with manageable false alarms

### 6. Drift Monitoring
- Kolmogorov-Smirnov test compares incoming data distribution against training data
- Flags features where p-value drops below 0.05
- Triggers retraining recommendation when drift is detected

### 7. Prediction API
- FastAPI app serving real-time fraud predictions
- Returns fraud probability, binary decision, and risk tier (LOW/MEDIUM/HIGH)
- Loads saved model and scaler at startup for consistent transformations

## How to Run

### Run the notebook
```bash
jupyter notebook fraud-detection.ipynb
```

### Start the API
```bash
uvicorn api:app --reload
```

### Test the API
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{"income": 0.9, "customer_age": 45, "credit_risk_score": 200.0, ...}'
```

## Tech Stack
- **Python** — pandas, numpy, scikit-learn, XGBoost, scipy, matplotlib, seaborn
- **SQL** — feature engineering logic written in both Python and SQL
- **FastAPI** — lightweight prediction API with Pydantic validation
- **Jupyter Notebook** — end-to-end pipeline documentation

## Dataset
[Bank Account Fraud Dataset Suite (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)