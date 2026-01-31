# Fraud Detection Dashboard

Author: Hind Madkour (<madkourhind@gmail.com>)

## Overview
- Modern, interactive Streamlit dashboard for fraud detection built from a notebook analysis.
- Supports CSV upload, preprocessing, model training (Logistic Regression and SVM), metrics visualization, threshold optimization with business costs, feature importance, transactions explorer, and CSV exports.

## Dataset
- Primary dataset used: Fraud Detection Transactions — https://www.kaggle.com/datasets/samayashar/fraud-detection-transactions-dataset
- The app expects a CSV with a binary `Fraud_Label` target and the transactional fields listed below.

## Features
- Data upload and preview (CSV). Requires `Fraud_Label` as binary target.
- Preprocessing: timestamp parsing, feature engineering (`Hour`, `Day`, `Month`), numeric imputation, column cleanup, one‑hot encoding, standardization.
- Filters: `Transaction_Amount`, `Transaction_Type`, `Card_Type`, `Is_Weekend`.
- Models: Logistic Regression and SVM with sidebar hyperparameters (`class_weight`, `kernel`, `C`, `max_iter`).
- Metrics: accuracy, precision, recall, F1, confusion matrices (with normalization), ROC curves and AUC.
- Threshold optimization: interactive slider and cost curve (configure `Coût FP` and `Coût FN`).
- Feature importance: top features for linear SVM.
- Transactions explorer: probabilities and decisions for full dataset, top‑N highest‑risk display.
- Export: CSV for model comparison and full predictions.
- Theming: palette selector and Streamlit theme via `.streamlit/config.toml` (dark theme).

## Tech Stack
- Python, Streamlit, scikit‑learn, pandas, numpy, seaborn, matplotlib.

## Project Structure
- `app.py` — Streamlit app with tabs: Overview, Modeling, Threshold, Importance, Transactions, Export.
- `projet_detection_ipynb (1) (1).ipynb` — original notebook with end‑to‑end data exploration and modeling.
- `requirements.txt` — dependencies.
- `.streamlit/config.toml` — theme and server configuration.
- `.gitignore` — standard ignores for Python/Streamlit/IDE.

## Data Schema (expected columns)
- `Transaction_ID`, `User_ID`, `Transaction_Amount`, `Transaction_Type`, `Timestamp`, `Account_Balance`, `Device_Type`, `Location`, `Merchant_Category`, `IP_Address_Flag`, `Previous_Fraudulent_Activity`, `Daily_Transaction_Count`, `Avg_Transaction_Amount_7d`, `Failed_Transaction_Count_7d`, `Card_Type`, `Card_Age`, `Transaction_Distance`, `Authentication_Method`, `Risk_Score`, `Is_Weekend`, `Fraud_Label`.
- Target: `Fraud_Label` (0 = normal, 1 = fraude).

## Installation
- `python -m pip install -r requirements.txt`

## Run Locally
- `streamlit run app.py`
- Open `http://localhost:8501` and upload your CSV.

## Screenshots
- Overview: `screenshots/overview.png`
- Modeling ROC: `screenshots/modeling_roc.png`
- Modeling Confusion: `screenshots/modeling_confusion.png`
- Threshold Cost: `screenshots/threshold_cost.png`
- Feature Importance: `screenshots/importance.png`
- Transactions Top: `screenshots/transactions_top.png`
- User screenshots folder: `screenshot_of_the_dashboard/` (add your images as `dashboard_1.jpg` and `dashboard_2.jpg`)

Inline examples (if present):

![Dashboard Screenshot 1](screenshot_of_the_dashboard/dashboard_1.jpg)

![Dashboard Screenshot 2](screenshot_of_the_dashboard/dashboard_2.jpg)

To auto-create PNG/JPG copies for compatibility, run:

`python scripts/convert_screenshots.py`

## Configuration
- `.streamlit/config.toml` controls theme colors and server options.
- Palette selection is available in the sidebar within the app.

## Usage Guide
- Overview: metrics (size, fraud rate, best F1), filtered preview, target distribution.
- Modeling: comparison table, confusion matrices (normalized), ROC curves.
- Threshold: adjust decision threshold, real‑time metrics, confusion, cost curve (FP/FN).
- Importance: top features (linear SVM).
- Transactions: per‑record probability, decision, top‑N highest risk.
- Export: download model comparison and full predictions CSV.

## Notes
- Preprocessing replicates the notebook pipeline: numeric imputation, removal of ID/context columns, one‑hot encoding, scaling; stratified train/test split.
- Class imbalance handled via `class_weight="balanced"` options.

## Deployment to GitHub
- Initialize and push:
  - `git init`
  - `git add .`
  - `git commit -m "Fraud dashboard Streamlit"`
  - `git branch -M main`
  - `git remote add origin <URL_DU_DEPOT>`
  - `git push -u origin main`

## Contact
- Hind Madkour — <madkourhind@gmail.com>"# Frauds-detection-ML" 
