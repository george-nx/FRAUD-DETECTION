# E-Commerce Fraud Prediction and Monitoring System

A complete project following the supplied Data Science Project Guidelines.

## Included
- Data cleaning and preprocessing
- EDA and visualizations
- Logistic Regression and Random Forest comparison
- Train, test and independent validation evaluation
- Accuracy, precision, recall, F1 and ROC-AUC
- Confusion matrix, ROC curve data and error analysis
- Unseen sample prediction
- Saved best model: **Random Forest**
- Streamlit single prediction, batch monitoring and alerts
- Explainable Olist business-risk monitoring
- Complete DOCX and PDF documentation

## Validation summary
- Accuracy: 0.9994
- Precision: 0.8283
- Recall: 0.8283
- F1: 0.8283
- ROC-AUC: 0.9662

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Or double-click `run_app.bat` on Windows.

## Important technical note
The credit-card dataset supports supervised fraud prediction because it has a verified `Class` target. Olist does not have a verified fraud label, so it is used only for transparent rule-based risk monitoring. The two datasets are not incorrectly merged row-by-row.
