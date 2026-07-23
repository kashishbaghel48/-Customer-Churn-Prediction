# Customer Churn Prediction

Predicting whether a telecom customer will cancel their subscription (churn), using
demographic, account, and service-usage data — so a business can proactively target
at-risk customers with retention offers.

## Dataset

[IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) — 7,043 customers, 21 features (demographics, contract type, services subscribed, billing).

| Feature Type | Examples |
|---|---|
| Customer Details | Gender, Senior Citizen, Tenure |
| Service Usage | Internet Service, Streaming Services |
| Contract Details | Month-to-month, One year, Two year |
| Billing Info | Monthly Charges, Total Charges |
| Target | Churn: Yes / No |

## Approach

1. **Cleaning** — fixed `TotalCharges` (loaded as text due to blank values for new customers), dropped the ID column.
2. **EDA** — visualized churn rate, tenure vs churn, and monthly charges vs churn.
3. **Preprocessing** — label-encoded categorical features, scaled numeric features for Logistic Regression.
4. **Modeling** — trained and compared three classifiers:
   - Logistic Regression
   - Random Forest
   - XGBoost
5. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.798 | 0.641 | 0.548 | 0.591 | 0.840 |
| Random Forest | 0.805 | 0.679 | 0.503 | 0.578 | 0.842 |
| XGBoost | 0.801 | 0.659 | 0.516 | 0.579 | 0.840 |

*(Exact numbers from a single 80/20 split with `random_state=42` — re-run the notebook to reproduce.)*

Random Forest achieved the best ROC-AUC (0.842). **Contract type, tenure, and monthly charges**
were the strongest predictors of churn — customers on month-to-month contracts with short tenure
and high monthly charges are the highest-risk group.

![Model Comparison](images/model_comparison.png)
![Confusion Matrix and ROC Curve](images/confusion_matrix_roc.png)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Customer_Churn_Prediction.ipynb
```

## Tech stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn

## Next steps

- Handle class imbalance with SMOTE
- Hyperparameter tuning via GridSearchCV
- Deploy as a simple Streamlit app for live predictions
