  #                                                                               Telco Customer Churn Prediction

##  Tech Stack & Skills

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)![SQL](https://img.shields.io/badge/SQL-4479A1?style=for-the-badge&logo=postgresql&logoColor=white)![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)![XGBoost](https://img.shields.io/badge/XGBoost-189B64?style=for-the-badge)![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)


An end-to-end machine learning project that analyzes customer behavior, identifies churn patterns, compares classification models, and predicts customers who are likely to discontinue their telecom services.

**Built with:** Python · SQL · Pandas · NumPy · Scikit-learn · XGBoost · SMOTE · Streamlit


## 1. Project Overview

Customer churn is a major challenge for telecommunications companies. Losing existing customers can affect recurring revenue and increase customer acquisition costs.

This project develops a machine learning solution to identify customers with a higher probability of leaving a telecom service provider.

The solution combines exploratory data analysis, SQL-based business analysis, feature engineering, model evaluation, and an interactive Streamlit application.

### Business Objectives

- Measure the overall customer churn rate.
- Identify customer segments associated with higher churn.
- Understand the relationship between contracts, payment methods, tenure, and churn.
- Evaluate multiple classification algorithms.
- Generate churn probability scores to support customer retention decisions.

## 2. Dataset Information

The dataset contains **7,043 customer records** with demographic, account, subscription, service, and billing information.

| Dataset information | Details |
|---|---|
| Total customers | 7,043 |
| Target variable | Churn |
| Customer information | Demographics and account details |
| Service information | Internet, phone, security and streaming |
| Billing information | Monthly Charges and Total Charges |
| Subscription information | Contract and Payment Method |

### Important Features

- Demographics: Gender, Senior Citizen, Partner, Dependents
- Account: Tenure, Contract, Paperless Billing
- Services: Phone Service, Multiple Lines, Internet Service
- Additional services: Online Security, Online Backup, Device Protection, Tech Support
- Entertainment: Streaming TV, Streaming Movies
- Billing: Monthly Charges, Total Charges

**Target variable:** `Churn` — whether the customer discontinued the service.

## 3. Project Workflow

1. Data loading and initial inspection
2. SQL-based business analysis
3. Data cleaning and preprocessing
4. Exploratory Data Analysis
5. Feature engineering
6. Categorical encoding and scaling
7. Class imbalance handling using SMOTE
8. Machine learning model comparison
9. Final model evaluation
10. Model serialization and Streamlit deployment

## 4. SQL Business Analysis

SQL was used to answer business questions and identify important customer segments.

| Business question | Analysis |
|---|---|
| What percentage of customers churn? | Overall churn rate |
| How do charges differ by churn status? | Average Monthly Charges |
| Which contract has the highest churn? | Contract-wise churn |
| Which payment method is associated with the most churn? | Payment method analysis |
| Which internet service has more churned customers? | Internet service analysis |
| How are customers distributed by tenure? | Tenure grouping |
| Which customer segments have high churn counts? | Contract, Internet Service and Payment Method combination |
| What recurring charges are associated with churned accounts? | Sum of Monthly Charges for churned customers |

### Key SQL Findings

- Overall churn rate: **26.54%**.
- Average Monthly Charges among churned customers: **74.44**.
- Average Monthly Charges among retained customers: **61.27**.
- Month-to-month contracts recorded 1,655 churned customers.
- Electronic check users recorded 1,071 churned customers.
- Fiber optic customers recorded 1,297 churned customers.

These are customer counts, not churn rates. Segment-level churn rates are calculated separately below.

## 5. Exploratory Data Analysis (EDA)

EDA was performed using Pandas, Matplotlib and Seaborn to understand customer characteristics and the factors associated with churn.

### 5.1 Customer Gender Distribution

<img width="722" height="570" alt="image" src="https://github.com/user-attachments/assets/a762e58c-d19a-491a-819a-f336aeb50e3b" />


**Visualization:** Count Plot

**Analysis:**
- Compares the number of male and female customers.
- Helps understand the demographic composition of the dataset.
- Provides a baseline for evaluating customer distribution.

**Business interpretation:** Gender distribution alone does not establish a strong churn driver. Retention decisions should be based on measurable differences in churn behavior rather than customer counts alone.

### 5.2 Contract Distribution

<img width="736" height="561" alt="image" src="https://github.com/user-attachments/assets/a88fdb15-4f60-48be-a1c9-bf9e88b3d134" />


**Visualization:** Count Plot

**Analysis:**
- Compares customers across month-to-month, one-year and two-year contracts.
- Shows the distribution of customer commitments.

**Business interpretation:** Contract type is an important segmentation variable. The following churn-by-contract analysis provides a clearer picture of retention differences.

### 5.3 Internet Service Distribution

<img width="772" height="587" alt="image" src="https://github.com/user-attachments/assets/b89ed8b8-e762-49ce-8ee4-dee6ae4d5de0" />


**Visualization:** Count Plot

**Analysis:**
- Compares customers using DSL, Fiber optic and no internet service.
- Highlights the composition of the service customer base.

**Business interpretation:** Internet service type can help identify customer segments requiring different retention strategies.

### 5.4 Churn by Contract Type


<img width="731" height="542" alt="image" src="https://github.com/user-attachments/assets/8deb12f1-1982-4edd-9409-071893c25339" />


**Visualization:** Count Plot with Churn as Hue

**Analysis:**

| Contract | Customers | Churned | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 3,875 | 1,655 | 42.71% |
| One year | 1,473 | 166 | 11.27% |
| Two year | 1,695 | 48 | 2.83% |

**Business insight:**

Month-to-month customers have a substantially higher churn rate than customers on longer contracts.

**Business recommendation:**
- Introduce incentives for customers considering longer contracts.
- Offer targeted retention campaigns to month-to-month customers.
- Identify early signs of dissatisfaction before contract renewal.

### 5.5 Churn by Payment Method

<img width="781" height="747" alt="image" src="https://github.com/user-attachments/assets/517635a5-a92f-4483-854d-678ff61d4785" />

**Visualization:** Count Plot with Churn as Hue

**Analysis:**
- Electronic check customers recorded the highest churn count.
- 1,071 out of 2,365 electronic check customers churned.
- This represents an approximate segment churn rate of 45.29%.

**Business insight:**

Electronic check customers form an important high-churn segment.

**Business recommendation:**
- Investigate payment experience and billing-related complaints.
- Encourage convenient automatic payment options where appropriate.
- Monitor electronic check customers for early churn signals.

### 5.6 Monthly Charges vs Customer Churn

<img width="798" height="556" alt="image" src="https://github.com/user-attachments/assets/67242cf8-ca6a-4ee9-b63a-f5cce5b7d4b7" />


**Visualization:** Box Plot

**Analysis:**
- Compares Monthly Charges distributions for churned and retained customers.
- Helps identify differences in billing levels and distribution.
- SQL analysis also shows average monthly charges of 74.44 for churned customers versus 61.27 for retained customers.

**Business insight:**

Customers who churned had higher average monthly charges in this dataset.

**Business recommendation:**
- Review pricing and service combinations for high-charge customers.
- Evaluate whether customers perceive sufficient value for their subscription cost.
- Consider targeted offers based on customer tenure and service usage.

*Note: A difference in average charges does not establish that higher prices cause churn.*

## 6. Feature Engineering

Two additional features were created to capture customer behavior more effectively.

### Tenure Groups

Customers were grouped according to their subscription duration:

- 0–12 months
- 12–24 months
- 24–48 months
- 48–60 months
- 60–72 months

This feature helps the model capture differences between newer and longer-term customers.

### Total Service Count

A feature named `TotalService` was created using:

- Phone Service
- Online Security
- Online Backup
- Streaming TV
- Streaming Movies

This feature represents the number of selected services used by a customer.

### Additional Preprocessing

- Removed the customer identifier.
- Converted Total Charges to a numeric data type.
- Handled missing Total Charges values using median imputation.
- Applied one-hot encoding to categorical variables.
- Preserved the model's feature order for deployment.

## 7. Handling Class Imbalance

The dataset contains fewer churned customers than retained customers.

To address this, **SMOTE (Synthetic Minority Oversampling Technique)** was applied to the training data.

The data was divided using an 80:20 stratified train-test split.

SMOTE was applied only to the training data to avoid artificially changing the test distribution.

StandardScaler was fitted on the resampled training data and then applied to the test data.

## 8. Machine Learning Models

Multiple classification algorithms were explored and compared.

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 73.81% |
| Decision Tree | 79.21% |
| Random Forest | 78.14% |
| Extra Trees | 76.93% |
| AdaBoost | 78.57% |
| Gradient Boosting | 78.99% |
| XGBoost | 78.99% |
| LightGBM | 79.21% |

The comparison above represents exploratory model runs in the notebook. The final deployed XGBoost model was trained separately using the documented 80:20 split, SMOTE and scaling workflow.

## 9. Final Model: XGBoost

The final XGBoost model was configured with:

- `n_estimators = 300`
- `learning_rate = 0.05`
- `max_depth = 5`
- `random_state = 42`

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 77.22% |
| ROC-AUC | 0.8342 |
| Churn Precision | 56% |
| Churn Recall | 64% |
| Churn F1-score | 60% |

### Confusion Matrix

| Actual / Predicted | Retained | Churned |
|---|---:|---:|
| Retained | 848 | 187 |
| Churned | 134 | 240 |

**Interpretation:**

- 848 retained customers were correctly identified.
- 240 churned customers were correctly identified.
- 134 churned customers were missed by the model.
- 187 retained customers were incorrectly classified as churn risks.

**Business interpretation:**

The model identifies 64% of actual churn customers in the test set. This provides a starting point for prioritizing retention outreach, although missed churn customers and false alerts remain important limitations.

## 10. Model Explainability — SHAP

<img width="1161" height="872" alt="image" src="https://github.com/user-attachments/assets/ef3e2340-7f63-42e1-b41a-0ed33b856bbd" />
<img width="978" height="300" alt="image" src="https://github.com/user-attachments/assets/9ddbb16e-50aa-4338-9162-4dd875d4af44" />


**Technique:** SHAP (SHapley Additive exPlanations)

**Purpose:**

SHAP was used to investigate how input features influence model predictions.

**How to interpret the visualization:**
- Each point represents a customer observation.
- Feature position indicates its contribution to the model output.
- Color represents the feature value.
- Features are ordered by their overall importance in the displayed summary.

**Business value:**

Model explainability helps analysts investigate which customer characteristics influence churn predictions and communicate model behavior to business stakeholders.

*The exact feature-level conclusions should be taken from the SHAP plot itself; no causal relationship is implied.*

## 11. Streamlit Deployment

The trained model was deployed as an interactive Streamlit application.

### Application Features

- Customer information input form.
- Interactive demographic and service selections.
- Real-time churn prediction.
- Churn probability score.
- Low, medium and high risk categorization.
- Customer retention-oriented prediction output.

### Prediction Workflow

1. User enters customer details.
2. The application constructs a model input using the saved feature order.
3. Categorical inputs are encoded.
4. Engineered features are calculated.
5. The saved scaler transforms the input.
6. The XGBoost model generates a prediction and probability.
7. The application displays the result.

**Live Application:** Add your verified Streamlit URL here.

## 12. Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| SQL Analysis | SQLite |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Data | SMOTE, Imbalanced-learn |
| Explainability | SHAP |
| Deployment | Streamlit |
| Model Serialization | Joblib |

## 13. Repository Structure

```text
telco-customer-churn-prediction/
│
├── app.py
├── telco_customer_churn.ipynb
├── Telco-Customer-Churn (1).csv
│
├── churn_model.pkl
├── scaler.pkl
├── features.pkl
│
├── churn.db
├── churn_icon.png
├── requirements.txt
│
├── assets/
│   ├── gender_distribution.png
│   ├── contract_distribution.png
│   ├── internet_service_distribution.png
│   ├── churn_by_contract.png
│   ├── churn_by_payment_method.png
│   ├── monthly_charges_vs_churn.png
│   └── shap_summary.png
│
└── README.md
```

## 14. Run the Project Locally

Clone the repository:

```bash
git clone https://github.com/sonamgupta21062003-cmyk/telco-customer-churn-prediction.git
```

Move into the project directory:

```bash
cd telco-customer-churn-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 15. Business Recommendations

Based on the observed customer patterns:

1. **Prioritize month-to-month customers:** This segment has a substantially higher churn rate.
2. **Monitor electronic check customers:** Investigate billing experience and customer satisfaction.
3. **Review high-charge accounts:** Assess pricing, service value and customer expectations.
4. **Strengthen early-tenure retention:** Pay particular attention to customers in their first year.
5. **Use risk scores responsibly:** Prioritize outreach while monitoring false positives and missed churn cases.

These recommendations are hypotheses for business action based on the observed associations, not proof of causation.

## 16. Limitations and Future Improvements

- Improve churn recall while maintaining acceptable precision.
- Tune the classification threshold based on retention campaign costs.
- Perform further hyperparameter optimization and cross-validation.
- Add deeper model explanations and customer-level SHAP analysis.
- Monitor model performance after deployment.
- Explore periodic model retraining and real-time prediction APIs.

## 17. Project Outcome

This project demonstrates an end-to-end machine learning workflow, from customer data analysis and SQL business queries to model development, evaluation, explainability and interactive deployment.

It shows how customer analytics can support more informed retention strategies and data-driven business decisions.

## 🚀 Live Demo

[https://telco-customer-churn-prediction-5zhhrapptviy9jlrzzdw2q.streamlit.app/]

<img width="1890" height="807" alt="image" src="https://github.com/user-attachments/assets/99793df4-d9b9-4678-94d1-b1ea2e42198a" />


**Author:** Sonam Gupta  
**Project:** Telco Customer Churn Prediction  
**Focus:** Data Analytics · Machine Learning · Customer Retention
