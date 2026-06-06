# **Telco Customer Churn Prediction**

## Project Overview



Customer churn is one of the biggest challenges faced by telecommunication companies. Acquiring a new customer is often more expensive than retaining an existing one. This project focuses on predicting whether a customer is likely to leave a telecom service provider based on demographic, account, and service-related information.



The objective of this project is to build an end-to-end Machine Learning solution that helps businesses identify high-risk customers and take proactive retention actions.

### 

### Problem Statement



Telecommunication companies lose revenue when customers discontinue their services. By leveraging historical customer data, we can build predictive models that identify customers who are likely to churn.



### **This project aims to:**



Predict customer churn using Machine Learning.

Analyze key factors influencing customer retention.

Provide churn probability scores for business decision-making.

Deploy the model through an interactive Streamlit application.

Dataset Information



The dataset contains customer demographics, account information, subscription details, and service usage patterns.



#### **Features Include:**

Gender

Senior Citizen Status

Partner

Dependents

Tenure

Phone Service

Multiple Lines

Internet Service

Online Security

Online Backup

Device Protection

Tech Support

Streaming TV

Streaming Movies

Contract Type

Paperless Billing

Payment Method

Monthly Charges

Total Charges

Target Variable

Churn (Yes / No)

#### **Project Workflow**

##### **1. Data Cleaning**

Removed unnecessary columns.

Handled missing values.

Converted data types.

Processed categorical features.

##### **2. Exploratory Data Analysis (EDA)**



Performed detailed analysis to understand:



Customer churn patterns.

Contract-wise churn behavior.

Monthly charges impact.

Tenure distribution.

Service utilization trends.

##### **3. Feature Engineering**



Created additional features such as:



Tenure Groups

Total Service Count



Applied:



One-Hot Encoding

Feature Transformation

Data Scaling

##### **4. Handling Class Imbalance**



The dataset contained an imbalance between churn and non-churn customers.



To address this:



Applied SMOTE (Synthetic Minority Oversampling Technique)

Machine Learning Models Evaluated



##### **The following models were trained and compared:**



Logistic Regression

Decision Tree

Random Forest

K-Nearest Neighbors

Naive Bayes

XGBoost



After comparison, XGBoost was selected as the final deployment model.



Model Performance

Final XGBoost Model

Metric	Score

Accuracy	77.2%

ROC-AUC	0.834

Precision (Churn)	56%

Recall (Churn)	64%

F1 Score (Churn)	60%



The model demonstrates strong discrimination capability with an ROC-AUC score above 0.83 and provides reliable churn risk predictions.



## **Deployment**



The trained model was deployed using Streamlit.



Application Features

Customer Information Input Form

Real-Time Churn Prediction

Churn Probability Score

Risk Categorization:

Low Risk

Medium Risk

High Risk

Interactive User Interface

Technologies Used

Programming

Python

Data Analysis

Pandas

NumPy

Visualization

Matplotlib

Seaborn

Machine Learning

Scikit-Learn

XGBoost

Imbalanced-Learn (SMOTE)

Deployment

Streamlit

Model Serialization

Joblib

Project Structure

Telco-Customer-Churn-Prediction/



│

├── app.py

├── churn\_model.pkl

├── scaler.pkl

├── features.pkl

├── requirements.txt

├── README.md

│

└── assets/

&#x20;   ├── logo.png

&#x20;   └── banner.png

#### **Installation**



Clone the repository:



git clone <repository-url>



Install dependencies:



pip install -r requirements.txt



Run the application:



streamlit run app.py

Business Impact



#### **This solution enables telecom companies to:**



Identify customers likely to churn.

Improve customer retention strategies.

Reduce revenue loss.

Increase customer lifetime value.

Support data-driven decision making.

Future Improvements

Hyperparameter Optimization

CatBoost and LightGBM Comparison

Explainable AI using SHAP

Cloud Deployment

Real-Time API Integration

Automated Retraining Pipeline

Author



###### **Data Science \& Machine Learning Project**



###### **Developed using Python, XGBoost, and Streamlit.**

