import streamlit as st
import pandas as pd
import joblib
import numpy as np
import pickle
#------------------------------------
#PAGE CONFIG
#------------------------------------
from PIL import Image

icon = Image.open("churn_icon.png")
st.set_page_config(
    page_title= "Customer Churn Prediction",
    page_icon ="icon",
    layout ="wide"
)
#----------------------------------
#LOAD FILE
#--------------------------------
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
feature = joblib.load("features.pkl")

#-----------------------------------------
# HEADER
#----------------------------------------

st.markdown("""
<hi style = 'text-align:center;color;#1f77b4'>
Cistomer hurn Prediction System
</h1>
""",unsafe_allow_html = True)

st.markdown("""
<p style ='text-align:center'>
Prediction whether a customer is likely ti churn using Machine Learning.
    </p>""",unsafe_allow_html= True)
st.divider()
#--------------------
# INPUTE SELECTION
#---------------------------
col1,col2 =st.columns(2)

with col1:
    SeniorCitizen = st.selectbox(
    "Senior Citizen",
    [0,1]
    )
    tenure = st.slider("Tenure (Months)",
                       0,
                       72,
                       24
    )
    MonthlyCharges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value = 70.0
    )
    TotalCharges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value = 2000.0
    )
    gender = st.selectbox(
        "Gender",
        ["Female","Male"]
    )
    Partner = st.selectbox(
        "Partner",
        ["No","Yes"]
    )
    Dependents = st.selectbox(
        "Dependents",
        ["No","Yes"]
    )

    PhoneService = st.selectbox(
        "Phone Service",
        ["No","Yes"]
    )
with col2:

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["No","Yes","No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL","Fiber optic","No"]
    )
    OnlineSecurity = st.selectbox(
        "Online Security",
        ["No","Yes","No internet service"]
    )
    DeviceProtection = st.selectbox(
        "Device Protection",
        ["No","Yes","No internet service"]
    )

    TechSupport = st.selectbox(
        "Tech Support",
        ["No","Yes","No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["No","Yes","No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["No","Yes","No internet service"]
    )
st.divider()
col3,col4 = st.columns(2)
with col3:
    Contract = st.selectbox(
        "Contract",
        ["Month-to-month","One year","Two year"]
    )
with col4:
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    )

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    ["No","Yes"]
)
#------------------------------------
# PREDICTION
# 
# ---------------------------------------
features = pickle.load(open('features.pkl', 'rb'))
if st.button("Predict Churn", use_container_width=True):
    input_df = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    # numerical

    input_df["SeniorCitizen"] = SeniorCitizen
    input_df["tenure"] = tenure
    input_df["MonthlyCharges"] = MonthlyCharges
    input_df["TotalCharges"] = TotalCharges

    # encoded features

    if "gender_Male" in input_df.columns:
        input_df["gender_Male"] = 1 if gender=="Male" else 0

    if "Partner_Yes" in input_df.columns:
        input_df["Partner_Yes"] = 1 if Partner=="Yes" else 0

    if "Dependents_Yes" in input_df.columns:
        input_df["Dependents_Yes"] = 1 if Dependents=="Yes" else 0

    if "PhoneService_Yes" in input_df.columns:
        input_df["PhoneService_Yes"] = 1 if PhoneService=="Yes" else 0

    if "MultipleLines_Yes" in input_df.columns:
        input_df["MultipleLines_Yes"] = 1 if MultipleLines=="Yes" else 0

    if "MultipleLines_No phone service" in input_df.columns:
        input_df["MultipleLines_No phone service"] = (
            1 if MultipleLines=="No phone service" else 0
        )

    if "InternetService_Fiber optic" in input_df.columns:
        input_df["InternetService_Fiber optic"] = (
            1 if InternetService=="Fiber optic" else 0
        )

    if "InternetService_No" in input_df.columns:
        input_df["InternetService_No"] = (
            1 if InternetService=="No" else 0
        )

for col in [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]:

    yes_col = f"{col}_Yes"
    no_net_col = f"{col}_No internet service"

    if yes_col in input_df.columns:
        input_df[yes_col] = (
            1 if eval(col)=="Yes" else 0
            )

    if no_net_col in input_df.columns:
        input_df[no_net_col] = (
                1 if eval(col)=="No internet service" else 0
            )

    if "Contract_One year" in input_df.columns:
        input_df["Contract_One year"] = (
            1 if Contract=="One year" else 0
        )

    if "Contract_Two year" in input_df.columns:
        input_df["Contract_Two year"] = (
            1 if Contract=="Two year" else 0
        )

    if "PaperlessBilling_Yes" in input_df.columns:
        input_df["PaperlessBilling_Yes"] = (
            1 if PaperlessBilling=="Yes" else 0
        )

    if "PaymentMethod_Credit card (automatic)" in input_df.columns:
        input_df["PaymentMethod_Credit card (automatic)"] = (
            1 if PaymentMethod=="Credit card (automatic)" else 0
        )

    if "PaymentMethod_Electronic check" in input_df.columns:
        input_df["PaymentMethod_Electronic check"] = (
            1 if PaymentMethod=="Electronic check" else 0
        )

    if "PaymentMethod_Mailed check" in input_df.columns:
        input_df["PaymentMethod_Mailed check"] = (
            1 if PaymentMethod=="Mailed check" else 0
        )

    scaled = scaler.transform(input_df)

    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]

    st.divider()

    st.subheader("Prediction Result")

    if probability < 0.30:
        risk = "LOW"
        st.success(f"Risk Level: {risk}")

    elif probability < 0.70:
        risk = "MEDIUM"
        st.warning(f"Risk Level: {risk}")

    else:
        risk = "HIGH"
        st.error(f"Risk Level: {risk}")

    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")

    st.progress(float(probability))       
