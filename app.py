
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from PIL import Image

# ------------------------------------
# PAGE CONFIG
# ------------------------------------

icon = Image.open("churn_icon.png")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon=icon,
    layout="wide"
)

# ------------------------------------
# LOAD MODEL FILES
# ------------------------------------

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

# ------------------------------------
# HEADER
# ------------------------------------

st.markdown(
    """
    <h1 style="text-align:center; color:#1f77b4;">
        Customer Churn Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style="text-align:center;">
        Predict whether a customer is likely to churn using Machine Learning.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ------------------------------------
# CUSTOMER INPUTS
# ------------------------------------

col1, col2 = st.columns(2)

with col1:

    SeniorCitizen = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    tenure = st.slider(
        "Tenure (Months)", 0, 72, 24
    )

    MonthlyCharges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    TotalCharges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=2000.0
    )

    gender = st.selectbox(
        "Gender", ["Female", "Male"]
    )

    Partner = st.selectbox(
        "Partner", ["No", "Yes"]
    )

    Dependents = st.selectbox(
        "Dependents", ["No", "Yes"]
    )

    PhoneService = st.selectbox(
        "Phone Service", ["No", "Yes"]
    )

with col2:

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

    DeviceProtection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

    TechSupport = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

st.divider()

col3, col4 = st.columns(2)

with col3:

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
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
    ["No", "Yes"]
)

# ------------------------------------
# PREDICTION
# ------------------------------------

if st.button("Predict Churn", use_container_width=True):

    # Create input dataframe in exact model feature order

    input_df = pd.DataFrame(
        np.zeros((1, len(features))),
        columns=features
    )

    # Numerical features

    input_df["SeniorCitizen"] = SeniorCitizen
    input_df["tenure"] = tenure
    input_df["MonthlyCharges"] = MonthlyCharges
    input_df["TotalCharges"] = TotalCharges

    # Categorical feature encoding

    binary_inputs = {
        "gender_Male": gender == "Male",
        "Partner_Yes": Partner == "Yes",
        "Dependents_Yes": Dependents == "Yes",
        "PhoneService_Yes": PhoneService == "Yes",
        "MultipleLines_Yes": MultipleLines == "Yes",
        "MultipleLines_No phone service": MultipleLines == "No phone service",
        "InternetService_Fiber optic": InternetService == "Fiber optic",
        "InternetService_No": InternetService == "No",
        "Contract_One year": Contract == "One year",
        "Contract_Two year": Contract == "Two year",
        "PaperlessBilling_Yes": PaperlessBilling == "Yes",
        "PaymentMethod_Credit card (automatic)": PaymentMethod == "Credit card (automatic)",
        "PaymentMethod_Electronic check": PaymentMethod == "Electronic check",
        "PaymentMethod_Mailed check": PaymentMethod == "Mailed check"
    }

    for column, value in binary_inputs.items():

        if column in input_df.columns:
            input_df[column] = int(value)

    # Internet-related service encoding

    service_inputs = {
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies
    }

    for col, value in service_inputs.items():

        yes_col = f"{col}_Yes"
        no_net_col = f"{col}_No internet service"

        if yes_col in input_df.columns:
            input_df[yes_col] = int(value == "Yes")

        if no_net_col in input_df.columns:
            input_df[no_net_col] = int(
                value == "No internet service"
            )

    # Tenure group feature engineering
    # Based on the notebook's tenure_group function

    tenure_groups = {
        "TenureGroup_12-24": 12 < tenure <= 24,
        "TenureGroup_24-48": 24 < tenure <= 48,
        "TenureGroup_48-60": 48 < tenure <= 60,
        "TenureGroup_60-72": tenure > 60
    }

    for column, value in tenure_groups.items():

        if column in input_df.columns:
            input_df[column] = int(value)

    # TotalService feature engineering
    # Use the same definition as the notebook

    total_service = (
        int(PhoneService == "Yes")
        + int(OnlineSecurity == "Yes")
        + int(OnlineBackup == "Yes")
        + int(StreamingTV == "Yes")
        + int(StreamingMovies == "Yes")
    )

    if "TotalService" in input_df.columns:
        input_df["TotalService"] = total_service

    # Verify model input columns

    if list(input_df.columns) != list(features):
        st.error("Input feature order does not match the saved model.")
        st.stop()

    # Scaling

    scaled_input = scaler.transform(input_df)

    # Prediction

    prediction = model.predict(scaled_input)[0]

    probability = model.predict_proba(scaled_input)[0][1]

    # ------------------------------------
    # RESULTS
    # ------------------------------------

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
