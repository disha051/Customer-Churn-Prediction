
import streamlit as st
import pandas as pd
import joblib

# Load saved model and columns
model = joblib.load("models/churn_model.pkl")
model_columns = joblib.load("models/model_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Predict whether a telecom customer is likely to leave the company.")

st.subheader("Enter Customer Details")

# Input fields
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)

phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device_protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=float(monthly * tenure)
)

# Prediction button

if st.button("Predict Churn"):

    # Step 1: Create customer dictionary
    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    # Step 2: Convert dictionary into DataFrame
    input_df = pd.DataFrame([customer])

    # Step 3: Encode categorical columns
    input_df = pd.get_dummies(
        input_df,
        drop_first=True,
        dtype=int
    )

    # Step 4: Match training columns
    input_df = input_df.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Step 5: Predict
    prediction = model.predict(input_df)[0]

    # Step 6: Calculate probability
    probabilities = model.predict_proba(input_df)[0]

    churn_probability = probabilities[1] * 100
    stay_probability = probabilities[0] * 100

    # Step 7: Display result
    st.subheader("Prediction Results")

    if prediction == 1:
        st.error("Customer is likely to Churn!")
    else:
        st.success("Customer is likely to Stay!")

    # Step 8: Display metrics
    col1, col2 = st.columns(2)

    col1.metric("Churn Probability", f"{churn_probability:.2f}%")
    col2.metric("Stay Probability", f"{stay_probability:.2f}%")

    # Step 9: Display chart
    chart_data = pd.DataFrame({
        "Customer Status": ["Churn", "Stay"],
        "Probability": [churn_probability, stay_probability]
    })

    st.bar_chart(chart_data.set_index("Customer Status"))
