# ===========================================
# TELCO CUSTOMER CHURN PREDICTION - Streamlit
# ===========================================
import streamlit as st
import pandas as pd
import pickle

# Load trained model
model_path = "churn_model.pkl"
with open(model_path, "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Telco Churn Prediction", layout="centered")
st.title("📊 Telco Customer Churn Prediction")
st.write("Enter customer details below to predict whether the customer is likely to churn.")

# --- Input form ---
with st.form("churn_form"):
    # Numeric Inputs
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1000.0)

    # Categorical Inputs
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
    device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    submitted = st.form_submit_button("🔮 Predict")

# --- Prediction ---
if submitted:
    # Build input DataFrame
    input_dict = {
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges],
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
    }

    input_df = pd.DataFrame.from_dict(input_dict)

    # --- Recreate feature engineering ---
    # tenure_group
    bins = [0, 12, 24, 48, 999]
    labels = ['0-12','13-24','25-48','49+']
    input_df['tenure_group'] = pd.cut(input_df['tenure'], bins=bins, labels=labels, include_lowest=True)

    # num_services
    service_cols = [
        'PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies'
    ]

    def service_flag(row, col):
        v = row[col]
        if pd.isnull(v): return 0
        if col == 'InternetService':
            return 0 if v.lower() in ('no', 'none') else 1
        return 1 if str(v).lower() == 'yes' else 0

    input_df['num_services'] = input_df.apply(lambda r: sum(service_flag(r, c) for c in service_cols), axis=1)

    # avg_charge_per_tenure
    input_df['avg_charge_per_tenure'] = input_df['MonthlyCharges'] / (input_df['tenure'] + 1)

    # --- Predict ---
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # Show results
    st.subheader("📌 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ The customer is **likely to churn** (Probability: {probability:.2f})")
    else:
        st.success(f"✅ The customer is **not likely to churn** (Probability: {probability:.2f})")
