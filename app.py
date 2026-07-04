import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("label_encoders.pkl")

# -----------------------------
# Page Title
# -----------------------------
st.markdown("""
<h1 style='text-align:center;'>
💳 Credit Card Fraud Detection
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center;font-size:18px;margin-bottom:25px;'>
Predict whether a credit card transaction is <b>Fraud</b> or <b>Legitimate</b>.
</div>
""", unsafe_allow_html=True)

# -----------------------------
# Input Fields
# -----------------------------

amt = st.number_input(
    "Transaction Amount ($)",
    min_value=0.0,
    value=100.0,
    step=1.0
)

category = st.selectbox(
    "Merchant Category",
    encoders["category"].classes_
)

gender = st.selectbox(
    "Gender",
    encoders["gender"].classes_
)

state = st.selectbox(
    "State",
    encoders["state"].classes_
)

city_pop = st.number_input(
    "City Population",
    min_value=0,
    value=50000,
    step=1000
)

hour = st.slider(
    "Transaction Hour",
    0,
    23,
    12
)

age = st.slider(
    "Card Holder Age",
    18,
    100,
    30
)

weekend = st.selectbox(
    "Weekend",
    ["No", "Yes"]
)

# -----------------------------
# Predict Button
# -----------------------------

st.write("")

col1, col2, col3 = st.columns([1,1,1])

with col2:
    predict = st.button(
        "Predict",
        use_container_width=True
    )

# -----------------------------
# Prediction
# -----------------------------

if predict:

    # Encode categorical values
    category_encoded = encoders["category"].transform([category])[0]
    gender_encoded = encoders["gender"].transform([gender])[0]
    state_encoded = encoders["state"].transform([state])[0]
    weekend_encoded = 1 if weekend == "Yes" else 0

    # Create dataframe in EXACT training order
    sample = pd.DataFrame({

        "amt":[amt],
        "category":[category_encoded],
        "gender":[gender_encoded],
        "state":[state_encoded],
        "city_pop":[city_pop],
        "Hour":[hour],
        "Age":[age],
        "Weekend":[weekend_encoded]

    })

    # Scale
    sample_scaled = scaler.transform(sample)

    # Predict
    prediction = model.predict(sample_scaled)[0]

    probability = model.predict_proba(sample_scaled)

    confidence = probability[0].max() * 100

    st.write("")

    if prediction == 1:

        st.error("🚨 Fraudulent Transaction Detected")

        st.markdown(
            f"""
            <h3 style='text-align:center;color:red;'>
            Fraud Probability : {confidence:.2f}%
            </h3>
            """,
            unsafe_allow_html=True
        )

    else:

        st.success("✅ Legitimate Transaction")

        st.markdown(
            f"""
            <h3 style='text-align:center;color:green;'>
            Legitimate Probability : {confidence:.2f}%
            </h3>
            """,
            unsafe_allow_html=True
        )