import streamlit as st
import pandas as pd
import joblib

# Load saved objects
model = joblib.load("car_modell.pkl")
scaler = joblib.load("scalerr.pkl")
expected_columns = joblib.load("columnss.pkl")

st.title("🚗 Car Price Prediction")
st.markdown("Provide the following details")

# ---------------- INPUTS ----------------
year = st.slider("Manufacturing Year", 1990, 2024, 2015)
mileage = st.number_input("Mileage (km)", 0, 500000, 50000)
tax = st.number_input("Road Tax", 0, 10000, 150)
mpg = st.number_input("Mileage per Gallon (mpg)", 5.0, 100.0, 40.0)
engineSize = st.number_input("Engine Size (Litres)", 0.5, 6.0, 1.5)

fuel = st.selectbox(
    "Fuel Type",
    [c.replace("fuelType_", "") for c in expected_columns if c.startswith("fuelType_")]
)

car_model = st.selectbox(
    "Car Model",
    [c.replace("model_", "") for c in expected_columns if c.startswith("model_")]
)

transmission = st.selectbox(
    "Transmission",
    [c.replace("transmission_", "") for c in expected_columns if c.startswith("transmission_")]
)

# ---------------- PREDICTION ----------------
if st.button("Predict"):

    # Raw input dictionary (heart-app style)
    raw_input = {
        'year': year,
        'mileage': mileage,
        'tax': tax,
        'mpg': mpg,
        'engineSize': engineSize,
        'fuelType_' + fuel: 1,
        'model_' + car_model: 1,
        'transmission_' + transmission: 1
    }

    # Create DataFrame
    input_df = pd.DataFrame([raw_input])

    # Fill missing columns with 0
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns exactly as training
    input_df = input_df[expected_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict price
    prediction = model.predict(scaled_input)[0]

    st.success(f"💰 Estimated Car Price: ₹ {int(prediction):,}")
