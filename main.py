import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import streamlit as st

def indian(n):
    s = str(int(n))
    out = s[-3:]
    s = s[:-3]
    while len(s) > 0:
        out = s[-2:] + ',' + out
        s = s[:-2]
    return out
st.title("🚗 Car Price Prediction")

st.markdown("Enter the car details below:")

with st.form(key='car_form'):
    brand = st.selectbox("Brand", ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Other'])
    model_name = st.text_input("Model Name")
    vehicle_age = st.number_input("Vehicle Age (years)", min_value=0, max_value=30, value=5)
    km_driven = st.number_input("KM Driven", min_value=0, max_value=1000000, value=20000)
    seller_type = st.selectbox("Seller Type", ['Individual', 'Dealer', 'Trustmark Dealer'])
    fuel_type = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'Electric'])
    transmission_type = st.selectbox("Transmission Type", ['Manual', 'Automatic'])
    mileage = st.number_input("Mileage (km/l)", min_value=0.0, max_value=50.0, value=18.0)
    engine = st.number_input("Engine (CC)", min_value=0, max_value=5000, value=1200)
    max_power = st.number_input("Max Power (BHP)", min_value=0.0, max_value=1000.0, value=80.0)
    seats = st.number_input("Seats", min_value=2, max_value=12, value=5)

    submit_button = st.form_submit_button(label='Predict Price')
if submit_button:
    new_df = pd.DataFrame({
        'brand': [brand],
        'model': [model_name],
        'vehicle_age': [vehicle_age],
        'km_driven': [km_driven],
        'seller_type': [seller_type],
        'fuel_type': [fuel_type],
        'transmission_type': [transmission_type],
        'mileage': [mileage],
        'engine': [engine],
        'max_power': [max_power],
        'seats': [seats]
    })

    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    # Encode categorical columns
    for col in ['brand', 'model']:
        new_df[col] = new_df[col].apply(
            lambda x: encoders[col].transform([x])[0]
            if x in encoders[col].classes_
            else -1
        )

    # Preprocess & predict
    new_df = preprocessor.transform(new_df)
    prediction = model.predict(new_df)

    st.success(f"💰 Estimated Car Price: ₹ {indian(prediction[0])}")
    


    
