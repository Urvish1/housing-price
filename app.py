# Predicting House prices in California


import streamlit as st  # to build the web app.
import joblib           # to load the saved machine learning model.
import pandas as pd
import numpy as np
import shap             #for model explanation. # (SHapley Additive exPlanations) 
import matplotlib.pyplot as plt
from utils import explain_prediction

st.set_page_config(page_title="California Housing Predictor", layout="wide")   #Sets the title of the browser tab and makes the layout wide.

# Load pipeline
pipeline = joblib.load('model.joblib')

st.title("🏠 California Housing Price Prediction")
st.markdown("Enter input values to predict housing prices and view SHAP explanations.")

# Input form
with st.form("input_form"):   #Here you build a form 
    MedInc = st.slider("Median Income (10k USD)", 0.5, 15.0, 3.0)   # min_value, max_value, default_value
    HouseAge = st.slider("House Age (years)", 1, 50, 20)
    AveRooms = st.slider("Average Rooms", 1.0, 10.0, 5.0)
    AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
    Population = st.slider("Population", 100, 5000, 1000)
    AveOccup = st.slider("Average Occupants per Household", 1.0, 5.0, 3.0)
    Latitude = st.slider("Latitude", 32.0, 42.0, 35.0)
    Longitude = st.slider("Longitude", -124.0, -114.0, -120.0)

    submitted = st.form_submit_button("Predict")

if submitted:    #Wraps the user input into a table format that the model understands.
    input_data = pd.DataFrame([[
        MedInc, HouseAge, AveRooms, AveBedrms,
        Population, AveOccup, Latitude, Longitude
    ]], columns=[
        'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
        'Population', 'AveOccup', 'Latitude', 'Longitude'
    ])

    # Prediction
    prediction = pipeline.predict(input_data)[0]
    st.success(f"🏡 Predicted Median House Value: ${prediction * 100000:.2f}") #Uses the loaded model to predict the house price and shows it to the user. The                                                                                  result is scaled back by multiplying with 100,000.
    # SHAP
    shap_values, explainer = explain_prediction(input_data)                     #This gets SHAP values, which explain how each input affected the prediction.
    st.subheader("🔍 SHAP Explanation")

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap.Explanation(values=shap_values[0],                #Draws a waterfall plot showing which features pushed the price up or down
                                          base_values=explainer.expected_value,
                                          data=input_data.iloc[0]), max_display=8, show=False)   #MAX-Only the top 8 contributing features
    st.pyplot(fig)

