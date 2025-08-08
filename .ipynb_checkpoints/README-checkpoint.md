# 🏠 California Housing Value Prediction App

This project predicts median house values in California using various socio-economic features. It includes a machine learning pipeline with real-time predictions through a Streamlit web app, SHAP-based model explainability, and robust validation for production-like conditions.

---

## 📌 Project Overview

- **Objective:** Predict housing prices using Random Forest Regression.
- **Dataset:** California Housing dataset from Scikit-learn.
- **Key Features:** Median income, house age, average rooms, population, and location (lat/lon).
- **ML Tools:** `scikit-learn`, `joblib`, `shap`, `streamlit`.

---

## 🛠️ Project Structure

Task-5/
├── app.py # Streamlit app for real-time prediction
├── train_model.py # Script for training and saving the pipeline
├── utils.py # SHAP-based explainability function
├── model.joblib # Serialized trained model
├── README.md # Project documentation


---

## 🚀 Getting Started

### 1. 📦 Install Requirements

```bash
pip install scikit-learn shap streamlit matplotlib pandas joblib

### 2. 🧠 Train the Model

```bash
python train_model.py
This creates model.joblib.

### 3. 🌐 Run Streamlit App
```bash
streamlit run app.py

### 🧮 Inputs Used in the App
- **MedInc**: Median Income  
- **HouseAge**: Age of house  
- **AveRooms**: Average rooms per household  
- **AveBedrms**: Average bedrooms per household  
- **Population**: Neighborhood population  
- **AveOccup**: Average occupants  
- **Latitude**, **Longitude**: Geo-coordinates  

---

### 📊 SHAP Explainability
The app visualizes **SHAP Waterfall plots** to show how input features contribute to the final prediction, increasing transparency and trust in the model.

---

### ✅ Model Performance
On test data:
- **RMSE**: √Mean Squared Error  
- **R² Score**: Indicates the amount of variance explained by the model

---

### 🔒 Production Considerations
- Preprocessing and prediction are integrated in a single `Pipeline`.  
- Uses `joblib` for efficient model serialization.  
- Streamlit app includes:
  - Input validation  
  - Real-time predictions  
  - Visual explanations  
- Easily deployable to **Streamlit Cloud** or via **Docker**.

---

### 📘 Conclusion
This project demonstrates an end-to-end regression pipeline with:
- Real-time predictions  
- User-friendly UI  
- Model interpretability  
- Readiness for production deployment using a real-world dataset.
