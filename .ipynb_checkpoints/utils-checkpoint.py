
import shap
import joblib
import pandas as pd

# Load model
pipeline = joblib.load('model.joblib')
model = pipeline.named_steps['model']

def explain_prediction(input_df):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    return shap_values, explainer
