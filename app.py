import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("breast_cancer_model.pkl")

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")

st.title("🩺 Breast Cancer Prediction System")
st.write("This app predicts whether a breast tumor is **Benign** or **Malignant** using Machine Learning.")

st.sidebar.header("Enter Tumor Features")

def user_input_features():
    features = []

    feature_names = [
        "radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean",
        "compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean",
        "radius_se","texture_se","perimeter_se","area_se","smoothness_se",
        "compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se",
        "radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst",
        "compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"
    ]

    for feature in feature_names:
        value = st.sidebar.number_input(feature, value=0.0)
        features.append(value)

    return np.array([features])

input_data = user_input_features()

if st.button("Predict"):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error("🔴 **Malignant Tumor Detected**")
    else:
        st.success("🟢 **Benign Tumor Detected**")

    st.write("### Prediction Confidence")
    st.write(f"Benign Probability: {prediction_proba[0][0]:.2f}")
    st.write(f"Malignant Probability: {prediction_proba[0][1]:.2f}")

