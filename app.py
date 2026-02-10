# =============================
# Heart Disease Predictor - Streamlit App
# =============================

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# Load models, scaler & selector
# -----------------------------
models_dict = {
    "Logistic Regression": joblib.load("logistic_regression.pkl"),
    "SVC": joblib.load("svc.pkl"),
    "KNN": joblib.load("knn.pkl"),
    "XGBoost": joblib.load("xgboost.pkl")
}

scaler = joblib.load("scaler.pkl")
selector = joblib.load("selector.pkl")

# Load train/test data for metrics
X_train = joblib.load("X_train.pkl")
X_test = joblib.load("X_test.pkl")
y_train = joblib.load("y_train.pkl")
y_test = joblib.load("y_test.pkl")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("❤️ Heart Disease Predictor")

st.write("Enter patient details below and choose a model to predict heart disease risk.")

# -----------------------------
# User Input
# -----------------------------
def user_input_features():
    age = st.number_input("Age", 20, 120, 50)
    sex = st.selectbox("Sex", [1, 0])
    cp = st.selectbox("Chest Pain Type (cp)", [0,1,2,3])
    trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
    restecg = st.selectbox("Resting ECG results (0,1,2)", [0,1,2])
    thalach = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina", [0,1])
    oldpeak = st.number_input("ST depression induced by exercise", 0.0, 10.0, 1.0)
    slope = st.selectbox("Slope of peak exercise ST segment", [0,1,2])
    ca = st.selectbox("Number of major vessels (0-3)", [0,1,2,3])
    thal = st.selectbox("Thalassemia (1=normal,2=fixed,3=reversible)", [1,2,3])
    
    data = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# -----------------------------
# Model Selection
# -----------------------------
model_name = st.selectbox("Select Model", list(models_dict.keys()))
model = models_dict[model_name]

# -----------------------------
# Preprocess Input
# -----------------------------
input_selected = selector.transform(input_df)
input_scaled = scaler.transform(input_selected)

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)[:,1] if hasattr(model, "predict_proba") else None

st.subheader(f"Prediction using {model_name}")
if prediction[0] == 1:
    if prediction_proba is not None:
        st.error(f"⚠️ HIGH risk of Heart Disease (Probability: {prediction_proba[0]:.2f})")
    else:
        st.error("⚠️ HIGH risk of Heart Disease")
else:
    if prediction_proba is not None:
        st.success(f"✅ LOW risk of Heart Disease (Probability: {prediction_proba[0]:.2f})")
    else:
        st.success("✅ LOW risk of Heart Disease")

st.subheader("Input Data")
st.write(input_df)

# -----------------------------
# Show Train & Test Accuracy
# -----------------------------
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = round((y_train_pred == y_train).mean(), 4)
test_acc = round((y_test_pred == y_test).mean(), 4)
st.write(f"Training Accuracy: {train_acc}")
st.write(f"Testing Accuracy: {test_acc}")

# Confusion matrix for test
test_cm = confusion_matrix(y_test, y_test_pred)
st.write("Confusion Matrix (Test Set):")
plt.figure(figsize=(4,3))
sns.heatmap(test_cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease","Disease"],
            yticklabels=["No Disease","Disease"])
plt.ylabel("Actual")
plt.xlabel("Predicted")
st.pyplot(plt)
