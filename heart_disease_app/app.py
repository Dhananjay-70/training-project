import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "heart_model.pkl")
DATA_PATH = os.path.join(BASE, "data", "heart.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `python train_model.py` first, then restart the app.")
    st.stop()

bundle = load_model()
model = bundle["model"]
data = load_data()

# ---------------- Header ----------------
st.title("❤️ Heart Disease Prediction")
st.caption("Logistic Regression model trained on the UCI Heart Disease dataset")

tab_predict, tab_data, tab_about = st.tabs(["🩺 Predict", "📊 Dataset", "ℹ️ About"])

# ---------------- Predict tab ----------------
with tab_predict:
    st.subheader("Enter patient details")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", 1, 120, 50)
        sex_label = st.selectbox("Sex", ["Female", "Male"])
        cp_label = st.selectbox(
            "Chest Pain Type",
            ["0 - Typical angina", "1 - Atypical angina", "2 - Non-anginal pain", "3 - Asymptomatic"],
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 120)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)

    with c2:
        fbs_label = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        restecg_label = st.selectbox(
            "Resting ECG",
            ["0 - Normal", "1 - ST-T wave abnormality", "2 - Left ventricular hypertrophy"],
        )
        thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
        exang_label = st.selectbox("Exercise Induced Angina", ["No", "Yes"])

    with c3:
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope_label = st.selectbox(
            "Slope of Peak Exercise ST", ["0 - Upsloping", "1 - Flat", "2 - Downsloping"]
        )
        ca = st.selectbox("Major Vessels Colored (0-4)", [0, 1, 2, 3, 4])
        thal_label = st.selectbox(
            "Thalassemia", ["0 - Null", "1 - Fixed defect", "2 - Normal", "3 - Reversible defect"]
        )

    input_data = (
        age,
        1 if sex_label == "Male" else 0,
        int(cp_label[0]),
        trestbps,
        chol,
        1 if fbs_label == "Yes" else 0,
        int(restecg_label[0]),
        thalach,
        1 if exang_label == "Yes" else 0,
        oldpeak,
        int(slope_label[0]),
        ca,
        int(thal_label[0]),
    )

    if st.button("🔍 Predict", type="primary", width="stretch"):
        X_in = pd.DataFrame([input_data], columns=bundle["features"])
        pred = model.predict(X_in)[0]
        proba = model.predict_proba(X_in)[0]

        st.divider()
        r1, r2 = st.columns([2, 1])
        with r1:
            if pred == 1:
                st.error("⚠️ The person **has Heart Disease** (high risk)")
            else:
                st.success("✅ The person **does not have Heart Disease**")
        with r2:
            st.metric("Probability of Heart Disease", f"{proba[1] * 100:.1f}%")
        st.progress(float(proba[1]))
        st.caption("This is a student ML project, not a medical diagnosis. Consult a doctor.")

# ---------------- Dataset tab ----------------
with tab_data:
    st.subheader("Dataset preview")
    st.dataframe(data, width="stretch", height=300)

    d1, d2, d3 = st.columns(3)
    d1.metric("Rows", data.shape[0])
    d2.metric("Columns", data.shape[1])
    d3.metric("Missing values", int(data.isnull().sum().sum()))

    st.subheader("Target distribution")
    counts = data["target"].map({0: "Healthy Heart (0)", 1: "Defective Heart (1)"}).value_counts()
    st.bar_chart(counts)

    st.subheader("Statistical summary")
    st.dataframe(data.describe().T, width="stretch")

# ---------------- About tab ----------------
with tab_about:
    st.subheader("Model performance")
    a1, a2 = st.columns(2)
    a1.metric("Training accuracy", f"{bundle['train_acc'] * 100:.2f}%")
    a2.metric("Test accuracy", f"{bundle['test_acc'] * 100:.2f}%")
    st.markdown(
        """
**Algorithm:** Logistic Regression (with StandardScaler)  
**Split:** 80% train / 20% test (stratified, `random_state=2`)  
**Target:** `1` = Defective Heart, `0` = Healthy Heart
        """
    )
