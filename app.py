"""Streamlit app:  streamlit run app.py   (run `python train.py` first)"""
import json
import os

import streamlit as st

from common import METRICS_PATH, OUT_DIR
from predict import predict_patient

st.set_page_config(page_title="Heart Disease Risk", page_icon="🫀", layout="wide")
st.title("🫀 Heart Disease Risk Predictor")
st.caption("Educational project - not a medical device. Not a substitute for a clinician.")

tab1, tab2 = st.tabs(["Predict", "Model performance"])

with tab1:
    c1, c2, c3 = st.columns(3)
    age = c1.slider("Age", 20, 90, 55)
    sex = c1.selectbox("Sex", {0: "Female", 1: "Male"}.items(), format_func=lambda x: x[1])[0]
    cp = c1.selectbox("Chest pain type", {1: "Typical angina", 2: "Atypical angina",
                      3: "Non-anginal pain", 4: "Asymptomatic"}.items(), format_func=lambda x: x[1])[0]
    trestbps = c2.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = c2.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = c2.selectbox("Fasting blood sugar > 120 mg/dl", {0: "No", 1: "Yes"}.items(), format_func=lambda x: x[1])[0]
    restecg = c2.selectbox("Resting ECG", {0: "Normal", 1: "ST-T abnormality",
                           2: "LV hypertrophy"}.items(), format_func=lambda x: x[1])[0]
    thalach = c3.slider("Max heart rate achieved", 60, 210, 150)
    exang = c3.selectbox("Exercise-induced angina", {0: "No", 1: "Yes"}.items(), format_func=lambda x: x[1])[0]
    oldpeak = c3.slider("ST depression (oldpeak)", 0.0, 7.0, 1.0, 0.1)
    slope = c3.selectbox("ST slope", {1: "Upsloping", 2: "Flat", 3: "Downsloping"}.items(), format_func=lambda x: x[1])[0]
    ca = c3.selectbox("Major vessels coloured (0-3)", [None, 0, 1, 2, 3], format_func=lambda x: "Unknown" if x is None else str(x))
    thal = c3.selectbox("Thalassemia", [None, 3, 6, 7], format_func=lambda x: {None: "Unknown", 3: "Normal",
                        6: "Fixed defect", 7: "Reversible defect"}[x])

    if st.button("Predict risk", type="primary"):
        try:
            r = predict_patient(dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                                     restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                                     slope=slope, ca=float("nan") if ca is None else ca,
                                     thal=float("nan") if thal is None else thal))
            st.metric("Estimated probability of heart disease", f"{r['probability']:.0%}")
            st.progress(min(r["probability"], 1.0))
            (st.error if r["flagged"] else st.success)(f"Risk band: **{r['band']}**"
                + (" - consider clinical follow-up." if r["flagged"] else ""))
        except FileNotFoundError:
            st.warning("No trained model found. Run `python train.py` first.")

with tab2:
    if os.path.exists(METRICS_PATH):
        st.json(json.load(open(METRICS_PATH)))
        for img in ("evaluation.png", "feature_importance.png"):
            if os.path.exists(f"{OUT_DIR}/{img}"):
                st.image(f"{OUT_DIR}/{img}")
    else:
        st.info("Train the model to see metrics.")
