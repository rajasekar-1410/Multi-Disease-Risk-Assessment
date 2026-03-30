import streamlit as st
import pickle
import sys
import os
import pandas as pd
from PIL import Image

# -------------------------------------------------
# Utility
# -------------------------------------------------
def safe_text(value):
    try:
        if value is None:
            return ""
        if isinstance(value, (list, tuple, set)):
            return ", ".join([str(v) for v in value])
        if isinstance(value, dict):
            return str(value)
        return str(value)
    except Exception:
        return ""

# -------------------------------------------------
# Import modules
# -------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from disease_prediction.predict_disease import predict_disease
from drug_recommendation.recommend_drug import recommend_drugs
from drug_safety.safety_check import check_drug_safety
from diabetes_prediction.predict_diabetes import predict_diabetes
from heart_prediction.predict_heart_disease import predict_heart_disease
from kidney_prediction.predict_kidney import predict_kidney_disease
from kidney_prediction.kidney_ct_predict import predict_kidney_ct

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(page_title="Disease System", layout="wide")

# -------------------------------------------------
# SESSION STATE NAVIGATION
# -------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

def go(page):
    st.session_state.page = page

# -------------------------------------------------
# HOME PAGE (🔥 CLEAN UI)
# -------------------------------------------------
if st.session_state.page == "home":

    st.markdown("<h1 style='text-align:center;'>🩺 Disease Risk Assessment System</h1>", unsafe_allow_html=True)

    st.markdown(
        "<p style='text-align:center;'>AI-powered disease prediction, drug safety, and medical analysis platform</p>",
        unsafe_allow_html=True
    )

    st.info("⚠️ This is a clinical decision-support tool and does not replace professional diagnosis.")

    st.write("")
    st.write("")

    col1, col2, col3 = st.columns(3)
    col4, col5 = st.columns(2)

    with col1:
        if st.button("🧠 Disease Prediction", use_container_width=True):
            go("disease")

    with col2:
        if st.button("💊 Drug Safety Checker", use_container_width=True):
            go("drug")

    with col3:
        if st.button("🩸 Diabetes Prediction", use_container_width=True):
            go("diabetes")

    with col4:
        if st.button("❤️ Heart Disease", use_container_width=True):
            go("heart")

    with col5:
        if st.button("🧬 Kidney Disease", use_container_width=True):
            go("kidney")

# =================================================
# DISEASE PREDICTION PAGE
# =================================================
elif st.session_state.page == "disease":

    st.button("⬅ Back", on_click=go, args=("home",))

    with open("models/symptom_list.pkl", "rb") as f:
        symptom_list = pickle.load(f)

    st.subheader("Select Symptoms")

    BASE_CATEGORIES = {
        "General": ["fever","fatigue","chills"],
    }

    selected_symptoms = []

    for symptom in symptom_list:
        if st.checkbox(symptom.replace("_"," ").title(), key=symptom):
            selected_symptoms.append(symptom)

    if st.button("Predict Disease"):
        if not selected_symptoms:
            st.warning("Select symptoms")
        else:
            top_2_diseases, contributing_symptoms = predict_disease(selected_symptoms)

            for disease, prob in top_2_diseases:
                st.write(f"{disease} - {prob}%")

            primary_disease = top_2_diseases[0][0]
            drugs = recommend_drugs(primary_disease)

            st.subheader("Drugs")
            for d in drugs:
                st.write(d)

            st.subheader("Safety")
            results = check_drug_safety(drugs)
            for r in results:
                st.write(r)

# =================================================
# DRUG CHECK PAGE
# =================================================
elif st.session_state.page == "drug":

    st.button("⬅ Back", on_click=go, args=("home",))

    interaction_df = pd.read_csv("drug_safety/interaction_data.csv")
    all_drugs = sorted(set(interaction_df["drug1"]).union(set(interaction_df["drug2"])))

    selected = st.multiselect("Select Drugs", all_drugs)

    if st.button("Check"):
        results = check_drug_safety(selected)
        for r in results:
            st.write(r)

# =================================================
# DIABETES PAGE
# =================================================
elif st.session_state.page == "diabetes":

    st.button("⬅ Back", on_click=go, args=("home",))

    age = st.text_input("Age")
    bmi = st.text_input("BMI")

    if st.button("Predict"):
        data = {
            "gender": "Male",
            "age": int(age),
            "hypertension": 0,
            "heart_disease": 0,
            "bmi": float(bmi),
            "HbA1c_level": 5.5,
            "blood_glucose_level": 100,
            "smoking_history": "never"
        }

        result, prob = predict_diabetes(data)
        st.write(result, prob)

# =================================================
# HEART PAGE
# =================================================
elif st.session_state.page == "heart":

    st.button("⬅ Back", on_click=go, args=("home",))

    st.subheader("Heart Disease")

    age = st.text_input("Age")

    if st.button("Predict"):
        result, prob = predict_heart_disease(50,1,0,120,200,0,0,150,0,1.0,1,0,1)
        st.write(result, prob)

# =================================================
# KIDNEY PAGE
# =================================================
elif st.session_state.page == "kidney":

    st.button("⬅ Back", on_click=go, args=("home",))

    st.subheader("Kidney Disease")

    if st.button("Predict"):
        result, prob = predict_kidney_disease([1]*24)
        st.write(result, prob)