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
# Allow importing from project root
# -------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from disease_prediction.predict_disease import predict_disease
from drug_recommendation.recommend_drug import recommend_drugs
from drug_safety.safety_check import check_drug_safety
from diabetes_prediction.predict_diabetes import predict_diabetes
#from heart_prediction.predict_heart import predict_ecg, is_model_available, CLASS_DESCRIPTIONS
from heart_prediction.predict_heart_disease import predict_heart_disease
from heart_prediction.heart_ecg_predict import predict_heart_ecg
from kidney_prediction.predict_kidney import predict_kidney_disease
from kidney_prediction.kidney_ct_predict import predict_kidney_ct

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Disease Risk Assessment & Safe Drug Recommendation",
    layout="wide"
)

st.title("🩺 Disease Risk Assessment & Safe Drug Recommendation System")

st.write(
    "This system provides symptom-based disease risk assessment, "
    "drug recommendation with safety validation, patient-data-based "
    "diabetes risk prediction, and ECG-image-based heart disease detection."
)

st.info(
    "⚠️ Disclaimer: This system is a clinical decision-support tool and "
    "does not replace professional medical diagnosis."
)

# -------------------------------------------------
# Create Tabs
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Disease Prediction",
    "💊 Standalone DDI Checker",
    "🩸 Diabetes Risk Prediction",
    "❤️ Heart Disease Detection",
    "🧠 Kidney Disease Prediction"
])

# =================================================
# TAB 1: SYMPTOM-BASED DISEASE PREDICTION
# =================================================
with tab1:

    # Load symptom list from models folder
    with open("models/symptom_list.pkl", "rb") as f:
        symptom_list = pickle.load(f)

    st.subheader("Select Symptoms (Grouped for Better Experience)")

    BASE_CATEGORIES = {
        "🌡️ General & Systemic": [
            "fever","fatigue","chills","sweating","weight_loss","weight_gain",
            "loss_of_appetite","malaise","lethargy","restlessness","dehydration"
        ],
        "🤧 ENT & Respiratory": [
            "cough","sneezing","breathlessness","wheezing","runny_nose",
            "nasal_congestion","throat_irritation","phlegm",
            "sinus_pressure","chest_congestion"
        ],
        "❤️ Cardiovascular": [
            "chest_pain","palpitations","fast_heart_rate","slow_heart_rate",
            "cold_hands_and_feets","swelling_of_legs","fainting"
        ],
        "🤢 Gastrointestinal": [
            "nausea","vomiting","abdominal_pain","stomach_pain","acidity",
            "diarrhea","constipation","indigestion","bloating",
            "loss_of_taste","loss_of_smell"
        ],
        "🧠 Neurological": [
            "headache","dizziness","seizures","loss_of_balance",
            "tingling","numbness","confusion","blurred_vision","memory_loss"
        ],
        "🧠 Psychological": [
            "anxiety","depression","irritability","mood_swings",
            "insomnia","excessive_sleepiness"
        ],
        "🦴 Musculoskeletal": [
            "joint_pain","muscle_pain","muscle_weakness","stiff_neck",
            "back_pain","neck_pain","cramps"
        ],
        "🧴 Skin & Dermatological": [
            "itching","skin_rash","skin_peeling","red_spots",
            "ulcers_on_tongue","yellowish_skin","dark_urine",
            "bruising","pus_filled_pimples"
        ],
        "🚽 Urinary & Renal": [
            "burning_micturition","frequent_urination",
            "blood_in_urine","foul_smelling_urine"
        ],
        "🧬 Endocrine & Metabolic": [
            "increased_appetite","excessive_hunger",
            "excessive_thirst","polyuria","weight_fluctuations"
        ],
        "🦠 Infection & Others": [
            "swollen_glands","toxic_look_(typhos)",
            "patches_in_throat","high_fever",
            "pain_behind_the_eyes"
        ]
    }

    categorized = {cat: [] for cat in BASE_CATEGORIES}
    uncategorized = []

    for symptom in symptom_list:
        placed = False
        for cat, items in BASE_CATEGORIES.items():
            if symptom in items:
                categorized[cat].append(symptom)
                placed = True
                break
        if not placed:
            uncategorized.append(symptom)

    if uncategorized:
        categorized["📌 Other Symptoms"] = uncategorized

    selected_symptoms = []

    for category, symptoms in categorized.items():
        if symptoms:
            with st.expander(category):
                cols = st.columns(4)
                for i, symptom in enumerate(sorted(symptoms)):
                    with cols[i % 4]:
                        if st.checkbox(
                            symptom.replace("_", " ").title(),
                            key=f"sym_{symptom}"
                        ):
                            selected_symptoms.append(symptom)

    if st.button("Predict Disease"):
        if not selected_symptoms:
            st.warning("⚠️ Please select at least one symptom")
        else:
            top_2_diseases, contributing_symptoms = predict_disease(selected_symptoms)

            st.subheader("🧠 Possible Conditions")
            for idx, (disease, prob) in enumerate(top_2_diseases, start=1):
                st.write(f"**{idx}. {disease} — {prob}%**")

            if top_2_diseases[0][1] < 50:
                st.warning("⚠️ Prediction confidence is moderate. Further tests are recommended.")

            st.subheader("🔍 Contributing Symptoms (from your selection)")
            if contributing_symptoms:
                for sym in contributing_symptoms:
                    st.write(f"- {sym.replace('_', ' ').title()}")
            else:
                st.write("No dominant symptom influence identified.")

            primary_disease = top_2_diseases[0][0]
            drugs = recommend_drugs(primary_disease)

            st.subheader("💊 Recommended Drugs")
            for drug in drugs:
                st.write(f"- {safe_text(drug)}")

            st.subheader("🛡️ Drug Safety Validation")
            safety_messages = check_drug_safety(drugs)

            for msg in safety_messages:
                msg_text = safe_text(msg)
                if msg_text.startswith("⚠️"):
                    st.warning(msg_text)
                else:
                    st.success(msg_text)


# =================================================
# TAB 2: STANDALONE DDI CHECKER
# =================================================
with tab2:
    st.subheader("💊 Standalone Drug–Drug Interaction Checker")

    interaction_df = pd.read_csv("drug_safety/interaction_data.csv")
    all_drugs = sorted(set(interaction_df["drug1"]).union(set(interaction_df["drug2"])))

    selected_drugs = st.multiselect("Select two or more drugs", all_drugs)

    if st.button("Check Drug Interaction"):
        if len(selected_drugs) < 2:
            st.warning("⚠️ Please select at least two drugs")
        else:
            results = check_drug_safety(selected_drugs)
            for res in results:
                if res.startswith("⚠️"):
                    st.warning(res)
                else:
                    st.success(res)

# =================================================
# TAB 3: DIABETES RISK PREDICTION
# =================================================
with tab3:

    st.subheader("🩸 Diabetes Risk Prediction")

    st.write(
        "Enter patient clinical information to estimate the probability of diabetes."
    )

    # -----------------------------
    # User Inputs
    # -----------------------------

    gender = st.selectbox(
        "Gender",
        ["Select Gender", "Female", "Male", "Other"]
    )

    hypertension = st.selectbox(
        "Hypertension",
        ["Select Option", "No", "Yes"]
    )

    heart_disease = st.selectbox(
        "Heart Disease",
        ["Select Option", "No", "Yes"]
    )

    smoking_history = st.selectbox(
        "Smoking History",
        ["Select Smoking History", "never", "former", "current", "ever", "not current"]
    )

    age = st.text_input("Age", "0")

    bmi = st.text_input("BMI", "0.0")

    hba1c = st.text_input("HbA1c Level", "0.0")

    glucose = st.text_input("Blood Glucose Level", "0")

    # -----------------------------
    # Prediction
    # -----------------------------
    if st.button("Predict Diabetes Risk"):

        try:

            if (
                gender == "Select Gender"
                or hypertension == "Select Option"
                or heart_disease == "Select Option"
                or smoking_history == "Select Smoking History"
            ):
                st.warning("⚠️ Please fill all required fields.")
            else:

                user_inputs = {
                    "gender": gender,
                    "age": int(age),
                    "hypertension": 1 if hypertension == "Yes" else 0,
                    "heart_disease": 1 if heart_disease == "Yes" else 0,
                    "bmi": float(bmi),
                    "HbA1c_level": float(hba1c),
                    "blood_glucose_level": int(glucose),
                    "smoking_history": smoking_history
                }

                risk, probability = predict_diabetes(user_inputs)

                st.subheader("Prediction Result")

                if "Detected" in risk:
                    st.error(
                        f"⚠️ Diabetes Detected\n\n"
                        f"Prediction Probability: {probability:.2f}"
                    )
                else:
                    st.success(
                        f"✅ No Diabetes Detected\n\n"
                        f"Prediction Probability: {probability:.2f}"
                    )

        except ValueError:
            st.error("⚠️ Please enter valid numeric values.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")


# =================================================
# TAB 4: HEART DISEASE DETECTION
# =================================================
with tab4:

    st.subheader("❤️ Heart Disease Risk Assessment")

    st.write(
        "This module estimates heart disease risk using patient clinical test values."
    )

    heart_tab1, heart_tab2 = st.tabs([
        "🧪 Clinical Data Prediction",
        "🖼️ ECG Image Analysis "
    ])

    # =================================================
    # SUBTAB 1: CLINICAL DATA PREDICTION
    # =================================================
    with heart_tab1:

        st.markdown("### 🧪 Clinical Heart Disease Risk Prediction")

        st.write(
            "Enter patient clinical measurements typically collected during cardiology evaluation."
        )

        col1, col2, col3 = st.columns(3)

        # COLUMN 1
        with col1:

            age = st.text_input(
                "Age",
                placeholder="Enter age"
            )

            sex = st.selectbox(
                "Sex",
                ["Select Sex", "Female", "Male"]
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [
                    "Select Chest Pain Type",
                    "Typical Angina",
                    "Atypical Angina",
                    "Non-anginal Pain",
                    "Asymptomatic"
                ]
            )

            trestbps = st.text_input(
                "Resting Blood Pressure (mm Hg)",
                placeholder="Example: 120"
            )

            chol = st.text_input(
                "Serum Cholesterol (mg/dl)",
                placeholder="Example: 200"
            )

        # COLUMN 2
        with col2:

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                ["Select Option", "No", "Yes"]
            )

            restecg = st.selectbox(
                "Resting ECG Result",
                [
                    "Select ECG Result",
                    "Normal",
                    "ST-T Wave Abnormality",
                    "Left Ventricular Hypertrophy"
                ]
            )

            thalachh = st.text_input(
                "Maximum Heart Rate Achieved",
                placeholder="Example: 150"
            )

            exang = st.selectbox(
                "Exercise Induced Angina",
                ["Select Option", "No", "Yes"]
            )

        # COLUMN 3
        with col3:

            oldpeak = st.text_input(
                "ST Depression (Oldpeak)",
                placeholder="Example: 1.0"
            )

            slope = st.selectbox(
                "ST Segment Slope",
                ["Select Slope", "Upsloping", "Flat", "Downsloping"]
            )

            ca = st.text_input(
                "Number of Major Vessels (0–3)",
                placeholder="Example: 0"
            )

            thal = st.selectbox(
                "Thalassemia",
                ["Select Thalassemia", "Normal", "Fixed Defect", "Reversible Defect"]
            )

        # -----------------------------
        # PREDICTION
        # -----------------------------
        if st.button("Predict Heart Disease Risk"):

            try:

                if (
                    sex == "Select Sex"
                    or cp == "Select Chest Pain Type"
                    or fbs == "Select Option"
                    or restecg == "Select ECG Result"
                    or exang == "Select Option"
                    or slope == "Select Slope"
                    or thal == "Select Thalassemia"
                ):
                    st.warning("⚠️ Please fill all required fields.")
                else:

                    age = int(age)
                    trestbps = int(trestbps)
                    chol = int(chol)
                    thalachh = int(thalachh)
                    oldpeak = float(oldpeak)
                    ca = int(ca)

                    sex_val = 1 if sex == "Male" else 0
                    fbs_val = 1 if fbs == "Yes" else 0
                    exang_val = 1 if exang == "Yes" else 0

                    cp_map = {
                        "Typical Angina": 0,
                        "Atypical Angina": 1,
                        "Non-anginal Pain": 2,
                        "Asymptomatic": 3
                    }

                    restecg_map = {
                        "Normal": 0,
                        "ST-T Wave Abnormality": 1,
                        "Left Ventricular Hypertrophy": 2
                    }

                    slope_map = {
                        "Upsloping": 0,
                        "Flat": 1,
                        "Downsloping": 2
                    }

                    thal_map = {
                        "Normal": 1,
                        "Fixed Defect": 2,
                        "Reversible Defect": 3
                    }

                    result, probability = predict_heart_disease(
                        age,
                        sex_val,
                        cp_map[cp],
                        trestbps,
                        chol,
                        fbs_val,
                        restecg_map[restecg],
                        thalachh,
                        exang_val,
                        oldpeak,
                        slope_map[slope],
                        ca,
                        thal_map[thal]
                    )

                    st.subheader("Prediction Result")

                    if "Detected" in result:
                        st.error(
                            f"⚠️ {result}\n\nRisk Probability: {probability:.2f}"
                        )
                    else:
                        st.success(
                            f"✅ {result}\n\nRisk Probability: {probability:.2f}"
                        )

            except ValueError:
                st.error("⚠️ Please enter valid numeric values.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # =================================================
    # SUBTAB 2: ECG PLACEHOLDER
    # =================================================
    with heart_tab2:

        st.subheader("🖼️ ECG Image-Based Heart Disease Detection")

        st.write(
            "Upload an ECG image to detect potential heart abnormalities using a deep learning model."
        )

        uploaded_image = st.file_uploader(
            "Upload ECG Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_image is not None:

            st.image(uploaded_image, caption="Uploaded ECG Image", use_container_width=True)

            if st.button("Analyze ECG Image"):

                with st.spinner("Analyzing ECG image..."):

                    prediction, confidence = predict_heart_ecg(uploaded_image)

                st.success("Analysis Complete")

                st.markdown("### Prediction Result")

                st.write(f"**Detected Condition:** {prediction}")
                st.write(f"**Confidence:** {confidence:.2%}")

                # 🔥 Medical Interpretation Layer (VERY IMPORTANT FOR PROJECT VALUE)
                if prediction.lower() == "normal":
                    st.success("✅ No significant heart abnormality detected.")
                else:
                    st.error("⚠️ Possible heart abnormality detected. Please consult a cardiologist.")

# =================================================
# TAB 5: KIDNEY DISEASE DETECTION
# =================================================
with tab5:

    st.subheader("🧠 Chronic Kidney Disease Risk Assessment")

    st.write(
        "This module provides two ways to assess kidney disease risk:\n\n"
        "• **Clinical Data Prediction** using laboratory values\n"
        "• **Medical Image Analysis** CT  "
    )

    kidney_tab1, kidney_tab2 = st.tabs([
        "🧪 Clinical Data Prediction",
        "🖼️ Medical Image Analysis "
    ])

    # -------------------------------------------------
    # KIDNEY SUBTAB 1: CLINICAL DATA
    # -------------------------------------------------
    with kidney_tab1:

        st.markdown("### 🧪 Clinical Kidney Disease Risk Prediction")

        st.write(
            "Enter clinical laboratory values used in nephrology diagnosis."
        )

        col1, col2, col3 = st.columns(3)

        # COLUMN 1
        with col1:

            age = st.text_input("Age", placeholder="Example: 45")

            bp = st.text_input("Blood Pressure", placeholder="Example: 80")

            sg = st.text_input("Specific Gravity", placeholder="Example: 1.02")

            al = st.text_input("Albumin", placeholder="Example: 1")

            su = st.text_input("Sugar", placeholder="Example: 0")

            rbc = st.selectbox(
                "Red Blood Cells",
                ["Select", "Normal", "Abnormal"]
            )

            pc = st.selectbox(
                "Pus Cells",
                ["Select", "Normal", "Abnormal"]
            )

            pcc = st.selectbox(
                "Pus Cell Clumps",
                ["Select", "No", "Yes"]
            )

        # COLUMN 2
        with col2:

            ba = st.selectbox(
                "Bacteria",
                ["Select", "No", "Yes"]
            )

            bgr = st.text_input("Blood Glucose Random", placeholder="Example: 120")

            bu = st.text_input("Blood Urea", placeholder="Example: 36")

            sc = st.text_input("Serum Creatinine", placeholder="Example: 1.2")

            sod = st.text_input("Sodium", placeholder="Example: 138")

            pot = st.text_input("Potassium", placeholder="Example: 4.5")

            hemo = st.text_input("Hemoglobin", placeholder="Example: 15")

            pcv = st.text_input("Packed Cell Volume", placeholder="Example: 44")

        # COLUMN 3
        with col3:

            wc = st.text_input("White Blood Cell Count", placeholder="Example: 7800")

            rc = st.text_input("Red Blood Cell Count", placeholder="Example: 5.2")

            htn = st.selectbox(
                "Hypertension",
                ["Select", "No", "Yes"]
            )

            dm = st.selectbox(
                "Diabetes Mellitus",
                ["Select", "No", "Yes"]
            )

            cad = st.selectbox(
                "Coronary Artery Disease",
                ["Select", "No", "Yes"]
            )

            appet = st.selectbox(
                "Appetite",
                ["Select", "Good", "Poor"]
            )

            pe = st.selectbox(
                "Pedal Edema",
                ["Select", "No", "Yes"]
            )

            ane = st.selectbox(
                "Anemia",
                ["Select", "No", "Yes"]
            )

        if st.button("Predict Kidney Disease Risk"):

            try:

                rbc_val = 1 if rbc == "Normal" else 0
                pc_val = 1 if pc == "Normal" else 0
                pcc_val = 1 if pcc == "Yes" else 0
                ba_val = 1 if ba == "Yes" else 0

                htn_val = 1 if htn == "Yes" else 0
                dm_val = 1 if dm == "Yes" else 0
                cad_val = 1 if cad == "Yes" else 0
                appet_val = 1 if appet == "Good" else 0
                pe_val = 1 if pe == "Yes" else 0
                ane_val = 1 if ane == "Yes" else 0

                patient_data = [
                    float(age), float(bp), float(sg), float(al), float(su),
                    rbc_val, pc_val, pcc_val, ba_val,
                    float(bgr), float(bu), float(sc), float(sod), float(pot),
                    float(hemo), float(pcv), float(wc), float(rc),
                    htn_val, dm_val, cad_val, appet_val, pe_val, ane_val
                ]

                result, probability = predict_kidney_disease(patient_data)

                st.subheader("Prediction Result")

                if "Detected" in result:
                    st.error(
                        f"⚠️ {result}\n\nRisk Probability: {probability:.4f}"
                    )
                else:
                    st.success(
                        f"✅ {result}\n\nRisk Probability: {probability:.4f}"
                    )

            except ValueError:
                st.error("⚠️ Please enter valid numeric values.")

    # -------------------------------------------------
    # KIDNEY SUBTAB 2: IMAGE ANALYSIS
    # -------------------------------------------------
    with kidney_tab2:

        st.subheader("Kidney CT Image Analysis")

        st.write(
            "Upload a kidney CT scan image to detect potential abnormalities "
            "such as cyst, tumor, or kidney stone."
        )

        uploaded_image = st.file_uploader(
            "Upload CT Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_image is not None:

            st.image(uploaded_image, caption="Uploaded CT Image", use_container_width=True)

            if st.button("Analyze CT Image"):

                with st.spinner("Analyzing CT scan..."):

                    prediction, confidence = predict_kidney_ct(uploaded_image)

                st.success("Analysis Complete")

                st.markdown("### Prediction Result")

                st.write(f"**Detected Condition:** {prediction}")
                st.write(f"**Confidence:** {confidence:.2%}")