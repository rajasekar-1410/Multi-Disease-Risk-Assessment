import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# -------------------------------
# Load trained model
# -------------------------------
model = load_model("models/diabetes_model.h5")

# -------------------------------
# Load scaler
# -------------------------------
with open("models/diabetes_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -------------------------------
# Load feature list
# -------------------------------
with open("models/diabetes_features.pkl", "rb") as f:
    feature_columns = pickle.load(f)


def predict_diabetes(user_inputs):

    # ------------------------------------
    # Create dataframe with all features
    # ------------------------------------
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # ------------------------------------
    # Insert numerical values
    # ------------------------------------
    input_df.at[0, "age"] = user_inputs["age"]
    input_df.at[0, "hypertension"] = user_inputs["hypertension"]
    input_df.at[0, "heart_disease"] = user_inputs["heart_disease"]
    input_df.at[0, "bmi"] = user_inputs["bmi"]
    input_df.at[0, "HbA1c_level"] = user_inputs["HbA1c_level"]
    input_df.at[0, "blood_glucose_level"] = user_inputs["blood_glucose_level"]

    # ------------------------------------
    # Handle gender encoding
    # ------------------------------------
    if user_inputs["gender"] == "Male":
        if "gender_Male" in input_df.columns:
            input_df.at[0, "gender_Male"] = 1

    # ------------------------------------
    # Handle smoking history encoding
    # ------------------------------------
    smoking = user_inputs["smoking_history"]

    col_name = f"smoking_history_{smoking}"

    if col_name in input_df.columns:
        input_df.at[0, col_name] = 1

    # ------------------------------------
    # Scale input
    # ------------------------------------
    input_scaled = scaler.transform(input_df)

    # ------------------------------------
    # Predict
    # ------------------------------------
    probability = model.predict(input_scaled)[0][0]

    risk = "Diabetes Detected" if probability > 0.5 else "No Diabetes"

    return risk, probability