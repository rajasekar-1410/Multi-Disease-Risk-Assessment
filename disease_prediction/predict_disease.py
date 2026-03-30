import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pickle
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model


# -------------------------------------------------
# Load trained ANN model
# -------------------------------------------------
MODEL_PATH = os.path.join("models", "disease_prediction_model.h5")
SYMPTOM_PATH = os.path.join("models", "symptom_list.pkl")
ENCODER_PATH = os.path.join("models", "label_encoder.pkl")

model = load_model(MODEL_PATH)

with open(SYMPTOM_PATH, "rb") as f:
    symptom_list = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)


# -------------------------------------------------
# Prediction function
# -------------------------------------------------
def predict_disease(selected_symptoms):

    # Create binary symptom vector
    input_vector = [1 if symptom in selected_symptoms else 0 for symptom in symptom_list]

    input_data = pd.DataFrame([input_vector], columns=symptom_list)

    # Predict probabilities
    probabilities = model.predict(input_data)[0]

    # Get top 2 predictions
    top_indices = np.argsort(probabilities)[::-1][:2]

    top_2_diseases = []

    for i in top_indices:
        disease = label_encoder.inverse_transform([i])[0]
        probability = round(probabilities[i] * 100, 2)

        top_2_diseases.append((disease, probability))

    contributing_symptoms = selected_symptoms

    return top_2_diseases, contributing_symptoms