import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Load scaler
scaler = pickle.load(open("models/heart_scaler.pkl", "rb"))

# Load trained model
model = load_model("models/heart_disease_dnn_model.h5")


def predict_heart_disease(
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalachh,
        exang,
        oldpeak,
        slope,
        ca,
        thal
):

    # Create input array
    input_data = np.array([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalachh, exang,
        oldpeak, slope, ca, thal
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict probability
    prediction = model.predict(input_scaled)[0][0]

    # Convert to class
    if prediction > 0.5:
        result = "Heart Disease Detected"
    else:
        result = "No Heart Disease"

    return result, float(prediction)