import numpy as np
import joblib
from tensorflow.keras.models import load_model


# Load trained model
model = load_model("models/ckd_dnn_model.h5")

# Load scaler
scaler = joblib.load("models/ckd_scaler.pkl")


def predict_kidney_disease(features):

    try:
        input_data = np.array(features).reshape(1, -1)

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0][0]

        if prediction > 0.5:
            result = "Chronic Kidney Disease Detected"
        else:
            result = "No Chronic Kidney Disease Detected"

        return result, float(prediction)

    except Exception as e:
        return "Prediction Failed", str(e)