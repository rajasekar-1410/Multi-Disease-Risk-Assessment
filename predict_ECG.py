import numpy as np
import pickle
import sys
import os
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# =========================
# LOAD MODEL & LABELS
# =========================

MODEL_PATH = "models/ecg_model_fixed.h5"
LABEL_PATH = "models/ecg_labels.pkl"

if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found!")
    sys.exit()

if not os.path.exists(LABEL_PATH):
    print("❌ Label file not found!")
    sys.exit()

model = load_model(MODEL_PATH, compile=False)

with open(LABEL_PATH, "rb") as f:
    class_names = pickle.load(f)

print("✅ Model and labels loaded successfully")
print("Classes:", class_names)


# =========================
# INTERPRETATION FUNCTION
# =========================

def interpret_result(pred_class):
    mapping = {
        "N": "Normal Heartbeat ✅",
        "S": "Supraventricular Abnormality ⚠️",
        "V": "Ventricular Abnormality ⚠️",
        "F": "Fusion Beat ⚠️",
        "Q": "Unknown Condition ❓",
        "M": "Modified/Other Abnormality ⚠️"
    }
    return mapping.get(pred_class, "Unknown")


# =========================
# PREDICTION FUNCTION
# =========================

def predict_ecg(img_path):
    try:
        img = image.load_img(img_path, target_size=(224, 224))
    except:
        print("❌ Error loading image!")
        sys.exit()

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    predicted_class = class_names[class_index]

    return predicted_class, confidence, img


# =========================
# MAIN FUNCTION
# =========================

def main():
    if len(sys.argv) < 2:
        print("❗ Usage: python predict_ecg.py <image_path>")
        sys.exit()

    img_path = sys.argv[1]

    if not os.path.exists(img_path):
        print("❌ Image file not found!")
        sys.exit()

    pred_class, conf, img = predict_ecg(img_path)
    result = interpret_result(pred_class)

    print("\n=========================")
    print("🫀 ECG Prediction Result")
    print("=========================")
    print("Class:", pred_class)
    print("Interpretation:", result)
    print(f"Confidence: {conf:.4f}")
    print("=========================\n")

    # Show image
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"{result} ({conf:.2f})")
    plt.show()


# =========================
# RUN
# =========================

if __name__ == "__main__":
    main()