import numpy as np
import pickle
import sys
import os
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout

# =========================
# PATHS
# =========================
WEIGHTS_PATH = "models/ecg.weights.h5"
LABEL_PATH = "models/ecg_labels.pkl"

# =========================
# CHECK FILES
# =========================
if not os.path.exists(WEIGHTS_PATH):
    print("❌ Weights file not found!")
    sys.exit()

if not os.path.exists(LABEL_PATH):
    print("❌ Label file not found!")
    sys.exit()

# =========================
# LOAD LABELS
# =========================
with open(LABEL_PATH, "rb") as f:
    class_names = pickle.load(f)

print("✅ Labels Loaded:", class_names)

# =========================
# BUILD MODEL (same as training)
# =========================
base_model = MobileNetV2(
    weights=None,
    include_top=False,
    input_shape=(224, 224, 3)
)

for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Load weights
model.load_weights(WEIGHTS_PATH)

print("✅ Model Loaded Successfully")

# =========================
# INTERPRETATION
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
    print("📸 Loading image...")

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    print("🧠 Predicting...")

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    predicted_class = class_names[class_index]

    return predicted_class, confidence, img

# =========================
# MAIN
# =========================
def main():
    print("🚀 ECG Prediction Script Started")

    if len(sys.argv) < 2:
        print("❗ Usage: python new.py <image_path>")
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
# RUN (UPDATED - NO ARGUMENT NEEDED)
# =========================

if __name__ == "__main__":
    print("🚀 ECG Prediction Script Started")

    # 👉 GIVE YOUR IMAGE PATH HERE
    img_path = "C:\\Users\\acer\\Desktop\\Disease-Prediction-and-Drug-Recommendation\\test _image\\sample2.png"   # change this if needed

    if not os.path.exists(img_path):
        print("❌ Image file not found! Check path:", img_path)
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