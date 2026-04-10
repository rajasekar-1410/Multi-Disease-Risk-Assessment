import tensorflow as tf
import numpy as np
import pickle
from PIL import Image
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "../models/ecg.weights.h5")
label_path = os.path.join(BASE_DIR, "../models/ecg_labels.pkl")

IMG_SIZE = 224

# ------------------------------
# 🔥 Rebuild Model Architecture
# ------------------------------
def build_model(num_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs)

    return model


# Load labels
with open(label_path, "rb") as f:
    class_names = pickle.load(f)

num_classes = len(class_names)

# Build + load weights
model = build_model(num_classes)
model.load_weights(model_path)

# ---------------------------
# Image Preprocessing
# ---------------------------
def preprocess_image(image):
    img = Image.open(image).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ---------------------------
# Prediction Function
# ---------------------------
def predict_heart_ecg(image):
    img = preprocess_image(image)

    predictions = model.predict(img)

    predicted_index = np.argmax(predictions)
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index])

    return predicted_class, confidence