import tensorflow as tf
import numpy as np
import pickle
from PIL import Image
import os

# base path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# paths
model_path = os.path.join(BASE_DIR, "../models/heart_ecg_model.h5")
label_path = os.path.join(BASE_DIR, "../models/heart_ecg_labels.pkl")

# load model
model = tf.keras.models.load_model(
    model_path,
    compile=False,
    safe_mode=False
)

# load labels
with open(label_path, "rb") as f:
    class_names = pickle.load(f)

IMG_SIZE = 224


# preprocess image
def preprocess_image(image):

    img = Image.open(image).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# prediction function
def predict_heart_ecg(image):

    img = preprocess_image(image)

    predictions = model.predict(img)

    predicted_index = np.argmax(predictions)

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[0][predicted_index])

    return predicted_class, confidence