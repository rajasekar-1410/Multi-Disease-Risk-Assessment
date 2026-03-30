import tensorflow as tf
import numpy as np
import pickle
from PIL import Image
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "../models/kidney_ct_model.h5")
label_path = os.path.join(BASE_DIR, "../models/kidney_ct_labels.pkl")

model = tf.keras.models.load_model(model_path)

with open(label_path, "rb") as f:
    class_names = pickle.load(f)

IMG_SIZE = 224


def preprocess_image(image):
    img = Image.open(image).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def predict_kidney_ct(image):

    img = preprocess_image(image)

    predictions = model.predict(img)

    predicted_index = np.argmax(predictions)

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[0][predicted_index])

    return predicted_class, confidence