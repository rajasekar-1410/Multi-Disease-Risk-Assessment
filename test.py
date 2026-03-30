from heart_prediction.heart_ecg_predict import predict_heart_ecg

prediction, confidence = predict_heart_ecg("test_image.jpg")

print(prediction, confidence)
