from kidney_prediction.predict_kidney import predict_kidney_disease

sample_patient = [
35,     # age
75,     # bp (normal blood pressure)
1.025,  # sg (healthy urine specific gravity)
0,      # al (no albumin in urine)
0,      # su (no sugar in urine)
1,      # rbc (normal)
1,      # pc (normal)
0,      # pcc
0,      # ba
100,    # bgr (normal glucose)
25,     # bu (normal blood urea)
0.9,    # sc (normal creatinine)
140,    # sod
4.0,    # pot
15.5,   # hemo
45,     # pcv
7500,   # wc
5.0,    # rc
0,      # htn (no hypertension)
0,      # dm (no diabetes)
0,      # cad
1,      # appet (good appetite)
0,      # pe
0       # ane
]

result, prob = predict_kidney_disease(sample_patient)

print("Prediction:", result)
print("Probability:", prob)