from kidney_prediction.predict_kidney import predict_kidney_disease

sample_patient = [
45,      # age
80,      # bp
1.02,    # sg
1,       # al
0,       # su
1,       # rbc
1,       # pc
0,       # pcc
0,       # ba
121,     # bgr
36,      # bu
1.2,     # sc
138,     # sod
4.5,     # pot
15,      # hemo
44,      # pcv
7800,    # wc
5.2,     # rc
1,       # htn
0,       # dm
0,       # cad
1,       # appet
0,       # pe
0       # ane
]

result, prob = predict_kidney_disease(sample_patient)

print("Prediction:", result)
print("Probability:", prob)