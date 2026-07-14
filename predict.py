import numpy as np
import joblib

model = joblib.load("seizure_model.pkl")

X = np.load("X.npy")

sample = X[0].reshape(1, -1)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Seizure Detected")
else:
    print("Normal EEG")