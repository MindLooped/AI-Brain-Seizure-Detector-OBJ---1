import sys
import mne
import numpy as np
import joblib

if len(sys.argv) != 2:
    print("Usage: python3 predict_edf.py <edf_file>")
    sys.exit(1)

EDF_FILE = sys.argv[1]

print(f"\nAnalyzing: {EDF_FILE}")

model = joblib.load("seizure_model.pkl")

raw = mne.io.read_raw_edf(
    EDF_FILE,
    preload=True,
    verbose=False
)

data = raw.get_data()
sfreq = int(raw.info["sfreq"])

window_size = sfreq * 5

all_features = []

for start in range(0, data.shape[1] - window_size, window_size):

    segment = data[:, start:start + window_size]

    segment_features = []

    for channel in segment:

        mean = np.mean(channel)
        std = np.std(channel)
        var = np.var(channel)
        energy = np.sum(channel ** 2)
        rms = np.sqrt(np.mean(channel ** 2))

        segment_features.extend([
            mean,
            std,
            var,
            energy,
            rms
        ])

    all_features.append(segment_features)

X = np.array(all_features)

predictions = model.predict(X)

seizure_count = np.sum(predictions == 1)
normal_count = np.sum(predictions == 0)

percentage = seizure_count / len(predictions)

print(f"Total Segments   : {len(predictions)}")
print(f"Seizure Segments : {seizure_count}")
print(f"Normal Segments  : {normal_count}")
print(f"Seizure %        : {percentage*100:.2f}%")

if percentage > 0.10:
    print("\n🚨 Possible Seizure Detected")
else:
    print("\n✅ Normal EEG")