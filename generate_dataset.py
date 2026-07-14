import mne
import numpy as np

NORMAL_FILES = [
    "chb01/chb01_01.edf",
    "chb01/chb01_02.edf",
    "chb01/chb01_03.edf",
    "chb01/chb01_04.edf",
    "chb01/chb01_07.edf"
]

SEIZURE_FILES = [
    "chb01/chb01_15.edf",
    "chb01/chb01_18.edf"
]

SEGMENT_DURATION = 5


def extract_features_from_file(file_path):
    print(f"Processing: {file_path}")

    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

    data = raw.get_data()

    sfreq = int(raw.info["sfreq"])

    window_size = sfreq * SEGMENT_DURATION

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

    return np.array(all_features)


normal_features = []

for file in NORMAL_FILES:
    feats = extract_features_from_file(file)
    normal_features.append(feats)

normal_features = np.vstack(normal_features)

np.save("normal_features.npy", normal_features)

print("Normal Features Shape:", normal_features.shape)


seizure_features = []

for file in SEIZURE_FILES:
    feats = extract_features_from_file(file)
    seizure_features.append(feats)

seizure_features = np.vstack(seizure_features)

np.save("seizure_features.npy", seizure_features)

print("Seizure Features Shape:", seizure_features.shape)

print("Dataset Generation Complete")