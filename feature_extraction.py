import numpy as np

print("Loading Segments...")

segments = np.load("segments.npy")

print("Segments Shape:", segments.shape)

features = []

for segment in segments:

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

    features.append(segment_features)

features = np.array(features)

print("Feature Matrix Shape:", features.shape)

np.save("features.npy", features)

print("Features saved as features.npy")