import numpy as np

# Load feature files
normal = np.load("normal_features.npy")
seizure = np.load("seizure_features.npy")

# Combine features
X = np.vstack((normal, seizure))

# Create labels
y_normal = np.zeros(len(normal))
y_seizure = np.ones(len(seizure))

y = np.concatenate((y_normal, y_seizure))

# Save
np.save("X.npy", X)
np.save("y.npy", y)

print("X shape:", X.shape)
print("y shape:", y.shape)