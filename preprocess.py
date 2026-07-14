import mne
import numpy as np

print("Loading EEG File...")

# Load EEG file
raw = mne.io.read_raw_edf(
    "chb01/chb01_03.edf",
    preload=True
)

# Extract EEG data
data = raw.get_data()

print("Original EEG Shape:", data.shape)

# Sampling rate
sampling_rate = int(raw.info['sfreq'])

print("Sampling Rate:", sampling_rate)

# Create 5-second windows
window_size = sampling_rate * 5

segments = []

for start in range(
        0,
        data.shape[1] - window_size,
        window_size):

    segment = data[:, start:start + window_size]

    segments.append(segment)

segments = np.array(segments)

print("Segments Created:", len(segments))
print("Segment Shape:", segments.shape)

# Save segments
np.save("segments.npy", segments)

print("Segments saved as segments.npy")
print("Preprocessing Completed Successfully")