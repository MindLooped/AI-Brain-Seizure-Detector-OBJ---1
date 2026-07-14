import mne
import numpy as np

print("Loading EEG File...")

raw = mne.io.read_raw_edf(
    "chb01/chb01_03.edf",
    preload=True
)

data = raw.get_data()

print("\nEEG Loaded Successfully")
print("Channels:", data.shape[0])
print("Samples:", data.shape[1])

sampling_rate = int(raw.info['sfreq'])

print("Sampling Rate:", sampling_rate, "Hz")

duration = data.shape[1] / sampling_rate

print("Recording Duration:", duration, "seconds")

window_size = sampling_rate * 5

segments = []

for start in range(
        0,
        data.shape[1] - window_size,
        window_size):

    segment = data[:, start:start+window_size]
    segments.append(segment)

print("Total EEG Segments Created:", len(segments))

print("\nExecution Completed Successfully")