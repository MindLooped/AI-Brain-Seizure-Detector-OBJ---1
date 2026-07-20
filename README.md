# AI-Brain-Seizure-Detector-OBJ---1
# AI Brain Seizure Detector

An AI/ML-based prototype for detecting seizure-like activity from EEG (Electroencephalogram) recordings using the **CHB-MIT Scalp EEG Dataset**.

The system processes EEG recordings stored in EDF format, divides them into 5-second segments, extracts statistical features, and uses a trained Random Forest classifier to classify EEG segments.

## Project Workflow

```text
CHB-MIT EDF Files
        ↓
EEG Loading using MNE
        ↓
5-Second Segmentation
        ↓
Feature Extraction
        ↓
115 Features per Segment
        ↓
Label Creation
        ↓
Random Forest Training
        ↓
Model Evaluation
        ↓
EDF File Prediction
```

## Features Extracted

For each EEG channel, the following five statistical features are extracted:

- Mean
- Standard Deviation
- Variance
- Energy
- Root Mean Square (RMS)

The EEG recordings used in the initial pipeline contain 23 channels.

Therefore:

```text
23 channels × 5 features = 115 features per EEG segment
```

## Model

The project uses a:

```text
Random Forest Classifier
```

The current prototype experiment achieved approximately:

```text
Test Accuracy: 91.36%
```

> Note: This is the test accuracy obtained from the current prototype dataset and labeling approach. It should not be interpreted as clinical diagnostic accuracy.

---

# Setup on a New Computer

## 1. Install Required Software

Make sure the computer has:

- Python 3
- Git

Check using:

```bash
python3 --version
git --version
```

On Windows, if `python3` does not work, use:

```bash
python --version
```

---

## 2. Clone the GitHub Repository

Open Terminal or Command Prompt and run:

```bash
git clone https://github.com/MindLooped/AI-Brain-Seizure-Detector-OBJ---1.git
```

Enter the project directory:

```bash
cd AI-Brain-Seizure-Detector-OBJ---1
```

---

## 3. Create a Virtual Environment

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

After activation, the terminal should normally show:

```text
(venv)
```

---

## 4. Install Python Dependencies

Run:

```bash
pip install -r requirements.txt
```

The main dependencies include:

```text
numpy
mne
scikit-learn
joblib
```

---

# Download the EEG Dataset

The EDF dataset files are stored separately because they are too large to store directly in the GitHub repository.

Google Drive Dataset Folder:

https://drive.google.com/drive/folders/1EZIo1NJQDIRv4SI0dHJaJtt_zb80dHeh

Download the required EEG folders from Google Drive.

After downloading, place them inside the cloned project directory.

The structure should look similar to:

```text
AI-Brain-Seizure-Detector-OBJ---1/
│
├── chb01/
│   ├── chb01_01.edf
│   ├── chb01_02.edf
│   ├── chb01_03.edf
│   └── ...
│
├── chb02/
│   ├── chb02_01.edf
│   ├── chb02_02.edf
│   └── ...
│
├── chb03/
├── chb04/
├── chb05/
│
├── main.py
├── preprocess.py
├── feature_extraction.py
├── generate_dataset.py
├── label_creation.py
├── train_model.py
├── predict.py
├── predict_edf.py
├── requirements.txt
└── README.md
```

Do not rename the EDF files or patient folders unless the paths in the Python scripts are also updated.

---

# Option 1: Run Using an Already-Trained Model

This is the easiest method for a demonstration on another computer.

If you have been provided with:

```text
seizure_model.pkl
```

place it in the root project folder:

```text
AI-Brain-Seizure-Detector-OBJ---1/
│
├── seizure_model.pkl
├── predict_edf.py
├── chb01/
├── chb02/
└── ...
```

Make sure the virtual environment is activated.

Then run:

```bash
python3 predict_edf.py chb02/chb02_16.edf
```

On Windows, if necessary:

```bash
python predict_edf.py chb02/chb02_16.edf
```

You can test another EDF file simply by changing the terminal argument:

```bash
python3 predict_edf.py chb01/chb01_18.edf
```

or:

```bash
python3 predict_edf.py chb03/chb03_01.edf
```

There is no need to edit `predict_edf.py`.

The program automatically:

```text
Receives EDF Filename
        ↓
Loads EEG
        ↓
Creates 5-Second Segments
        ↓
Extracts 115 Features per Segment
        ↓
Loads Trained Random Forest Model
        ↓
Predicts Each Segment
        ↓
Displays Prediction Summary
```

Example output may look like:

```text
Total Segments   : 191
Seizure Segments : 77
Normal Segments  : 114
Seizure %        : 40.31%

Possible Seizure Detected
```

---

# Option 2: Train the Model From Scratch

If `seizure_model.pkl` is not available, the model must first be trained.

Make sure the required CHB-MIT EDF files are placed in the correct patient folders.

## Step 1 — Generate Dataset Features

Run:

```bash
python3 generate_dataset.py
```

This processes the configured EDF recordings and generates:

```text
normal_features.npy
seizure_features.npy
```

## Step 2 — Create Labels

Run:

```bash
python3 label_creation.py
```

This generates:

```text
X.npy
y.npy
```

Where:

```text
X = EEG feature vectors
y = class labels
```

The prototype uses:

```text
0 = Normal
1 = Seizure
```

## Step 3 — Train the Random Forest

Run:

```bash
python3 train_model.py
```

The program trains and evaluates the classifier.

The current prototype previously produced approximately:

```text
Accuracy: 91.36%
```

After training, the model is saved as:

```text
seizure_model.pkl
```

## Step 4 — Run Prediction

Now run:

```bash
python3 predict_edf.py chb02/chb02_16.edf
```

You can replace the EDF path with any compatible EDF file available locally.

---

# Project Files

| File | Purpose |
|---|---|
| `main.py` | Initial EEG loading and inspection |
| `preprocess.py` | EEG segmentation into 5-second windows |
| `feature_extraction.py` | Statistical feature extraction |
| `generate_dataset.py` | Processes multiple EDF recordings for training |
| `label_creation.py` | Combines features and creates labels |
| `train_model.py` | Trains and evaluates the Random Forest model |
| `predict.py` | Simple feature-based prediction |
| `predict_edf.py` | Direct EDF-file prediction from the terminal |
| `requirements.txt` | Required Python dependencies |
| `.gitignore` | Excludes datasets, generated files, and virtual environments |

Generated files may include:

```text
segments.npy
features.npy
normal_features.npy
seizure_features.npy
X.npy
y.npy
seizure_model.pkl
```

These files may not be included in GitHub because they are generated locally or can be large.

---

# Quick Demo Setup

For a quick demonstration on another computer:

```bash
git clone https://github.com/MindLooped/AI-Brain-Seizure-Detector-OBJ---1.git

cd AI-Brain-Seizure-Detector-OBJ---1

python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

Then:

1. Download/copy the `chb01`, `chb02`, etc. EDF folders into the project.
2. Copy `seizure_model.pkl` into the project root if using the pre-trained model.
3. Run:

```bash
python3 predict_edf.py chb02/chb02_16.edf
```

---

# Troubleshooting

## Error: `No module named 'mne'`

The virtual environment may not be activated.

### macOS/Linux

```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Windows

```bash
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Error: `No such file or directory`

Check that the EDF path is correct.

For example:

```bash
ls chb02
```

Then run using the exact filename:

```bash
python3 predict_edf.py chb02/chb02_16.edf
```

---

## Error: `seizure_model.pkl` not found

Either:

1. Copy the provided `seizure_model.pkl` into the project root,

or

2. Train the model:

```bash
python3 generate_dataset.py
python3 label_creation.py
python3 train_model.py
```

Then run prediction again.

---

# Current Limitations

This project is an educational machine-learning prototype and is not intended for clinical diagnosis.

The current training pipeline uses a simplified labeling approach based on selected seizure-containing and normal recordings.

A more rigorous version should:

- Use official CHB-MIT seizure start/end annotations.
- Label individual EEG windows according to exact seizure intervals.
- Train using data from multiple patients.
- Evaluate on completely unseen patients.
- Measure sensitivity, specificity, precision, recall, F1-score, and false alarms per hour.
- Add EEG filtering and artifact-removal techniques.
- Explore frequency-domain features and deep-learning models.

---

# Disclaimer

This project is intended for educational and research purposes only.

It is **not a medical device** and should not be used to diagnose, monitor, or make treatment decisions regarding epilepsy or seizures.
