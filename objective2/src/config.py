"""Shared constants for Objective 2 (no torch import, so validation scripts can use it)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("OBJ2_DATA_DIR", ROOT / "data" / "clients"))
OUT_DIR = Path(os.environ.get("OBJ2_OUT_DIR", ROOT / "outputs"))

N_FEATURES = 115          # 23 channels x 5 statistics
WINDOW_SEC = 5

# A "hospital" is a group of patients (simulated). Plain patient ids also work as clients.
HOSPITALS = {
    "hospital_A": ["chb01", "chb02"],
    "hospital_B": ["chb03", "chb04", "chb05"],
}
# Every patient in a hospital is REQUIRED for this experiment.
REQUIRED_PATIENTS = sorted({p for members in HOSPITALS.values() for p in members})


def list_clients(data_dir=None):
    """Patient ids that have built data. Returns [] if the data folder does not exist."""
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    if not data_dir.exists():
        return []
    return sorted(p.name for p in data_dir.iterdir()
                  if not p.name.startswith(".") and (p / "train.npz").exists())