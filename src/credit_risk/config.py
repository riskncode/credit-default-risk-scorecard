"""Project-wide constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
STANDIN_DIR = ROOT / "data" / "standin"
OUTPUT_DIR = ROOT / "outputs"

ID = "SK_ID_CURR"
BUREAU_ID = "SK_ID_BUREAU"
TARGET = "TARGET"

RANDOM_STATE = 42
HOLDOUT_SHARE = 0.30  # stratified holdout used for every reported metric
EARLY_STOP_SHARE = 0.15  # share of the development sample used for GBM early stopping

# Scorecard scaling: 600 points at good:bad odds of 50:1, 20 points to double the odds
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Feature selection for the scorecard
IV_MIN = 0.02  # drop "unpredictive" characteristics
IV_SUSPICIOUS = 0.50  # flag for leakage review
CORR_MAX = 0.70  # pairwise |Pearson| on WoE values

# Stability traffic lights (industry rule of thumb)
PSI_AMBER = 0.10
PSI_RED = 0.25

DAYS_EMPLOYED_SENTINEL = 365243
