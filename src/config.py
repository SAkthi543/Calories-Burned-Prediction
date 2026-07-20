from pathlib import Path

# -----------------------------
# Project Directories
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs"

LOG_DIR = BASE_DIR / "logs"

# -----------------------------
# File Paths
# -----------------------------

RAW_DATA_FILE = RAW_DATA_DIR / "calories.csv"

PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "processed_calories.csv"

MODEL_FILE = MODEL_DIR / "linear_regression.pkl"

METRICS_FILE = OUTPUT_DIR / "metrics.json"

LOG_FILE = LOG_DIR / "project.log"

# -----------------------------
# Model Parameters
# -----------------------------

TARGET_COLUMN = "Calories_Burned"

TEST_SIZE = 0.30

RANDOM_STATE = 42

# ===========================================================
# Model Selection
# ===========================================================



# ===========================================================
# Validation Rules
# ===========================================================

EXPECTED_COLUMNS = [
    'Age',
    'Weight (kg)',
    'Height (m)',
    'Max_BPM',
    'Avg_BPM',
    'Resting_BPM',
    'Session_Duration (hours)',
    'Fat_Percentage',
    'Water_Intake (liters)',
    'Workout_Frequency (days/week)',
    'Experience_Level',
    'Calories_Burned'
]

# Maximum allowed missing values in a column
MAX_MISSING_PERCENT = 5

# Maximum allowed duplicate rows
MAX_DUPLICATES = 0

# Minimum rows required for training
MINIMUM_ROWS = 100

# Expected Data Types
EXPECTED_DTYPES = {
    'Age': 'int64',
    'Weight (kg)': 'float64',
    'Height (m)': 'float64',
    'Max_BPM': 'int64',
    'Avg_BPM': 'int64',
    'Resting_BPM': 'int64',
    'Session_Duration (hours)': 'float64',
    'Fat_Percentage': 'float64',
    'Water_Intake (liters)': 'float64',
    'Workout_Frequency (days/week)': 'int64',
    'Experience_Level': 'int64',
    'Calories_Burned': 'float64'
}

# ===========================================================
# Data Versioning
# ===========================================================

VERSION_DIR = DATA_DIR / "versions"

METADATA_DIR = BASE_DIR / "metadata"

VERSION_METADATA_FILE = METADATA_DIR / "dataset_versions.json"

# ===========================================================
# Feature Engineering
# ===========================================================

ENGINEERED_DATA_DIR = DATA_DIR / "engineered"

ENGINEERED_DATA_FILE = ENGINEERED_DATA_DIR / "engineered_calories.csv"

TARGET_COLUMN = "Calories_Burned"

FEATURE_SELECTION_K = 8

# ==============================================
# Train Configuration
# ==============================================

TEST_SIZE = 0.3

RANDOM_STATE = 42

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "model.pkl"

PIPELINE_FILE = MODEL_DIR / "training_pipeline.pkl"

FEATURE_SELECTION_K = 8

MLFLOW_EXPERIMENT_NAME = "Calories_Burned_Prediction"

MODEL_NAME = "CaloriesBurnedPrediction"

MODEL_ALIAS = "champion"

MODEL_VERSION = "8"