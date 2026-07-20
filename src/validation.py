import pandas as pd
from pathlib import Path

from src.logger import logger
from src.config import (
    EXPECTED_COLUMNS,
    EXPECTED_DTYPES,
    MAX_DUPLICATES,
    MAX_MISSING_PERCENT,
    MINIMUM_ROWS
)


class DataValidation:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def validate_file_exists(self):

        if not Path(self.file_path).exists():
            raise FileNotFoundError(f"{self.file_path} not found.")

        logger.info("Dataset Found")

    def load_dataset(self):

        self.df = pd.read_csv(self.file_path)

        logger.info("Dataset Loaded Successfully")

    def validate_empty_dataset(self):

        if self.df.empty:
            raise ValueError("Dataset is empty.")

        logger.info("Dataset is not empty.")

    def validate_minimum_rows(self):

        if len(self.df) < MINIMUM_ROWS:
            raise ValueError(
                f"Dataset contains only {len(self.df)} rows."
            )

        logger.info(f"Dataset contains {len(self.df)} rows.")

    def validate_columns(self):

        missing = set(EXPECTED_COLUMNS) - set(self.df.columns)

        if missing:
            raise ValueError(
                f"Missing Columns: {missing}"
            )

        logger.info("All required columns are available.")

    def validate_missing_values(self):

        missing_percent = (
            self.df.isnull().mean() * 100
        )

        logger.info(
            f"\nMissing Value Percentage:\n{missing_percent}"
        )

        for column, value in missing_percent.items():

            if value > MAX_MISSING_PERCENT:

                raise ValueError(
                    f"{column} has {value:.2f}% missing values."
                )

    def validate_duplicates(self):

        duplicates = self.df.duplicated().sum()

        logger.info(f"Duplicate Rows: {duplicates}")

        if duplicates > MAX_DUPLICATES:

            raise ValueError(
                f"Duplicate rows found: {duplicates}"
            )

    def validate_target(self):

        if self.df["Calories_Burned"].isnull().sum() > 0:

            raise ValueError(
                "Target column contains missing values."
            )

        logger.info("Target Column Validated")

    def validate_datatypes(self):

        for column, dtype in EXPECTED_DTYPES.items():

            actual = str(self.df[column].dtype)

            if actual != dtype:

                raise TypeError(
                    f"{column} should be {dtype} but got {actual}"
                )

        logger.info("Data Types Validated")

    def run_validation(self):

        logger.info("=" * 60)
        logger.info("DATA VALIDATION STARTED")
        logger.info("=" * 60)

        self.validate_file_exists()

        self.load_dataset()

        self.validate_empty_dataset()

        self.validate_minimum_rows()

        self.validate_columns()

        self.validate_datatypes()

        self.validate_missing_values()

        self.validate_duplicates()

        self.validate_target()

        logger.info("=" * 60)
        logger.info("DATA VALIDATION COMPLETED")
        logger.info("=" * 60)

        return self.df