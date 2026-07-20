import os
from datetime import datetime

import pandas as pd

from src.logger import logger


####################################################
# Log File
####################################################

LOG_DIR = "logs"

LOG_FILE = os.path.join(
    LOG_DIR,
    "prediction_logs.csv"
)


####################################################
# Create Log Directory
####################################################

os.makedirs(
    LOG_DIR,
    exist_ok=True
)


####################################################
# Prediction Logger
####################################################

class PredictionLogger:

    @staticmethod
    def log(
        input_data: dict,
        prediction: float,
        model_name: str,
        model_version: str
    ):

        logger.info(
            "Logging Prediction"
        )

        record = input_data.copy()

        record["Prediction"] = float(prediction)

        record["Model_Name"] = model_name

        record["Model_Version"] = model_version

        record["Timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        df = pd.DataFrame([record])

        if os.path.exists(LOG_FILE):

            df.to_csv(
                LOG_FILE,
                mode="a",
                header=False,
                index=False
            )

        else:

            df.to_csv(
                LOG_FILE,
                index=False
            )

        logger.info(
            "Prediction Logged Successfully"
        )


####################################################
# Read Logs
####################################################

    @staticmethod
    def load_logs():

        if not os.path.exists(LOG_FILE):

            return pd.DataFrame()

        return pd.read_csv(LOG_FILE)