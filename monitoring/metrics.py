import os
import pandas as pd

from monitoring.prediction_logger import LOG_FILE


####################################################
# Monitoring Metrics
####################################################

class MonitoringMetrics:

    @staticmethod
    def load_logs():

        if not os.path.exists(LOG_FILE):

            return pd.DataFrame()

        return pd.read_csv(LOG_FILE)


    ################################################
    # Total Predictions
    ################################################

    @staticmethod
    def total_predictions():

        df = MonitoringMetrics.load_logs()

        return int(len(df))


    ################################################
    # Latest Prediction
    ################################################

    @staticmethod
    def latest_prediction():

        df = MonitoringMetrics.load_logs()

        if df.empty:

            return None

        latest = df.iloc[-1]

        return {
            "prediction": round(float(latest["Prediction"]),2),
            "timestamp": pd.to_datetime(latest["Timestamp"]).isoformat(),
            "model_name": str(latest["Model_Name"]),
            "model_version": int(latest["Model_Version"])
        }


    ################################################
    # Average Prediction
    ################################################

    @staticmethod
    def average_prediction():

        df = MonitoringMetrics.load_logs()

        if df.empty:

            return 0.0

        return float(round(

            df["Prediction"].mean(),

            2

        ))


    ################################################
    # Maximum Prediction
    ################################################

    @staticmethod
    def max_prediction():

        df = MonitoringMetrics.load_logs()

        if df.empty:

            return 0.0

        return float(round(

            df["Prediction"].max(),

            2

        ))


    ################################################
    # Minimum Prediction
    ################################################

    @staticmethod
    def min_prediction():

        df = MonitoringMetrics.load_logs()

        if df.empty:

            return 0.0

        return float(round(

            df["Prediction"].min(),

            2

        ))


    ################################################
    # Model Version
    ################################################

    @staticmethod
    def current_model_version():

        df = MonitoringMetrics.load_logs()

        if df.empty:

            return None

        return int(df.iloc[-1]["Model_Version"])