from fastapi import APIRouter

from monitoring.metrics import MonitoringMetrics

from src.logger import logger


####################################################
# Monitoring Router
####################################################

router = APIRouter()


####################################################
# Monitoring Endpoint
####################################################

@router.get(
    "/monitor"
)
def monitor():

    logger.info(
        "Fetching Monitoring Metrics"
    )

    return {

        "total_predictions":

            MonitoringMetrics.total_predictions(),

        "average_prediction":

            MonitoringMetrics.average_prediction(),

        "max_prediction":

            MonitoringMetrics.max_prediction(),

        "min_prediction":

            MonitoringMetrics.min_prediction(),

        "current_model_version":

            MonitoringMetrics.current_model_version(),

        "latest_prediction":

            MonitoringMetrics.latest_prediction()

    }