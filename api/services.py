from src.predict import predict
from src.logger import logger
from monitoring.prediction_logger import PredictionLogger
from src.config import MODEL_NAME, MODEL_ALIAS
from src.model_registry import get_alias_version


####################################################
# Prediction Service
####################################################

class PredictionService:

    @staticmethod
    def predict(request,model):

        logger.info(
            "Prediction Service Started"
        )

        ################################################
        # Convert Pydantic Model to Dictionary
        ################################################

        input_data = request.model_dump(
            by_alias=True
        )

        ################################################
        # Get Current Model Version
        ################################################

        MODEL_VERSION = "8"

        ################################################
        # Predict
        ################################################

        prediction = predict(
            input_data=input_data,
            model=model
        )

        ################################################
        # Log Prediction
        ################################################

        PredictionLogger.log(

            input_data=input_data,

            prediction=float(prediction),

            model_name=MODEL_NAME,

            model_version=MODEL_VERSION

        )


        logger.info(
            "Prediction Service Completed"
        )

        return {

            "predicted_calories": round(

                float(prediction),

                2

            ),"model_name": MODEL_NAME,"model_alias": MODEL_ALIAS

        }