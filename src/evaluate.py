import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


from src.logger import logger



class ModelEvaluator:


    def __init__(
            self,
            pipeline,
            X_test,
            y_test
    ):


        self.pipeline = pipeline

        self.X_test = X_test

        self.y_test = y_test



    ####################################################
    # Prediction
    ####################################################


    def predict(self):


        logger.info(
            "Generating Predictions"
        )


        self.predictions = self.pipeline.predict(

            self.X_test

        )


        logger.info(
            "Prediction Completed"
        )



    ####################################################
    # Calculate Metrics
    ####################################################


    def calculate_metrics(self):


        logger.info(
            "Calculating Evaluation Metrics"
        )


        mae = mean_absolute_error(

            self.y_test,

            self.predictions

        )


        mse = mean_squared_error(

            self.y_test,

            self.predictions

        )


        rmse = np.sqrt(mse)



        r2 = r2_score(

            self.y_test,

            self.predictions

        )



        metrics = {


            "MAE": mae,


            "MSE": mse,


            "RMSE": rmse,


            "R2_SCORE": r2


        }


        return metrics



    ####################################################
    # Run Evaluation
    ####################################################


    def run(self):


        logger.info(
            "Evaluation Started"
        )


        self.predict()


        metrics = self.calculate_metrics()



        logger.info(
            f"Evaluation Results: {metrics}"
        )


        return metrics