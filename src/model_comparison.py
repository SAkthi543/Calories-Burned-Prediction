from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import numpy as np



def evaluate_models(
        results,
        X_test,
        y_test
):


    comparison = {}


    for name, data in results.items():


        pipeline = data["pipeline"]


        predictions = pipeline.predict(
            X_test
        )


        r2 = r2_score(

            y_test,

            predictions

        )


        mae = mean_absolute_error(

            y_test,

            predictions

        )


        rmse = np.sqrt(

            mean_squared_error(

                y_test,

                predictions

            )

        )


        comparison[name] = {


            "R2": r2,

            "MAE": mae,

            "RMSE": rmse

        }


    return comparison