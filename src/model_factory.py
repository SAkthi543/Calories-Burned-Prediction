from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor

from src.logger import logger



def get_model(model_name):


    logger.info(
        f"Creating Model: {model_name}"
    )
    
    models = {


        "LinearRegression":

            LinearRegression(),



        "RandomForest":

            RandomForestRegressor(

                n_estimators=200,

                max_depth=5,

                random_state=42

            ),
        "GradientBoosting":

            GradientBoostingRegressor(

                n_estimators=100,

                learning_rate=0.05,

                random_state=42

            ),



        "XGBoost":

            XGBRegressor(

                n_estimators=200,

                learning_rate=0.05,

                max_depth=5,

                random_state=42

            )

    }

    logger.info(
        "Model Created Successfully"
    )
    
    if model_name not in models:

        raise Exception(
            "Model not available"
        )


    return models[model_name]                


def get_all_models():


    return [

        "LinearRegression",

        "RandomForest",

        "GradientBoosting",

        "XGBoost"

    ]





