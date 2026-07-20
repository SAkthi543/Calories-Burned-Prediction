import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from src.config import (
    MODEL_NAME,
    MODEL_ALIAS
)
from src.config import MODEL_NAME

from src.logger import logger

import time

from mlflow.tracking import MlflowClient

def get_best_model(results):


    logger.info(
        "Selecting Best Model"
    )


    best_model = None

    best_score = float("-inf")



    for model_name, data in results.items():


        r2_score = data["metrics"]["R2"]


        if r2_score > best_score:

            best_score = r2_score

            best_model = model_name



    logger.info(
        f"Best Model Selected: {best_model}"
    )


    return best_model


def register_model(
        results,
        best_model_name,
        assign_champion=False
):

    logger.info("Registering Best Model")

    client = MlflowClient()

    ################################################
    # Get Best Model Run ID
    ################################################

    best_run_id = results[best_model_name]["run_id"]

    model_uri = f"runs:/{best_run_id}/model"

    ################################################
    # Register Model
    ################################################

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    ################################################
    # Wait for MLflow to finish registration
    ################################################

    for _ in range(10):

        model_version = client.get_model_version(
            MODEL_NAME,
            registered_model.version
        )

        if model_version.status == "READY":
            break

        time.sleep(1)

        logger.info(
            f"Model Registered: Version {registered_model.version}"
        )

    ################################################
    # Assign Alias
    ################################################

    if assign_champion:

        try:
            logger.info("Reached alias assignment block")

            client.set_registered_model_alias(
                name=MODEL_NAME,
                alias="champion",
                version=registered_model.version
            )

            logger.info("Alias assignment completed")
            
            alias = client.get_model_version_by_alias(
                MODEL_NAME,
                "champion"
            )

            logger.info(
                f"Champion -> Version {alias.version}"
            )

        except Exception as e:

            logger.error(
                f"Alias assignment failed: {e}"
            )

            raise
        
    return registered_model
    
def get_latest_version():

    client = MlflowClient()

    latest_versions = client.get_latest_versions(MODEL_NAME)

    if not latest_versions:

        logger.warning("No registered model found.")

        return None

    latest = max(

        latest_versions,

        key=lambda x: int(x.version)

    )

    logger.info(

        f"Latest Version : {latest.version}"

    )

    return latest
    
 
def load_production_model():

    logger.info(

        f"Loading Model Alias: {MODEL_ALIAS}"

    )


    model = mlflow.pyfunc.load_model(

        "models/champion"

    )

    logger.info(

        "Model Loaded Successfully"

    )

    return model
    
    
def get_alias_version(alias="champion"):

    client = MlflowClient()

    version = client.get_model_version_by_alias(

        MODEL_NAME,

        alias

    )

    logger.info(

        f"{alias} -> Version {version.version}"

    )

    return version

def change_alias(version, alias="champion"):

    client = MlflowClient()

    client.set_registered_model_alias(

        MODEL_NAME,

        alias,

        version

    )

    logger.info(

        f"{alias} now points to Version {version}"

    )

def assign_alias(version, alias="champion"):

    client = MlflowClient()

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=alias,
        version=version
    )

    logger.info(
        f"Alias '{alias}' assigned to version {version}"
    )