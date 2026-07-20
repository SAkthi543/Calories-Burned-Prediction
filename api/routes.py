from datetime import datetime

from fastapi import APIRouter, Depends

from api.dependencies import get_model
from api.schemas import (
    PredictionRequest,
    PredictionResponse
)
from api.services import PredictionService

from src.config import (
    MODEL_NAME,
    MODEL_ALIAS
)
from src.model_registry import get_alias_version


####################################################
# API Router
####################################################

router = APIRouter(
    tags=["Calories Burned Prediction API"]
)


####################################################
# Home Endpoint
####################################################

@router.get("/")
def home():

    return {

        "application": "Calories Burned Prediction API",

        "version": "1.0.0",

        "framework": "FastAPI",

        "status": "Running",

        "docs": "/docs",

        "health": "/health"

    }


####################################################
# API Information
####################################################

@router.get("/info")
def api_info():

    return {

        "application": "Calories Burned Prediction",

        "framework": "FastAPI",

        "model_registry": "MLflow",

        "deployment": "Local",

        "prediction_endpoint": "/predict",

        "documentation": "/docs",

        "redoc": "/redoc"

    }


####################################################
# Model Information
####################################################

@router.get("/model-info")
def model_info():

    version = get_alias_version(
        MODEL_ALIAS
    )

    return {

        "model_name": MODEL_NAME,

        "alias": MODEL_ALIAS,

        "version": version.version,

        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    }


####################################################
# Prediction Endpoint
####################################################

@router.post(
    "/predict",
    response_model=PredictionResponse
)
def make_prediction(

    request: PredictionRequest,

    model=Depends(get_model)

):

    return PredictionService.predict(

        request=request,

        model=model

    )
    
####################################################
# Health Check
####################################################

@router.get("/health")
def health():

    return {

        "status": "Healthy",

        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    }