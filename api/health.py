from fastapi import APIRouter, Depends

from api.dependencies import get_model

from src.config import MODEL_NAME
from src.config import MODEL_ALIAS


router = APIRouter(
    prefix="/health",
    tags=["Health"]
)


@router.get("/")
def health_check(model=Depends(get_model)):
    """
    Health Check Endpoint
    """

    return {

        "status": "healthy",

        "model_loaded": model is not None,

        "model_name": MODEL_NAME,

        "model_alias": MODEL_ALIAS

    }