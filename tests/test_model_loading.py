import mlflow.pyfunc

from src.config import (
    MODEL_NAME,
    MODEL_ALIAS
)

from src.model_registry import (
    load_production_model
)


################################################
# Test Champion Model Loading
################################################

def test_model_loading():

    model = load_production_model()

    assert model is not None


################################################
# Test Model Alias Exists
################################################

def test_model_alias():

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    model = mlflow.pyfunc.load_model(model_uri)

    assert model is not None


################################################
# Test Prediction Method Exists
################################################

def test_model_has_predict():

    model = load_production_model()

    assert hasattr(model, "predict")