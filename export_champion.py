import mlflow
import shutil
import os

MODEL_NAME = "CaloriesBurnedPrediction"
MODEL_ALIAS = "champion"

mlflow.set_tracking_uri("file:./mlruns")

model = mlflow.pyfunc.load_model(
    f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
)

export_path = "models/champion"

if os.path.exists(export_path):
    shutil.rmtree(export_path)

mlflow.pyfunc.save_model(
    path=export_path,
    python_model=model._model_impl.python_model,
)