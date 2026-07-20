from mlflow.tracking import MlflowClient
from src.config import MODEL_NAME

client = MlflowClient()

try:
    version = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    print(f"Champion alias points to Version {version.version}")

except Exception as e:
    print(e)