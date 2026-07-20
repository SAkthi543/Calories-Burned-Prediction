import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from src.config import MLFLOW_EXPERIMENT_NAME



def setup_mlflow():

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )



def start_run(model_name):

    return mlflow.start_run(
        run_name=model_name
    )



def log_parameters(params):

    mlflow.log_params(
        params
    )



def log_metrics(metrics):

    mlflow.log_metrics(
        metrics
    )

def log_tag(key, value):
    mlflow.set_tag(key, value)


def log_model(model, X_train):

    signature = infer_signature(

        X_train,

        model.predict(X_train)

    )

    mlflow.sklearn.log_model(

        sk_model=model,

        artifact_path="model",

        signature=signature,

        input_example=X_train.head(5)

    )