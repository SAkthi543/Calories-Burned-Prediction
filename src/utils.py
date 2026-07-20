import joblib
import json


def save_model(model, file_path):

    joblib.dump(model, file_path)


def load_model(file_path):

    return joblib.load(file_path)


def save_metrics(metrics, file_path):

    with open(file_path, "w") as f:

        json.dump(metrics, f, indent=4)