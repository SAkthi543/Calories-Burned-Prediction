import time
import mlflow
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from src.hyperparameter_tuning import HyperparameterTuner
from src.pipeline_builder import build_pipeline
from src.model_factory import get_all_models
from src.hyperparameter_config import SEARCH_STRATEGY
from src.config import (
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE
)

from src.logger import logger

from src.mlflow_manager import (
    setup_mlflow,
    log_parameters,
    log_metrics,
    log_model,
    log_tag
)


class MultipleModelTrainer:

    def __init__(self, dataframe):

        self.df = dataframe.copy()

        self.results = {}

    ################################################
    # Split Dataset
    ################################################

    def split_data(self):

        logger.info("Splitting Dataset")

        X = self.df.drop(columns=[TARGET_COLUMN])

        y = self.df[TARGET_COLUMN]

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test

        ) = train_test_split(

            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE

        )

        logger.info("Dataset Split Completed")

    ################################################
    # Train Multiple Models
    ################################################

    def train_models(self):

        logger.info("=" * 60)
        logger.info("MULTIPLE MODEL TRAINING STARTED")
        logger.info("=" * 60)

        setup_mlflow()

        models = get_all_models()

        numerical_features = (

            self.X_train

            .select_dtypes(include=["int64", "float64"])

            .columns

            .tolist()

        )

        categorical_features = (

            self.X_train

            .select_dtypes(include=["object"])

            .columns

            .tolist()

        )

        for model_name in models:

            logger.info("=" * 60)
            logger.info(f"Training Model : {model_name}")
            logger.info("=" * 60)

            with mlflow.start_run(run_name=model_name):

                start_time = time.time()

                ################################################
                # Linear Regression
                ################################################

                if model_name == "LinearRegression":

                    logger.info(
                        "Skipping Hyperparameter Tuning"
                    )

                    pipeline = build_pipeline(

                        model_name,

                        numerical_features,

                        categorical_features

                    )

                    pipeline.fit(

                        self.X_train,

                        self.y_train

                    )

                    best_params = {}

                    best_cv_score = None

                ################################################
                # Hyperparameter Tuning
                ################################################

                else:

                    search_type = SEARCH_STRATEGY.get(

                        model_name,

                        "grid"

                    )

                    logger.info(

                        f"Search Strategy : {search_type}"

                    )

                    tuner = HyperparameterTuner(

                        model_name=model_name,

                        X_train=self.X_train,

                        y_train=self.y_train,

                        numerical_features=numerical_features,

                        categorical_features=categorical_features,

                        search_type=search_type

                    )

                    (

                        pipeline,

                        best_params,

                        best_cv_score

                    ) = tuner.tune()

                ################################################
                # Training Time
                ################################################

                training_time = time.time() - start_time

                ################################################
                # Prediction
                ################################################

                predictions = pipeline.predict(

                    self.X_test

                )

                ################################################
                # Evaluation
                ################################################

                r2 = r2_score(

                    self.y_test,

                    predictions

                )

                mae = mean_absolute_error(

                    self.y_test,

                    predictions

                )

                rmse = np.sqrt(

                    mean_squared_error(

                        self.y_test,

                        predictions

                    )

                )

                ################################################
                # Metrics
                ################################################

                metrics = {

                    "R2": r2,

                    "MAE": mae,

                    "RMSE": rmse,

                    "Training_Time": training_time

                }

                if best_cv_score is not None:

                    metrics["CV_R2"] = best_cv_score

                ################################################
                # MLflow Logging
                ################################################

                if best_params:

                    log_parameters(

                        best_params

                    )

                log_metrics(

                    metrics

                )

                log_tag(

                    "Algorithm",

                    model_name

                )

                log_tag(

                    "Project",

                    "Calories Burned Prediction"

                )

                log_tag(

                    "Dataset",

                    "Gym Members Exercise"

                )

                log_tag(

                    "Pipeline",

                    "Feature Engineering + Hyperparameter Tuning"

                )

                log_model(

                    pipeline,self.X_train

                )

                ################################################
                # Store Results
                ################################################

                self.results[model_name] = {

                    "pipeline": pipeline,

                    "metrics": metrics,

                    "best_params": best_params,

                    "best_cv_score": best_cv_score,

                    "training_time": training_time,

                    "run_id": mlflow.active_run().info.run_id

                }

                ################################################
                # Logging
                ################################################

                logger.info(f"{model_name} Completed")

                logger.info(f"R2 Score : {r2:.4f}")

                logger.info(f"MAE : {mae:.4f}")

                logger.info(f"RMSE : {rmse:.4f}")

                if best_cv_score is not None:

                    logger.info(

                        f"CV Score : {best_cv_score:.4f}"

                    )

                logger.info(

                    f"Training Time : {training_time:.2f} seconds"

                )

                logger.info("=" * 60)

        logger.info("ALL MODELS TRAINED SUCCESSFULLY")

    ################################################
    # Run
    ################################################

    def run(self):

        self.split_data()

        self.train_models()

        return (

            self.results,

            self.X_test,

            self.y_test

        )