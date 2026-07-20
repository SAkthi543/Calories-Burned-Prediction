from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV
)

from src.pipeline_builder import build_pipeline

from src.hyperparameter_config import (
    RANDOM_FOREST_PARAM_GRID,
    GRADIENT_BOOSTING_PARAM_GRID,
    XGBOOST_PARAM_GRID
)

from src.logger import logger


class HyperparameterTuner:

    def __init__(
        self,
        model_name,
        X_train,
        y_train,
        numerical_features,
        categorical_features,
        search_type="grid"
    ):

        self.model_name = model_name

        self.X_train = X_train

        self.y_train = y_train

        self.numerical_features = numerical_features

        self.categorical_features = categorical_features

        self.search_type = search_type

    ################################################
    # Parameter Grid
    ################################################

    def get_parameter_grid(self):

        parameter_grids = {

            "RandomForest": RANDOM_FOREST_PARAM_GRID,

            "GradientBoosting": GRADIENT_BOOSTING_PARAM_GRID,

            "XGBoost": XGBOOST_PARAM_GRID

        }

        return parameter_grids.get(self.model_name, {})

    ################################################
    # Hyperparameter Search
    ################################################

    def tune(self):

        logger.info("=" * 60)
        logger.info(
            f"Starting Hyperparameter Tuning for {self.model_name}"
        )
        logger.info("=" * 60)

        ################################################
        # Build Pipeline
        ################################################

        pipeline = build_pipeline(

            self.model_name,

            self.numerical_features,

            self.categorical_features

        )

        ################################################
        # Parameter Grid
        ################################################

        parameter_grid = self.get_parameter_grid()

        ################################################
        # Select Search Strategy
        ################################################

        if self.search_type == "grid":

            logger.info("Using GridSearchCV")

            search = GridSearchCV(

                estimator=pipeline,

                param_grid=parameter_grid,

                scoring="r2",

                cv=5,

                n_jobs=-1,

                verbose=1,

                refit=True

            )

        elif self.search_type == "random":

            logger.info("Using RandomizedSearchCV")

            search = RandomizedSearchCV(

                estimator=pipeline,

                param_distributions=parameter_grid,

                n_iter=10,

                scoring="r2",

                cv=5,

                random_state=42,

                n_jobs=-1,

                verbose=1,

                refit=True

            )

        else:

            raise ValueError(

                "search_type must be either 'grid' or 'random'."

            )

        ################################################
        # Fit Search
        ################################################

        search.fit(

            self.X_train,

            self.y_train

        )

        ################################################
        # Logging
        ################################################

        logger.info("=" * 60)

        logger.info(
            "Hyperparameter Tuning Completed"
        )

        logger.info(
            f"Best Parameters : {search.best_params_}"
        )

        logger.info(
            f"Best Cross Validation Score : {search.best_score_:.4f}"
        )

        logger.info("=" * 60)

        ################################################
        # Return Best Model
        ################################################

        return (

            search.best_estimator_,

            search.best_params_,

            search.best_score_

        )