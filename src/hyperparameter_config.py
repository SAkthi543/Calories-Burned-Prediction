# src/hyperparameter_config.py

RANDOM_FOREST_PARAM_GRID = {

    "model__n_estimators": [100, 200, 300],

    "model__max_depth": [5, 10, 15],

    "model__min_samples_split": [2, 5],

    "model__min_samples_leaf": [1, 2]

}


GRADIENT_BOOSTING_PARAM_GRID = {

    "model__n_estimators": [100, 200],

    "model__learning_rate": [0.05, 0.1],

    "model__max_depth": [3, 5]

}


XGBOOST_PARAM_GRID = {

    "model__n_estimators": [100, 200],

    "model__learning_rate": [0.05, 0.1],

    "model__max_depth": [3, 5],

    "model__subsample": [0.8, 1.0]

}

SEARCH_STRATEGY = {

    "RandomForest": "grid",

    "GradientBoosting": "grid",

    "XGBoost": "random"

}