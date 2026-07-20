from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.feature_selection import (
    SelectKBest,
    f_regression
)
from src.model_factory import get_model
from src.config import FEATURE_SELECTION_K

def build_pipeline(
        model_name,
        numerical_features,
        categorical_features
):


    # ==========================================
    # Numerical Pipeline
    # ==========================================

    numerical_pipeline = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )

            ),


            (
                "scaler",

                StandardScaler()

            )

        ]

    )


    # ==========================================
    # Categorical Pipeline
    # ==========================================

    categorical_pipeline = Pipeline(

        steps=[


            (
                "imputer",

                SimpleImputer(
                    strategy="most_frequent"
                )

            ),


            (
                "encoder",

                OneHotEncoder(

                    handle_unknown="ignore"

                )

            )

        ]

    )


    # ==========================================
    # Column Transformer
    # ==========================================

    preprocessor = ColumnTransformer(

        transformers=[


            (
                "numerical",

                numerical_pipeline,

                numerical_features

            ),


            (
                "categorical",

                categorical_pipeline,

                categorical_features

            )

        ]

    )


    # ==========================================
    # Complete ML Pipeline
    # ==========================================

    pipeline = Pipeline(

        steps=[


            (
                "preprocessor",

                preprocessor

            ),


            (
                "feature_selection",

                SelectKBest(

                    score_func=f_regression,

                    k=FEATURE_SELECTION_K

                )

            ),


            (
                "model",

                get_model(model_name)

            )

        ]

    )


    return pipeline