import os
import joblib

from sklearn.model_selection import train_test_split

from src.pipeline_builder import build_pipeline

from src.logger import logger

from src.config import (
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
    MODEL_DIR,
    PIPELINE_FILE
)


class ModelTrainer:


def __init__(self, dataframe, model_name):

    self.df = dataframe.copy()

    self.model_name = model_name


    numerical_features = (

        self.df
        .select_dtypes(
            include=["int64","float64"]
        )
        .columns
        .tolist()

    )


    categorical_features = (

        self.df
        .select_dtypes(
            include=["object"]
        )
        .columns
        .tolist()

    )


    self.pipeline = build_pipeline(

        model_name,

        numerical_features,

        categorical_features

    )


    ####################################################
    # Split Dataset
    ####################################################

    def split_dataset(self):

        logger.info("Splitting Dataset")


        X = self.df.drop(
            columns=[TARGET_COLUMN]
        )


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


        logger.info(
            "Dataset Split Completed"
        )



    ####################################################
    # Train Pipeline
    ####################################################

    def train_model(self):

        logger.info(
            f"Training {self.model_name}"
        )


        self.pipeline.fit(

            self.X_train,

            self.y_train

        )


        logger.info(
            "Training Completed"
        )



    ####################################################
    # Save Pipeline
    ####################################################

    def save_pipeline(self):

        os.makedirs(

            MODEL_DIR,

            exist_ok=True

        )


        joblib.dump(

            self.pipeline,

            PIPELINE_FILE

        )


        logger.info(
            "Training Pipeline Saved"
        )



    ####################################################
    # Run Training Pipeline
    ####################################################

    def run(self):

        logger.info("="*60)

        logger.info(
            "MODEL TRAINING STARTED"
        )

        logger.info("="*60)



        self.split_dataset()


        self.train_model()


        self.save_pipeline()



        logger.info("="*60)

        logger.info(
            "MODEL TRAINING COMPLETED"
        )

        logger.info("="*60)



        return (

            self.pipeline,

            self.X_test,

            self.y_test

        )