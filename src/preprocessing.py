import pandas as pd

from src.logger import logger


def load_data(file_path):

    logger.info("Loading dataset")

    df = pd.read_csv(file_path)

    logger.info("Dataset Loaded Successfully")

    return df


def split_features_target(df, target_column):

    logger.info("Splitting Features and Target")

    X = df.drop(columns=[target_column])

    y = df[target_column]

    return X, y