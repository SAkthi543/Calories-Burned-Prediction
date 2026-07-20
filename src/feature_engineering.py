import os
import pandas as pd
import numpy as np

from src.logger import logger

from src.config import (
    ENGINEERED_DATA_FILE,
    ENGINEERED_DATA_DIR
)


class FeatureEngineering:


    def __init__(self, dataframe):

        self.df = dataframe.copy()


    ####################################################
    # Remove Duplicate Records
    ####################################################

    def remove_duplicates(self):

        logger.info("Removing Duplicate Records")


        before = len(self.df)


        self.df.drop_duplicates(
            inplace=True
        )


        after = len(self.df)


        logger.info(
            f"Removed {before-after} duplicate rows"
        )



    ####################################################
    # Handle Invalid Values
    ####################################################

    def handle_invalid_values(self):

        logger.info(
            "Checking Invalid Values"
        )


        # Age cannot be negative

        if "Age" in self.df.columns:

            self.df = self.df[
                self.df["Age"] > 0
            ]


        # Height cannot be zero

        if "Height (m)" in self.df.columns:

            self.df = self.df[
                self.df["Height (m)"] > 0
            ]


        # Session duration cannot be negative

        if "Session_Duration (hours)" in self.df.columns:

            self.df = self.df[
                self.df["Session_Duration (hours)"] > 0
            ]


        logger.info(
            "Invalid Values Handled"
        )



    ####################################################
    # Create Business Features
    ####################################################

    def create_features(self):

        logger.info(
            "Creating New Features"
        )
        
        self.df["BMI"] = (

            self.df["Weight (kg)"]

            /

            (self.df["Height (m)"] ** 2)

        )        
        
        self.df["CaloriesPerHour"] = (

            0.0

        )
        # Heart Rate Reserve

        self.df["HeartRateReserve"] = (

            self.df["Max_BPM"]

            -

            self.df["Resting_BPM"]

        )


        # Workout Intensity

        self.df["WorkoutIntensity"] = (

            self.df["Avg_BPM"]

            /

            self.df["Max_BPM"]

        )

        # Hydration Efficiency

        self.df["HydrationEfficiency"] = (

            self.df["Water_Intake (liters)"]

            /

            self.df["Session_Duration (hours)"]

        )


        # Experience and Frequency Interaction

        self.df["ExperienceWorkoutScore"] = (

            self.df["Experience_Level"]

            *

            self.df["Workout_Frequency (days/week)"]

        )


        logger.info(
            "Feature Creation Completed"
        )



    ####################################################
    # Save Engineered Dataset
    ####################################################

    def save_dataset(self):

        logger.info(
            "Saving Engineered Dataset"
        )


        os.makedirs(

            ENGINEERED_DATA_DIR,

            exist_ok=True

        )


        self.df.to_csv(

            ENGINEERED_DATA_FILE,

            index=False

        )


        logger.info(
            "Dataset Saved Successfully"
        )



    ####################################################
    # Complete Pipeline
    ####################################################

    def run(self):

        logger.info("="*60)

        logger.info(
            "FEATURE ENGINEERING STARTED"
        )

        logger.info("="*60)


        self.remove_duplicates()


        self.handle_invalid_values()


        self.create_features()


        self.save_dataset()


        logger.info("="*60)

        logger.info(
            "FEATURE ENGINEERING COMPLETED"
        )

        logger.info("="*60)


        return self.df