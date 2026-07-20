import pandas as pd
from src.config import MODEL_NAME, MODEL_ALIAS
from src.logger import logger
from src.model_registry import load_production_model


####################################################
# Feature Engineering for Prediction
####################################################

def create_features(df):

    logger.info(
        "Creating Prediction Features"
    )

    df["HeartRateReserve"] = (

        df["Max_BPM"]

        -

        df["Resting_BPM"]

    )

    df["WorkoutIntensity"] = (

        df["Avg_BPM"]

        /

        df["Max_BPM"]

    )

    df["HydrationEfficiency"] = (

        df["Water_Intake (liters)"]

        /

        df["Session_Duration (hours)"]

    )

    df["ExperienceWorkoutScore"] = (

        df["Experience_Level"]

        *

        df["Workout_Frequency (days/week)"]

    )

    df["BMI"] = (

        df["Weight (kg)"]

        /

        (df["Height (m)"] ** 2)

    )
    
    df["CaloriesPerHour"] = 0.0
    
    print(df.columns.tolist())
    
    return df


####################################################
# Input Validation
####################################################

def validate_input(df):

    required_columns = [

        "Age",
        "Gender",
        "Weight (kg)",
        "Height (m)",
        "Max_BPM",
        "Avg_BPM",
        "Resting_BPM",
        "Session_Duration (hours)",
        "Workout_Type",
        "Fat_Percentage",
        "Water_Intake (liters)",
        "Workout_Frequency (days/week)",
        "Experience_Level"

    ]

    missing_columns = [

        col for col in required_columns

        if col not in df.columns

    ]

    if missing_columns:

        raise ValueError(

            f"Missing columns: {missing_columns}"

        )

    logger.info(

        "Input Validation Successful"

    )


####################################################
# Prediction Function
####################################################

def predict(input_data, model=None):

    logger.info(

        "Prediction Started"

    )

    ################################################
    # Convert Dictionary to DataFrame
    ################################################

    input_df = pd.DataFrame(

        [input_data]

    )

    ################################################
    # Validate Input
    ################################################

    validate_input(

        input_df

    )

    ################################################
    # Feature Engineering
    ################################################

    input_df = create_features(

        input_df

    )

    float_columns = [
        "Weight (kg)",
        "Height (m)",
        "Session_Duration (hours)",
        "Fat_Percentage",
        "Water_Intake (liters)",
        "BMI",
        "CaloriesPerHour",
        "WorkoutIntensity",
        "HydrationEfficiency"
    ]

    for col in float_columns:
        input_df[col] = input_df[col].astype(float)

    int_columns = [
        "Age",
        "Max_BPM",
        "Avg_BPM",
        "Resting_BPM",
        "Workout_Frequency (days/week)",
        "Experience_Level",
        "HeartRateReserve",
        "ExperienceWorkoutScore"
    ]

    for col in int_columns:
        input_df[col] = input_df[col].astype(int)


    ################################################
    # Load Production Model
    ################################################

    if model is None:
        model = load_production_model()
    

    ################################################
    # Prediction
    ################################################
    
        
        
    prediction = model.predict(

        input_df

    )

    logger.info(

        "Prediction Generated Successfully"

    )

    return prediction[0]