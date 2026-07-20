import pandas as pd

from src.predict import create_features


def test_feature_creation():

    df = pd.DataFrame([{

        "Age": 25,

        "Gender": "Male",

        "Weight (kg)": 70,

        "Height (m)": 1.75,

        "Max_BPM": 190,

        "Avg_BPM": 150,

        "Resting_BPM": 60,

        "Session_Duration (hours)": 1.2,

        "Workout_Type": "Cardio",

        "Fat_Percentage": 18,

        "Water_Intake (liters)": 2.5,

        "Workout_Frequency (days/week)": 4,

        "Experience_Level": 2

    }])

    df = create_features(df)

    ################################################
    # Check Engineered Columns
    ################################################

    assert "HeartRateReserve" in df.columns

    assert "WorkoutIntensity" in df.columns

    assert "HydrationEfficiency" in df.columns

    assert "ExperienceWorkoutScore" in df.columns

    ################################################
    # Ensure No Missing Values
    ################################################

    assert df.isnull().sum().sum() == 0

    ################################################
    # Row Count Should Remain Same
    ################################################

    assert len(df) == 1