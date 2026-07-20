import pytest


@pytest.fixture
def sample_input():

    return {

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

    }