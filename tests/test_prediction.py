from src.predict import predict

import pytest

################################################
# Sample Input
################################################

sample_input = {

    "Age": 25,

    "Gender": "Male",

    "Weight (kg)": 75,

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


################################################
# Prediction Test
################################################

def test_prediction():

    result = predict(sample_input)

    assert result is not None

    assert isinstance(result, (float, int))

    assert result > 0
	
	
################################################
# Invalid Input Test
################################################


def test_missing_column():

    invalid_input = {

        "Age": 25,

        "Gender": "Male"

    }

    with pytest.raises(ValueError):

        predict(invalid_input)
		
################################################
# Wrong Data Type
################################################

def test_invalid_data_type():

    invalid_input = {

        "Age": "Twenty",

        "Gender": "Male",

        "Weight (kg)": 75,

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

    with pytest.raises(Exception):

        predict(invalid_input)