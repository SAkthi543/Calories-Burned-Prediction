from pydantic import BaseModel, Field


####################################################
# Prediction Request Schema
####################################################

class PredictionRequest(BaseModel):

    Age: int = Field(
        ...,
        gt=0,
        example=25
    )

    Gender: str = Field(
        ...,
        example="Male"
    )

    Weight_kg: float = Field(
        ...,
        alias="Weight (kg)",
        gt=0,
        example=75.0
    )

    Height_m: float = Field(
        ...,
        alias="Height (m)",
        gt=0,
        example=1.75
    )

    Max_BPM: int = Field(
        ...,
        gt=0,
        example=190
    )

    Avg_BPM: int = Field(
        ...,
        gt=0,
        example=150
    )

    Resting_BPM: int = Field(
        ...,
        gt=0,
        example=60
    )

    Session_Duration_hours: float = Field(
        ...,
        alias="Session_Duration (hours)",
        gt=0,
        example=1.5
    )

    Workout_Type: str = Field(
        ...,
        example="Cardio"
    )

    Fat_Percentage: float = Field(
        ...,
        gt=0,
        example=20.5
    )

    Water_Intake_liters: float = Field(
        ...,
        alias="Water_Intake (liters)",
        gt=0,
        example=2.5
    )

    Workout_Frequency_days_week: int = Field(
        ...,
        alias="Workout_Frequency (days/week)",
        ge=0,
        example=4
    )

    Experience_Level: int = Field(
        ...,
        ge=0,
        le=3,
        example=2
    )

    model_config = {
        "populate_by_name": True
    }


####################################################
# Prediction Response Schema
####################################################

class PredictionResponse(BaseModel):

    predicted_calories: float

    model_name: str

    model_alias: str