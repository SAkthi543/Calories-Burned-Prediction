import pandas as pd


from src.config import (
    RAW_DATA_FILE
)


from src.feature_engineering import FeatureEngineering


from src.train_multiple_models import MultipleModelTrainer


from src.model_registry import (
    get_best_model,
    register_model
)


from src.logger import logger



def main():


    logger.info(
        "PROJECT PIPELINE STARTED"
    )


    ################################################
    # 1. Load Raw Dataset
    ################################################

    df = pd.read_csv(

        RAW_DATA_FILE

    )


    logger.info(
        "Raw Dataset Loaded"
    )



    ################################################
    # 2. Feature Engineering
    ################################################


    feature_pipeline = FeatureEngineering(

        df

    )


    engineered_df = feature_pipeline.run()



    ################################################
    # 3. Train Multiple Models
    ################################################


    trainer = MultipleModelTrainer(

        engineered_df

    )


    results, X_test, y_test = trainer.run()



    logger.info(

        "Multiple Models Training Completed"

    )



    ################################################
    # 4. Select Best Model
    ################################################


    best_model_name = get_best_model(

        results

    )

    logger.info(

        f"Best Model: {best_model_name}"

    )



    ################################################
    # 5. Register Best Model in MLflow
    ################################################


    registered_model = register_model(

        results,

        best_model_name,
        
        assign_champion=True

    )


    logger.info(

        f"Registered Model Version: {registered_model.version}"

    )



    ################################################
    # 6. Print Comparison Results
    ################################################


    print("\nModel Comparison\n")


    for model, data in results.items():


        print(

            model,

            " : ",

            data["metrics"]

        )



    logger.info(

        "PROJECT PIPELINE COMPLETED"

    )




if __name__ == "__main__":

    main()