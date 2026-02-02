import sys 

from src.exception import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        try:
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()

            transformation = DataTransformation()
            train_arr, test_arr, _ = transformation.initiate_data_transformation(train_path, test_path)

            trainer = ModelTrainer()
            accuracy = trainer.initiate_model_trainer(train_arr, test_arr)

            print(f'✅ Training Complete! Final Accuracy: {accuracy:.2f}')

            return accuracy
        
        except Exception as e:
            raise CustomException(e,sys)
        

if __name__ == '__main__':
    train_pipeline = TrainPipeline()
    train_pipeline.run_pipeline()