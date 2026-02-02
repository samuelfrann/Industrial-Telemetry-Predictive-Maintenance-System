import os
import sys
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join('artifacts', 'model.pkl')

class ModelTrainer:
    def __init__(self):
        self.model_trainer_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info('Splitting Train and Test Set from Transformed Arrays')

            x_train, y_train, x_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            logging.info('Initializing the Best Performing Model')
            model = RandomForestClassifier(n_estimators=100, random_state=42)

            logging.info('Fitting the model')
            model.fit(x_train, y_train)

            predictions = model.predict(x_test)
            acc_score = accuracy_score(y_test, predictions)
            rec_score = recall_score(y_test, predictions)

            logging.info(f'Model Training Complete. Accuracy Score: {acc_score:.2f}, Recall Score: {rec_score:.2f}')

            if acc_score < 0.6:
                raise CustomException('Model Accuracy is below the acceptable threshold (0.6)')

            logging.info('Saving trained model to artifacts')

            save_object(
                file_path = self.model_trainer_trainer_config.trained_model_file_path,
                obj = model
            )

            return acc_score
        
        except Exception as e:
            raise CustomException(e,sys)
