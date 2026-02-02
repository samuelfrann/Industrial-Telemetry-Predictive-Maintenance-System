import os
import sys
import pandas as pd
import numpy as np

from pathlib import Path
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_transformer_object(self):
        try:
            numerical_features = ['temperature', 'pressure', 'vibration', 'humidity']

            categorical_features = ['equipment', 'location']

            logging.info(f'Numerical Features: {numerical_features}')
            logging.info(f'Categorical Features: {categorical_features}')
            
            preprocessor = ColumnTransformer(transformers=[
                ('scaled', StandardScaler(), (numerical_features)),
                ('encoded', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), (categorical_features))
            ],
            remainder='passthrough')

            logging.info('Numerical Features Scaled')
            logging.info('Categorical Features Encoded')

            return preprocessor
        
        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self, train_path, test_path):
        try:
            df_train = pd.read_csv(train_path)
            df_test = pd.read_csv(test_path)

            logging.info('Obtaining Preprocessor Object')
            logging.info('Read Train and Test Set Complete')

            preprocessing_obj = self.get_transformer_object()
                
            target_feature_column = 'faulty'
            numerical_features = ['temperature', 'pressure', 'vibration', 'humidity']

            input_feature_df_train = df_train.drop(columns=[target_feature_column])
            target_feature_df_train = df_train[target_feature_column]

            input_feature_df_test = df_test.drop(columns=[target_feature_column])
            target_feature_df_test = df_test[target_feature_column]

            logging.info('Applying Preprocessing Object on Train and Test Set')

            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_df_train)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_df_test)

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_df_train)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_df_test)]

            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessing_obj
            )

            return(
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
            
        except Exception as e:
            raise CustomException(e,sys)