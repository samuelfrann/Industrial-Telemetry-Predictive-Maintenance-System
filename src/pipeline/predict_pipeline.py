import os
import sys
import pandas as pd

from src.logger import logging 
from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join('artifacts', 'model.pkl')
            preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')

            logging.info('Loading Model and Preprocessor')

            model = load_object(file_path = model_path)
            preprocessor = load_object(file_path = preprocessor_path)

            data_scaled = preprocessor.transform(features)

            preds = model.predict(data_scaled)

            return preds

        except Exception as e:
            raise CustomException(e,sys)
        

class CustomData:
    def __init__(self,
                 temperature: float,
                 pressure: float,
                 vibration: float,
                 humidity: float,
                 equipment: str,
                 location: str):
        
                self.temperature = temperature
                self.pressure = pressure
                self.vibration = vibration
                self.humidity = humidity
                self.equipment = equipment
                self.location = location

    def get_data_as_data_frame(self):
         try:
              custom_data_input_dict = {
                   'temperature': [self.temperature],
                   'pressure': [self.pressure],
                   'vibration': [self.vibration],
                   'humidity': [self.humidity],
                   'equipment': [self.equipment],
                   'location': [self.location]
              }

              logging.info('Converting Input Data to DataFrame')
              return pd.DataFrame(custom_data_input_dict)
         
         except Exception as e:
              raise CustomException(e,sys)
            
        
       