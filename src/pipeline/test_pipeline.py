import traceback
from src.pipeline.predict_pipeline import CustomData, PredictPipeline


def test_single_prediction():
    try:
        data = CustomData(
            temperature = 70.5,
            pressure = 15.3,
            vibration = 0.08,
            humidity = 55.5,
            equipment = 'Pump',
            location = 'Atlanta'
        )

        final_df = data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()
        prediction = predict_pipeline.predict(final_df)

        result_value = prediction[0]
        result_text = '⚠️ FAULTY (Alert Maintenance!)' if int(result_value) == 1 else '✅ HEALTHY!'

        print('\n PREDICTION RESULT')
        print(f'THE MACHINE IS: {result_text}\n')

    except Exception as e:
        print(f'❌ Error Occured')

        traceback.print_exc()


if __name__ == '__main__':
    test_single_prediction()