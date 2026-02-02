from flask import Flask, render_template, request

from src.pipeline.predict_pipeline import PredictPipeline, CustomData

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    
    else:
        data = CustomData(
            temperature = request.form.get('temperature'),
            pressure = request.form.get('pressure'),
            vibration = request.form.get('vibration'),
            humidity = request.form.get('humidity'),
            equipment = request.form.get('equipment'),
            location = request.form.get('location'),
        )

        pred_df = data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)

        output = '⚠️ FAULTY - MAINTENANCE REQUIRED' if results[0] == 1 else '✅ HEALTHY!'

        return render_template('home.html', results=output)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
