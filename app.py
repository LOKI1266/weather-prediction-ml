from flask import Flask, request, jsonify
import numpy as np
import joblib
from flask_cors import CORS


app = Flask(__name__)
CORS(app)


# Load your saved model
model = joblib.load('weather_rf_model.pkl')

# Label map (adjust if needed)
label_map = {0: 'Clear', 1: 'Cloudy', 2: 'Rainy'}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        maxtemp = float(data['maxtempC'])
        mintemp = float(data['mintempC'])
        windspeed = float(data['windspeedKmph'])

        input_data = np.array([[maxtemp, mintemp, windspeed]])
        prediction = model.predict(input_data)[0]
        result = label_map[prediction]

        return jsonify({'weather_condition': result})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
