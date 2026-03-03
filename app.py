import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get all 30 input values
        features = [float(x) for x in request.form.values()]
        
        # Convert to array
        final_features = np.array(features).reshape(1, -1)
        
        # Scale data
        scaled_data = scaler.transform(final_features)
        
        # Predict
        prediction = model.predict(scaled_data)

        if prediction[0] == 1:
            result = "Malignant (Cancer Detected)"
        else:
            result = "Benign (No Cancer)"

        return render_template("index.html", prediction_text=result)

    except:
        return render_template("index.html", prediction_text="Error in Input")

if __name__ == "__main__":
    app.run(debug=True)