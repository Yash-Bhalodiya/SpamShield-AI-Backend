from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os

app = Flask(__name__)
CORS(app)

model = pickle.load(open('model/model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

@app.route('/')
def home():
    return "SpamShield AI Backend Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data['message']

    vector = vectorizer.transform([message])
    prediction = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0][1]

    return jsonify({
        "prediction": int(prediction),
        "confidence": float(prob)
    })



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)