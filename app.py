from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from risk_predictor import predict_impact_api

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news = request.json['news']
    result = predict_impact_api(news)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)