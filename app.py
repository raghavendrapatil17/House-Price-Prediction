from flask import Flask, request, jsonify, render_template
import json
import pickle
import numpy as np

app = Flask(__name__)

# Load columns and model
with open("columns.json", "r") as f:
    columns = json.load(f)["data_columns"]

with open("banglore_home_prices_model.pickle", "rb") as f:
    model = pickle.load(f)

# Define known features and area types
known_features = {'bhk', 'total_sqft', 'bath', 'balcony'}
area_types = {'super built-up  area', 'built-up  area', 'plot  area', 'carpet  area'}

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/location')
def location():
    # Dynamically extract location names by excluding known features and area types
    location_names = [
        col for col in columns
        if col.lower() not in known_features and col.lower() not in area_types
    ]
    return jsonify(location_names)

@app.route('/area')
def area():
    # Return only the area types
    return jsonify([col for col in columns if col.lower() in area_types])

@app.route('/predict', methods=['POST'])
def predict():
    area_type = request.form['area_type']
    location = request.form['location']
    bhk = int(request.form['bhk'])
    total_sqft = float(request.form['total_sqft'])
    bath = int(request.form['bath'])
    balcony = int(request.form['balcony'])

    # Handle area_type with extra spaces
    tokens = area_type.split(" ")
    if len(tokens) == 2:
        area_type = tokens[0] + "  " + tokens[1]
    else:
        area_type = tokens[0] + " " + tokens[1] + "  " + tokens[2]

    # Prepare input data for prediction
    data = np.zeros(len(columns))
    data[0] = bhk
    data[1] = total_sqft
    data[2] = bath
    data[3] = balcony

    # Set one-hot for area_type
    if area_type.lower() in columns:
        area_type_ind = columns.index(area_type.lower())
        data[area_type_ind] = 1

    # Set one-hot for location
    if location.lower() in columns:
        location_ind = columns.index(location.lower())
        data[location_ind] = 1

    # Predict and return result
    output = np.round(model.predict([data])[0], 2)
    return jsonify(output)

if __name__ == '__main__':
    print("Starting flask server...")
    app.run(debug=True)
