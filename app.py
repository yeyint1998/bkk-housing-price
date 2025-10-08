from flask import Flask, request, render_template
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load trained pipeline
pipeline = joblib.load("pipeline.pkl")

# Load dataset for dropdown options
data = pd.read_csv("Bangkok Housing Condo Apartment Prices.csv")
data = data[data["Area (sq. ft.)"] >= 100]

property_types = sorted(data["Property Type"].unique())
locations = sorted(data["Location"].unique())
min_area = int(data["Area (sq. ft.)"].min())
max_area = int(data["Area (sq. ft.)"].max())

@app.route("/", methods=["GET"])
def home():
    return render_template(
        "housingprice.html",
        prediction=None,
        property_types=property_types,
        locations=locations,
        min_area=min_area,
        max_area=max_area,
        selected_property=None,
        selected_location=None,
        selected_area=min_area,
        selected_bedrooms=1,
        selected_bathrooms=1
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get user input
        property_type = request.form["Property_Type"]
        location = request.form["Location"]
        area = float(request.form["Area"])
        bedrooms = int(request.form["Bedrooms"])
        bathrooms = int(request.form["Bathrooms"])

        # Create dataframe for prediction
        input_df = pd.DataFrame({
            "Property Type": [property_type],
            "Location": [location],
            "Area (sq. ft.)": [area],
            "Bedrooms": [bedrooms],
            "Bathrooms": [bathrooms]
        })

        # Predict using pipeline
        prediction = np.exp(pipeline.predict(input_df)[0])
        prediction = max(0, prediction)  # prevent negative prices

        return render_template(
            "housingprice.html",
            prediction=f"Predicted price: {prediction:,.0f} THB",
            property_types=property_types,
            locations=locations,
            min_area=min_area,
            max_area=max_area,
            selected_property=property_type,
            selected_location=location,
            selected_area=area,
            selected_bedrooms=bedrooms,
            selected_bathrooms=bathrooms
        )

    except Exception as e:
        return render_template(
            "housingprice.html",
            prediction=f"Error: {e}",
            property_types=property_types,
            locations=locations,
            min_area=min_area,
            max_area=max_area
        )

# Only used for local testing
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)

