"""Predict the price of one house with the trained model.

Usage:
    python predict.py
    (then type the values when asked)
"""
import pickle

import pandas as pd

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years",
            "distance_km", "floor"]

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("Enter house details:")
values = {
    "area_sqft": float(input("Area (sqft): ")),
    "bedrooms": int(input("Bedrooms: ")),
    "bathrooms": int(input("Bathrooms: ")),
    "age_years": int(input("Building age (years): ")),
    "distance_km": float(input("Distance from city centre (km): ")),
    "floor": int(input("Floor: ")),
}

price = model.predict(pd.DataFrame([values], columns=FEATURES))[0]
print(f"\nPredicted price: {price:.2f} lakh BDT "
      f"(approx. {price * 100000:,.0f} BDT)")
