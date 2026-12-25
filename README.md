# House Price Prediction 🏠

A beginner-friendly Machine Learning project that predicts house/flat
prices (in lakh BDT) from features like area, bedrooms, bathrooms,
building age, distance from the city centre and floor.

## What this project does

- Generates a realistic synthetic dataset of 1,000 houses
- Trains two regression models: **Linear Regression** and **Random Forest**
- Compares them with MAE, RMSE and R² score
- Saves the best model and an actual-vs-predicted chart
- Lets you type in a house's details and get a predicted price

## Tech stack

- Python
- pandas, NumPy
- scikit-learn
- Matplotlib

## How to run

```bash
pip install -r requirements.txt
python generate_data.py   # creates data/house_prices.csv
python train.py           # trains models, saves model.pkl + results.png
python predict.py         # predict a price interactively
```

## Features used

| Feature | Meaning |
|---|---|
| `area_sqft` | Flat size in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `age_years` | Age of the building |
| `distance_km` | Distance from city centre |
| `floor` | Floor number |
| `price_lakh` | Target: price in lakh BDT |

## What I learned

- How regression differs from classification
- Train/test split and why we never test on training data
- Comparing models with MAE, RMSE and R²
- Saving a trained model with pickle and reusing it for prediction

## Future improvements

- Use a real housing dataset
- Add location/area name as a feature
- Build a small web UI for predictions
