"""Train and compare two models for house price prediction.

Models: Linear Regression vs Random Forest.
Metrics: MAE, RMSE and R2 score on a held-out test set.
The best model is saved to model.pkl and a chart to results.png.
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years",
            "distance_km", "floor"]
TARGET = "price_lakh"

df = pd.read_csv("data/house_prices.csv")
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "model": model,
        "pred": pred,
        "mae": mean_absolute_error(y_test, pred),
        "rmse": mean_squared_error(y_test, pred) ** 0.5,
        "r2": r2_score(y_test, pred),
    }
    print(f"{name}: MAE={results[name]['mae']:.2f} lakh, "
          f"RMSE={results[name]['rmse']:.2f} lakh, R2={results[name]['r2']:.3f}")

best_name = max(results, key=lambda n: results[n]["r2"])
print(f"\nBest model: {best_name}")

with open("model.pkl", "wb") as f:
    pickle.dump(results[best_name]["model"], f)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, results[best_name]["pred"], alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual price (lakh BDT)")
plt.ylabel("Predicted price (lakh BDT)")
plt.title(f"Actual vs Predicted — {best_name}")
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("Saved model.pkl and results.png")
