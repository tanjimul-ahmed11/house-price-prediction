"""Generate a realistic synthetic house-price dataset (Dhaka-style flats).

Price is in lakh BDT. The formula mixes area, rooms, age and distance
from the city centre, plus random noise, so a model has to learn the
pattern instead of memorising an exact equation.
"""
import csv
import random

random.seed(42)
ROWS = 1000

with open("data/house_prices.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["area_sqft", "bedrooms", "bathrooms", "age_years",
         "distance_km", "floor", "price_lakh"]
    )
    for _ in range(ROWS):
        area = random.randint(650, 3200)
        bedrooms = max(1, min(6, round(area / 550 + random.uniform(-0.6, 0.6))))
        bathrooms = max(1, min(5, bedrooms - random.choice([0, 1, 1, 2])))
        age = random.randint(0, 30)
        distance = round(random.uniform(0.5, 25), 1)
        floor = random.randint(1, 15)

        price = (
            area * 0.045            # bigger flat -> higher price
            + bedrooms * 4.5
            + bathrooms * 3.0
            - age * 0.55            # older building -> cheaper
            - distance * 1.15       # farther from centre -> cheaper
            + floor * 0.35
            + random.gauss(0, 6)    # noise
        )
        writer.writerow([area, bedrooms, bathrooms, age, distance, floor,
                         round(max(price, 18), 2)])

print(f"Wrote {ROWS} rows to data/house_prices.csv")
