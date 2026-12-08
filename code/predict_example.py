"""Load the saved rent model and predict one listing.

Run from the project folder after code/model.py:  python code/predict_example.py
A frontend does the same: build a one-row DataFrame with the columns in models/model_meta.json.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rent_models  # noqa: E402,F401  (custom estimator classes the saved model may use)

meta = json.loads(Path("models/model_meta.json").read_text())
model = joblib.load("models/rent_model.joblib")

row = pd.read_csv("data/listings_enriched.csv", dtype={"zip": str}).sample(1, random_state=7)
row["sqft_missing"] = row.sqft.isna().astype(int)   # derived input, as in model.py
X = row[meta["features"]]

pred = model.predict(X)[0]
r = row.iloc[0]
print(f"model: {meta['model']} (trained {meta['trained_on']}, CV MAE ${meta['cv_mae']:.0f})")
print(f"{r.address}, {r.city}: {int(r.beds)} bd / {r.baths:g} ba {r.property_type}, {r.sqft:.0f} sqft")
print(f"asking ${r.rent:,.0f}, predicted ${pred:,.0f}")
