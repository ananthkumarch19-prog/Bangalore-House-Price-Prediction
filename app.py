import hashlib
import io
import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
# The numbered parts contain one losslessly compressed copy of the trained forest.
parts = sorted((ROOT / "model-parts").glob("forest-*.part"))
if parts:
    packed = b"".join(part.read_bytes() for part in parts)
    expected = "473af227cb2b7e578220dcbeab2f3643eb348320c86ae1ca0c80716e484d8425"
    if hashlib.sha256(packed).hexdigest() != expected:
        raise ValueError("Model files are incomplete or damaged. Download a fresh copy.")
    model = joblib.load(io.BytesIO(packed))
    del packed
else:
    model = joblib.load(ROOT / "bangalore_home_price_model.pkl")
columns = json.loads((ROOT / "columns.json").read_text())["data_columns"]
if list(model.feature_names_in_) != columns:
    raise ValueError("The model and feature schema do not match.")


def normalized(value):
    return " ".join(str(value).replace("_", " ").strip().casefold().split())


def category_columns(prefix):
    return {normalized(c.removeprefix(prefix)): c for c in columns if c.startswith(prefix)}


locations = category_columns("location_grouped_")
categories = {"location": locations, "age_group": category_columns("age_group_"),
              "facing": category_columns("facing_")}


def positive_number(payload, key, *, allow_zero=False):
    raw = payload.get(key)
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Enter a number for {key}.") from None
    if isinstance(raw, bool) or not isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"Enter a {'non-negative' if allow_zero else 'positive'} number for {key}.")
    return value


def feature_row(payload):
    values = dict.fromkeys(columns, 0.0)
    for key in ("total_sqft", "bhk", "bath"):
        values[key] = positive_number(payload, key)
    values["sqft_per_bhk"] = values["total_sqft"] / values["bhk"]
    parking = payload.get("parking", payload.get("parking_spaces", 0))
    values["parking_spaces"] = positive_number({"parking": parking}, "parking", allow_zero=True)
    values["has_parking"] = float(values["parking_spaces"] > 0)
    for key in ("distance_to_metro_km", "property_age", "school_rating"):
        if payload.get(key) is not None:
            values[key] = positive_number(payload, key, allow_zero=True)
    for key, options in categories.items():
        if not payload.get(key):
            continue
        label = normalized(payload[key])
        if key == "location":
            label = label.removeprefix("location grouped ").removeprefix("grouped ")
        if label not in options:
            raise ValueError(f"Unknown {key}. Choose a listed value.")
        values[options[label]] = 1.0
    return pd.DataFrame([values], columns=columns)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/get_location_names")
def get_location_names():
    return jsonify(locations=sorted(name.title() for name in locations))


@app.post("/predict_home_price")
def predict_home_price():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Provide a JSON object with the property details."), 400
    try:
        row = feature_row(payload)
        price = float(model.predict(row)[0])
    except (ValueError, OverflowError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(estimated_price=round(price, 2))


if __name__ == "__main__":
    app.run()
