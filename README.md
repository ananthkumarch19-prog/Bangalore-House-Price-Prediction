# Bangalore House Price Prediction

Compare estimated prices for two Bengaluru properties using a trained random forest. Enter a location, floor area, bedroom count, bathroom count and parking spaces. The Flask app displays prices in lakh rupees and keeps the last 50 predictions in the browser, with CSV export.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root, run the following commands.

```sh
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. The app verifies and loads the numbered files in `model-parts/` as one compressed model. No model download, API key or training step is required. The first startup takes a few seconds.

## Try a prediction

`GET /get_location_names` returns supported locations. Send the following JSON to `POST /predict_home_price` for a 1,200-square-foot home in Whitefield.

```json
{"location":"Whitefield","total_sqft":1200,"bhk":2,"bath":2,"parking":1}
```

The response field `estimated_price` is in lakh rupees. The model has 250 trees and uses the 58 features in `columns.json`. The API computes area per bedroom and both parking features. It also accepts optional model inputs for facing, age group, property age, distance to metro and school rating. Omitted optional features retain their original zero encoding.

## Model scope

This repository contains the original fitted model and inference app. The supplied project did not include the training data, training notebook or evaluation split. The price breakdown shown in the interface is a separate illustrative formula.
