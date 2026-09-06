import pandas as pd
import numpy as np
import requests
import time

API_URL = "http://34.93.105.144/predict"

np.random.seed(2026)

# Use the training data to generate realistic values
df = pd.read_csv("data/data.csv")
df["gender"] = pd.factorize(df["gender"])[0]
cleaned_df = df.dropna()

FEATURES = [
    "sno",
    "age",
    "gender",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

# Sample 100 rows from the cleaned training distribution
samples = cleaned_df[FEATURES].sample(
    n=100,
    replace=True,
    random_state=2026
).reset_index(drop=True)

results = []

for i, row in samples.iterrows():
    payload = row.to_dict()

    response = requests.post(
        API_URL,
        json=payload,
        timeout=10
    )

    response.raise_for_status()

    result = response.json()

    results.append({
        **payload,
        "prediction": result["prediction"],
        "prediction_label": result["prediction_label"],
        "timestamp": result["timestamp"]
    })

    print(
        f"{i+1}/100 -> "
        f"prediction={result['prediction_label']} "
        f"timestamp={result['timestamp']}"
    )

    time.sleep(0.05)

output = pd.DataFrame(results)
output.to_csv("prediction_results_100.csv", index=False)

print("\nCompleted 100 predictions.")
print("Saved to prediction_results_100.csv")
print("\nPrediction counts:")
print(output["prediction_label"].value_counts())
