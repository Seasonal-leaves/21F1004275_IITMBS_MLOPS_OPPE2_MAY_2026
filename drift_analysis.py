import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# Training data: same preprocessing source used by the model
train = pd.read_csv("data/data.csv")
train["gender"] = pd.factorize(train["gender"])[0]
train = train.dropna()

# 100-row prediction dataset
pred = pd.read_csv("prediction_results_100.csv")

features = [
    "sno", "age", "gender", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal"
]

results = []

for feature in features:
    train_values = pd.to_numeric(train[feature], errors="coerce").dropna()
    pred_values = pd.to_numeric(pred[feature], errors="coerce").dropna()

    statistic, p_value = ks_2samp(train_values, pred_values)

    results.append({
        "feature": feature,
        "train_mean": train_values.mean(),
        "prediction_mean": pred_values.mean(),
        "train_std": train_values.std(),
        "prediction_std": pred_values.std(),
        "ks_statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < 0.05
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv("drift_results.csv", index=False)
print("\nSaved to drift_results.csv")

print("\nFeatures with detected drift:")
print(results_df[results_df["drift_detected"]]["feature"].tolist())
