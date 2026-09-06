import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio
)
from fairlearn.metrics import selection_rate
from fairlearn.metrics import MetricFrame


# --------------------------------------------------
# 1. Load and preprocess the training data
# --------------------------------------------------

df = pd.read_csv("data/data.csv")

# Same preprocessing as the original notebook
df["gender"] = pd.factorize(df["gender"])[0]
cleaned_df = df.dropna()

X = cleaned_df.drop("target", axis=1)
y = cleaned_df["target"]

print("Dataset shape after preprocessing:", cleaned_df.shape)


# --------------------------------------------------
# 2. Train the same Logistic Regression model
# --------------------------------------------------

np.random.seed(42)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)

param_grid = {
    "C": np.logspace(-4, 4, 20),
    "solver": ["liblinear"]
}

search = RandomizedSearchCV(
    LogisticRegression(),
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    verbose=0
)

search.fit(X_train, y_train)

model = search.best_estimator_

print("\nBest model parameters:")
print(search.best_params_)


# --------------------------------------------------
# 3. Generate predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# --------------------------------------------------
# 4. Convert target labels to binary values
# --------------------------------------------------
# Fairlearn selection_rate requires a meaningful
# positive class. The original model uses:
# no  -> 0
# yes -> 1

y_test_binary = y_test.map({"no": 0, "yes": 1})
y_pred_binary = pd.Series(y_pred, index=y_test.index).map({
    "no": 0,
    "yes": 1
})


# --------------------------------------------------
# 5. Fairness analysis using AGE
# --------------------------------------------------

sensitive_feature = X_test["age"]

dp_difference = demographic_parity_difference(
    y_test_binary,
    y_pred_binary,
    sensitive_features=sensitive_feature
)

dp_ratio = demographic_parity_ratio(
    y_test_binary,
    y_pred_binary,
    sensitive_features=sensitive_feature
)


# --------------------------------------------------
# 6. Per-age selection rates
# --------------------------------------------------

metric_frame = MetricFrame(
    metrics=selection_rate,
    y_true=y_test_binary,
    y_pred=y_pred_binary,
    sensitive_features=sensitive_feature
)

selection_rates = metric_frame.by_group

selection_results = selection_rates.reset_index()
selection_results.columns = ["age", "selection_rate"]


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("FAIRNESS ANALYSIS")
print("=" * 60)

print("Sensitive attribute:", "age")
print("Positive class:", "yes")
print("Accuracy:", accuracy)
print("Accuracy (%):", round(accuracy * 100, 2))
print("Demographic Parity Difference:", dp_difference)
print("Demographic Parity Ratio:", dp_ratio)

print("\nSelection rates by age:")
print(selection_results.to_string(index=False))


# --------------------------------------------------
# 8. Save overall fairness results
# --------------------------------------------------

results = pd.DataFrame([{
    "sensitive_attribute": "age",
    "positive_class": "yes",
    "accuracy": accuracy,
    "demographic_parity_difference": dp_difference,
    "demographic_parity_ratio": dp_ratio
}])

results.to_csv("fairness_results.csv", index=False)

selection_results.to_csv(
    "fairness_selection_rates.csv",
    index=False
)

print("\nSaved:")
print("- fairness_results.csv")
print("- fairness_selection_rates.csv")
