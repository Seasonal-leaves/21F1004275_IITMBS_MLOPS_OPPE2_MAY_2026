import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression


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
print("Number of features:", X.shape[1])


# --------------------------------------------------
# 2. Train the Logistic Regression model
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

rs_log_reg = RandomizedSearchCV(
    LogisticRegression(),
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    verbose=0
)

rs_log_reg.fit(X_train, y_train)

model = rs_log_reg.best_estimator_

print("\nBest model parameters:")
print(rs_log_reg.best_params_)

print("\nTest accuracy:")
print(model.score(X_test, y_test))


# --------------------------------------------------
# 3. SHAP analysis
# --------------------------------------------------

print("\nRunning SHAP analysis...")

explainer = shap.LinearExplainer(model, X_train)
shap_values = explainer(X_test)

# Mean absolute SHAP value for each feature
importance = pd.DataFrame({
    "feature": X.columns,
    "mean_abs_shap": np.abs(shap_values.values).mean(axis=0)
})

importance = importance.sort_values(
    "mean_abs_shap",
    ascending=True
).reset_index(drop=True)


# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("SHAP FEATURE IMPORTANCE")
print("=" * 60)

print(importance.to_string(index=False))


print("\n" + "=" * 60)
print("LEAST IMPACTFUL FEATURES")
print("=" * 60)

print(importance.head(3).to_string(index=False))


# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

importance.to_csv("shap_results.csv", index=False)

print("\nSHAP results saved to: shap_results.csv")
