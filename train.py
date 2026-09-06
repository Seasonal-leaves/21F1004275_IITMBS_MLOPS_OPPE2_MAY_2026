import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/data.csv")

# Same preprocessing as the provided notebook
df["gender"] = pd.factorize(df["gender"])[0]
cleaned_df = df.dropna()

X = cleaned_df.drop("target", axis=1)
y = cleaned_df["target"]

np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

log_reg = LogisticRegression(max_iter=1000)

rs_log_reg = RandomizedSearchCV(
    log_reg,
    param_distributions={
        "C": np.logspace(-4, 4, 20),
        "solver": ["liblinear"]
    },
    n_iter=20,
    cv=5,
    verbose=0
)

rs_log_reg.fit(X_train, y_train)

print("Best parameters:", rs_log_reg.best_params_)
print("Test accuracy:", rs_log_reg.score(X_test, y_test))

with open("model.pkl", "wb") as f:
    pickle.dump(rs_log_reg.best_estimator_, f)

print("Model saved to model.pkl")
