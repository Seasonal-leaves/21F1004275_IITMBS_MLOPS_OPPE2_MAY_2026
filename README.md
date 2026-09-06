# Heart Disease Prediction — MLOps OPPE-2

## Project Overview

This project implements a production-oriented machine learning deployment pipeline for **heart disease prediction**.

The solution covers:

- Explainability using **SHAP**
- Fairness evaluation using **Fairlearn** with `age` as the sensitive attribute
- Dockerized model serving using **FastAPI**
- Deployment on **Google Kubernetes Engine (GKE)**
- Horizontal Pod Autoscaling (HPA)
- CI/CD using **GitHub Actions**
- Per-request prediction logging using **Google Cloud Logging**
- Load testing using **wrk**
- Input drift detection using the **Kolmogorov-Smirnov (KS) test**

---

## 1. Machine Learning Model

The model is based on the provided heart disease training notebook.

### Dataset

The model uses `data/data.csv`.

After preprocessing:

- Missing rows are removed using `dropna()`
- `gender` is converted to a numerical representation using `pd.factorize()`
- The target variable is `target`

The model uses the following 14 input features:

```text
sno
age
gender
cp
trestbps
chol
fbs
restecg
thalach
exang
oldpeak
slope
ca
thal
```

### Model

A **Logistic Regression** classifier is used.

Hyperparameter tuning was performed using `RandomizedSearchCV` with:

- Solver: `liblinear`
- C: approximately `0.615848`

The resulting model achieved a test accuracy of approximately:

**98.31%**

The trained model is saved as:

```text
model.pkl
```

---

# 2. SHAP Explainability

SHAP was used to identify the relative contribution of input features to the model's predictions.

A `LinearExplainer` was used with the trained Logistic Regression model.

The features with the lowest average absolute SHAP values were:

| Feature | Mean Absolute SHAP |
|---|---:|
| `exang` | 0.006960 |
| `thal` | 0.007379 |
| `fbs` | 0.011561 |
| `gender` | 0.011657 |

Therefore, **`exang`, `thal`, and `fbs` have the least impact on the model's predictions** among the evaluated features.

The analysis was performed using the same model and preprocessing pipeline used for deployment.

---

# 3. Fairness Analysis using Fairlearn

Fairness was evaluated using **Fairlearn**, with:

```text
age
```

as the sensitive attribute.

The evaluation produced:

| Metric | Result |
|---|---:|
| Model Accuracy | 98.31% |
| Demographic Parity Difference | 1.0 |
| Demographic Parity Ratio | 0.0 |

The results indicate a significant disparity in positive prediction rates across the age groups represented in the test data. Therefore, the model does not satisfy demographic parity with respect to `age` in this evaluation.

---

# 4. API Deployment

The trained model is served through a **FastAPI** application.

### API endpoint

```text
POST /predict
```

The API accepts all 14 model input features.

Example request:

```json
{
  "sno": 1,
  "age": 63,
  "gender": 1,
  "cp": 1,
  "trestbps": 145,
  "chol": 233,
  "fbs": 1,
  "restecg": 2,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3,
  "slope": 0,
  "ca": 0,
  "thal": 1
}
```

Example response:

```json
{
  "prediction": 1,
  "prediction_label": "yes",
  "timestamp": "2026-09-06T08:58:26.366332+00:00"
}
```

The API also records the input features, prediction output, and timestamp for each prediction request.

---

# 5. Dockerization

The API is packaged as a Docker container.

The Docker image contains:

- Python 3.11
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- The trained `model.pkl`

The container exposes port:

```text
8080
```

The application is started using Uvicorn.

---

# 6. Google Kubernetes Engine Deployment

The Dockerized API is deployed to **Google Kubernetes Engine (GKE)**.

### GKE Configuration

```text
Cluster: iris-cluster
Zone: asia-south1-a
Project: iris-mlops-500315
```

The API is exposed through a Kubernetes `LoadBalancer` service.

The deployed service received the external IP:

```text
34.93.105.144
```

The deployed API was successfully tested using the external endpoint.

---

# 7. Kubernetes Horizontal Pod Autoscaling

A Kubernetes Horizontal Pod Autoscaler is configured for the API deployment.

Configuration:

```text
Minimum replicas: 1
Maximum replicas: 3
CPU target utilization: 60%
```

During the high-concurrency load test, CPU utilization reached:

```text
368% / 60%
```

The HPA automatically scaled the deployment to:

```text
3 replicas
```

All three pods were in the `Running` and `Ready` state.

This demonstrates horizontal scaling of the deployed API under load.

---

# 8. CI/CD using GitHub Actions

GitHub Actions is used to automate the deployment pipeline.

The workflow performs the following steps:

1. Checkout the repository
2. Authenticate to Google Cloud using GitHub Workload Identity Federation
3. Configure Docker authentication
4. Build the Docker image
5. Push the image to Google Artifact Registry
6. Obtain GKE credentials
7. Update the Kubernetes deployment with the new image
8. Wait for the deployment rollout to complete

The workflow is triggered on pushes to the `main` branch.

The CI/CD workflow was successfully executed and the deployment was verified on GKE.

---

# 9. Prediction Generation and Observability

A 100-row prediction dataset was generated for testing the deployed API.

The script:

```text
generate_predictions.py
```

sends each row individually to the deployed `/predict` endpoint.

The resulting predictions are stored in:

```text
prediction_results_100.csv
```

The file contains:

- Input features
- Prediction
- Prediction label
- Timestamp

The generated dataset contains:

```text
100 predictions
```

Prediction distribution:

```text
yes: 56
no: 44
```

---

# 10. Google Cloud Logging

Each prediction request is individually logged by the API.

The logged information includes:

```text
prediction input
prediction output
timestamp
```

The logs were verified in **Google Cloud Logging** using the Kubernetes container resource.

This provides observability into individual model prediction requests made against the deployed API.

---

# 11. Load Testing

The deployed service was load tested using `wrk`.

## Baseline Test

Configuration:

```text
Threads: 4
Connections: 100
Duration: 30 seconds
```

Results:

| Metric | Result |
|---|---:|
| Requests/sec | 561.34 |
| Average latency | 125.89 ms |
| Maximum latency | 1.67 s |
| Timeouts | 6 |
| Connect errors | 0 |
| Read errors | 1 |
| Write errors | 2 |

## High-Concurrency Test

Configuration:

```text
Threads: 8
Connections: 2000
Duration: 60 seconds
```

Results:

| Metric | Result |
|---|---:|
| Requests/sec | **1,151.37** |
| Average latency | **248.17 ms** |
| Maximum latency | **2.00 s** |
| Timeouts | **156** |
| Connect errors | **987** |
| Read errors | **48** |
| Write errors | **2** |

### Analysis

At 2,000 concurrent connections, throughput reached approximately **1,151 requests/sec**.

Average latency increased from **125.89 ms** at 100 connections to **248.17 ms** at 2,000 connections, indicating increased contention under high concurrency.

The test also produced connection errors, read errors, and timeouts. In particular, 156 requests timed out and 987 connection attempts failed during the high-concurrency test.

During this workload, the Kubernetes HPA detected high CPU utilization and scaled the application to its configured maximum of **3 pods**.

---

# 12. Input Drift Detection

Input drift was evaluated by comparing:

1. The training data distribution
2. The 100-row prediction dataset

The analysis was performed independently for all 14 model input features using the **two-sample Kolmogorov-Smirnov (KS) test**.

A significance level of:

```text
0.05
```

was used.

### Result

```text
Features with detected drift: []
```

Therefore:

**0 out of 14 features showed statistically significant input drift.**

The largest KS statistic was observed for `trestbps`:

```text
KS statistic: 0.111365
p-value: 0.286836
```

Since the p-value is greater than 0.05, statistically significant drift was not detected.

The complete drift results are stored in:

```text
drift_results.csv
```

The analysis script is:

```text
drift_analysis.py
```

---

# 13. Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── deploy.yml
│
├── data/
│   └── data.csv
│
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── hpa.yaml
│
├── app.py
├── train.py
├── model.pkl
├── requirements.txt
├── Dockerfile
│
├── generate_predictions.py
├── prediction_results_100.csv
│
├── drift_analysis.py
├── drift_results.csv
│
└── README.md
```

---

# 14. Key Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression
- SHAP
- Fairlearn
- FastAPI
- Uvicorn
- Docker
- Google Artifact Registry
- Google Kubernetes Engine (GKE)
- Kubernetes HPA
- GitHub Actions
- Google Cloud Logging
- wrk

---

# 15. Summary

This project demonstrates an end-to-end MLOps workflow for a heart disease prediction model, including:

**Model → Explainability → Fairness → Docker → GKE → Autoscaling → CI/CD → Observability → Load Testing → Drift Detection**

The deployed service was successfully tested under high concurrency, automatically scaled to three Kubernetes pods, processed 100 individually logged prediction requests, and was evaluated for both fairness and input distribution drift.
