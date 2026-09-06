# AI Usage Documentation

## MLOps OPPE-2 — May 2026

**Candidate Roll Number:** 21F1004275  
**Repository:** `21F1004275_IITMBS_MLOPS_OPPE2_MAY_2026`

---

## 1. AI Tools Utilized and Conversation History

| Tool Name | Purpose | Shared Chat Link | Notes |
|---|---|---|---|
| ChatGPT | Assistance with MLOps implementation, model explainability, fairness analysis, Dockerization, GKE deployment, Kubernetes configuration, CI/CD, observability, load testing, and input drift analysis | Not available | Used interactively throughout the implementation |
| ChatGPT | Debugging deployment/configuration issues and interpreting command outputs | Not available | Commands and generated code were executed and validated by the candidate |

No publicly shareable conversation URL was available for this interaction. The AI assistance and resulting implementation are documented in this file.

---

# 2. Prompts and Responses Used

## 2.1 Understanding the Existing ML Model

### Prompt

> Review the provided HeartDiseaseTrainingAndPrediction notebook and help me understand the existing preprocessing, features, model, and training process so that I can deploy the same model for the MLOps OPPE-2 requirements.

### Response / Usage

ChatGPT analyzed the provided notebook and identified the existing preprocessing and model pipeline, including:

- Loading `data/data.csv`
- Handling missing values using `dropna()`
- Encoding the `gender` column using `pd.factorize()`
- Using the 14 non-target columns as model features
- Training a Logistic Regression model
- Hyperparameter tuning using `RandomizedSearchCV`
- Saving the trained model for deployment

The candidate used this information to maintain consistency between the original training notebook and the deployed API.

---

## 2.2 SHAP Explainability

### Prompt

> Use SHAP on the existing heart disease model and identify the features having the least impact on the model's predictions. Provide a plain-English explanation suitable for the exam submission.

### Response / Usage

ChatGPT provided the SHAP analysis approach using `shap.LinearExplainer` and helped interpret the resulting mean absolute SHAP values.

The lowest-impact features identified were:

1. `exang` — 0.006960
2. `thal` — 0.007379
3. `fbs` — 0.011561
4. `gender` — 0.011657

The results were then used to prepare the explanation submitted for the SHAP requirement.

---

## 2.3 Fairness Analysis Using Fairlearn

### Prompt

> Perform fairness analysis using Fairlearn with age as the sensitive attribute for the heart disease prediction model. Interpret the demographic parity results in plain English.

### Response / Usage

ChatGPT helped construct and interpret the Fairlearn evaluation.

The resulting metrics were:

- Accuracy: **98.31%**
- Demographic Parity Difference: **1.0**
- Demographic Parity Ratio: **0.0**

The results were interpreted as indicating a significant disparity in positive prediction rates across the age groups represented in the test dataset.

The candidate used `age` as the sensitive attribute as required by the question.

---

## 2.4 FastAPI and Docker Deployment

### Prompt

> Help me create a simple production-oriented FastAPI application to serve the trained heart disease model. The API should expose a `/predict` endpoint and return the prediction, prediction label, and timestamp. Then create a Dockerfile for deployment.

### Response / Usage

ChatGPT provided the initial structure for:

- `app.py`
- `requirements.txt`
- `Dockerfile`

The API was built using FastAPI and Uvicorn.

The application accepts the 14 model features and returns the prediction and timestamp.

The Docker image was built and tested locally before deployment.

The generated implementation was reviewed, executed, and validated by the candidate.

---

## 2.5 Google Kubernetes Engine Deployment

### Prompt

> Help deploy the Dockerized heart disease prediction API to GKE and expose it using a Kubernetes LoadBalancer service. Configure the deployment appropriately for autoscaling.

### Response / Usage

ChatGPT assisted with Kubernetes manifests for:

- Deployment
- LoadBalancer Service
- Horizontal Pod Autoscaler

The GKE deployment was successfully created and the API became accessible through an external IP.

The deployed service was tested using the `/predict` endpoint.

---

## 2.6 Kubernetes Horizontal Pod Autoscaling

### Prompt

> Configure a Kubernetes HPA for the heart disease API with a minimum of 1 pod and maximum of 3 pods, using CPU utilization as the scaling metric.

### Response / Usage

ChatGPT provided the Kubernetes HPA configuration.

The final configuration used:

- Minimum replicas: **1**
- Maximum replicas: **3**
- Target CPU utilization: **60%**

During the load test, CPU utilization reached **368% / 60%**, and the deployment automatically scaled to **3 replicas**.

All three replicas were verified to be running and ready.

---

## 2.7 GitHub Actions CI/CD

### Prompt

> Help configure GitHub Actions to build and push the Docker image to Google Artifact Registry and deploy the updated image to GKE whenever code is pushed to the main branch.

### Response / Usage

ChatGPT helped create the GitHub Actions workflow.

The workflow performs:

1. Repository checkout
2. Google Cloud authentication
3. Docker authentication
4. Docker image build
5. Image push to Artifact Registry
6. GKE credential setup
7. Kubernetes deployment update
8. Rollout verification

Workload Identity Federation was used for GitHub-to-GCP authentication.

The GitHub Actions workflow was successfully executed and the deployment was verified.

---

## 2.8 Prediction Generation and Cloud Logging

### Prompt

> Generate a 100-row random dataset based on the model input data, send each row individually to the deployed API, save the predictions with timestamps, and log each input and output so that the results can be demonstrated in Google Cloud Logging.

### Response / Usage

ChatGPT assisted in creating:

```text
generate_predictions.py
```

The script sent 100 individual prediction requests to the deployed API.

The results were stored in:

```text
prediction_results_100.csv
```

The generated prediction counts were:

- `yes`: 56
- `no`: 44

The API logged the prediction input, prediction output, and timestamp for each request.

The logs were verified using Google Cloud Logging.

---

## 2.9 Load Testing Using wrk

### Prompt

> Help perform the required wrk load test with more than 2000 concurrent connections and interpret throughput, latency, errors, and timeouts.

### Response / Usage

The deployed service was tested using:

```text
8 threads
2000 concurrent connections
60 seconds
```

The observed results were:

- Requests/sec: **1,151.37**
- Average latency: **248.17 ms**
- Maximum latency: **2.00 seconds**
- Timeouts: **156**
- Connection errors: **987**
- Read errors: **48**
- Write errors: **2**

The results were interpreted in terms of increased latency and errors under extreme concurrency.

The load also triggered Kubernetes autoscaling, with the HPA scaling the deployment to its maximum of three replicas.

---

## 2.10 Input Drift Analysis

### Prompt

> Compare the training feature distributions with the 100-row prediction dataset and perform input drift analysis. Use a statistical test and provide a clear interpretation.

### Response / Usage

ChatGPT helped create:

```text
drift_analysis.py
```

A two-sample Kolmogorov-Smirnov (KS) test was performed independently for all 14 model input features.

A significance level of **0.05** was used.

Result:

```text
Features with detected drift: []
```

Therefore, **no statistically significant input drift was detected in any of the 14 features**.

The results were saved in:

```text
drift_results.csv
```

---

# 3. AI Usage Summary

AI assistance was used as a development and analysis aid during the MLOps implementation.

The assistance covered:

- Understanding the provided ML training pipeline
- SHAP explainability
- Fairness analysis with Fairlearn
- FastAPI development
- Docker configuration
- Kubernetes manifests
- GKE deployment
- Horizontal Pod Autoscaling
- GitHub Actions CI/CD
- Google Cloud authentication configuration
- Prediction generation
- Cloud Logging
- Load-test interpretation
- Input drift analysis
- Debugging and troubleshooting

AI-generated commands and code were **reviewed, executed, and validated by the candidate** in the actual GCP, GKE, Docker, and GitHub environments.

The final implementation was tested against the required OPPE-2 functionality before submission.

---

# 4. Conversation Availability

The AI assistance was provided through an interactive ChatGPT conversation.

A publicly shareable conversation URL was not available for this interaction. Therefore, the prompts and relevant AI-assisted activities have been documented directly in this file.

---

# 5. Declaration

I confirm that AI tools were used as an assistance tool during the implementation of this MLOps project. The generated suggestions, commands, and code were reviewed and executed by me, and the resulting implementation and outputs were validated in the actual project environment.

**Candidate Roll Number:** 21F1004275

**Exam:** MLOps OPPE-2 — May 2026

