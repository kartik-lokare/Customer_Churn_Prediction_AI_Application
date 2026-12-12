<div align="center">

# 📉 Customer Churn Prediction AI Application

### End-to-end Deep Learning project — from data cleaning to a containerized, cloud-deployed web app

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://YOUR-FRONTEND-NAME.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Keras](https://img.shields.io/badge/Keras-ANN-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://github.com/kartik-lokare/Customer_Churn_Prediction_AI_Application/actions/workflows/ci.yml/badge.svg)](https://github.com/kartik-lokare/Customer_Churn_Prediction_AI_Application/actions)

**[🚀 Try the Live App](https://customer-churn-prediction-ai-application-vxcf.onrender.com)**

</div>

---

## 📌 Overview

This project predicts **whether a telecom customer is likely to leave (churn)** from a handful of account details: how long they have been a customer, what they pay, their contract type, internet service and payment method.

It covers the **complete ML lifecycle**, not just model training:

1. **Data cleaning & exploratory analysis** on 7,043 telecom customers
2. **Feature engineering & selection** down to the 6 most useful inputs
3. **Training an Artificial Neural Network (ANN)** with Keras
4. **Serialization** of the model, the scaler and the column order
5. **REST API** built with FastAPI to serve predictions
6. **Interactive web UI** built with Streamlit
7. **Containerization** with Docker & Docker Compose
8. **Automated tests & CI** with pytest and GitHub Actions
9. **Cloud deployment** on Render as two independent services (frontend + backend)

> ⏳ **Note:** The app is hosted on Render's free tier, so the first request after a period of inactivity can take ~30–60 seconds while the services wake up.

---

## ✨ Features

- 🔮 Instant churn probability and risk level through a clean web interface
- 🎯 Only **2 required inputs** (tenure, monthly charges). Every other field has a sensible default
- ⚡ Decoupled **microservice-style architecture** (UI ↔ REST API)
- 🪶 **Lightweight inference:** the API runs the trained network with NumPy, so **TensorFlow is not needed at runtime** (small Docker image, fits the free hosting tier)
- ✅ Request validation with **Pydantic** (bad values are rejected with a clear error)
- 🩺 Health-check endpoint (`GET /`) for monitoring
- 📖 Auto-generated, interactive API docs (Swagger UI at `/docs`)
- 🐳 One-command local setup using Docker Compose
- 🧪 Automated tests and a **GitHub Actions** pipeline (tests + Docker build)
- ☁️ Push to GitHub → Render builds & deploys

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) -->|Browser| F[Streamlit Frontend<br/>:8501]
    F -->|POST /predict<br/>JSON| B[FastAPI Backend<br/>:8000]
    B -->|loads at startup| M[(ANN weights .keras<br/>+ scaler.pkl<br/>+ feature_columns.json)]
    B -->|probability, risk level| F
    F -->|Displays result| U
```

| Service      | Tech                            | Responsibility                                                   |
| ------------ | ------------------------------- | ---------------------------------------------------------------- |
| **Frontend** | Streamlit, Requests             | Collects user input, calls the API, shows the result             |
| **Backend**  | FastAPI, Pydantic, Uvicorn      | Validates input, applies defaults, preprocesses, runs the model  |
| **Model**    | Keras ANN + scikit-learn scaler | `StandardScaler` → Dense(64) → Dense(8) → Dense(1, sigmoid)      |

---

## 🧠 Machine Learning Workflow

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers × 21 columns. Roughly **27% of customers churned**, so the classes are imbalanced.

### 1. Data Cleaning
- Converted `TotalCharges` to numeric (blank values for brand-new customers set to 0)
- Dropped the `customerID` column
- Encoded the target `Churn` as 1 (Yes) / 0 (No)

### 2. Feature Engineering
- **One-hot encoding** for the categorical features (`drop_first=True`)
- **Standard scaling** of the numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`)
- The scaler is fitted on the **training split only**, so no information leaks from the test set

### 3. Feature Selection
- Correlation analysis against the target
- Random Forest feature importances

**Final model inputs (6 features → 10 model columns):**

| Feature           | Type        | Description                                      | Default                  |
| ----------------- | ----------- | ------------------------------------------------ | ------------------------ |
| `tenure` ⭐        | number      | Months the customer has been with the company    | **required**             |
| `MonthlyCharges` ⭐ | number      | Current monthly bill ($)                         | **required**             |
| `TotalCharges`    | number      | Total billed so far ($)                          | `tenure × MonthlyCharges` |
| `Contract`        | categorical | Month-to-month / One year / Two year             | Month-to-month           |
| `InternetService` | categorical | DSL / Fiber optic / No                           | Fiber optic              |
| `PaymentMethod`   | categorical | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) | Electronic check |

The three categorical features expand into 7 one-hot columns, which together with the 3 numeric ones give the 10 inputs of the network.

### 4. Model

An **Artificial Neural Network** built with Keras:

```
Input (10) → Dense(64, ReLU) → Dense(8, ReLU) → Dense(1, Sigmoid)
```

Optimizer: Adam · Loss: binary cross-entropy · 80% / 20% stratified train/test split (`random_state=42`)

### 5. Final Performance

| Metric                    | Value                          |
| ------------------------- | ------------------------------ |
| **Test accuracy**         | ~79%                           |
| **Churn recall**          | ~51%                           |
| Train / Test split        | 80% / 20% (stratified)         |

> 💡 About 73% of the customers do **not** churn, so a model that always answers "No churn" would already score ~73% accuracy. That is why the **churn recall** matters: at the default 0.5 threshold the model finds about half of the customers who actually leave. Lowering the decision threshold finds more of them at the cost of more false alarms (see [Future Improvements](#-future-improvements)). The app is meant as a **retention-targeting aid**, not a guarantee.

### 6. How a prediction is made

1. The API fills in the default values for any optional field that was left out
2. The categorical choices are turned into one-hot columns (in the exact training order)
3. The three numeric values are scaled with the saved `StandardScaler`
4. The network outputs a churn **probability**:
   - `≥ 0.5` → **Churn**
   - Risk level: `< 30%` Low · `30–60%` Medium · `≥ 60%` High

---

## 🛠️ Tech Stack

| Category        | Tools                                                  |
| --------------- | ------------------------------------------------------ |
| **Language**    | Python 3.11                                            |
| **Data & ML**   | Pandas, NumPy, scikit-learn, Keras / TensorFlow (training), Matplotlib, Seaborn |
| **Backend**     | FastAPI, Uvicorn, Pydantic, h5py                       |
| **Frontend**    | Streamlit                                              |
| **Testing/CI**  | pytest, GitHub Actions                                 |
| **DevOps**      | Docker, Docker Compose, Git & GitHub                   |
| **Cloud**       | Render                                                 |

---

## 📂 Project Structure

```
customer-churn-prediction/
│
├── backend/
│   ├── main.py                       # FastAPI application (NumPy inference)
│   ├── main_keras.py                 # Alternative version using load_model()/predict()
│   ├── test_api.py                   # pytest tests for the API
│   ├── customer_churn_model.keras    # Trained ANN
│   ├── scaler.pkl                    # Fitted StandardScaler
│   ├── feature_columns.json          # Column order used in training
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── app.py                        # Streamlit UI
│   ├── requirements.txt
│   └── Dockerfile
│
├── notebooks/
│   ├── EDA_customer_churn_ANN.ipynb              # Exploratory data analysis
│   └── ANN__Customer_Churn_Predection.ipynb      # Preprocessing & model training
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv      # Source dataset
│
├── .github/workflows/ci.yml          # Tests + Docker build on every push
├── docker-compose.yml                # Run both services locally
├── render.yaml                       # Render Blueprint (deploys both services)
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Option 1 — Docker Compose (recommended)

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/) & Docker Compose

```bash
# 1. Clone the repository
git clone https://github.com/kartik-lokare/REPO_NAME.git
cd REPO_NAME

# 2. Build and start both services
docker compose up --build
```

| Service        | URL                          |
| -------------- | ---------------------------- |
| Streamlit app  | http://localhost:8501        |
| API            | http://localhost:8000        |
| API docs       | http://localhost:8000/docs   |

Stop everything with `docker compose down`.

### Option 2 — Run without Docker

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

```bash
# Frontend (in a new terminal)
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The frontend reads the API address from the `API_URL` environment variable (default: `http://127.0.0.1:8000` when run locally).

### Run the tests

```bash
cd backend
pip install pytest httpx
pytest -q
```

---

## 🔌 API Reference

### `GET /`
Checks that the service is up and the model is loaded.

```json
{ "status": "ok", "model_loaded": true, "backend": "numpy" }
```

### `POST /predict`
Returns the churn prediction. Only `tenure` and `MonthlyCharges` are required.

**Minimal request body**

```json
{
  "tenure": 2,
  "MonthlyCharges": 85.0
}
```

**Full request body**

```json
{
  "tenure": 24,
  "MonthlyCharges": 70.5,
  "TotalCharges": 1692.0,
  "Contract": "One year",
  "InternetService": "DSL",
  "PaymentMethod": "Credit card (automatic)"
}
```

| Field             | Allowed values                                                                  |
| ----------------- | ------------------------------------------------------------------------------- |
| `tenure`          | integer, 0 – 120                                                                |
| `MonthlyCharges`  | number ≥ 0                                                                      |
| `TotalCharges`    | number ≥ 0 (optional; default `tenure × MonthlyCharges`)                        |
| `Contract`        | `Month-to-month`, `One year`, `Two year`                                        |
| `InternetService` | `DSL`, `Fiber optic`, `No`                                                      |
| `PaymentMethod`   | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |

**Response** (illustrative values)

```json
{
  "churn_probability": 0.827,
  "prediction": "Churn",
  "risk_level": "High",
  "inputs_used": {
    "tenure": 2,
    "MonthlyCharges": 85.0,
    "TotalCharges": 170.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check"
  }
}
```

**cURL example**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 2, "MonthlyCharges": 85.0}'
```

Invalid input (a missing required field, a negative tenure, an unknown contract type) is rejected with HTTP `422`.

> Interactive documentation is available at `/docs` (Swagger UI) when the API is running.

---

## 🧪 Testing & CI

Every push and pull request runs the **GitHub Actions** workflow (`.github/workflows/ci.yml`):

| Job                | What it does                                                       |
| ------------------ | ------------------------------------------------------------------ |
| **Backend tests**  | Starts the API and runs the `pytest` suite against the real model  |
| **Frontend check** | Installs the dependencies and verifies that `app.py` compiles      |
| **Docker build**   | Validates `docker-compose.yml` and builds both images              |

The tests check the health endpoint, a prediction with only the required fields (including that defaults are applied), that a long-term customer scores a lower churn risk than a brand-new one, and that invalid input is rejected.

---

## ☁️ Deployment (Render)

The project is deployed as **two separate Docker web services** on [Render](https://render.com), both built directly from this GitHub repository (the included `render.yaml` Blueprint describes both):

| Service      | Root Directory | Runtime | Key Environment Variable                 |
| ------------ | -------------- | ------- | ---------------------------------------- |
| **Backend**  | `backend`      | Docker  | `PORT` (provided by Render)              |
| **Frontend** | `frontend`     | Docker  | `API_URL` = public URL of the backend    |

Every `git push` to the main branch triggers an automatic rebuild and redeploy.

🔗 **Live app:** (https://customer-churn-prediction-ai-application-vxcf.onrender.com)

---

## 📸 Screenshots

<p align="center">
  <img src="screenshots/app-home.png" width="45%" alt="Home page">
  <img src="screenshots/app-prediction.png" width="45%" alt="Prediction result">
</p>

---

## 🔮 Future Improvements

- [ ] Improve churn **recall**: tune the decision threshold, use class weights, or try resampling (SMOTE)
- [ ] Compare against other models (Logistic Regression, Random Forest, XGBoost) and report precision / recall / ROC-AUC
- [ ] Add more input features (tech support, online security, senior citizen, …) and measure the gain
- [ ] Explain each prediction with SHAP values in the UI
- [ ] Calibrate the probabilities so the risk levels match real churn rates
- [ ] Experiment tracking & model versioning with MLflow
- [ ] Model monitoring and data-drift detection

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome! Feel free to open an [issue](../../issues) or submit a pull request.

---

## 👤 Author

**Kartik Lokare**

- 💼 LinkedIn: [linkedin.com/in/kartik-lokare](https://www.linkedin.com/in/kartik-lokare)
- 🐙 GitHub: [@kartik-lokare](https://github.com/kartik-lokare)
- 📧 Email: kartiklokare8@gmail.com

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
