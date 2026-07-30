<div align="center">

<img src="https://img.shields.io/badge/NexusDetect-AI%20Fraud%20Detection-00D4FF?style=for-the-badge&logo=shield&logoColor=white" alt="NexusDetect"/>

# 🛡️ NexusDetect
### Zero-Touch AI-Powered Financial Fraud Detection Pipeline

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gradio](https://img.shields.io/badge/Gradio-Elite%20UI-FF7C00?style=flat-square&logo=gradio&logoColor=white)](https://gradio.app)
[![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-9ACD32?style=flat-square)](https://lightgbm.readthedocs.io)
[![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-FF6600?style=flat-square)](https://catboost.ai)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

*An end-to-end MLOps pipeline that automatically trains, evaluates, registers, and serves a real-time fraud detection model — zero manual intervention required.*

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [API Docs](#-api-reference) • [UI Preview](#-ui-preview)

</div>

---

## 📌 Overview

**NexusDetect** is a production-grade, end-to-end **Zero-Touch MLOps pipeline** built for real-time financial fraud detection. The system automatically handles class imbalance using SMOTE, trains and compares multiple ML models, registers the champion model to MLflow Model Registry, and serves predictions through a FastAPI backend with an elite cybersecurity-themed Gradio dashboard.

Built as part of a university Final Year Project at **UET Lahore, RCET Campus** — demonstrating real-world MLOps practices in a financial intelligence context.

---

## ✨ Features

- 🤖 **Zero-Touch Training** — fully automated model selection, no human intervention needed
- ⚖️ **SMOTE Balancing** — handles extreme class imbalance (400 fraud vs 7600 normal) with zero data leakage
- 🏆 **Champion Selection** — programmatically compares LightGBM vs CatBoost and registers the winner
- 📦 **MLflow Integration** — full experiment tracking, metric logging, and model registry
- ⚡ **FastAPI Backend** — production-ready REST API with Pydantic validation and middleware logging
- 🛡️ **Elite Cybersecurity UI** — Gradio dashboard with radar animations, SVG arc gauge, and threat badges
- 🔄 **Environment-Driven Config** — no hardcoded URLs or constants anywhere

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     NexusDetect Pipeline                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Raw CSV Data                                              │
│       │                                                     │
│       ▼                                                     │
│   Stratified Split (80/20)                                  │
│       │                                                     │
│       ▼                                                     │
│   SMOTE (Train only — zero leakage)                         │
│       │                                                     │
│       ├──────────────┬──────────────┐                       │
│       ▼              ▼              ▼                       │
│   LightGBM       CatBoost     RandomForest*                 │
│       │              │                                      │
│       └──────┬───────┘                                      │
│              ▼                                              │
│      Champion Selection (ROC-AUC)                           │
│              │                                              │
│              ▼                                              │
│      MLflow Model Registry                                  │
│         [Production]                                        │
│              │                                              │
│              ▼                                              │
│      FastAPI  ←──────  Gradio UI                           │
│      /predict            (Port 7860)                        │
│      (Port 8000)                                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
* RandomForest used as fallback if CatBoost not installed
```

---

## 📁 Project Structure

```
NexusDetect/
├── config.py                  # Centralized config — single source of truth
├── src/
│   ├── train.py               # Full training pipeline (SMOTE → Train → Register)
│   └── generate_dummy_data.py # Synthetic fraud dataset generator
├── api/
│   └── main.py                # FastAPI inference server
├── frontend/
│   └── app.py                 # Gradio cybersecurity dashboard
├── data/
│   └── raw/
│       └── fraud_data.csv     # Raw dataset (generated)
├── mlflow.db                  # MLflow SQLite backend (auto-created)
├── pipeline.log               # Structured log output (auto-created)
├── requirements.txt           # All dependencies
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| ML Models | LightGBM, CatBoost, Scikit-learn |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Experiment Tracking | MLflow (SQLite backend) |
| API Server | FastAPI + Uvicorn |
| Frontend | Gradio 4.x |
| Data Processing | Pandas, NumPy |
| Validation | Pydantic v2 |
| Logging | Python logging (structured) |

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/MuhammadAliShan77/NexusDetect.git
cd NexusDetect
```

### 2. Create virtual environment

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\activate.bat

# Linux/Mac
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate dataset

```bash
python src/generate_dummy_data.py
```

### 5. Run Training Pipeline (once)

```bash
python src/train.py
```

### 6. Start FastAPI Backend

```bash
# Open new terminal
python api/main.py
```

### 7. Launch Gradio Dashboard

```bash
# Open new terminal
python frontend/app.py
```

### 8. Open in browser

```
Gradio UI  →  http://127.0.0.1:7860
API Docs   →  http://127.0.0.1:8000/docs
```

---

## 📡 API Reference

### `GET /health`
Returns API and model status.

```json
{
  "status": "online",
  "model_status": "loaded",
  "loaded_model_uri": "models:/Fraud_Detector@Production"
}
```

### `POST /predict`
Scores a transaction for fraud risk.

**Request:**
```json
{
  "amount": 1850.00,
  "location_distance": 480.5,
  "time_of_day": 3.2,
  "user_age": 29,
  "device_trust_score": 0.08,
  "transaction_velocity": 9
}
```

**Response:**
```json
{
  "is_fraud": 1,
  "fraud_probability": 0.9823,
  "status": "FRAUD DETECTED",
  "risk_level": "HIGH",
  "model_source": "models:/Fraud_Detector@Production"
}
```

---

## 🖥️ UI Preview

The Gradio dashboard features an elite **"Threat Operations Console"** design:

- 🎯 **Radar pulse animation** on header
- 📊 **SVG semicircle arc gauge** for fraud probability
- 🔴🟡🟢 **Animated threat badges** — breathing glow animations per risk level
- 📋 **2×2 metric tiles** — Risk Level, Classification, Decision, Model
- 🖥️ **Scanline texture** for terminal authenticity
- 🌙 **Obsidian dark theme** with cyan accent system

---

## 🧠 ML Pipeline Details

### Class Imbalance Handling
- Dataset: **7,600 normal** vs **400 fraud** transactions (19:1 ratio)
- SMOTE applied **only on training fold** — test set remains real-world distribution
- `k_neighbors` auto-clamped to prevent errors on small minority classes

### Model Selection
- Both LightGBM and CatBoost trained on SMOTE-resampled data
- Champion selected by **ROC-AUC** (more robust than F1 on imbalanced data)
- Winner auto-registered to MLflow Model Registry with `Production` alias

### Anti-Leakage Measures
- Train/test split **before** SMOTE
- SMOTE `fit_resample` called **only on X_train**
- Test set never touched during preprocessing

---

## 👨‍💻 Author

**Muhammad Ali Shan**
BS Computer Science — UET Lahore, RCET Campus, Gujranwala
Session 2023–2027

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">
Built with ❤️ for InoTech Solutions (Pvt) Ltd Internship
</div>
