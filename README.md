# CTR Distributed Training – Fairness-Aware Click-Through Rate Prediction

## Project Overview
This repository implements a **Click-Through Rate (CTR) prediction model infrastructure** using PyTorch, with a focus on **fairness in advertising**.  
The system predicts the probability that a user will click on a given job advertisement, based on **anonymized** user, product, and context features from the [Criteo Fairness in Job Ads Dataset](https://www.kaggle.com/datasets/borhanitrash/fairness-in-job-ads-dataset).

Even though this project currently uses anonymized data for fairness research, **the same pipeline can be used with non-anonymized datasets** — for example, recruiter-owned data containing real user attributes and job details — to build production-grade CTR models for targeted recommendations and ad placements.

CTR prediction plays a vital role in:
- Online advertising optimization
- Personalized recommendation systems
- Audience targeting for higher ROI
- Fairness-aware ranking to reduce bias in ad delivery

---

## Repository Structure

```bash

CTR Distributed Training/
├── Data/
│ └── fairjob.csv/
│ ├── criteo_fairness_dataset_2024-01-01_2024-05-20.csv # Raw dataset (NOT tracked)
│ └── README.md # Dataset description & license
│
├── Model/
│ ├── ctr_model.py # PyTorch Wide & Deep CTR model architecture
│ └── pycache/ # Python bytecode (ignored)
│
├── Scripts/
│ ├── preprocess.py # Clean/encode/scale/split; exports encoders & scaler
│ ├── train.py # Training loop; saves best_model.pt + artifacts.pkl
│ ├── app.py # FastAPI service: POST /predict, GET /health
│ └── pycache/ # Python bytecode (ignored)
│
│
├── artifacts.pkl # Encoders + scaler + column lists (NOT tracked)
├── best_model.pt # Trained weights (NOT tracked)
└── README.md
```
---

## Dataset Description
**Source:** [Kaggle – Criteo Fairness in Job Ads Dataset](https://www.kaggle.com/datasets/borhanitrash/fairness-in-job-ads-dataset)  
**Size:** ~1,072,226 rows, 55 columns  
**Purpose:** Train CTR models and measure fairness across demographic groups.

### Main Feature Groups
- **User categorical features:** `cat0`–`cat5` *(anonymized user attributes)*
- **Product categorical features:** `cat6`–`cat12` *(anonymized job/product attributes)*
- **User numerical features:** `num13`–`num47` *(anonymized behavioral/context signals)*
- **Labels & context:**
  - `click` – binary target (1 = clicked, 0 = not clicked)
  - `protected_attribute` – gender proxy (0 = female, 1 = male)
  - `senior` – job seniority indicator
  - `rank` – display position in an impression
  - `displayrandom` – whether positions were randomized

---
## Git ignore policy

We keep the repo lightweight and reproducible by excluding large/generated files:

- **Data/**
  - `Data/**` (except dataset README) – large raw/processed data should not live in git history.
  - Rationale: size, licensing, and reproducibility (fetch from source instead).

- **Model artifacts**
  - `*.pt`, `*.pth`, `*.pkl`, `artifacts.pkl` – trained weights and fitted encoders/scalers.
  - Rationale: binary blobs; rebuildable; use releases/LFS/artifact storage instead.

- **Python caches**
  - `__pycache__/`, `*.pyc`, `*.pyo`, `*.pyd`
  - Rationale: generated locally by the interpreter.

- **Env/IDE files**
  - `.venv/`, `venv/`, `env/`, `*.env`, `.vscode/`, `.idea/`, `.DS_Store`
  - Rationale: local-only configuration, secrets, OS cruft.

---

##  Current Components

### **1. Data Preprocessing** – `Scripts/preprocess.py`
- Reads the raw CSV dataset.
- Filters `displayrandom == 1` to reduce positional bias.
- Encodes categorical features with `LabelEncoder`.
- Scales numerical features with `StandardScaler`.
- Splits into Train (80%), Validation (10%), Test (10%).
- Returns PyTorch `Dataset` objects plus fitted encoders/scaler.

### **2. Model Definition** – `Model/ctr_model.py`
- Implements a **Wide & Deep** neural network architecture:
  - **Embedding layers** for categorical features.
  - **Fully connected layers** for combined embeddings + numerical features.
  - Sigmoid output for CTR probability.
- Configurable embedding sizes based on category cardinality.

### **3. Training** – `Scripts/train.py`
- Loads preprocessed data.
- Initializes the model and optimizer.
- Uses **Binary Cross-Entropy Loss** for training.
- Tracks Validation Loss, saves `best_model.pt` checkpoint when improved.
- Saves `artifacts.pkl` with encoders/scaler/column names for inference.

### **4. API Deployment** – `Scripts/app.py`
- Loads `best_model.pt` and preprocessing artifacts (`artifacts.pkl`).
- Provides a **FastAPI** REST endpoint:
  - `POST /predict` → returns `{"ctr": <probability>}`
  - `GET /health` → service health check
- Can be served locally:
```bash
py -3.13 -m uvicorn Scripts.app:app --reload --port 8000
