# Calories Burned Prediction API

## Overview

Production-ready Machine Learning API built with:

- FastAPI
- XGBoost
- MLflow
- Docker
- Pytest

---

## Build Docker Image

```bash
docker build -t calories-api .
```

---

## Run Docker Container

```bash
docker run -p 8000:8000 calories-api
```

---

## Using Docker Compose

```bash
docker compose up --build
```

---

## API Documentation

Open

http://localhost:8000/docs

---

## Endpoints

GET /

GET /health

GET /model-info

GET /monitor

POST /predict

---

## Run Tests

```bash
pytest
```

---

## Technologies

- Python
- FastAPI
- MLflow
- XGBoost
- Docker
- Pytest

## GitHub Actions CI enabled

git add .
git commit -m "Trigger GitHub Actions"
git push