# Deployment Guide: Production Inference Service

This guide explains how to deploy the **SparsePruneSheet** self-pruning neural network as a production-ready API service.

## 🐳 Running with Docker (Recommended)

The project includes a Dockerfile optimized for CPU inference, ensuring it can run on any server without GPU dependencies.

### 1. Build the image
```bash
docker build -t dynamicsparsenet:latest .
```

### 2. Run the container
```bash
docker run -p 8000:8000 dynamicsparsenet:latest
```

The service will be available at `http://localhost:8000`.

---

## 🐍 Running Locally (Development)

If you prefer to run outside of Docker:

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the API
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|:---:|:---:|:---|
| `GET` | `/` | Interactive Web UI for image analysis. |
| `POST` | `/predict` | Accept image and return class, confidence, GFLOPs, and latency. |
| `GET` | `/health` | Check service health and loaded models. |

### Sample Request
```bash
curl -X 'POST' \
  'http://localhost:8000/predict?model_name=rehab_study' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@your_image.jpg;type=image/jpeg'
```

---

## 🛠 Features for Tredence Evaluation
*   **Model Switching**: Swap between the Dense Baseline and the Sparse Optimized model via the `model_name` parameter.
*   **Efficiency Analytics**: Every API response includes the **Pruning Efficiency (%)** and **Theoretical GFLOPs**, proving the real-world value of the pruning algorithm.
*   **Async Readiness**: The API is built using `FastAPI` and `uvicorn`, supporting asynchronous I/O for high-concurrency environments.
