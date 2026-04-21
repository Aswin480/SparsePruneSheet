# ─────────────────────────────────────────────────────────────────────────────
# DynamicSparseNet Dockerfile
# Optimized for Production Inference
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

LABEL maintainer="Aswin S"
LABEL project="SparsePruneSheet"

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies (CPU optimized torch to save ~2GB space)
RUN pip3 install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
    torchvision --index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Copy the entire project
COPY . .

# Set PYTHONPATH to include the root directory
ENV PYTHONPATH=/app

# Expose FastAPI port
EXPOSE 8000

# Healthcheck to verify service is up
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
