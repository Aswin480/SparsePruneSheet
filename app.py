import os
import time
import io
import json
import torch
import torchvision.transforms as T
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pathlib import Path

from src.model import DynamicSparseNet
from src.evaluate import CIFAR10_CLASSES

app = FastAPI(
    title="SparsePruneSheet Analyst",
    description="Cyber-Obsidian Inference & Sparsity Profiler.",
    version="1.1.0"
)

# Setup Templates
templates = Jinja2Templates(directory="templates")

# ── Model Registry ───────────────────────────────────────────────────────────
models = {}
MODELS_DIR = Path("checkpoints")

def load_all_models():
    """Loads available checkpoints into memory on startup."""
    # Try to load as many as we find in results or checkpoints
    available_runs = ["baseline", "rehab_study", "lambda_low", "lambda_med", "lambda_high"]
    
    device = torch.device("cpu") # Default to CPU for API stability
    
    for run in available_runs:
        ckpt_path = MODELS_DIR / f"{run}_best.pt"
        if ckpt_path.exists():
            print(f"Loading model: {run}...")
            model = DynamicSparseNet()
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            if isinstance(state, dict) and "model_state" in state:
                model.load_state_dict(state["model_state"])
            else:
                model.load_state_dict(state)
            model.eval()
            models[run] = model
    
    if not models:
        print("⚠️ Warning: No models found in 'checkpoints/'. Run training first.")

@app.on_event("startup")
async def startup_event():
    load_all_models()

# ── Image Preprocessing ──────────────────────────────────────────────────────
transform = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serves the premium Cyber-Obsidian Dashboard."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/benchmark")
async def get_benchmark():
    """Serves total experiment data for Chart.js visualization."""
    results_file = Path("results/all_results.json")
    if not results_file.exists():
        return []
    with open(results_file) as f:
        return json.load(f)

@app.post("/predict")
async def predict(model_name: str = "baseline", file: UploadFile = File(...)):
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not loaded.")
    
    # Read image
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    
    # Preprocess
    img_tensor = transform(image).unsqueeze(0)
    
    # Infer
    model = models[model_name]
    t0 = time.time()
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(1)
    latency = (time.time() - t0) * 1000 # ms
    
    # Get efficiency stats from summary file
    efficiency = {"gflops": 0.764, "sparsity": 0.0}
    results_path = Path("results") / model_name / "summary.json"
    if results_path.exists():
        with open(results_path) as f:
            summary = json.load(f)
            efficiency["gflops"] = round(summary.get('gflops', 0.764), 3)
            efficiency["sparsity"] = round(summary.get('sparsity', 0) * 100, 1)

    return {
        "prediction": CIFAR10_CLASSES[pred.item()],
        "confidence": f"{conf.item()*100:.1f}%",
        "latency_ms": f"{latency:.2f}",
        "hardware_specs": {
            "model_architecture": "ResNet-18 (Prunable)",
            "pruning_efficiency": f"{efficiency['sparsity']}%",
            "theoretical_gflops": efficiency["gflops"],
            "device": "CPU (Production Optimized)"
        }
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "loaded_models": list(models.keys()),
        "uptime": time.process_time()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
