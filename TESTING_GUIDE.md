# 🧪 DynamicSparseNet Testing Guide

This guide provides step-by-step instructions to verify that every component of the DynamicSparseNet framework is working perfectly.

---

## 1. Mathematical Correctness (Unit Tests)
Before running the neural network, verify that the custom "Pruning Gates" allow gradients to flow.

```bash
export PYTHONPATH=$PYTHONPATH:.
./venv/bin/python3 tests/test_gradients.py
```
**Expected Result:** `🎉 ALL GRADIENT TESTS PASSED. The logic is mathematically sound.`

---

## 2. Research Benchmark (Full Sweep)
Test the entire pipeline by running the 7-configuration experiment sweep. This populates your graphs.

```bash
./venv/bin/python3 experiments/run_all.py
```
**Verification:**
- Check for `results/all_results.json`.
- Open `results/accuracy_vs_flops.png` to see the Pareto frontier.

---

## 3. The "Cyber-Obsidian" Dashboard (FastAPI)
Verify the production inference service and the premium user interface.

```bash
# Start server
./venv/bin/python3 -m uvicorn app:app --reload
```
**Testing Steps:**
1. Open **[http://localhost:8000](http://localhost:8000)**.
2. **Model Selection:** Choose `lambda_high` (The most efficient model).
3. **Upload:** Use any image (even a non-CIFAR image).
4. **Observation:** Ensure the **GFLOPs** meter shows a very low number (~0.005) compared to the Baseline (~0.764).

---

## 4. AI Pruning Advisor (Agent)
Verify the agent's reasoning capability for hardware-aware selection.

```bash
./venv/bin/python3 src/agent.py --latency 2.5 --accuracy 88.0
```
**Verification:** The agent should explain *why* it chose a specific model (e.g., `lambda_low`) based on your constraints.

---

## 5. Deployment Readiness (Docker)
Verify that the project can run in any cloud environment.

```bash
docker build -t dynamicsparsenet .
docker run -p 8000:8000 dynamicsparsenet
```
**Verification:** Access the dashboard via the Docker container at `http://localhost:8000`.

---

## 📂 Test Assets
You can use the official CIFAR-10 test set located in `data/` (once downloaded) or search for images of:
- **Plane**, **Car**, **Bird**, **Cat**, **Deer**, **Dog**, **Frog**, **Horse**, **Ship**, **Truck**.

> [!NOTE]
> Since the model is trained on 32x32 images, it performs best when the subject is centered.
