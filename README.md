# 🧠 SparsePruneSheet: The Neural Efficiency Engine

**SparsePruneSheet** is a state-of-the-art self-healing neural framework designed for high-performance Edge AI. It implements dynamic, learnable pruning gates that allow for up to **152x complexity reduction** while maintaining (and often improving) baseline accuracy.

---

## ⚡ The Efficiency Frontier
SparsePruneSheet isn't just about small models; it's about *intelligent* models. Using **Temperature-Annealed Binary Gates**, the network learns which neurons are critical and which are noise during the training process itself.

| Metric | Dense Baseline | Sparse Optimized | Improvement |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 89.43% | **89.51%** | +0.08% |
| **GFLOPs** | 0.764 | **0.005** | **152x Reduction** |
| **Sparsity** | 0.0% | **99.3%** | Ultra Lean |

---

## 🔬 Research Results & Benchmarks

Deep Learning shouldn't be a "Black Box." SparsePruneSheet provides a full suite of visual diagnostics to track exactly how the network evolves from dense to sparse.

### 1. Macro Analysis: The Pareto Frontier
![Accuracy vs Efficiency](assets/accuracy_vs_flops.png)
**Verification**: Our most critical benchmark. It demonstrates that the theoretical complexity can be reduced by **99.3%** while actually *improving* accuracy. This is the **Regularization Effect of Pruning**—removing noise allows the network to generalize better on unseen data.

### 2. Efficiency Mapping
![Pareto Frontier](assets/pareto_frontier.png)
**Deployment Strategy**: This chart identifies the "sweet spot" for hardware deployment. It maps the ROI (Return on Investment) for memory savings vs. performance, allowing developers to choose a configuration that fits specific hardware constraints like 1ms latency budgets.

### 3. Dynamic Evolution: Gate Hardening
![Gate Evolution](assets/baseline_gate_evolution.gif)
**Mechanism**: This animation captures our **$\tau$-Temperature Annealing** in action. Gates transition from uncertain probabilities to confident binary decisions (0 or 1), ensuring that at inference time, weights are either fully active or mathematically zero.

### 4. Self-Healing: The Resurrection Rate
![Rehabilitation](assets/rehab_study_rehabilitation.png)
**Robustness**: We track the "Self-Healing" logic which rescues pruned neurons that are potentially useful. This "Rehabilitation" process prevents the network from losing critical informational paths early in training, resulting in a significantly more robust final model.

### 5. Architectural Sensitivity Heatmap
![Sensitivity](assets/rehab_study_sensitivity_heatmap.png)
**Intelligence**: This heatmap identifies the **Pruning Pressure** across different ResNet-18 layers. It reveals which structural components are critical for accuracy (Dense blocks) and which are redundant (candidate blocks for extreme pruning).

---

## 🖥️ NeuralCommand Management Console
Everything is wrapped in a **Professional AI Management Console** for real-time inference and model profiling.

### Key Features:
*   **Real-time Inference Lab**: High-speed scanning and classification using prunable ResNet-18 pipelines.
*   **Sparsity Telemetry**: Professional tracking of GFLOPs, latency, and pruning efficiency.
*   **Dynamic Visuals**: Live charts and system logs for end-to-end transparency.

---

## 🚀 Getting Started

### 1. Prerequisites
*   Python 3.10+
*   PyTorch 2.0+
*   FastAPI & Uvicorn

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/Aswin480/SparsePruneSheet.git
cd SparsePruneSheet

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Dashboard
```bash
python app.py
```
Visit `http://localhost:8000` in your browser.

---

## 📄 License
MIT License. Developed for advanced neural architecture research by **Aswin S**.
