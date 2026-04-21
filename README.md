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

## 🖥️ NeuralCommand Management Console
We have completely overhauled the project UI into the **NeuralCommand Console**, a premium management dashboard for real-time inference and model profiling.

### Key Features:
*   **Real-time Inference Lab**: Upload and analyze images via the prunable ResNet-18 pipeline.
*   **Sparsity Telemetry**: Live tracking of GFLOPs, latency, and pruning efficiency.
*   **Pareto Frontier Visualization**: Interactive mapping of the Accuracy vs. Complexity trade-off.
*   **Self-Healing Diagnostics**: Monitor the "neuron resurrection" rates in real-time.

---

## 🚀 Getting Started

### 1. Prerequisites
*   Python 3.10+
*   PyTorch 2.0+
*   FastAPI & Uvicorn

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/Aswin/SparsePruneSheet.git
cd SparsePruneSheet

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Dashboard
Launch the NeuralCommand Console to begin real-time analysis:
```bash
python app.py
```
Visit `http://localhost:8000` in your browser.

### 4. Training (Optional)
To train your own prunable checkpoints:
```bash
python main.py --config config.yaml
```

---

## 🛠️ Project Architecture

```mermaid
graph TD
    A[Input Stream] --> B[Prunable Convolutional Layers]
    B --> C[Alpha-Pruning Gates]
    C --> D[Adaptive Global Average Pooling]
    D --> E[Prunable Linear Classifier]
    E --> F[Intelligence Output]
    
    subgraph "Sparsity Controller"
    G[Regularization Loss] --> C
    H[Temperature Annealing] --> C
    end
```

---

## 🤖 AI Pruning Advisor
The project includes an intelligent agent (`src/agent.py`) that helps you select the best model based on your hardware constraints.

**Example Query:**
*"Select a model with <1ms latency and >85% accuracy."*

```bash
python src/agent.py --latency 1.0 --accuracy 85.0
```

---

## 📄 License
MIT License. Developed for advanced neural architecture research by Aswin S.
