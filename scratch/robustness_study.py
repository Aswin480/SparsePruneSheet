"""
robustness_study.py
─────────────────────────────────────────────────────────────────────────────
Evaluates the robustness of existing checkpoints to inference noise.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import torch
from pathlib import Path
from src.model import DynamicSparseNet
from src.evaluate import evaluate_robustness
from src.visualize import plot_robustness_curve
from src.data import get_cifar10_loaders

def run_study():
    results_root = Path("results")
    checkpoint_dir = Path("checkpoints")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Load test data
    _, _, test_loader = get_cifar10_loaders(data_dir="./data", batch_size=128)
    
    # We'll test 'baseline' and 'lambda_high'
    runs = ["baseline", "lambda_high"]
    
    for name in runs:
        summary_path = results_root / name / "summary.json"
        checkpoint_path = checkpoint_dir / f"{name}_best.pt"
        
        if not summary_path.exists():
            print(f"Skipping {name}: no summary found")
            continue
            
        print(f"Evaluating Robustness for {name}...")
        
        model = DynamicSparseNet()
        if checkpoint_path.exists():
            try:
                state = torch.load(checkpoint_path, map_location=device, weights_only=True)
                if isinstance(state, dict) and "model_state" in state:
                    model.load_state_dict(state["model_state"])
                else:
                    model.load_state_dict(state)
            except Exception as e:
                print(f"  Warning: could not load checkpoint for {name}: {e}")
        
        model.to(device)
        model.eval()
        
        # Test Robustness
        robust_stats = evaluate_robustness(model, test_loader, device)
        
        # Update summary
        with open(summary_path) as f:
            summary = json.load(f)
        summary["robustness"] = robust_stats
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
            
        # Plot
        plot_robustness_curve(robust_stats, name, results_root / name)
        print(f"  Done {name}")

if __name__ == "__main__":
    run_study()
