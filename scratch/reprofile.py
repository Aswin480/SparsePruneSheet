"""
reprofile.py
─────────────────────────────────────────────────────────────────────────────
Updates existing experiment results with GFLOPs and Latency metrics.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import torch
from pathlib import Path
from src.model import DynamicSparseNet
from src.profile import ModelProfiler
from src.visualize import plot_accuracy_vs_flops, plot_pareto_frontier

def reprofile():
    results_root = Path("results")
    checkpoint_dir = Path("checkpoints")
    
    # 7 standard experiments
    run_names = [
        "baseline", "lambda_low", "lambda_med", "lambda_high",
        "annealed_low", "annealed_med", "annealed_high"
    ]
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    all_summaries = []

    for name in run_names:
        summary_path = results_root / name / "summary.json"
        checkpoint_path = checkpoint_dir / f"{name}_best.pt"
        
        if not summary_path.exists():
            print(f"Skipping {name}: no summary found")
            continue
            
        print(f"Processing {name}...")
        
        with open(summary_path) as f:
            summary = json.load(f)
        
        # Ensure 'name' exists in summary for compare_runs
        if "name" not in summary:
            summary["name"] = summary.get("run_name", name)
            
        # Load model to get current gating state for FLOP counting
        model = DynamicSparseNet()
        if checkpoint_path.exists():
            try:
                state = torch.load(checkpoint_path, map_location=device, weights_only=True)
                # Handle the dictionary-style checkpoints
                if isinstance(state, dict) and "model_state" in state:
                    model.load_state_dict(state["model_state"])
                else:
                    model.load_state_dict(state)
            except Exception as e:
                print(f"  Warning: could not load checkpoint for {name}: {e}")
        
        model.to(device)
        model.eval()
        
        # Profile
        profiler = ModelProfiler(model)
        flops_data = profiler.count_flops()
        latency_data = profiler.measure_latency()
        
        # Update summary
        summary["gflops"] = flops_data["gflops_sparse"]
        summary["latency_ms"] = latency_data["latency_ms"]
        
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
            
        all_summaries.append(summary)

    # Update aggregated results
    with open(results_root / "all_results.json", "w") as f:
        json.dump(all_summaries, f, indent=2, default=str)
        
    # Regenerate summary plots
    print("Regenerating summary plots...")
    plot_pareto_frontier(all_summaries, results_root)
    plot_accuracy_vs_flops(all_summaries, results_root)
    
    # Update results table
    print("Updating results table...")
    from src.evaluate import compare_runs
    markdown_table = compare_runs(all_summaries)
    with open(results_root / "results_table.md", "w") as f:
        f.write("# DynamicSparseNet Experiment Results\n\n")
        f.write(markdown_table)
    print("Done!")

if __name__ == "__main__":
    reprofile()
