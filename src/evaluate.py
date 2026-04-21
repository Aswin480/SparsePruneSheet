"""
evaluate.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Evaluation and Analysis Utilities

Functions
─────────
  evaluate_model       – full test accuracy + per-class accuracy
  compute_sparsity     – detailed sparsity breakdown
  resurrection_analysis– finds gates that "came back" after near-death
  compare_runs         – tabular summary across multiple experiment runs
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from typing import Optional

from .layers import PrunableLinear, PrunableConv2d
from .profile import ModelProfiler


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog",      "frog",       "horse","ship","truck",
]


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> dict:
    """
    Returns:
      - overall accuracy
      - per-class accuracy
      - confidence stats
    """
    model.eval()
    class_correct = torch.zeros(num_classes)
    class_total   = torch.zeros(num_classes)
    all_confs      = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits   = model(images)
        probs    = torch.softmax(logits, dim=1)
        preds    = logits.argmax(1)
        confs, _ = probs.max(1)

        all_confs.extend(confs.cpu().tolist())

        for c in range(num_classes):
            mask = labels == c
            class_correct[c] += (preds[mask] == labels[mask]).sum().item()
            class_total[c]   += mask.sum().item()

    per_class = {
        CIFAR10_CLASSES[i]: (
            class_correct[i] / class_total[i] * 100
            if class_total[i] > 0 else 0.0
        )
        for i in range(num_classes)
    }
    overall = class_correct.sum() / class_total.sum() * 100

    # Performance profiling
    profiler = ModelProfiler(model)
    perf_stats = profiler.count_flops()
    latency_stats = profiler.measure_latency()

    return {
        "overall_accuracy": overall.item(),
        "per_class_accuracy": per_class,
        "mean_confidence": float(np.mean(all_confs)),
        "std_confidence": float(np.std(all_confs)),
        "gflops": perf_stats["gflops_sparse"],
        "latency_ms": latency_stats["latency_ms"]
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sparsity analysis
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_sparsity(model: nn.Module, threshold: float = 1e-2) -> dict:
    """
    Detailed gate analysis per layer.

    Returns
    -------
    {
      layer_name: {
        type, n_gates, n_pruned, sparsity_pct, mean_gate, std_gate, min_gate
      },
      ...
      "_summary": { overall, conv, linear }
    }
    """
    results = {}

    for name, m in model.named_modules():
        if not isinstance(m, (PrunableConv2d, PrunableLinear)):
            continue

        g = m.gates()
        n_gates  = g.numel()
        n_pruned = (g < threshold).sum().item()

        results[name] = {
            "type":         "conv"   if isinstance(m, PrunableConv2d) else "linear",
            "n_gates":      n_gates,
            "n_pruned":     int(n_pruned),
            "sparsity_pct": n_pruned / n_gates * 100,
            "mean_gate":    g.mean().item(),
            "std_gate":     g.std().item(),
            "min_gate":     g.min().item(),
            "max_gate":     g.max().item(),
        }

    # Summary
    conv_rows   = [v for v in results.values() if v["type"] == "conv"]
    linear_rows = [v for v in results.values() if v["type"] == "linear"]

    def _weighted(rows):
        total = sum(r["n_gates"] for r in rows)
        if total == 0:
            return 0.0
        return sum(r["n_pruned"] for r in rows) / total * 100

    total_gates  = sum(v["n_gates"]  for v in results.values())
    total_pruned = sum(v["n_pruned"] for v in results.values())

    results["_summary"] = {
        "overall":        total_pruned / total_gates * 100 if total_gates else 0,
        "conv_sparsity":  _weighted(conv_rows),
        "linear_sparsity":_weighted(linear_rows),
        "total_gates":    total_gates,
        "total_pruned":   int(total_pruned),
    }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Resurrection analysis (novel research contribution)
# ─────────────────────────────────────────────────────────────────────────────

def resurrection_analysis(
    gate_snapshots: list,           # list of (epoch, flat_gates_tensor)
    near_zero_threshold: float = 0.05,
    recovery_threshold:  float = 0.3,
) -> dict:
    """
    Identifies "resurrected" gates:
    gates that went below near_zero_threshold at some epoch but later
    recovered above recovery_threshold.

    This is a novel analysis not typically seen in pruning papers.
    It reveals which parts of the network are most "uncertain" about
    their importance during different phases of training.

    Parameters
    ----------
    gate_snapshots      : list of (epoch, tensor)
    near_zero_threshold : gate considered "dead" below this
    recovery_threshold  : gate considered "recovered" above this

    Returns
    -------
    {
      "total_gates": int,
      "ever_dead": int,
      "resurrected": int,
      "resurrection_rate": float,
      "resurrection_epochs": list of (gate_idx, death_epoch, revival_epoch)
    }
    """
    if len(gate_snapshots) < 2:
        return {
            "resurrection_rate": 0.0,
            "resurrected": 0,
            "ever_dead": 0,
            "total_gates": 0,
            "resurrection_events": []
        }

    epochs_list  = [s[0] for s in gate_snapshots]
    gates_matrix = torch.stack([s[1] for s in gate_snapshots])  # (T, N)
    T, N         = gates_matrix.shape

    ever_dead   = torch.zeros(N, dtype=torch.bool)
    resurrected = torch.zeros(N, dtype=torch.bool)
    resurrect_info = []

    for t in range(T):
        current_dead = gates_matrix[t] < near_zero_threshold

        # Check if previously dead gates have recovered
        was_dead_and_not_resurrected = ever_dead & ~resurrected
        now_recovered = gates_matrix[t] > recovery_threshold

        newly_resurrected = was_dead_and_not_resurrected & now_recovered
        if newly_resurrected.any():
            for idx in newly_resurrected.nonzero(as_tuple=True)[0].tolist():
                # find death epoch
                death_t = None
                for td in range(t):
                    if gates_matrix[td, idx] < near_zero_threshold:
                        death_t = epochs_list[td]
                        break
                resurrect_info.append({
                    "gate_idx":     idx,
                    "death_epoch":  death_t,
                    "revival_epoch":epochs_list[t],
                    "death_value":  gates_matrix[t-1, idx].item(),
                    "revival_value":gates_matrix[t, idx].item(),
                })
            resurrected |= newly_resurrected

        ever_dead |= current_dead

    return {
        "total_gates":       N,
        "ever_dead":         int(ever_dead.sum().item()),
        "resurrected":       int(resurrected.sum().item()),
        "resurrection_rate": float(resurrected.sum().item() / max(ever_dead.sum().item(), 1)),
        "resurrection_events": resurrect_info[:20],   # limit to top-20
    }


# ─────────────────────────────────────────────────────────────────────────────
# Multi-run comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare_runs(run_results: list[dict]) -> str:
    """
    Formats a comparison table of multiple runs for the report.

    Parameters
    ----------
    run_results : list of dicts, each with:
        {name, lambda, val_acc, sparsity, tau_annealing}

    Returns
    -------
    Markdown table string
    """
    header = (
        "| Run | λ | τ Anneal | Test Acc (%) | Sparsity (%) | GFLOPs | "
        "Latency (ms) |\n"
        "|-----|---|----------|-------------|--------------|--------|--------------|\n"
    )
    baseline_acc = None
    rows = []
    for r in run_results:
        if r.get("is_baseline"):
            baseline_acc = r["val_acc"]

        rows.append(
            f"| {r['name']} | {r['lambda']:.0e} | "
            f"{'Yes' if r.get('tau_annealing') else 'No'} | "
            f"{r['val_acc']*100:.2f} | "
            f"{r['sparsity']*100:.1f} | "
            f"{r.get('gflops', 0):.3f} | "
            f"{r.get('latency_ms', 0):.2f} |"
        )

    return header + "\n".join(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Robustness Testing
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_robustness(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    noise_levels: list = [0.0, 0.05, 0.1, 0.2, 0.3],
) -> dict:
    """
    Evaluates model accuracy under various levels of additive Gaussian noise.
    """
    model.eval()
    results = {}

    print(f"  🧪 Robustness Test (Noise Levels: {noise_levels})")
    
    for level in noise_levels:
        correct, total = 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            
            # Inject noise (clamped to maintain image range [0, 1] if needed, 
            # though standard normalization usually makes clipping unnecessary 
            # if model was trained on normalized data. We assume standard range.)
            noise = level * torch.randn_like(images)
            noisy_images = images + noise
            
            logits = model(noisy_images)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            
        acc = correct / total * 100
        results[f"noise_{level}"] = acc
        print(f"    - Noise σ={level:<4} : Acc {acc:.2f}%")
        
    return results
