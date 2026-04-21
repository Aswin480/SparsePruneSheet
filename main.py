"""
main.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet — Single Entry Point

Usage
─────
  # Run a single experiment with λ=1e-3 and temperature annealing
  python main.py --lambda_sparsity 1e-3 --tau_annealing

  # Run baseline (no sparsity)
  python main.py --lambda_sparsity 0 --run_name baseline

  # Quick smoke test (5 epochs)
  python main.py --epochs 5 --run_name smoke_test

  # Run full experiment sweep (all 7 configs)
  python experiments/run_all.py

Flags
─────
  --lambda_sparsity  float   Sparsity regularization strength (default: 1e-3)
  --tau_annealing    bool    Enable temperature annealing (default: False)
  --epochs           int     Number of training epochs (default: 50)
  --batch_size       int     Batch size (default: 128)
  --lr               float   Learning rate (default: 3e-3)
  --run_name         str     Name for checkpoints and outputs
  --device           str     'cuda', 'mps', or 'cpu'
  --config           str     Path to config.yaml (default: ./config.yaml)
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Project imports
from src.data       import get_cifar10_loaders
from src.model      import DynamicSparseNet
from src.train      import Trainer
from src.evaluate   import evaluate_model, compute_sparsity, resurrection_analysis, evaluate_robustness
from src.visualize  import (
    plot_training_curves,
    plot_gate_distribution,
    plot_layer_sparsity,
    plot_gate_evolution_gif,
    plot_resurrection,
    plot_accuracy_vs_flops,
    plot_sensitivity_heatmap,
    plot_rehabilitation_stats,
    plot_robustness_curve,
)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────────────
# Device selection
# ─────────────────────────────────────────────────────────────────────────────

def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if   torch.cuda.is_available():       return torch.device("cuda")
        elif torch.backends.mps.is_available():return torch.device("mps")
        else:                                  return torch.device("cpu")
    return torch.device(requested)


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# CLI argument parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="DynamicSparseNet — Self-Pruning Neural Network",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",           type=str,   default="config.yaml")
    parser.add_argument("--run_name",         type=str,   default=None)
    parser.add_argument("--lambda_sparsity",  type=float, default=None)
    parser.add_argument("--tau_annealing",    action="store_true")
    parser.add_argument("--epochs",           type=int,   default=None)
    parser.add_argument("--batch_size",       type=int,   default=None)
    parser.add_argument("--lr",               type=float, default=None)
    parser.add_argument("--device",           type=str,   default="auto")
    parser.add_argument("--seed",             type=int,   default=42)
    parser.add_argument("--no_gif",           action="store_true",
                        help="Skip animated GIF generation (faster)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    cfg    = load_config(args.config)

    # ── Merge CLI args into config ─────────────────────────────────────────
    train_cfg = cfg["training"].copy()
    if args.lambda_sparsity is not None:
        train_cfg["lambda_sparsity"] = args.lambda_sparsity
    else:
        train_cfg.setdefault("lambda_sparsity", 1e-3)

    if args.epochs      is not None: train_cfg["epochs"]     = args.epochs
    if args.batch_size  is not None: train_cfg["batch_size"] = args.batch_size
    if args.lr          is not None: train_cfg["lr"]         = args.lr

    temp_cfg = cfg["temperature"]
    if not args.tau_annealing:
        # Fixed temperature: keep tau_start == tau_end (no annealing)
        temp_cfg["tau_end"] = temp_cfg["tau_start"]

    train_cfg["tau_start"]    = temp_cfg["tau_start"]
    train_cfg["tau_end"]      = temp_cfg["tau_end"]
    train_cfg["warmup_epochs"]= train_cfg.get("warmup_epochs", 10)
    train_cfg["patience"]     = train_cfg.get("patience", 15)

    # ── Run name ────────────────────────────────────────────────────────────
    run_name = args.run_name or (
        f"lambda_{train_cfg['lambda_sparsity']:.0e}"
        + ("_annealed" if args.tau_annealing else "")
    )

    # ── Output directories ──────────────────────────────────────────────────
    results_dir    = Path(cfg["paths"]["results_dir"]) / run_name
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── Setup ───────────────────────────────────────────────────────────────
    set_seed(args.seed)
    device = get_device(args.device)

    print(f"\n{'═'*65}")
    print("Initializing SparsePruneSheet Training Pipeline...")
    print(f"  Run: {run_name}")
    print(f"  Device: {device}  │  λ={train_cfg['lambda_sparsity']:.1e}  │  τ_anneal={args.tau_annealing}")
    print(f"{'═'*65}")

    # ── Data ────────────────────────────────────────────────────────────────
    data_cfg = cfg["data"]
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir   = data_cfg["data_dir"],
        batch_size = train_cfg["batch_size"],
        num_workers= data_cfg.get("num_workers", 2),
        val_split  = data_cfg.get("val_split", 0.1),
        seed       = args.seed,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model_cfg = cfg["model"]
    model = DynamicSparseNet(
        num_classes = model_cfg["num_classes"],
        temperature = temp_cfg["tau_start"],
        dropout     = model_cfg["dropout"],
    )

    param_info = model.count_parameters()
    print(f"\n  Model Parameters: {param_info['total_params']:,}")
    print(f"  Prunable Weights: {param_info['prunable_weights']:,}")

    # ── Train ────────────────────────────────────────────────────────────────
    trainer = Trainer(
        model          = model,
        train_loader   = train_loader,
        val_loader     = val_loader,
        cfg            = train_cfg,
        device         = device,
        run_name       = run_name,
        checkpoint_dir = checkpoint_dir,
    )

    t0 = time.time()
    history = trainer.train()
    train_time = time.time() - t0

    # ── Evaluate ──────────────────────────────────────────────────────────
    print(f"\n  Evaluating on test set...")
    eval_results  = evaluate_model(model, test_loader, device)
    robust_stats  = evaluate_robustness(model, test_loader, device)
    sparsity_data = compute_sparsity(model)

    print(f"\n  {'─'*50}")
    print(f"  Test Accuracy :  {eval_results['overall_accuracy']:.2f}%")
    print(f"  Overall Sparsity: {sparsity_data['_summary']['overall']:.1f}%")
    print(f"  Conv Sparsity:    {sparsity_data['_summary']['conv_sparsity']:.1f}%")
    print(f"  Linear Sparsity:  {sparsity_data['_summary']['linear_sparsity']:.1f}%")
    print(f"  GFLOPs (theoretical): {eval_results['gflops']:.3f}")
    print(f"  Latency (inference): {eval_results['latency_ms']:.2f} ms")
    print(f"  Train time:       {train_time/60:.1f} min")
    print(f"  {'─'*50}\n")

    # ── Resurrection analysis ─────────────────────────────────────────────
    resurrection_data = resurrection_analysis(history["gate_snapshots"])
    print(f"  Resurrection: {resurrection_data['resurrected']} gates recovered "
          f"from {resurrection_data['ever_dead']} ever-dead "
          f"(rate={resurrection_data['resurrection_rate']*100:.1f}%)")

    # ── Save results JSON ─────────────────────────────────────────────────
    summary = {
        "run_name":      run_name,
        "lambda":        train_cfg["lambda_sparsity"],
        "tau_annealing": args.tau_annealing,
        "val_acc":       eval_results["overall_accuracy"] / 100,
        "sparsity":      sparsity_data["_summary"]["overall"] / 100,
        "conv_sparsity": sparsity_data["_summary"]["conv_sparsity"] / 100,
        "linear_sparsity":sparsity_data["_summary"]["linear_sparsity"] / 100,
        "gflops":        eval_results["gflops"],
        "latency_ms":    eval_results["latency_ms"],
        "train_time_min":round(train_time / 60, 2),
        "best_epoch":    trainer.best_epoch,
        "resurrection":  resurrection_data,
        "sensitivity":   history.get("sensitivity", {}),
        "rehab_stats":   history.get("rehab_stats", {}),
        "robustness":    robust_stats,
        "per_class_acc": eval_results["per_class_accuracy"],
    }

    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── Plots ────────────────────────────────────────────────────────────
    print("  Generating plots...")
    plot_training_curves(history, run_name, results_dir)
    plot_gate_distribution(model, run_name, results_dir)
    plot_layer_sparsity(sparsity_data, run_name, results_dir)
    plot_resurrection(history["gate_snapshots"], resurrection_data, run_name, results_dir)
    plot_accuracy_vs_flops([summary], results_dir)
    plot_sensitivity_heatmap(history, run_name, results_dir)
    plot_rehabilitation_stats(history, run_name, results_dir)
    plot_robustness_curve(robust_stats, run_name, results_dir)
    if not args.no_gif:
        gif_path = plot_gate_evolution_gif(history["gate_snapshots"], run_name, results_dir)
        if gif_path:
            print(f"  Gate evolution GIF: {gif_path}")

    print(f"\n  Results saved to: {results_dir}")
    print(f"  Run complete ✓\n")

    return summary


if __name__ == "__main__":
    main()
