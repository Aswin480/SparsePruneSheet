"""
run_all.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet — Full Experiment Sweep

Runs all 7 experiment configurations sequentially and generates:
  1. Per-run plots and summaries (via main.py)
  2. Combined Pareto frontier plot
  3. Cross-run comparison table (Markdown)
  4. Final results aggregation (results/all_results.json)

Usage
─────
  python experiments/run_all.py
  python experiments/run_all.py --epochs 30       # faster sweep
  python experiments/run_all.py --skip baseline   # skip specific runs
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  type=str,  default="config.yaml")
    parser.add_argument("--epochs",  type=int,  default=None,
                        help="Override epochs for all runs (e.g. 30 for fast sweep)")
    parser.add_argument("--skip",    type=str,  nargs="*", default=[],
                        help="Run names to skip")
    parser.add_argument("--no_gif",  action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    experiments = cfg["experiments"]
    results_root = Path(cfg["paths"]["results_dir"])
    results_root.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    print(f"\n{'═'*65}")
    print(f"  DynamicSparseNet — Full Experiment Sweep")
    print(f"  {len(experiments)} experiments to run")
    print(f"{'═'*65}\n")

    for i, exp in enumerate(experiments):
        name = exp["name"]

        if name in args.skip:
            print(f"  ⏭  Skipping: {name}")
            continue

        print(f"\n[{i+1}/{len(experiments)}] Starting: {name}")

        # Check if already completed
        summary_path = results_root / name / "summary.json"
        if summary_path.exists():
            print(f"  ✓ Already done — loading cached summary")
            with open(summary_path) as f:
                summary = json.load(f)
            all_summaries.append(summary)
            continue

        # Build CLI command
        cmd = [
            sys.executable, "main.py",
            "--config",          args.config,
            "--run_name",        name,
            "--lambda_sparsity", str(exp["lambda_sparsity"]),
        ]
        if exp.get("tau_annealing"):
            cmd.append("--tau_annealing")
        if args.epochs:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.no_gif:
            cmd.append("--no_gif")

        # Run experiment as subprocess
        result = subprocess.run(cmd, capture_output=False, text=True)

        if result.returncode != 0:
            print(f"  ✗ FAILED: {name} (exit code {result.returncode})")
            continue

        # Load summary
        if summary_path.exists():
            with open(summary_path) as f:
                summary = json.load(f)
            summary["is_baseline"] = exp.get("is_baseline", False)
            all_summaries.append(summary)

    # ── Aggregate results ──────────────────────────────────────────────────
    if not all_summaries:
        print("\n  No completed runs found.")
        return

    with open(results_root / "all_results.json", "w") as f:
        json.dump(all_summaries, f, indent=2, default=str)

    # ── Generate combined Pareto plot ──────────────────────────────────────
    try:
        from src.visualize import plot_pareto_frontier, plot_accuracy_vs_flops
        pareto_path = plot_pareto_frontier(all_summaries, results_root)
        flops_path  = plot_accuracy_vs_flops(all_summaries, results_root)
        print(f"\n  Pareto frontier: {pareto_path}")
        print(f"  Efficiency Frontier: {flops_path}")
    except Exception as e:
        print(f"  ⚠ Summary plots failed: {e}")

    print(f"\n  {'Run':<18} │ {'λ':<8} │ {'τ Ann':<6} │ {'Acc':<10} │ {'Sparse':<10} │ {'GFLOPs':<8}")
    print(f"{'─'*75}")
    for s in all_summaries:
        print(
            f"  {s['run_name']:<18} │ "
            f"{s['lambda']:<8.0e} │ "
            f"{'Yes' if s.get('tau_annealing') else 'No':<6} │ "
            f"{s['val_acc']*100:<10.2f} │ "
            f"{s['sparsity']*100:<10.1f} │ "
            f"{s.get('gflops', 0):<8.3f}"
        )
    print(f"{'─'*75}\n")

    # ── Markdown table to file ─────────────────────────────────────────────
    markdown_table = (
        "| Run | λ | τ Anneal | Test Acc (%) | Sparsity (%) | GFLOPs |\n"
        "|-----|---|----------|-------------|--------------|--------|\n"
    )
    for s in all_summaries:
        markdown_table += (
            f"| {s['run_name']} | {s['lambda']:.0e} | "
            f"{'Yes' if s.get('tau_annealing') else 'No'} | "
            f"{s['val_acc']*100:.2f} | "
            f"{s['sparsity']*100:.1f} | "
            f"{s.get('gflops', 0):.3f} |\n"
        )

    table_path = results_root / "results_table.md"
    with open(table_path, "w") as f:
        f.write("# DynamicSparseNet Experiment Results\n\n")
        f.write(markdown_table)
    print(f"  Results table: {table_path}")
    print(f"\n  Sweep complete ✓")


if __name__ == "__main__":
    main()
