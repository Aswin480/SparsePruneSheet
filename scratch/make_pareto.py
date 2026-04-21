import json
from pathlib import Path
from src.visualize import plot_pareto_frontier

results_root = Path("results")
with open(results_root / "all_results.json") as f:
    all_summaries = json.load(f)

plot_pareto_frontier(all_summaries, results_root)
print(f"Generated Pareto Frontier at {results_root / 'pareto_frontier.png'}")
