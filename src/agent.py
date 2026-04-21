import json
from pathlib import Path

class PruningAdvisorAgent:
    """
    An AI Agent that selects the optimal pruned architecture 
    based on hardware constraints and accuracy requirements.
    """
    
    def __init__(self, results_path="results/all_results.json"):
        self.results_path = Path(results_path)
        if not self.results_path.exists():
            print(f"⚠️ Error: Results file {results_path} not found.")
            self.data = []
        else:
            with open(self.results_path) as f:
                self.data = json.load(f)

    def select_best_model(self, max_latency_ms=None, min_accuracy=None, max_gflops=None):
        """
        Agent reasoning logic to find the best model.
        """
        candidates = []
        for run in self.data:
            # Check constraints
            if max_latency_ms and run["latency_ms"] > max_latency_ms:
                continue
            if min_accuracy and (run["val_acc"] * 100) < min_accuracy:
                continue
            if max_gflops and run["gflops"] > max_gflops:
                continue
            
            candidates.append(run)

        if not candidates:
            return "❌ Agent reasoning: No model in the registry meets all your constraints. Consider relaxing your latency or accuracy targets."

        # Find best accuracy among valid candidates
        best_model = max(candidates, key=lambda x: x["val_acc"])
        
        reasoning = f"""
🤖 **Advisor Agent Reasoning:**
-----------------------------------------
Selected Model: **{best_model['run_name']}**

I have analyzed {len(self.data)} checkpoints. 
I selected `{best_model['run_name']}` because:
1. It satisfies your constraint (Accuracy: {best_model['val_acc']*100:.2f}%).
2. It is hardware-optimal (Latency: {best_model['latency_ms']:.2f}ms, GFLOPs: {best_model['gflops']:.3f}).
3. Among all compliant models, it offers the highest predictive confidence.

Efficiency Gain: {((0.764 - best_model['gflops']) / 0.764 * 100):.1f}% reduction in theoretical complexity vs. Dense Baseline.
-----------------------------------------
        """
        return reasoning.strip()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Pruning Advisor Agent")
    parser.add_argument("--latency", type=float, help="Max latency budget (ms)")
    parser.add_argument("--accuracy", type=float, help="Min accuracy required (%%)")
    parser.add_argument("--gflops", type=float, help="Max GFLOPs budget")
    
    args = parser.parse_args()
    
    agent = PruningAdvisorAgent()
    print(agent.select_best_model(
        max_latency_ms=args.latency,
        min_accuracy=args.accuracy,
        max_gflops=args.gflops
    ))
