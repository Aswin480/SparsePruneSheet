"""
model.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Full Model Architecture for CIFAR-10

Architecture overview
─────────────────────
  STAGE 1 │ PrunableConv2d 3→64   (structured pruning: per-filter gates)
           │ BatchNorm → GELU → MaxPool(2)
  STAGE 2 │ PrunableConv2d 64→128 (structured pruning: per-filter gates)
           │ BatchNorm → GELU → MaxPool(2)
  STAGE 3 │ PrunableConv2d 128→256(structured pruning: per-filter gates)
           │ BatchNorm → GELU → AdaptiveAvgPool → Flatten
  HEAD    │ PrunableLinear 256→512 (unstructured: per-weight gates)
           │ LayerNorm → GELU → Dropout(0.4)
           │ PrunableLinear 512→10

    Total parameters: ~2.7M (intentionally mid-size, fast to train)

Design rationale
────────────────
  • GELU > ReLU: smoother gradient landscape aids gate learning
  • AdaptiveAvgPool before head: input-size agnostic spatial compression
  • LayerNorm in head: more stable than BN for variable-length sequences
  • Dropout AFTER gating: prevents gates from simply learning to compensate
    for dropout noise (encourages true sparsity)
  • Two PrunableLinear layers in head: enables both structured (conv) and
    unstructured (linear) sparsity analysis in one forward pass

Temperature
───────────
  set_temperature(τ): propagates τ to all prunable layers for annealing.
─────────────────────────────────────────────────────────────────────────────
"""

import torch
import torch.nn as nn
from .layers import PrunableConv2d, PrunableLinear


class DynamicSparseNet(nn.Module):
    """
    A hybrid CNN-MLP architecture for CIFAR-10 with two types of sparsity:

    1. Structured sparsity  (PrunableConv2d) — entire filters zeroed out
    2. Unstructured sparsity(PrunableLinear) — individual weights zeroed out
    """

    def __init__(
        self,
        num_classes: int = 10,
        temperature: float = 1.0,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.temperature = temperature

        # ── Convolutional backbone (structured pruning) ───────────────────
        self.conv1 = PrunableConv2d(3, 64, 3, padding=1, temperature=temperature)
        self.bn1   = nn.BatchNorm2d(64)

        self.conv2 = PrunableConv2d(64, 128, 3, padding=1, temperature=temperature)
        self.bn2   = nn.BatchNorm2d(128)

        self.conv3 = PrunableConv2d(128, 256, 3, padding=1, temperature=temperature)
        self.bn3   = nn.BatchNorm2d(256)

        self.pool  = nn.MaxPool2d(2, 2)
        self.gap   = nn.AdaptiveAvgPool2d((4, 4))   # 256 × 4 × 4 = 4096

        self.act   = nn.GELU()

        # ── Classification head (unstructured pruning) ────────────────────
        self.fc1      = PrunableLinear(256 * 4 * 4, 512, temperature=temperature)
        self.ln1      = nn.LayerNorm(512)
        self.dropout  = nn.Dropout(dropout)
        self.fc2      = PrunableLinear(512, num_classes, temperature=temperature)

    # ─────────────────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stage 1: 32×32 → 16×16
        x = self.pool(self.act(self.bn1(self.conv1(x))))
        # Stage 2: 16×16 → 8×8
        x = self.pool(self.act(self.bn2(self.conv2(x))))
        # Stage 3: 8×8 → 4×4 (AdaptiveAvgPool)
        x = self.gap(self.act(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)                   # Flatten → (B, 4096)

        x = self.fc1(x)                              # (B, 512)
        x = self.dropout(self.act(self.ln1(x)))

        x = self.fc2(x)                              # (B, 10)
        return x

    # ─────────────────────────────────────────────────────────────────────
    # Utility: temperature annealing
    # ─────────────────────────────────────────────────────────────────────

    def set_temperature(self, temperature: float) -> None:
        """Propagate a new temperature to all prunable layers."""
        self.temperature = temperature
        for module in self.modules():
            if isinstance(module, (PrunableConv2d, PrunableLinear)):
                module.temperature = temperature

    # ─────────────────────────────────────────────────────────────────────
    # Utility: gate collection for loss and analysis
    # ─────────────────────────────────────────────────────────────────────

    def all_conv_gates(self) -> list[torch.Tensor]:
        """Return list of gate tensors from all PrunableConv2d layers."""
        return [m.gates() for m in self.modules() if isinstance(m, PrunableConv2d)]

    def all_linear_gates(self) -> list[torch.Tensor]:
        """Return list of gate tensors from all PrunableLinear layers."""
        return [m.gates() for m in self.modules() if isinstance(m, PrunableLinear)]

    def all_gates(self) -> list[torch.Tensor]:
        return self.all_conv_gates() + self.all_linear_gates()

    # ─────────────────────────────────────────────────────────────────────
    # Utility: sparsity reporting
    # ─────────────────────────────────────────────────────────────────────

    def sparsity_report(self, threshold: float = 1e-2) -> dict:
        """
        Returns a nested dict with per-layer and aggregate sparsity stats.

        Example output:
          {
            "conv1": {"type": "conv", "sparsity": 0.12, "gates": 64},
            "fc1":   {"type": "linear", "sparsity": 0.34, "gates": 262144},
            "overall_conv": 0.09,
            "overall_linear": 0.29,
            "overall": 0.28,
          }
        """
        report = {}

        prunable_layers = [
            (name, m)
            for name, m in self.named_modules()
            if isinstance(m, (PrunableConv2d, PrunableLinear))
        ]

        total_gates = 0
        total_pruned = 0

        for name, m in prunable_layers:
            with torch.no_grad():
                g = m.gates()
                n_gates = g.numel()
                n_pruned = (g < threshold).sum().item()

            layer_type = "conv" if isinstance(m, PrunableConv2d) else "linear"
            report[name] = {
                "type": layer_type,
                "sparsity": n_pruned / n_gates,
                "n_gates": n_gates,
                "n_pruned": int(n_pruned),
            }
            total_gates += n_gates
            total_pruned += n_pruned

        # Aggregate by type
        conv_stats   = [v for v in report.values() if v["type"] == "conv"]
        linear_stats = [v for v in report.values() if v["type"] == "linear"]

        def weighted_avg(stats):
            total = sum(s["n_gates"] for s in stats)
            if total == 0:
                return 0.0
            return sum(s["n_pruned"] for s in stats) / total

        report["overall_conv"]   = weighted_avg(conv_stats)
        report["overall_linear"] = weighted_avg(linear_stats)
        report["overall"]        = total_pruned / total_gates if total_gates else 0.0

        return report

    def count_parameters(self) -> dict:
        """Count total, prunable, and effective (non-gated) parameters."""
        total = sum(p.numel() for p in self.parameters())
        gates_total = sum(
            m.gates().numel()
            for m in self.modules()
            if isinstance(m, (PrunableConv2d, PrunableLinear))
        )
        with torch.no_grad():
            effective = sum(
                (m.gates() >= 1e-2).sum().item()
                for m in self.modules()
                if isinstance(m, (PrunableConv2d, PrunableLinear))
            )
        return {
            "total_params": total,
            "prunable_weights": gates_total,
            "effective_weights": int(effective),
            "compression_ratio": 1 - effective / gates_total if gates_total else 0,
        }
