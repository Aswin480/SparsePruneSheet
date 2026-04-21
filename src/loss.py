"""
loss.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Sparsity-Aware Loss and Lambda Scheduler

SparsityLoss
────────────
  Total Loss = CrossEntropyLoss(logits, labels)
             + λ * SparsityLoss(model)

  SparsityLoss = (1/N) * Σ |gate_i|     (L1 norm, averaged over all gates)

  Mathematical justification:
    The L1 norm is the only convex relaxation of the L0 "counting" norm.
    For x ∈ [0,1] (sigmoid outputs), L1 IS L0-like at the boundary: if we
    penalize gate = sigmoid(s), the gradient w.r.t. s is:
      ∂L1/∂s = sign(gate) * gate*(1-gate) / τ
    This is maximally strong when gate ≈ 0.5 and relaxes as gate → 0,
    giving a "soft push" that does not catastrophically zero all gates.

Lambda Scheduler
────────────────
  Linear warmup from 0 → λ_target over `warmup_epochs` then holds constant.
  This prevents premature pruning before the network has learned meaningful
  features — a critical trick that most implementations miss.

  Schedule:
    epoch < warmup_epochs : λ = λ_target * (epoch / warmup_epochs)
    epoch ≥ warmup_epochs : λ = λ_target

Temperature Scheduler
─────────────────────
  Cosine decay from τ_start → τ_end over `total_epochs`:
    τ(epoch) = τ_end + 0.5 * (τ_start - τ_end) * (1 + cos(π*t))
    where t = epoch / total_epochs

  As τ → 0, sigmoid(s/τ) becomes a step function → binary gates.
─────────────────────────────────────────────────────────────────────────────
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class SparsityLoss(nn.Module):
    """
    Computes the sparsity regularization term:
        SparsityLoss = mean(|gates|)*   [conv gates]
                     + mean(|gates|)*   [linear gates]
    weighted by their respective lambda coefficients.

    Parameters
    ----------
    lambda_conv   : float  – λ applied to conv (structured) gate sparsity
    lambda_linear : float  – λ applied to linear (unstructured) gate sparsity
    sep_lambdas   : bool   – if False, uses a single λ for both (lambda_conv)
    """

    def __init__(
        self,
        lambda_conv: float = 1e-3,
        lambda_linear: Optional[float] = None,
        sep_lambdas: bool = False,
    ) -> None:
        super().__init__()
        self.lambda_conv   = lambda_conv
        self.lambda_linear = lambda_linear if sep_lambdas else lambda_conv
        self.sep_lambdas   = sep_lambdas

    def forward(self, model: nn.Module) -> torch.Tensor:
        """
        Computes λ_conv * mean(conv_gates) + λ_linear * mean(linear_gates).
        Both terms support autograd.
        """
        from .layers import PrunableConv2d, PrunableLinear  # avoid circular import

        conv_gates, linear_gates = [], []

        for m in model.modules():
            if isinstance(m, PrunableConv2d):
                conv_gates.append(m.gates().flatten())
            elif isinstance(m, PrunableLinear):
                linear_gates.append(m.gates().flatten())

        loss = torch.tensor(0.0, device=next(model.parameters()).device)

        if conv_gates:
            all_conv = torch.cat(conv_gates)
            loss = loss + self.lambda_conv * all_conv.mean()

        if linear_gates:
            all_lin = torch.cat(linear_gates)
            loss = loss + self.lambda_linear * all_lin.mean()

        return loss

    def update_lambda(self, new_lambda: float) -> None:
        """Externally update λ (used by scheduler)."""
        self.lambda_conv   = new_lambda
        self.lambda_linear = new_lambda


# ─────────────────────────────────────────────────────────────────────────────
# Lambda Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class LambdaScheduler:
    """
    Warms up the sparsity lambda from 0 → λ_target over warmup_epochs.

    This is critical: if we apply full λ from epoch 0, the gates are driven
    to zero before the network learns any features, causing training collapse.
    The warmup gives the network time to learn features first.

    Usage
    ─────
        scheduler = LambdaScheduler(sparsity_loss, lambda_target=1e-3,
                                    warmup_epochs=10, total_epochs=50)
        for epoch in range(total_epochs):
            scheduler.step(epoch)
            # now sparsity_loss.lambda_conv is correctly scaled
    """

    def __init__(
        self,
        sparsity_criterion: SparsityLoss,
        lambda_target: float,
        warmup_epochs: int = 10,
        total_epochs: int = 50,
    ) -> None:
        self.criterion      = sparsity_criterion
        self.lambda_target  = lambda_target
        self.warmup_epochs  = warmup_epochs
        self.total_epochs   = total_epochs
        self.current_lambda = 0.0

    def step(self, epoch: int) -> float:
        """Compute and apply the current lambda. Returns the current value."""
        if epoch < self.warmup_epochs:
            factor = epoch / max(self.warmup_epochs, 1)
        else:
            factor = 1.0
        self.current_lambda = self.lambda_target * factor
        self.criterion.update_lambda(self.current_lambda)
        return self.current_lambda


# ─────────────────────────────────────────────────────────────────────────────
# Temperature Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class TemperatureScheduler:
    """
    Cosine-anneals the gate temperature from τ_start → τ_end.

    As τ decreases, sigmoid(s/τ) sharpens toward a step function,
    making gate decisions increasingly binary. At τ_end ~ 0.1–0.3,
    gates are effectively {0, 1} threshold functions.

    Parameters
    ----------
    model        : nn.Module  – the DynamicSparseNet model
    tau_start    : float      – starting temperature (default: 2.0)
    tau_end      : float      – ending temperature (default: 0.1)
    total_epochs : int

    Usage
    ─────
        temp_sched = TemperatureScheduler(model, 2.0, 0.1, 50)
        for epoch in range(total_epochs):
            tau = temp_sched.step(epoch)
            # model.temperature is now updated
    """

    def __init__(
        self,
        model: nn.Module,
        tau_start: float = 2.0,
        tau_end: float = 0.1,
        total_epochs: int = 50,
    ) -> None:
        self.model        = model
        self.tau_start    = tau_start
        self.tau_end      = tau_end
        self.total_epochs = total_epochs

    def step(self, epoch: int) -> float:
        """Apply cosine-annealed temperature. Returns current τ."""
        t = epoch / max(self.total_epochs - 1, 1)
        tau = self.tau_end + 0.5 * (self.tau_start - self.tau_end) * (
            1 + math.cos(math.pi * t)
        )
        # Propagate to model
        if hasattr(self.model, "set_temperature"):
            self.model.set_temperature(tau)
        return tau
