"""
layers.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Custom Prunable Layers

Two novel layer implementations built entirely from primitives (no nn.Linear,
no nn.Conv2d used internally):

  • PrunableLinear  – per-weight learnable gates (unstructured sparsity)
  • PrunableConv2d  – per-filter learnable gates (structured sparsity)

Gate mechanism
──────────────
  gate       = sigmoid(gate_score / temperature)
  eff_weight = weight * gate

When temperature → 0 (annealing schedule), gates become nearly binary {0,1},
making sparsity real rather than just "small weights".

The L1 penalty on gate values (not gate_scores) pushes them toward 0:
  ∂(L1)/∂gate_score = ∂(||gates||₁)/∂gate_score
                    = sign(gate) * sigmoid' = gate * (1-gate) / temperature
This creates a smooth gradient signal driving gates to zero.
─────────────────────────────────────────────────────────────────────────────
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# PrunableLinear
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A fully-connected layer with per-weight learnable gate parameters.

    Parameters
    ----------
    in_features  : int
    out_features : int
    bias         : bool, default True
    temperature  : float, starting sigmoid temperature (annealed externally)

    Attributes
    ----------
    weight       : (out_features, in_features) – raw weight tensor
    bias         : (out_features,) – bias (optional)
    gate_scores  : (out_features, in_features) – pre-sigmoid gate logits

    Forward
    -------
    gates        = sigmoid(gate_scores / temperature)
    pruned_weight = weight * gates
    out          = pruned_weight @ x.T + bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.temperature = temperature

        # ── Learnable parameters ──────────────────────────────────────────
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Kaiming-uniform for weights; small positive logits for gates
        so sigmoid ≈ 0.73 at init (slightly open — prevents dead-gate start)."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # gate_scores ~ Uniform(0.5, 1.0) → sigmoid ≈ [0.62, 0.73]
        nn.init.uniform_(self.gate_scores, 0.5, 1.0)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        """Return sigmoid-gated values (clamped for numerical stability)."""
        return torch.sigmoid(self.gate_scores / self.temperature)

    def effective_weight(self) -> torch.Tensor:
        """Return the pruned weight matrix used in the forward pass."""
        return self.weight * self.gates()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below threshold (effectively pruned)."""
        with torch.no_grad():
            g = self.gates()
            return (g < threshold).float().mean().item()

    @torch.no_grad()
    def rehabilitate(self, mask: torch.Tensor) -> int:
        """
        Reset weights and gate scores for indices where mask is True.
        Returns the number of rehabilitated weights.
        """
        count = mask.sum().item()
        if count == 0:
            return 0

        # Reset weights: Fresh Kaiming initialization at specific indices
        # We create a temporary tensor for the whole layer and only copy masked indices
        new_weights = torch.empty_like(self.weight)
        nn.init.kaiming_uniform_(new_weights, a=math.sqrt(5))
        self.weight[mask] = new_weights[mask]

        # Reset gate scores: Slightly open (Uniform 0.5 to 1.0)
        new_gates = torch.zeros_like(self.gate_scores).uniform_(0.5, 1.0)
        self.gate_scores[mask] = new_gates[mask]
        
        return int(count)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"bias={self.bias is not None}, temp={self.temperature:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# PrunableConv2d
# ─────────────────────────────────────────────────────────────────────────────

class PrunableConv2d(nn.Module):
    """
    A 2-D convolutional layer with per-FILTER learnable gate parameters.
    This implements STRUCTURED sparsity: when a filter's gate → 0,
    the entire output channel is zeroed — entire neurons disappear.

    Parameters
    ----------
    in_channels  : int
    out_channels : int
    kernel_size  : int or (int, int)
    stride       : int or (int, int), default 1
    padding      : int or (int, int), default 0
    bias         : bool, default True
    temperature  : float, starting sigmoid temperature

    Design notes
    ────────────
    gate_scores shape : (out_channels,)         — one gate per output filter
    weight shape      : (out_channels, in_channels, kH, kW)
    gates are broadcast over (in_channels, kH, kW) dimension before multiply.

    This is "filter-level" or "channel-level" structured pruning — removing
    a gate prunes an entire convolutional filter, reducing FLOPs structurally.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        bias: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        self.stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
        self.padding = (
            (padding, padding) if isinstance(padding, int) else tuple(padding)
        )
        self.temperature = temperature

        # ── Learnable parameters ──────────────────────────────────────────
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size)
        )
        # One gate per output filter (structured)
        self.gate_scores = nn.Parameter(torch.empty(out_channels))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.uniform_(self.gate_scores, 0.5, 1.0)
        if self.bias is not None:
            fan_in = (
                self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            )
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        """Per-filter gate values in [0, 1]."""
        return torch.sigmoid(self.gate_scores / self.temperature)

    def effective_weight(self) -> torch.Tensor:
        """
        Broadcast gate (out_channels,) over weight (out_channels, C, kH, kW).
        Each filter is scaled by its gate value.
        """
        g = self.gates().view(self.out_channels, 1, 1, 1)
        return self.weight * g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.effective_weight(),
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of filters (channels) below threshold."""
        with torch.no_grad():
            g = self.gates()
            return (g < threshold).float().mean().item()

    @torch.no_grad()
    def rehabilitate(self, mask: torch.Tensor) -> int:
        """
        Reset entire convolutional filters where mask is True.
        mask shape: (out_channels,)
        """
        count = mask.sum().item()
        if count == 0:
            return 0
        
        # Reset weights for the entire filter (broadcast over C, H, W)
        new_weights = torch.empty_like(self.weight)
        nn.init.kaiming_uniform_(new_weights, a=math.sqrt(5))
        
        # Filter indices are the first dimension
        self.weight[mask] = new_weights[mask]
        
        # Reset gate scores
        new_gates = torch.zeros_like(self.gate_scores).uniform_(0.5, 1.0)
        self.gate_scores[mask] = new_gates[mask]
        
        # Reset bias if exists
        if self.bias is not None:
            self.bias[mask] = 0.0
            
        return int(count)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_channels}, out={self.out_channels}, "
            f"kernel={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, temp={self.temperature:.3f}"
        )
