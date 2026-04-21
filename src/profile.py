"""
profile.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Performance Profiler

Core logic for calculating theoretical FLOPs and actual inference latency.
Accounts for structured (layer-level/filter-level) and unstructured 
(weight-level) sparsity.

Calculations:
  • Conv FLOPs   = 2 * out_c * in_c * kH * kW * outH * outW
  • Linear FLOPs = 2 * out_f * in_f
  • Structured Savings: proportional to inactive filters
  • Unstructured Savings: proportional to inactive weights
─────────────────────────────────────────────────────────────────────────────
"""

import time
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Tuple

from src.layers import PrunableLinear, PrunableConv2d


class ModelProfiler:
    def __init__(self, model: nn.Module, input_size: Tuple[int, int, int] = (3, 32, 32)):
        self.model = model
        self.input_size = input_size
        self.device = next(model.parameters()).device

    def count_flops(self) -> Dict[str, float]:
        """
        Calculates theoretical FLOPs (floating point operations).
        Returns a dict with 'dense_flops' and 'sparse_flops'.
        """
        dense_flops = 0
        sparse_flops = 0

        # We need to track spatial dimensions through the network
        h, w = self.input_size[1], self.input_size[2]

        def get_spatial_after_conv(h, w, layer):
            # Simplified padding/stride logic for these layers
            p = layer.padding[0]
            s = layer.stride[0]
            k = layer.kernel_size[0]
            h_out = (h + 2 * p - k) // s + 1
            w_out = (w + 2 * p - k) // s + 1
            return h_out, w_out

        def get_spatial_after_pool(h, w, layer):
            if isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
                k = layer.kernel_size if isinstance(layer.kernel_size, int) else layer.kernel_size[0]
                s = layer.stride if isinstance(layer.stride, int) else layer.stride[0]
                return h // s, w // s
            return h, w

        # Pass through modules
        for name, m in self.model.named_modules():
            if isinstance(m, PrunableConv2d):
                # Standard Conv FLOPs: 2 * C_out * C_in * K^2 * H_out * W_out
                h_out, w_out = get_spatial_after_conv(h, w, m)
                
                ops_per_filter = 2 * m.in_channels * m.kernel_size[0] * m.kernel_size[1] * h_out * w_out
                
                # Dense: all filters
                dense_flops += m.out_channels * ops_per_filter
                
                # Sparse: only filters with gates > threshold
                with torch.no_grad():
                    active_filters = (m.gates() > 1e-2).sum().item()
                sparse_flops += active_filters * ops_per_filter
                
                # Update spatial for next layer
                h, w = h_out, w_out
                
            elif isinstance(m, nn.BatchNorm2d):
                # BN: 2 ops per element (scale, shift) -> simplified
                dense_flops += 2 * m.num_features * h * w
                sparse_flops += 2 * m.num_features * h * w # Usually not pruned
                
            elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
                h, w = get_spatial_after_pool(h, w, m)
                
            elif isinstance(m, PrunableLinear):
                # Standard Linear: 2 * F_out * F_in
                ops_total = 2 * m.out_features * m.in_features
                dense_flops += ops_total
                
                # Unstructured: count non-zero weights
                with torch.no_grad():
                    active_weights = (m.gates() > 1e-2).sum().item()
                sparse_flops += 2 * active_weights
                
            elif isinstance(m, nn.AdaptiveAvgPool2d):
                h, w = 1, 1

        return {
            "dense_flops": dense_flops,
            "sparse_flops": sparse_flops,
            "gflops_dense": dense_flops / 1e9,
            "gflops_sparse": sparse_flops / 1e9,
            "reduction_factor": dense_flops / max(1, sparse_flops)
        }

    @torch.no_grad()
    def measure_latency(self, warmup: int = 20, repeat: int = 100) -> Dict[str, float]:
        """
        Measures inference latency in milliseconds.
        """
        self.model.eval()
        x = torch.randn(1, *self.input_size).to(self.device)
        
        # Warmup
        for _ in range(warmup):
            _ = self.model(x)
        
        if self.device.type == 'mps':
            # MPS specific timing: need to synchronize
            # Note: synchronize is not directly available in same way as CUDA
            # We'll use multiple iterations to get a stable average
            pass
            
        start_time = time.perf_counter()
        for _ in range(repeat):
            _ = self.model(x)
            # Potentially sync here if on MPS/CUDA
            if self.device.type == 'mps':
                # Force execution
                torch.mps.synchronize()
            elif self.device.type == 'cuda':
                torch.cuda.synchronize()
        
        end_time = time.perf_counter()
        avg_latency_ms = ((end_time - start_time) / repeat) * 1000
        
        return {
            "latency_ms": avg_latency_ms,
            "fps": 1000 / max(1e-6, avg_latency_ms)
        }


if __name__ == "__main__":
    # Small test
    from src.model import DynamicSparseNet
    model = DynamicSparseNet()
    # Mock some pruning
    for m in model.modules():
        if hasattr(m, 'gate_scores'):
            nn.init.constant_(m.gate_scores, -5.0) # all pruned
    
    profiler = ModelProfiler(model)
    flops = profiler.count_flops()
    print("FLOPs Analysis:")
    for k, v in flops.items():
        print(f"  {k}: {v:.4f}")
    
    latency = profiler.measure_latency(repeat=10)
    print(f"\nLatency: {latency['latency_ms']:.3f} ms ({latency['fps']:.1f} FPS)")
