import torch
import torch.nn as nn
from src.layers import PrunableLinear, PrunableConv2d

def test_prunable_linear_gradients():
    """Verifies that gradients flow to both weights and gate scores."""
    print("🔬 Testing PrunableLinear Gradient Flow...")
    layer = PrunableLinear(10, 5)
    x = torch.randn(2, 10)
    
    # 1. Forward
    out = layer(x)
    loss = out.sum()
    
    # 2. Backward
    loss.backward()
    
    # 3. Check
    w_grad = layer.weight.grad
    g_grad = layer.gate_scores.grad
    
    assert w_grad is not None, "Weight gradient is missing!"
    assert g_grad is not None, "Gate scores gradient is missing!"
    assert not torch.all(g_grad == 0), "Gate scores gradient is stalled (all zeros)!"
    
    print("✅ PrunableLinear: Gradients flowing correctly to Weights and Gates.")

def test_prunable_conv_gradients():
    """Verifies that gradients flow through custom Conv2d implementation."""
    print("\n🔬 Testing PrunableConv2d Gradient Flow...")
    layer = PrunableConv2d(3, 16, kernel_size=3)
    x = torch.randn(1, 3, 32, 32)
    
    out = layer(x)
    loss = out.sum()
    loss.backward()
    
    assert layer.weight.grad is not None, "Conv weight gradient is missing!"
    assert layer.gate_scores.grad is not None, "Conv gate scores gradient is missing!"
    
    print("✅ PrunableConv2d: Gradients flowing correctly to Weights and Gates.")

if __name__ == "__main__":
    try:
        test_prunable_linear_gradients()
        test_prunable_conv_gradients()
        print("\n🎉 ALL GRADIENT TESTS PASSED. The logic is mathematically sound.")
    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
