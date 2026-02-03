"""
Example demonstrating the PyTorch-like nn.Module functionality in MicroNN
Shows how Module base class automatically tracks parameters and provides zero_grad()
"""

from core.Value import Value
from micronn.nn import Module, Linear, LinearModel, Sequential
from micronn.activation import ReLU


def example_manual_model():
    """Example using manual model construction"""
    print("=" * 60)
    print("Example 1: Manual Model Construction")
    print("=" * 60)
    
    # Create a simple 2-layer network
    model = LinearModel(input_size=3, layer_sizes=[4, 2])
    
    # Create input
    x = [Value(1.0), Value(2.0), Value(3.0)]
    
    # Forward pass
    output = model(x)
    
    print(f"Model: {model}")
    print(f"Number of parameters: {len(model.parameters())}")
    print(f"Output: {[o.data for o in output]}")
    
    # Check gradients before zero_grad
    print(f"\nGradients before zero_grad: {[p.grad for p in model.parameters()[:3]]}")
    
    # Simulate some gradients
    from numpy import float64
    for param in model.parameters():
        param.grad = float64(0.5)
    
    print(f"Gradients after setting to 0.5: {[p.grad for p in model.parameters()[:3]]}")
    
    # Use zero_grad
    model.zero_grad()
    print(f"Gradients after zero_grad: {[p.grad for p in model.parameters()[:3]]}")
    print()


def example_sequential():
    """Example using Sequential container"""
    print("=" * 60)
    print("Example 2: Sequential Container")
    print("=" * 60)
    
    # Create a model using Sequential
    model = Sequential(
        Linear(input_size=3, output_size=5),
        ReLU(),
        Linear(input_size=5, output_size=2)
    )
    
    print(f"Model:\n{model}")
    print(f"\nNumber of parameters: {len(model.parameters())}")
    
    # Create input
    x = [Value(0.5), Value(1.5), Value(2.5)]
    
    # Forward pass
    output = model(x)
    print(f"\nInput: {[inp.data for inp in x]}")
    print(f"Output: {[o.data for o in output]}")
    
    # Demonstrate zero_grad
    from numpy import float64
    for param in model.parameters():
        param.grad = float64(1.0)
    
    print(f"\nGradients before zero_grad: {[p.grad for p in model.parameters()[:5]]}")
    model.zero_grad()
    print(f"Gradients after zero_grad: {[p.grad for p in model.parameters()[:5]]}")
    print()


def example_custom_module():
    """Example creating a custom module"""
    print("=" * 60)
    print("Example 3: Custom Module")
    print("=" * 60)
    
    class SimpleNN(Module):
        def __init__(self, input_size: int, hidden_size: int, output_size: int):
            super().__init__()
            # These are automatically registered as submodules!
            self.layer1 = Linear(input_size, hidden_size)
            self.layer2 = Linear(hidden_size, output_size)
        
        def forward(self, x: list[Value]) -> list[Value]:
            # Custom forward pass with activation
            x = self.layer1(x)
            # Apply simple activation (could use tanh/relu from activation.py)
            x = [v.exp() for v in x]  # Simple exp activation
            x = self.layer2(x)
            return x
    
    # Create custom model
    model = SimpleNN(input_size=2, hidden_size=4, output_size=1)
    
    print(f"Model: {model}")
    print(f"Number of parameters: {len(model.parameters())}")
    
    # Test input
    x = [Value(1.0), Value(-1.0)]
    output = model(x)
    
    print(f"\nInput: {[inp.data for inp in x]}")
    print(f"Output: {[o.data for o in output]}")
    
    # Demonstrate parameter access
    print(f"\nFirst 5 parameters: {[p.data for p in model.parameters()[:5]]}")
    
    # Test zero_grad
    from numpy import float64
    for param in model.parameters():
        param.grad = float64(2.0)
    print(f"\nGradients before zero_grad (first 5): {[p.grad for p in model.parameters()[:5]]}")
    
    model.zero_grad()
    print(f"Gradients after zero_grad (first 5): {[p.grad for p in model.parameters()[:5]]}")
    print()


def example_training_loop():
    """Example showing a typical training loop pattern"""
    print("=" * 60)
    print("Example 4: Training Loop Pattern")
    print("=" * 60)
    
    # Create model
    model = LinearModel(input_size=2, layer_sizes=[3, 1])
    
    # Dummy training data
    X_train = [
        [Value(0.0), Value(0.0)],
        [Value(1.0), Value(0.0)],
        [Value(0.0), Value(1.0)],
        [Value(1.0), Value(1.0)],
    ]
    
    print("Training loop pattern (pseudo-code):")
    print("-" * 40)
    print("for epoch in range(num_epochs):")
    print("    for x_batch in data:")
    print("        # Forward pass")
    print("        output = model(x_batch)")
    print("        ")
    print("        # Compute loss (you'd use loss.py here)")
    print("        loss = compute_loss(output, target)")
    print("        ")
    print("        # Zero gradients before backward")
    print("        model.zero_grad()  # <-- This is what we implemented!")
    print("        ")
    print("        # Backward pass")
    print("        loss.backward()")
    print("        ")
    print("        # Update parameters (you'd use optimizer.py here)")
    print("        for param in model.parameters():")
    print("            param.data -= learning_rate * param.grad")
    print()
    
    # Demo one iteration
    print("Actual execution of one forward pass:")
    x = X_train[0]
    output = model(x)
    print(f"Input: {[v.data for v in x]}")
    print(f"Output: {[o.data for o in output]}")
    print(f"Number of parameters to update: {len(model.parameters())}")
    print()


if __name__ == "__main__":
    example_manual_model()
    example_sequential()
    example_custom_module()
    example_training_loop()
    
    print("=" * 60)
    print("Summary:")
    print("=" * 60)
    print("✓ Module base class provides automatic parameter tracking")
    print("✓ zero_grad() resets all gradients to zero")
    print("✓ Sequential allows easy stacking of layers")
    print("✓ All layers (Neuron, LinearLayer, MLP) inherit from Module")
    print("✓ Custom modules can be created by subclassing Module")
    print("=" * 60)
