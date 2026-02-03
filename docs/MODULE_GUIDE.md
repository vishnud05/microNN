# MicroNN Module System

PyTorch-like neural network module system with automatic parameter tracking and gradient management.

## Architecture Overview

### File Structure

```
src/micronn/nn/
├── module.py        # Base Module class (like nn.Module in PyTorch)
├── sequential.py    # Sequential container for stacking layers
├── nn.py           # Neural network building blocks (Neuron, LinearLayer, MLP)
└── __init__.py     # Clean exports
```

## Key Components

### 1. Module Base Class (`module.py`)

The `Module` class is the foundation of all neural network components. It provides:

#### Automatic Parameter Tracking

```python
class MyModel(Module):
    def __init__(self):
        super().__init__()
        self.layer1 = LinearLayer(10, 20)  # Automatically tracked!
        self.layer2 = LinearLayer(20, 5)   # Automatically tracked!
```

#### Key Methods

**`parameters()`** - Returns all parameters in the module and submodules

```python
model = MLP(input_size=3, layer_sizes=[10, 5])
params = model.parameters()  # List of all Value objects
print(f"Total parameters: {len(params)}")
```

**`zero_grad()`** - Resets all gradients to zero (call before backward pass)

```python
# Training loop pattern
for epoch in range(epochs):
    output = model(input)
    loss = compute_loss(output, target)

    model.zero_grad()  # Zero out previous gradients
    loss.backward()    # Compute new gradients

    # Update parameters...
```

**`forward()`** - Defines the computation (must be implemented by subclasses)

```python
class MyModel(Module):
    def forward(self, x):
        # Define your computation here
        return self.layer2(self.layer1(x))
```

**`__call__()`** - Makes the module callable (automatically calls `forward()`)

```python
model = MyModel()
output = model(input)  # Calls model.forward(input)
```

### 2. Sequential Container (`sequential.py`)

Stack layers in sequence, similar to `nn.Sequential` in PyTorch.

#### Basic Usage

```python
from micronn.nn import Sequential, LinearLayer

model = Sequential(
    LinearLayer(10, 20),
    LinearLayer(20, 10),
    LinearLayer(10, 2)
)

output = model(input)  # Passes through all layers in order
```

#### Methods

- `append(module)` - Add a layer to the end
- `parameters()` - Get all parameters from all layers
- `zero_grad()` - Zero gradients for all layers
- `__len__()` - Get number of layers
- `__getitem__(idx)` - Access layer by index

### 3. Neural Network Layers (`nn.py`)

#### Neuron

Single neuron with weights and bias.

```python
neuron = Neuron(input_size=3)
output = neuron([Value(1.0), Value(2.0), Value(3.0)])
```

#### LinearLayer

Fully connected layer with multiple neurons.

```python
layer = LinearLayer(input_size=5, output_size=10)
output = layer(input)  # Returns list of 10 Values
```

#### MLP (Multi-Layer Perceptron)

Multi-layer network.

```python
mlp = MLP(input_size=3, layer_sizes=[10, 5, 2])
# Creates: 3 -> 10 -> 5 -> 2 architecture
output = mlp(input)
```

## Usage Examples

### Example 1: Basic Model with zero_grad()

```python
from core.Value import Value
from micronn.nn import MLP

# Create model
model = MLP(input_size=3, layer_sizes=[10, 2])

# Create input
x = [Value(1.0), Value(2.0), Value(3.0)]

# Forward pass
output = model(x)

# Training step
model.zero_grad()           # Reset gradients
loss = compute_loss(output) # Your loss function
loss.backward()             # Compute gradients

# Update parameters
for param in model.parameters():
    param.data -= 0.01 * param.grad
```

### Example 2: Using Sequential

```python
from micronn.nn import Sequential, LinearLayer

model = Sequential(
    LinearLayer(3, 10),
    LinearLayer(10, 5),
    LinearLayer(5, 2)
)

# All Module methods work
print(f"Parameters: {len(model.parameters())}")
model.zero_grad()
output = model(input)
```

### Example 3: Custom Module

```python
from micronn.nn import Module, LinearLayer

class TwoLayerNet(Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # Automatic parameter tracking!
        self.layer1 = LinearLayer(input_dim, hidden_dim)
        self.layer2 = LinearLayer(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        # Add activation here (e.g., from activation.py)
        x = self.layer2(x)
        return x

# Use it
model = TwoLayerNet(10, 20, 2)
model.zero_grad()  # Works automatically!
output = model(input)
```

### Example 4: Complete Training Loop

```python
from core.Value import Value
from micronn.nn import MLP

# Setup
model = MLP(input_size=2, layer_sizes=[10, 1])
learning_rate = 0.01

# Training data
X_train = [[Value(0.0), Value(1.0)], ...]
y_train = [Value(1.0), ...]

# Training loop
for epoch in range(100):
    total_loss = 0

    for x, y_true in zip(X_train, y_train):
        # Forward
        y_pred = model(x)[0]

        # Loss (MSE)
        loss = (y_pred - y_true) ** 2

        # Backward
        model.zero_grad()  # Zero gradients
        loss.backward()    # Compute gradients

        # Update
        for param in model.parameters():
            param.data -= learning_rate * param.grad

        total_loss += loss.data

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss}")
```

## How It Works: Automatic Parameter Tracking

The `Module` class uses Python's `__setattr__` magic method to automatically detect and register:

1. **Submodules** - Any `Module` instance assigned as an attribute
2. **Parameters** - Any `Value` instance assigned as an attribute
3. **Module lists** - Lists of modules (like `self.layers`)

```python
class Module:
    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value  # Track submodule
        elif isinstance(value, Value):
            self._parameters[name] = value  # Track parameter
        # ...
```

When you call `model.parameters()`, it recursively collects parameters from all registered submodules.

## Benefits Over Manual Parameter Management

### Before (Manual)

```python
class MLP:
    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for layer in self.layers:
            for neuron in layer.neurons:
                for param in neuron.parameters():
                    param.grad = 0.0
```

### After (With Module)

```python
class MLP(Module):
    # parameters() and zero_grad() inherited automatically!
    # Just define forward()
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

## Testing

Run the demo to see everything in action:

```bash
uv run python examples/module_demo.py
```

## Best Practices

1. **Always call `super().__init__()`** in your `__init__` method
2. **Use `zero_grad()` before each backward pass** to clear old gradients
3. **Define computation in `forward()`** method, not `__call__()`
4. **Assign layers as attributes** for automatic tracking
5. **Use Sequential** for simple linear stacks of layers

## Comparison with PyTorch

| Feature            | PyTorch         | MicroNN         |
| ------------------ | --------------- | --------------- |
| Base class         | `nn.Module`     | `Module`        |
| Parameter tracking | Automatic       | Automatic       |
| Zero gradients     | `.zero_grad()`  | `.zero_grad()`  |
| Get parameters     | `.parameters()` | `.parameters()` |
| Sequential         | `nn.Sequential` | `Sequential`    |
| Forward method     | `forward()`     | `forward()`     |

The API is intentionally similar to PyTorch for familiarity!
