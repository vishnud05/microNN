# Loss Functions and Optimizers - Implementation Summary

## Implemented Loss Functions

### Regression Losses

1. **MSELoss (Mean Squared Error)**
   - Formula: `(1/n) * Σ(y_pred - y_true)²`
   - Use case: Standard regression tasks
   - Sensitive to outliers

2. **MAELoss (Mean Absolute Error)**
   - Formula: `(1/n) * Σ|y_pred - y_true|`
   - Use case: Robust regression (less sensitive to outliers)
   - L1 Loss

3. **HuberLoss (Smooth L1)**
   - Quadratic for small errors, linear for large errors
   - Use case: Robust regression with smooth gradients
   - Combines MSE and MAE benefits

### Classification Losses

4. **BCELoss (Binary Cross Entropy)**
   - Formula: `-Σ[y*log(p) + (1-y)*log(1-p)]`
   - Use case: Binary classification
   - Requires sigmoid activation

5. **CrossEntropyLoss**
   - Combines softmax and negative log likelihood
   - Use case: Multi-class classification
   - Accepts raw logits (applies softmax internally)

## Implemented Optimizers

### 1. SGD (Stochastic Gradient Descent)

```python
SGD(parameters, lr=0.01, momentum=0.9, weight_decay=0.0)
```

- Basic gradient descent with optional momentum
- Weight decay for L2 regularization
- Most widely used and understood

### 2. Adam (Adaptive Moment Estimation)

```python
Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
```

- Adaptive learning rates per parameter
- Combines momentum and RMSprop ideas
- Often works well out-of-the-box

### 3. RMSprop (Root Mean Square Propagation)

```python
RMSprop(parameters, lr=0.01, alpha=0.99, eps=1e-8, momentum=0.0)
```

- Adaptive learning rates based on moving average of squared gradients
- Good for non-stationary objectives
- Works well with RNNs

## Usage Examples

### Complete Training Loop

```python
from micronn.nn import Linear, Sequential, ReLU, MSELoss, Adam
from core.Value import Value

# Create model
model = Sequential(
    Linear(2, 10),
    ReLU(),
    Linear(10, 1)
)

# Setup
loss_fn = MSELoss()
optimizer = Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(epochs):
    for x, y in data:
        # Forward
        pred = model(x)
        loss = loss_fn(pred, y)

        # Backward
        optimizer.zero_grad()  # Can use model.zero_grad() too!
        loss.backward()

        # Update
        optimizer.step()
```

### Using Different Loss Functions

```python
# Regression with MSE
loss_fn = MSELoss()

# Robust regression with MAE
loss_fn = MAELoss()

# Smooth robust regression
loss_fn = HuberLoss(delta=1.0)

# Binary classification (after sigmoid)
model_with_sigmoid = Sequential(Linear(10, 1), Sigmoid())
loss_fn = BCELoss()

# Multi-class classification (with raw logits)
model = Sequential(Linear(10, 3))  # 3 classes
loss_fn = CrossEntropyLoss()
loss = loss_fn(logits, Value(class_index))  # class_index = 0, 1, or 2
```

### Comparing Optimizers

```python
# SGD with momentum
optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam (often best default choice)
optimizer = Adam(model.parameters(), lr=0.001)

# RMSprop
optimizer = RMSprop(model.parameters(), lr=0.01, alpha=0.99)
```

## Key Features

### 1. Integration with Module System

- All losses inherit from `Module` base class
- Optimizers work with `model.parameters()`
- Can use `model.zero_grad()` or `optimizer.zero_grad()`

### 2. Functional API

```python
from micronn.nn import mse_loss, mae_loss

loss = mse_loss(predictions, targets)  # Direct function call
```

### 3. Type Safety

- Proper type annotations throughout
- Compatible with Value autograd system
- No type errors

### 4. Flexible Input Handling

- Accepts single Value or list of Values
- CrossEntropyLoss accepts int or one-hot encoding
- Automatic shape handling

## Implementation Details

### Added to Value Class

- `abs()` method for proper absolute value computation with gradients
- Fixed `__pow__` to handle integer powers of negative numbers
- Removed debug print statements from `backward()`

### Files Modified/Created

- `src/micronn/nn/loss.py` - All loss functions
- `src/micronn/nn/optimizer.py` - All optimizers
- `src/micronn/nn/__init__.py` - Updated exports
- `examples/loss_optimizer_demo.py` - Comprehensive examples

## Tested Examples

All examples run successfully:

1. ✅ Regression with MSE + SGD
2. ✅ Robust regression with MAE + Adam
3. ✅ Regression with Huber + RMSprop
4. ✅ Binary classification with BCE
5. ✅ Multi-class classification with CrossEntropy
6. ✅ Optimizer comparison

## Best Practices

1. **Choose the right loss:**
   - MSE for standard regression
   - MAE/Huber for robust regression
   - BCE for binary classification (with sigmoid)
   - CrossEntropy for multi-class (with raw logits)

2. **Choose the right optimizer:**
   - Adam: good default, adaptive learning rates
   - SGD with momentum: proven, simple, works well tuned
   - RMSprop: good for RNNs and non-stationary objectives

3. **Always call `zero_grad()`** before `backward()`

4. **Learning rate tuning:**
   - Adam: typically 0.001 - 0.0001
   - SGD: typically 0.01 - 0.1 (with momentum)
   - RMSprop: typically 0.001 - 0.01

## Integration Complete

The loss functions and optimizers integrate seamlessly with the entire MicroNN ecosystem:

- Module system with automatic parameter tracking
- Activation functions (ReLU, Tanh, Sigmoid)
- Sequential container for building models
- Value autograd system for backpropagation
