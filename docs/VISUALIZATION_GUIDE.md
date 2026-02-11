# microNN Visualization Guide

This guide covers the visualization capabilities of microNN for understanding neural network structures and computation graphs.

## Table of Contents

1. [Overview](#overview)
2. [Installation Requirements](#installation-requirements)
3. [Computation Graph Visualization](#computation-graph-visualization)
4. [Network Architecture Visualization](#network-architecture-visualization)
5. [Training Visualization](#training-visualization)
6. [API Reference](#api-reference)
7. [Examples](#examples)

---

## Overview

microNN provides a powerful visualization engine that can render:

- **Computation Graphs**: Low-level view of Value operations and data flow
- **Network Architectures**: High-level view of layers and connections
- **Gradient Flow**: Visualization of backpropagation paths
- **Training Steps**: Combined view of forward/backward passes

All visualizations use [Graphviz](https://graphviz.org/) for rendering and can be exported to SVG, PNG, or PDF formats.

---

## Installation Requirements

```bash
# Install graphviz library
pip install graphviz

# You also need Graphviz installed on your system
# Windows: Download from https://graphviz.org/download/
# Linux: sudo apt-get install graphviz
# macOS: brew install graphviz
```

---

## Computation Graph Visualization

### Basic Usage

```python
from core.Value import Value
from graph.visualizer import draw_computation_graph, save_visualization

# Create a computation
a = Value(2.0)
b = Value(3.0)
c = (a + b) * a

# Visualize
graph = draw_computation_graph(c, title="My Computation")
save_visualization(graph, "my_graph")  # Saves as my_graph.svg
```

### With Gradients

```python
# Compute gradients
c.backward()

# Visualize with gradient highlighting
graph = draw_computation_graph(
    c,
    show_grad=True,      # Show gradient values
    highlight_path=True   # Highlight gradient flow
)
```

### Options

| Parameter        | Type              | Default  | Description             |
| ---------------- | ----------------- | -------- | ----------------------- |
| `root`           | Value/list[Value] | required | Root value(s) to trace  |
| `format`         | str               | 'svg'    | Output format           |
| `rankdir`        | 'LR'/'TB'         | 'LR'     | Graph direction         |
| `show_grad`      | bool              | True     | Show gradient values    |
| `show_data`      | bool              | True     | Show data values        |
| `title`          | str               | None     | Graph title             |
| `highlight_path` | bool              | False    | Highlight backward path |

---

## Network Architecture Visualization

### Using NetworkVisualizer

```python
from micronn.nn.sequential import Sequential
from micronn.nn.linear import Linear
from micronn.activation.activation import ReLU
from graph.visualizer import NetworkVisualizer

# Create a model
model = Sequential(
    Linear(4, 8),
    ReLU(),
    Linear(8, 2)
)

# Create visualizer
vis = NetworkVisualizer(model)

# Print text summary
print(vis.summary())

# Draw architecture diagram
graph = vis.draw_architecture(
    title="My Neural Network",
    show_params=True,
    detailed=False
)
graph.render("network_architecture", view=True)
```

### Simple vs Detailed View

**Simple View** (default): Shows layers as boxes with shapes and parameter counts

```python
graph = vis.draw_architecture(detailed=False)
```

**Detailed View**: Shows individual neurons and connections

```python
graph = vis.draw_architecture(detailed=True)
```

### Architecture Options

| Parameter     | Type      | Default | Description              |
| ------------- | --------- | ------- | ------------------------ |
| `format`      | str       | 'svg'   | Output format            |
| `rankdir`     | 'LR'/'TB' | 'TB'    | Graph direction          |
| `show_params` | bool      | True    | Show parameter counts    |
| `show_shapes` | bool      | True    | Show input/output shapes |
| `title`       | str       | None    | Graph title              |
| `detailed`    | bool      | False   | Show neurons             |

---

## Training Visualization

### Forward Pass

```python
inputs = [Value(1.0), Value(2.0)]

vis = NetworkVisualizer(model)
graph = vis.draw_forward_pass(inputs, title="Forward Pass")
```

### Backward Pass (Gradient Flow)

```python
from micronn.nn.loss import MSELoss

# Forward pass
output = model(inputs)

# Compute loss
loss_fn = MSELoss()
loss = loss_fn(output, targets)

# Backward pass
loss.backward()

# Visualize gradient flow
graph = vis.draw_backward_pass(loss, title="Gradient Flow")
```

---

## API Reference

### Core Functions

#### `draw_computation_graph(root, **kwargs)`

Draw the full computation graph from a Value or list of Values.

#### `trace(root) -> (nodes, edges)`

Trace the computation graph and return all nodes and edges.

#### `save_visualization(graph, filename, view=False)`

Save a Graphviz graph to file.

### Convenience Functions

#### `visualize_model(model, **kwargs)`

Quick visualization of a model's architecture.

```python
from graph.visualizer import visualize_model

graph = visualize_model(model, title="Quick View")
```

#### `visualize_value(value, **kwargs)`

Quick visualization of a computation graph.

```python
from graph.visualizer import visualize_value

result = a * b + c
graph = visualize_value(result)
```

### NetworkVisualizer Class

```python
class NetworkVisualizer:
    def __init__(self, model: Module)
    def summary(self) -> str
    def draw_architecture(self, **kwargs) -> Digraph
    def draw_forward_pass(self, inputs, **kwargs) -> Digraph
    def draw_backward_pass(self, loss, **kwargs) -> Digraph
```

---

## Examples

### Example 1: XOR Network

```python
from micronn.nn.sequential import Sequential
from micronn.nn.linear import Linear
from micronn.activation.activation import Tanh
from graph.visualizer import NetworkVisualizer

# XOR requires hidden layer
model = Sequential(
    Linear(2, 4),
    Tanh(),
    Linear(4, 1)
)

vis = NetworkVisualizer(model)
print(vis.summary())

# Save architecture
graph = vis.draw_architecture(title="XOR Network")
graph.render("xor_network")
```

### Example 2: Gradient Analysis

```python
from core.Value import Value
from graph.visualizer import draw_computation_graph

# Sigmoid approximation
x = Value(0.5)
sigmoid = 1 / (1 + (-x).exp())
sigmoid.backward()

graph = draw_computation_graph(
    sigmoid,
    title=f"Sigmoid({x.data}) = {sigmoid.data:.4f}, grad = {x.grad:.4f}",
    show_grad=True,
    highlight_path=True
)
graph.render("sigmoid_gradient")
```

### Example 3: Comparing Architectures

```python
from graph.visualizer import visualize_model

# Shallow network
shallow = Sequential(Linear(10, 1))

# Deep network
deep = Sequential(
    Linear(10, 8),
    ReLU(),
    Linear(8, 4),
    ReLU(),
    Linear(4, 1)
)

# Compare
g1 = visualize_model(shallow, title="Shallow")
g2 = visualize_model(deep, title="Deep")

g1.render("shallow_net")
g2.render("deep_net")
```

---

## Color Coding

The visualizer uses consistent colors:

### Layer Types

| Layer   | Color        |
| ------- | ------------ |
| Linear  | Sky Blue     |
| ReLU    | Light Pink   |
| Tanh    | Plum         |
| Sigmoid | Khaki        |
| Input   | Light Green  |
| Output  | Light Salmon |

### Operations

| Operation     | Color       |
| ------------- | ----------- |
| + (add)       | Light Blue  |
| \* (multiply) | Light Green |
| ^ (power)     | Gold        |
| exp           | Orange      |
| tanh          | Plum        |
| relu          | Light Pink  |

---

## Tips

1. **Large Networks**: Use `detailed=False` for networks with many neurons
2. **Debugging**: Use `show_grad=True` and `highlight_path=True` to trace gradient issues
3. **Direction**: Use `rankdir='TB'` for deep networks, `rankdir='LR'` for wide networks
4. **Export**: Use `format='png'` for documents, `format='svg'` for web

---

## Running the Demo

```bash
cd microNN
python examples/visualization_demo.py
```

This creates example visualizations in the `output/` directory.
