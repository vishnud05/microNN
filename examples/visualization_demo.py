"""
Visualization Demo for microNN

This script demonstrates the visualization capabilities of microNN:
1. Network Architecture Diagrams
2. Computation Graph Visualization
3. Forward/Backward Pass Visualization
4. Gradient Flow Analysis
"""

import sys
sys.path.insert(0, 'src')

from core.Value import Value
from micronn.nn.linear import Linear, LinearModel, Neuron
from micronn.nn.sequential import Sequential
from micronn.activation.activation import ReLU, Tanh, Sigmoid
from micronn.nn.loss import MSELoss
from graph.visualizer import (
    NetworkVisualizer,
    draw_computation_graph,
    visualize_model,
    visualize_value,
    save_visualization
)


def demo_simple_computation_graph():
    """Demo 1: Visualize a simple computation graph"""
    print("\n" + "="*60)
    print("Demo 1: Simple Computation Graph")
    print("="*60)
    
    # Create a simple expression: (a + b) * c
    a = Value(2.0)
    b = Value(3.0)
    c = Value(4.0)
    
    result = (a + b) * c
    
    # Visualize
    graph = draw_computation_graph(
        result,
        title="Simple Expression: (a + b) * c",
        show_grad=False
    )
    
    save_visualization(graph, "output/demo1_simple_computation")
    print("Saved: output/demo1_simple_computation.svg")
    
    return graph


def demo_computation_with_gradients():
    """Demo 2: Visualize computation graph with gradients after backward pass"""
    print("\n" + "="*60)
    print("Demo 2: Computation Graph with Gradients")
    print("="*60)
    
    # Create expression and compute gradients
    x = Value(2.0)
    y = Value(3.0)
    
    # f(x, y) = x^2 * y + y^2
    z = (x ** 2) * y + (y ** 2)
    z.backward()
    
    # Visualize with gradient highlighting
    graph = draw_computation_graph(
        z,
        title="f(x,y) = x² * y + y²  (with gradients)",
        show_grad=True,
        highlight_path=True
    )
    
    save_visualization(graph, "output/demo2_gradients")
    print("Saved: output/demo2_gradients.svg")
    print(f"  x.grad = {x.grad:.4f} (∂f/∂x = 2xy = {2*2*3})")
    print(f"  y.grad = {y.grad:.4f} (∂f/∂y = x² + 2y = {4 + 6})")
    
    return graph


def demo_neuron_visualization():
    """Demo 3: Visualize a single neuron"""
    print("\n" + "="*60)
    print("Demo 3: Single Neuron Visualization")
    print("="*60)
    
    # Create a neuron with specific weights
    weights = [Value(0.5), Value(-0.3), Value(0.8)]
    bias = Value(0.1)
    neuron = Neuron(input_size=3, weights=weights, bias=bias)
    
    # Forward pass
    inputs = [Value(1.0), Value(2.0), Value(0.5)]
    output = neuron(inputs)
    
    # Visualize
    graph = draw_computation_graph(
        output,
        title="Single Neuron: w·x + b",
        show_data=True,
        show_grad=False
    )
    
    save_visualization(graph, "output/demo3_neuron")
    print("Saved: output/demo3_neuron.svg")
    print(f"  Output = {output.data:.4f}")
    
    return graph


def demo_linear_layer_architecture():
    """Demo 4: Visualize Linear layer architecture"""
    print("\n" + "="*60)
    print("Demo 4: Linear Layer Architecture")
    print("="*60)
    
    # Create a linear layer
    layer = Linear(input_size=4, output_size=3)
    
    # Visualize architecture
    vis = NetworkVisualizer(layer)
    print(vis.summary())
    
    graph = vis.draw_architecture(
        title="Linear Layer (4 → 3)",
        show_params=True,
        show_shapes=True
    )
    
    save_visualization(graph, "output/demo4_linear_architecture")
    print("Saved: output/demo4_linear_architecture.svg")
    
    return graph


def demo_sequential_network():
    """Demo 5: Visualize Sequential network architecture"""
    print("\n" + "="*60)
    print("Demo 5: Sequential Network Architecture")
    print("="*60)
    
    # Create a multi-layer network
    model = Sequential(
        Linear(4, 8),
        ReLU(),
        Linear(8, 4),
        Tanh(),
        Linear(4, 2),
        Sigmoid()
    )
    
    # Visualize architecture
    vis = NetworkVisualizer(model)
    print(vis.summary())
    
    # Simple view
    graph_simple = vis.draw_architecture(
        title="MLP: 4 → 8 → 4 → 2",
        show_params=True,
        detailed=False
    )
    save_visualization(graph_simple, "output/demo5_sequential_simple")
    print("Saved: output/demo5_sequential_simple.svg")
    
    # Detailed view (shows neurons)
    graph_detailed = vis.draw_architecture(
        title="MLP: 4 → 8 → 4 → 2 (Detailed)",
        show_params=True,
        detailed=True
    )
    save_visualization(graph_detailed, "output/demo5_sequential_detailed")
    print("Saved: output/demo5_sequential_detailed.svg")
    
    return graph_simple


def demo_forward_pass_visualization():
    """Demo 6: Visualize forward pass with actual values"""
    print("\n" + "="*60)
    print("Demo 6: Forward Pass Visualization")
    print("="*60)
    
    # Create a small network
    model = Sequential(
        Linear(2, 3),
        ReLU(),
        Linear(3, 1)
    )
    
    # Initialize with some weights for interesting visualization
    params = model.parameters()
    for i, p in enumerate(params):
        p.data = 0.1 * (i + 1) * ((-1) ** i)
    
    # Forward pass
    inputs = [Value(1.0), Value(2.0)]
    
    vis = NetworkVisualizer(model)
    graph = vis.draw_forward_pass(
        inputs,
        title="Forward Pass: Input [1.0, 2.0]"
    )
    
    save_visualization(graph, "output/demo6_forward_pass")
    print("Saved: output/demo6_forward_pass.svg")
    
    return graph


def demo_training_visualization():
    """Demo 7: Visualize a training step with loss and gradients"""
    print("\n" + "="*60)
    print("Demo 7: Training Step Visualization")
    print("="*60)
    
    # Simple model
    model = Linear(2, 1)
    
    # Initialize weights
    from numpy import float64
    for p in model.parameters():
        p.data = float64(0.5)
    
    # Training data
    x = [Value(1.0), Value(2.0)]
    target = [Value(3.0)]  # Expected output
    
    # Forward pass
    output = model(x)
    
    # Loss
    loss_fn = MSELoss()
    loss = loss_fn(output, target)
    
    # Backward pass
    loss.backward()
    
    # Visualize with gradients
    graph = draw_computation_graph(
        loss,
        title=f"Training Step (Loss = {loss.data:.4f})",
        show_grad=True,
        highlight_path=True,
        rankdir='TB'
    )
    
    save_visualization(graph, "output/demo7_training_step")
    print("Saved: output/demo7_training_step.svg")
    print(f"  Loss = {loss.data:.4f}")
    print("  Gradients computed for all parameters")
    
    return graph


def demo_mlp_architecture():
    """Demo 8: Visualize a complete MLP using LinearModel"""
    print("\n" + "="*60)
    print("Demo 8: Complete MLP Architecture")
    print("="*60)
    
    # Create MLP
    mlp = LinearModel(input_size=3, layer_sizes=[4, 4, 2])
    
    vis = NetworkVisualizer(mlp)
    print(vis.summary())
    
    graph = vis.draw_architecture(
        title="MLP: 3 → 4 → 4 → 2",
        rankdir='LR',
        detailed=False
    )
    
    save_visualization(graph, "output/demo8_mlp")
    print("Saved: output/demo8_mlp.svg")
    
    return graph


def main():
    """Run all visualization demos"""
    import os
    
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    print("\n" + "="*60)
    print("microNN Visualization Engine Demo")
    print("="*60)
    
    demos = [
        demo_simple_computation_graph,
        demo_computation_with_gradients,
        demo_neuron_visualization,
        demo_linear_layer_architecture,
        demo_sequential_network,
        demo_forward_pass_visualization,
        demo_training_visualization,
        demo_mlp_architecture,
    ]
    
    for demo in demos:
        try:
            demo()
        except Exception as e:
            print(f"  Error in {demo.__name__}: {e}")
    
    print("\n" + "="*60)
    print("All demos completed!")
    print("Check the 'output/' directory for visualization files.")
    print("="*60)


if __name__ == "__main__":
    main()
