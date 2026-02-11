"""
Neural Network Visualization Engine for microNN

Provides comprehensive visualization capabilities for neural network graphs:
- Computation graph visualization (Value-level)
- Network architecture diagrams (Module-level)
- Gradient flow visualization
- Parameter statistics display
"""

from graphviz import Digraph
from core.Value import Value
from micronn.nn.module import Module
from typing import Union, Optional, Literal
import colorsys


# ============================================================================
# Color Palette and Styling
# ============================================================================

class StyleConfig:
    """Configuration for visualization styling"""
    
    # Layer type colors (pastel palette)
    LAYER_COLORS = {
        'Linear': '#87CEEB',      # Sky blue
        'Neuron': '#98FB98',      # Pale green
        'ReLU': '#FFB6C1',        # Light pink
        'Tanh': '#DDA0DD',        # Plum
        'Sigmoid': '#F0E68C',     # Khaki
        'Sequential': '#E6E6FA',  # Lavender
        'Input': '#90EE90',       # Light green
        'Output': '#FFA07A',      # Light salmon
        'default': '#D3D3D3',     # Light gray
    }
    
    # Operation colors for computation graph
    OP_COLORS = {
        '+': '#ADD8E6',      # Light blue
        '*': '#90EE90',      # Light green
        '^': '#FFD700',      # Gold
        'exp': '#FFA500',    # Orange
        'abs': '#FF69B4',    # Hot pink
        'tanh': '#DDA0DD',   # Plum
        'relu': '#FFB6C1',   # Light pink
        'sigmoid': '#F0E68C', # Khaki
        'default': '#D3D3D3', # Light gray
    }
    
    # Node shapes
    SHAPES = {
        'value': 'record',
        'operation': 'circle',
        'layer': 'box',
        'neuron': 'circle',
        'input': 'ellipse',
        'output': 'ellipse',
    }


# ============================================================================
# Computation Graph Visualization
# ============================================================================

def trace(root: Value) -> tuple[set, set]:
    """
    Trace through the computation graph starting from root.
    
    Args:
        root: The root Value node to trace from
        
    Returns:
        Tuple of (nodes, edges) sets
    """
    nodes, edges = set(), set()
    
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    
    build(root)
    return nodes, edges


def draw_computation_graph(
    root: Union[Value, list[Value]],
    format: str = 'svg',
    rankdir: Literal['LR', 'TB'] = 'LR',
    show_grad: bool = True,
    show_data: bool = True,
    title: Optional[str] = None,
    highlight_path: bool = False
) -> Digraph:
    """
    Draw the computation graph showing all Value nodes and operations.
    
    Args:
        root: The root Value(s) to trace from (single or list)
        format: Output format ('svg', 'png', etc.)
        rankdir: Graph direction - 'LR' (left-right) or 'TB' (top-bottom)
        show_grad: Whether to show gradient values
        show_data: Whether to show data values
        title: Optional title for the graph
        highlight_path: Highlight the backward pass path
        
    Returns:
        Graphviz Digraph object
    """
    assert rankdir in ['LR', 'TB'], "rankdir must be 'LR' or 'TB'"
    
    # Handle multiple roots
    if isinstance(root, list):
        all_nodes, all_edges = set(), set()
        for r in root:
            nodes, edges = trace(r)
            all_nodes.update(nodes)
            all_edges.update(edges)
        nodes, edges = all_nodes, all_edges
    else:
        nodes, edges = trace(root)
    
    # Create graph
    graph_attrs = {'rankdir': rankdir, 'bgcolor': '#FAFAFA'}
    if title:
        graph_attrs['label'] = title
        graph_attrs['labelloc'] = 't'
        graph_attrs['fontsize'] = '16'
    
    dot = Digraph(format=format, graph_attr=graph_attrs)
    dot.attr('node', fontname='Arial', fontsize='10')
    dot.attr('edge', fontname='Arial', fontsize='9')
    
    for n in nodes:
        # Build label based on options
        label_parts = []
        if show_data:
            label_parts.append(f"data: {n.data:.4f}")
        if show_grad:
            label_parts.append(f"grad: {n.grad:.4f}")
        
        if label_parts:
            label = "{ " + " | ".join(label_parts) + " }"
        else:
            label = "●"
        
        # Determine node color based on gradient magnitude
        if highlight_path and n.grad != 0:
            grad_intensity = min(abs(n.grad) / 2, 1.0)
            color = _gradient_color(grad_intensity)
        else:
            color = '#FFFFFF'
        
        dot.node(
            name=str(id(n)),
            label=label,
            shape='record',
            style='filled',
            fillcolor=color
        )
        
        # Add operation node
        if n._op:
            op_color = StyleConfig.OP_COLORS.get(n._op, StyleConfig.OP_COLORS['default'])
            dot.node(
                name=str(id(n)) + n._op,
                label=n._op,
                shape='circle',
                style='filled',
                fillcolor=op_color,
                width='0.4',
                height='0.4'
            )
            dot.edge(str(id(n)) + n._op, str(id(n)))
    
    for n1, n2 in edges:
        if n2._op:
            dot.edge(str(id(n1)), str(id(n2)) + n2._op)
        else:
            dot.edge(str(id(n1)), str(id(n2)))
    
    return dot


def _gradient_color(intensity: float) -> str:
    """Generate a color based on gradient intensity (red for high, white for low)"""
    # Interpolate between white and red
    r = 255
    g = int(255 * (1 - intensity))
    b = int(255 * (1 - intensity))
    return f'#{r:02x}{g:02x}{b:02x}'


# ============================================================================
# Network Architecture Visualization
# ============================================================================

class NetworkVisualizer:
    """
    Visualizer for neural network architecture.
    
    Provides high-level visualization of network structure showing:
    - Layers and their connections
    - Parameter counts
    - Data flow direction
    """
    
    def __init__(self, model: Module):
        """
        Initialize visualizer with a model.
        
        Args:
            model: The neural network module to visualize
        """
        self.model = model
        self._layer_info = []
        self._analyze_model()
    
    def _analyze_model(self):
        """Analyze the model structure and collect layer information"""
        self._layer_info = []
        self._collect_layers(self.model, prefix="")
    
    def _collect_layers(self, module: Module, prefix: str, depth: int = 0):
        """Recursively collect layer information"""
        layer_type = module.__class__.__name__
        params = module.parameters()
        param_count = len(params)
        
        # Get input/output sizes if available
        input_size = getattr(module, 'input_size', None)
        output_size = getattr(module, 'output_size', None)
        
        # For Sequential, process children
        if hasattr(module, 'layers') and isinstance(module.layers, list):
            self._layer_info.append({
                'name': prefix or 'Model',
                'type': layer_type,
                'params': param_count,
                'depth': depth,
                'input_size': input_size,
                'output_size': output_size,
                'is_container': True
            })
            for i, layer in enumerate(module.layers):
                layer_name = f"{prefix}.{i}" if prefix else str(i)
                self._collect_layers(layer, layer_name, depth + 1)
        elif hasattr(module, '_modules') and module._modules:
            self._layer_info.append({
                'name': prefix or 'Model',
                'type': layer_type,
                'params': param_count,
                'depth': depth,
                'input_size': input_size,
                'output_size': output_size,
                'is_container': True
            })
            for name, submodule in module._modules.items():
                layer_name = f"{prefix}.{name}" if prefix else name
                self._collect_layers(submodule, layer_name, depth + 1)
        else:
            self._layer_info.append({
                'name': prefix or layer_type,
                'type': layer_type,
                'params': param_count,
                'depth': depth,
                'input_size': input_size,
                'output_size': output_size,
                'is_container': False
            })
    
    def draw_architecture(
        self,
        format: str = 'svg',
        rankdir: Literal['LR', 'TB'] = 'TB',
        show_params: bool = True,
        show_shapes: bool = True,
        title: Optional[str] = None,
        detailed: bool = False
    ) -> Digraph:
        """
        Draw the network architecture diagram.
        
        Args:
            format: Output format ('svg', 'png', etc.)
            rankdir: Graph direction - 'LR' or 'TB'
            show_params: Show parameter counts
            show_shapes: Show input/output shapes
            title: Optional title
            detailed: Show individual neurons (for small networks)
            
        Returns:
            Graphviz Digraph object
        """
        graph_attrs = {
            'rankdir': rankdir,
            'bgcolor': '#FAFAFA',
            'splines': 'ortho',
            'nodesep': '0.5',
            'ranksep': '0.8'
        }
        if title:
            graph_attrs['label'] = title
            graph_attrs['labelloc'] = 't'
            graph_attrs['fontsize'] = '20'
            graph_attrs['fontname'] = 'Arial Bold'
        
        dot = Digraph(format=format, graph_attr=graph_attrs)
        dot.attr('node', fontname='Arial', fontsize='11')
        dot.attr('edge', fontname='Arial', fontsize='9', color='#666666')
        
        if detailed:
            return self._draw_detailed(dot, show_params)
        else:
            return self._draw_simple(dot, show_params, show_shapes)
    
    def _draw_simple(self, dot: Digraph, show_params: bool, show_shapes: bool) -> Digraph:
        """Draw simplified architecture (layers as boxes)"""
        # Filter to non-container layers only
        layers = [l for l in self._layer_info if not l['is_container']]
        
        if not layers:
            layers = self._layer_info
        
        prev_node = None
        
        for i, layer in enumerate(layers):
            node_id = f"layer_{i}"
            layer_type = layer['type']
            color = StyleConfig.LAYER_COLORS.get(layer_type, StyleConfig.LAYER_COLORS['default'])
            
            # Build label
            label_lines = [f"<b>{layer_type}</b>"]
            
            if show_shapes:
                if layer['input_size'] and layer['output_size']:
                    label_lines.append(f"{layer['input_size']} → {layer['output_size']}")
                elif layer['output_size']:
                    label_lines.append(f"out: {layer['output_size']}")
            
            if show_params and layer['params'] > 0:
                label_lines.append(f"params: {layer['params']}")
            
            label = '<' + '<br/>'.join(label_lines) + '>'
            
            dot.node(
                node_id,
                label=label,
                shape='box',
                style='filled,rounded',
                fillcolor=color,
                penwidth='2'
            )
            
            if prev_node:
                dot.edge(prev_node, node_id)
            
            prev_node = node_id
        
        return dot
    
    def _draw_detailed(self, dot: Digraph, show_params: bool) -> Digraph:
        """Draw detailed architecture showing individual neurons"""
        # Collect all Linear layers with their neuron structure
        linear_layers = []
        other_layers = []
        
        for layer in self._layer_info:
            if layer['type'] == 'Linear':
                linear_layers.append(layer)
            elif not layer['is_container'] and layer['type'] != 'Neuron':
                other_layers.append(layer)
        
        # Draw layer by layer
        prev_nodes = None
        layer_idx = 0
        
        # Add input layer
        if linear_layers and linear_layers[0]['input_size']:
            input_size = linear_layers[0]['input_size']
            with dot.subgraph(name='cluster_input') as c:
                c.attr(label='Input', style='rounded', bgcolor='#E8F5E9')
                input_nodes = []
                for j in range(min(input_size, 10)):  # Limit display
                    node_id = f"input_{j}"
                    c.node(node_id, label=f'x{j}', shape='circle', 
                           style='filled', fillcolor='#90EE90', width='0.5')
                    input_nodes.append(node_id)
                if input_size > 10:
                    c.node('input_more', label='...', shape='plaintext')
                prev_nodes = input_nodes
        
        # Process layers
        for layer in self._layer_info:
            if layer['is_container']:
                continue
            
            layer_type = layer['type']
            color = StyleConfig.LAYER_COLORS.get(layer_type, StyleConfig.LAYER_COLORS['default'])
            
            if layer_type == 'Linear':
                output_size = layer['output_size'] or 1
                with dot.subgraph(name=f'cluster_layer_{layer_idx}') as c:
                    c.attr(label=f'{layer_type}\n({layer["input_size"]}→{output_size})', 
                           style='rounded', bgcolor='#E3F2FD')
                    current_nodes = []
                    for j in range(min(output_size, 10)):
                        node_id = f"layer_{layer_idx}_n{j}"
                        c.node(node_id, label='', shape='circle',
                               style='filled', fillcolor=color, width='0.4')
                        current_nodes.append(node_id)
                    if output_size > 10:
                        c.node(f'layer_{layer_idx}_more', label='...', shape='plaintext')
                
                # Connect to previous layer
                if prev_nodes:
                    for pn in prev_nodes:
                        for cn in current_nodes:
                            dot.edge(pn, cn, color='#CCCCCC', penwidth='0.5')
                
                prev_nodes = current_nodes
                layer_idx += 1
            
            elif layer_type in ['ReLU', 'Tanh', 'Sigmoid']:
                # Activation layers - add as labels on edges
                if prev_nodes:
                    # Add activation indicator
                    act_id = f"act_{layer_idx}"
                    dot.node(act_id, label=layer_type, shape='diamond',
                            style='filled', fillcolor=color, width='0.6', height='0.4')
                    
                    for pn in prev_nodes:
                        dot.edge(pn, act_id, color='#666666')
                    
                    prev_nodes = [act_id]
                layer_idx += 1
        
        return dot
    
    def summary(self) -> str:
        """
        Generate a text summary of the network architecture.
        
        Returns:
            String containing the network summary
        """
        lines = ["=" * 60]
        lines.append("Network Architecture Summary")
        lines.append("=" * 60)
        
        total_params = 0
        
        for layer in self._layer_info:
            indent = "  " * layer['depth']
            type_str = layer['type']
            
            if layer['input_size'] and layer['output_size']:
                shape_str = f"({layer['input_size']} → {layer['output_size']})"
            else:
                shape_str = ""
            
            param_str = f"params: {layer['params']}" if layer['params'] else ""
            
            lines.append(f"{indent}{type_str} {shape_str} {param_str}".strip())
            
            if not layer['is_container']:
                total_params += layer['params']
        
        lines.append("-" * 60)
        lines.append(f"Total Parameters: {total_params}")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def draw_forward_pass(
        self,
        inputs: list[Value],
        format: str = 'svg',
        title: Optional[str] = None
    ) -> Digraph:
        """
        Visualize a forward pass through the network with actual data.
        
        Args:
            inputs: Input values to pass through the network
            format: Output format
            title: Optional title
            
        Returns:
            Graphviz Digraph object showing the computation
        """
        # Run forward pass
        outputs = self.model(inputs)
        
        # Make sure outputs is a list
        if not isinstance(outputs, list):
            outputs = [outputs]
        
        # Draw the computation graph
        return draw_computation_graph(
            outputs,
            format=format,
            title=title or "Forward Pass Visualization",
            show_grad=False,
            show_data=True
        )
    
    def draw_backward_pass(
        self,
        loss: Value,
        format: str = 'svg',
        title: Optional[str] = None
    ) -> Digraph:
        """
        Visualize the backward pass showing gradient flow.
        
        Args:
            loss: The loss value after backward() has been called
            format: Output format
            title: Optional title
            
        Returns:
            Graphviz Digraph object showing gradients
        """
        return draw_computation_graph(
            loss,
            format=format,
            title=title or "Backward Pass - Gradient Flow",
            show_grad=True,
            show_data=True,
            highlight_path=True
        )


# ============================================================================
# Utility Functions
# ============================================================================

def visualize_model(model: Module, **kwargs) -> Digraph:
    """
    Convenience function to quickly visualize a model.
    
    Args:
        model: Neural network module
        **kwargs: Additional arguments passed to draw_architecture
        
    Returns:
        Graphviz Digraph object
    """
    vis = NetworkVisualizer(model)
    return vis.draw_architecture(**kwargs)


def visualize_value(value: Union[Value, list[Value]], **kwargs) -> Digraph:
    """
    Convenience function to quickly visualize a computation graph.
    
    Args:
        value: Value or list of Values to visualize
        **kwargs: Additional arguments passed to draw_computation_graph
        
    Returns:
        Graphviz Digraph object
    """
    return draw_computation_graph(value, **kwargs)


def save_visualization(graph: Digraph, filename: str, view: bool = False):
    """
    Save a visualization to file.
    
    Args:
        graph: Graphviz Digraph object
        filename: Output filename (without extension)
        view: Whether to open the file after saving
    """
    graph.render(filename, view=view, cleanup=True)


# ============================================================================
# Export for backward compatibility
# ============================================================================

# Keep the original draw_dot function available
draw_dot = draw_computation_graph
