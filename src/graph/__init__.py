"""
Graph visualization module for microNN

Provides tools for visualizing:
- Computation graphs (Value-level operations)
- Neural network architectures (Module-level structure)
"""

from graph.visualizer import (
    # Main visualizer class
    NetworkVisualizer,
    
    # Computation graph functions
    draw_computation_graph,
    trace,
    
    # Convenience functions
    visualize_model,
    visualize_value,
    save_visualization,
    
    # Styling
    StyleConfig,
    
    # Backward compatibility
    draw_dot,
)

# Legacy import
from graph.draw import draw_dot as _legacy_draw_dot

__all__ = [
    'NetworkVisualizer',
    'draw_computation_graph',
    'trace',
    'visualize_model',
    'visualize_value',
    'save_visualization',
    'StyleConfig',
    'draw_dot',
]
