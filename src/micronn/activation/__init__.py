"""
Activation functions for MicroNN

Two ways to use activations:

1. Module classes (for Sequential):
   from micronn.activation import ReLU, Tanh, Sigmoid
   model = Sequential(Linear(10, 20), ReLU(), Linear(20, 5))

2. Functional API (for manual use):
   from micronn.activation import activation
   output = activation.relu(x)
"""

from micronn.activation.activation import Activation, ReLU, Tanh, Sigmoid, activation

__all__ = [
    'Activation',  # The class with static methods
    'ReLU',        # Module wrapper for Sequential
    'Tanh',        # Module wrapper for Sequential  
    'Sigmoid',     # Module wrapper for Sequential
    'activation',  # Singleton instance for functional API
]
