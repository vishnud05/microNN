"""
MicroNN Neural Network Module
PyTorch-like neural network building blocks
"""

from micronn.nn.module import Module
from micronn.nn.linear import Neuron, Linear, LinearModel
from micronn.nn.sequential import Sequential
from micronn.activation import ReLU, Tanh, Sigmoid
from micronn.nn.loss import (
    Loss, MSELoss, MAELoss, HuberLoss, BCELoss, CrossEntropyLoss,
    mse_loss, mae_loss, huber_loss, bce_loss, cross_entropy_loss
)
from micronn.nn.optimizer import Optimizer, SGD, Adam, RMSprop

__all__ = [
    # Core
    'Module',
    'Neuron',
    'Linear',
    'LinearModel',
    'Sequential',
    # Activations
    'ReLU',
    'Tanh',
    'Sigmoid',
    # Losses
    'Loss',
    'MSELoss',
    'MAELoss',
    'HuberLoss',
    'BCELoss',
    'CrossEntropyLoss',
    'mse_loss',
    'mae_loss',
    'huber_loss',
    'bce_loss',
    'cross_entropy_loss',
    # Optimizers
    'Optimizer',
    'SGD',
    'Adam',
    'RMSprop',
]
