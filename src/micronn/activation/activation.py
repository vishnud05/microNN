from core.Value import Value
from micronn.nn.module import Module

class Activation:
  @staticmethod
  def _tanh(x: Value) -> Value:
    e = (2*x).exp()
    val = (e-1) / (e+1)
    out = Value(val.data, _prev=(x,), _op='tanh')
    def _backward():
      x.grad += (1 - out.data ** 2) * out.grad
    out._backward = _backward
    
    return out

  @staticmethod
  def _relu(x: Value) -> Value:
    out = Value(max(0, x.data), _prev=(x,), _op='relu')
    def _backward():
      x.grad += out.data * out.grad
    out._backward = _backward
    return out
  
  @staticmethod
  def _sigmoid(x: Value) -> Value:
    val = 1 / (1 + (-x).exp())
    out = Value(val.data, _prev=(x,), _op='sigmoid')
    def _backward():
      x.grad += (out.data * (1 - out.data)) * out.grad
    out._backward = _backward
    return out

  


# Module wrapper classes for use in Sequential
class ReLU(Module):
  """ReLU activation module for use in Sequential"""
  def __init__(self):
    super().__init__()
  
  def forward(self, x: Value | list[Value]) -> list[Value]:
    if isinstance(x, list):
      return [Activation._relu(xi) for xi in x]
    return [Activation._relu(x)]
  
  def __repr__(self) -> str:
    return "ReLU()"


class Tanh(Module):
  """Tanh activation module for use in Sequential"""
  def __init__(self):
    super().__init__()
  
  def forward(self, x: Value | list[Value]) -> list[Value]:
    if isinstance(x, list):
      return [Activation._tanh(xi) for xi in x]
    return[Activation._tanh(x)]
  
  def __repr__(self) -> str:
    return "Tanh()"


class Sigmoid(Module):
  """Sigmoid activation module for use in Sequential"""
  def __init__(self):
    super().__init__()
  
  def forward(self, x: Value | list[Value]) -> list[Value]:
    if isinstance(x, list):
      return [Activation._sigmoid(xi) for xi in x]
    return [Activation._sigmoid(x)]
  
  def __repr__(self) -> str:
    return "Sigmoid()"


# Create singleton instances for functional API
activation = Activation()
