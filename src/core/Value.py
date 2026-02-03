from __future__ import annotations
from typing import Tuple, Union
from numpy import float64
from math import exp, log

class Value:
  

  def __init__(self, data:Union[int, float, float64], _prev:Tuple=(), _op:str=''):
    self.data:float64 = float64(data)
    self.grad:float64 = float64(0.0)
    self._backward = lambda: None
    self._prev: Tuple = _prev
    self._op: str = _op

  def __add__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    out = Value(self.data + other.data, _prev=(self, other), _op='+')
    def _backward():
      self.grad += 1.0 * out.grad
      other.grad += 1.0 * out.grad
    out._backward = _backward
    return out

  def __mul__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    out = Value(self.data * other.data, _prev=(self, other), _op='*')
    def _backward():
      self.grad += other.data * out.grad
      other.grad += self.data * out.grad
    out._backward = _backward
    return out
    
  def __pow__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    
    # Special handling for integer powers (works with negative base)
    if isinstance(other.data, (int, float)) and float(other.data) == int(other.data):
      # Integer power - can handle negative base
      out = Value(self.data ** other.data, _prev=(self, other), _op='^')
      def _backward():
        self.grad += (other.data * self.data ** (other.data - 1)) * out.grad
        # For integer powers of negative bases, gradient wrt exponent is complex
        # We skip it for simplicity (typically exponent is constant anyway)
      out._backward = _backward
      return out
    else:
      # Non-integer power - requires positive base for real result
      assert self.data > 0.0, 'Invalid Operation: Non-integer exponent requires positive base'
      out = Value(self.data ** other.data, _prev=(self, other), _op='^')
      def _backward():
        self.grad += (other.data * self.data ** (other.data - 1)) * out.grad
        other.grad += out.data * log(self.data) * out.grad
      out._backward = _backward
      return out
  
  def exp(self) -> Value:
    out = Value(float(exp(self.data)), _prev=(self,), _op='exp')
    def _backward():
      self.grad += out.data * out.grad
    out._backward = _backward
    return out
  
  def abs(self) -> Value:
    """Absolute value operation"""
    out = Value(abs(self.data), _prev=(self,), _op='abs')
    def _backward():
      # Derivative of abs(x) is sign(x) = x/|x| for x != 0
      self.grad += (1.0 if self.data >= 0 else -1.0) * out.grad
    out._backward = _backward
    return out

  def backward(self):
    self.grad = float64(1.0)
    topo = []
    visited = set()
    def build_topo(self):
      if self not in visited:
        visited.add(self)
        for child in self._prev:
          build_topo(child)
        topo.append(self)
        
    build_topo(self)
    for node in reversed(topo):
      node._backward()
    
  def __sub__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    return self + (other * -1.0)
  
  def __truediv__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    return self * (other **(-1.0))
  
  def __neg__(self) -> Value:
    return self * (-1.0)

  def __radd__(self, other: Union[Value, int, float]) -> Value:
    return self.__add__(other)

  def __rmul__(self, other: Union[Value, int, float]) -> Value:
    return self.__mul__(other)
  
  def __rsub__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    return other + (-self)
  
  def __rtruediv__(self, other: Union[Value, int, float]) -> Value:
    other = Value(other) if isinstance(other, (int, float)) else other
    return other * (self ** (-1.0))

  def __repr__(self):
    return f'Value(data:{self.data})'