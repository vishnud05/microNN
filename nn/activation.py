from core.core import Value

class Activation:
  @staticmethod
  def tanh(x: Value) -> Value:
    e = (2*x).exp()
    val = (e-1) / (e+1)
    out = Value(val.data, _prev=(x,), _op='tanh')
    def _backward():
      x.grad += (1 - out.data ** 2) * out.grad
    out._backward = _backward
    return out
  
  @staticmethod
  def relu(x: Value) -> Value:
    out = Value(max(0, x.data), _prev=(x,), _op='relu')
    def _backward():
      x.grad += out.data * out.grad
    out._backward = _backward
    return out

  @staticmethod
  def sigmoid(x: Value) -> Value:
    out = Value((1 / (1 + (-x).exp())).data, _prev=(x,), _op='sigmoid')
    def _backward():
      x.grad += out.data * (1 - out.data) * out.grad
    out._backward = _backward
    return out

