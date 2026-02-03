from core.Value import Value
from micronn.nn.module import Module
from typing import Union


class Neuron(Module):
    def __init__(self, input_size: int, weights: Union[list[Value], None]=None, bias: Union[Value, None]=None) -> None:
        super().__init__()
        
        if weights is not None:
            assert len(weights) == input_size, "Weights length must match input size."
        else:
            weights = [Value(0.0) for _ in range(input_size)]
        if bias is not None:
            assert isinstance(bias, Value), "Bias must be a Value instance."
        else:
            bias = Value(0.0)

        self.weights = weights
        self.bias = bias

    def forward(self, x: list[Value]) -> Value:
        # Weighted sum + bias
        act = sum((wi*xi for wi, xi in zip(self.weights, x)), self.bias)
        return act
    
    def parameters(self) -> list[Value]:
        return self.weights + [self.bias]
    
    def __repr__(self) -> str:
        return f"Neuron(input_size={len(self.weights)})"


class Linear(Module):
    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.neurons = [Neuron(input_size) for _ in range(output_size)]

    def forward(self, x: list[Value]) -> list[Value]:
        outs = [neuron(x) for neuron in self.neurons]
        return outs

    def parameters(self) -> list[Value]:
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params
    
    def __repr__(self) -> str:
        return f"Linear(input_size={self.input_size}, output_size={self.output_size})"

    
class LinearModel(Module):
    def __init__(self, input_size: int, layer_sizes: list[int]) -> None:
        super().__init__()
        self.input_size = input_size
        self.layer_sizes = layer_sizes
        sizes = [input_size] + layer_sizes
        self.layers = [Linear(sizes[i], sizes[i+1]) for i in range(len(layer_sizes))]

    def forward(self, x: list[Value]) -> list[Value]:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
    
    def __repr__(self) -> str:
        return f"MLP(input_size={self.input_size}, layer_sizes={self.layer_sizes})"

