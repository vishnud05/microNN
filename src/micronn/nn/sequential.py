from micronn.nn.module import Module
from core.Value import Value
from typing import Union


class Sequential(Module):
    """
    A sequential container for modules.
    Modules will be added in the order they are passed in the constructor.
    The forward() method accepts input and passes it through each module in order.
    
    Example:
        model = Sequential(
            LinearLayer(10, 20),
            ReLU(),
            LinearLayer(20, 10)
        )
        output = model(input)
    """
    
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.layers = list(modules)
        
        # Register all modules for automatic parameter tracking
        for idx, module in enumerate(self.layers):
            self.register_module(f"layer_{idx}", module)
    
    def forward(self, x: Union[list[Value], Value]) -> Union[list[Value], Value]:
        """
        Sequential forward pass through all layers.
        
        Args:
            x: Input (can be single Value or list of Values)
        
        Returns:
            Output after passing through all layers
        """
        for layer in self.layers:
            x = layer(x)
        return x
    
    def append(self, module: Module) -> None:
        """
        Appends a module to the end of the sequence.
        
        Args:
            module: Module to append
        """
        idx = len(self.layers)
        self.layers.append(module)
        self.register_module(f"layer_{idx}", module)
    
    def __repr__(self) -> str:
        """String representation showing all layers."""
        layer_str = "\n  ".join([f"({i}): {layer}" for i, layer in enumerate(self.layers)])
        return f"Sequential(\n  {layer_str}\n)"
    
    def __len__(self) -> int:
        """Returns the number of layers."""
        return len(self.layers)
    
    def __getitem__(self, idx: int) -> Module:
        """Access layer by index."""
        return self.layers[idx]
