from core.Value import Value
from typing import Any


class Module:
    """
    Base class for all neural network modules.
    Similar to PyTorch's nn.Module, provides automatic parameter tracking
    and gradient management.
    """
    
    def __init__(self) -> None:
        self._modules: dict[str, Module] = {}
        self._parameters: dict[str, Value] = {}
    
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Forward pass. Subclasses should implement forward() method.
        """
        return self.forward(*args, **kwargs)
    
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """
        Define the computation performed at every call.
        Should be overridden by all subclasses.
        """
        raise NotImplementedError("Subclasses must implement forward() method")
    
    def parameters(self) -> list[Value]:
        """
        Returns a list of all parameters in the module and its submodules.
        This recursively collects parameters from all child modules.
        """
        params = []
        
        # Add direct parameters
        params.extend(self._parameters.values())
        
        # Add parameters from submodules
        for module in self._modules.values():
            params.extend(module.parameters())
        
        return params
    
    def zero_grad(self) -> None:
        """
        Sets gradients of all parameters to zero.
        Should be called before a backward pass.
        """
        from numpy import float64
        for param in self.parameters():
            param.grad = float64(0.0)
    
    def register_parameter(self, name: str, param: Value) -> None:
        """
        Adds a parameter to the module.
        
        Args:
            name: Name of the parameter
            param: Parameter value
        """
        self._parameters[name] = param
    
    def register_module(self, name: str, module: 'Module') -> None:
        """
        Adds a child module to the current module.
        
        Args:
            name: Name of the child module
            module: The module to add
        """
        self._modules[name] = module
    
    def __setattr__(self, name: str, value: Any) -> None:
        """
        Automatically register Module and Value instances as submodules/parameters.
        This allows for automatic parameter tracking when you assign attributes.
        """
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Value):
            self._parameters[name] = value
        elif isinstance(value, list):
            # Handle lists of modules (for storing layers)
            if value and isinstance(value[0], Module):
                for i, module in enumerate(value):
                    self._modules[f"{name}_{i}"] = module
        
        object.__setattr__(self, name, value)
    
    def __repr__(self) -> str:
        """String representation of the module."""
        return f"{self.__class__.__name__}()"
