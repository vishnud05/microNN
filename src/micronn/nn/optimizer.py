"""
Optimizers for MicroNN neural networks
Implements common gradient descent optimization algorithms
"""

from core.Value import Value
from typing import List
from numpy import float64, sqrt


class Optimizer:
    """Base class for all optimizers"""
    
    def __init__(self, parameters: List[Value], lr: float = 0.01):
        """
        Args:
            parameters: List of model parameters to optimize
            lr: Learning rate
        """
        self.parameters = parameters
        self.lr = lr
    
    def step(self):
        """
        Performs a single optimization step (parameter update).
        Should be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement step()")
    
    def zero_grad(self):
        """Sets gradients of all parameters to zero"""
        for param in self.parameters:
            param.grad = float64(0.0)


class SGD(Optimizer):
    """
    Stochastic Gradient Descent Optimizer
    
    The most basic optimizer - updates parameters in the opposite direction of gradients.
    
    Formula: θ = θ - lr * ∇θ
    
    With momentum:
        v = momentum * v - lr * ∇θ
        θ = θ + v
    
    Args:
        parameters: List of parameters to optimize
        lr: Learning rate (default: 0.01)
        momentum: Momentum factor (default: 0.0)
        weight_decay: L2 regularization factor (default: 0.0)
    
    Example:
        optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
        
        for epoch in range(epochs):
            output = model(input)
            loss = loss_fn(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    """
    
    def __init__(self, parameters: List[Value], lr: float = 0.01, 
                 momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        
        # Initialize velocity for momentum
        if self.momentum > 0:
            self.velocity = [float64(0.0) for _ in parameters]
    
    def step(self):
        """Performs a single optimization step"""
        for i, param in enumerate(self.parameters):
            # Add weight decay (L2 regularization)
            grad = param.grad
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
            
            # Apply momentum if enabled
            if self.momentum > 0:
                self.velocity[i] = float64(self.momentum * self.velocity[i] - self.lr * grad)
                param.data = param.data + self.velocity[i]
            else:
                # Standard SGD update
                param.data = param.data - self.lr * grad
    
    def __repr__(self) -> str:
        return f"SGD(lr={self.lr}, momentum={self.momentum}, weight_decay={self.weight_decay})"


class Adam(Optimizer):
    """
    Adam (Adaptive Moment Estimation) Optimizer
    
    Combines ideas from RMSprop and momentum. Computes adaptive learning rates
    for each parameter using estimates of first and second moments of gradients.
    
    Formula:
        m = β₁ * m + (1 - β₁) * ∇θ           # First moment (mean)
        v = β₂ * v + (1 - β₂) * (∇θ)²        # Second moment (variance)
        m̂ = m / (1 - β₁ᵗ)                    # Bias correction
        v̂ = v / (1 - β₂ᵗ)                    # Bias correction
        θ = θ - lr * m̂ / (√v̂ + ε)
    
    Args:
        parameters: List of parameters to optimize
        lr: Learning rate (default: 0.001)
        betas: Coefficients for computing running averages (default: (0.9, 0.999))
        eps: Term for numerical stability (default: 1e-8)
        weight_decay: L2 regularization factor (default: 0.0)
    
    Example:
        optimizer = Adam(model.parameters(), lr=0.001)
        
        for epoch in range(epochs):
            output = model(input)
            loss = loss_fn(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    """
    
    def __init__(self, parameters: List[Value], lr: float = 0.001,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        
        # Initialize first moment (mean) and second moment (variance)
        self.m = [float64(0.0) for _ in parameters]  # First moment
        self.v = [float64(0.0) for _ in parameters]  # Second moment
        self.t = 0  # Time step
    
    def step(self):
        """Performs a single optimization step"""
        self.t += 1
        
        for i, param in enumerate(self.parameters):
            # Add weight decay
            grad = param.grad
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
            
            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            
            # Update biased second raw moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad * grad)
            
            # Compute bias-corrected first moment estimate
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            
            # Compute bias-corrected second raw moment estimate
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            param.data = param.data - self.lr * m_hat / (float64(sqrt(float(v_hat))) + self.eps)
    
    def __repr__(self) -> str:
        return f"Adam(lr={self.lr}, betas=({self.beta1}, {self.beta2}), eps={self.eps})"


class RMSprop(Optimizer):
    """
    RMSprop (Root Mean Square Propagation) Optimizer
    
    Maintains a moving average of squared gradients and divides the gradient
    by the root of this average. Helps deal with vanishing/exploding gradients.
    
    Formula:
        v = α * v + (1 - α) * (∇θ)²
        θ = θ - lr * ∇θ / (√v + ε)
    
    Args:
        parameters: List of parameters to optimize
        lr: Learning rate (default: 0.01)
        alpha: Smoothing constant for moving average (default: 0.99)
        eps: Term for numerical stability (default: 1e-8)
        weight_decay: L2 regularization factor (default: 0.0)
        momentum: Momentum factor (default: 0.0)
    
    Example:
        optimizer = RMSprop(model.parameters(), lr=0.01, alpha=0.99)
        
        for epoch in range(epochs):
            output = model(input)
            loss = loss_fn(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    """
    
    def __init__(self, parameters: List[Value], lr: float = 0.01,
                 alpha: float = 0.99, eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum: float = 0.0):
        super().__init__(parameters, lr)
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum = momentum
        
        # Initialize moving average of squared gradients
        self.v = [float64(0.0) for _ in parameters]
        
        # Initialize momentum buffer if needed
        if self.momentum > 0:
            self.buf = [float64(0.0) for _ in parameters]
    
    def step(self):
        """Performs a single optimization step"""
        for i, param in enumerate(self.parameters):
            # Add weight decay
            grad = param.grad
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
            
            # Update moving average of squared gradients
            self.v[i] = float64(self.alpha * self.v[i] + (1 - self.alpha) * (grad * grad))
            
            # Compute update
            update = grad / (float64(sqrt(float(self.v[i]))) + self.eps)
            
            # Apply momentum if enabled
            if self.momentum > 0:
                self.buf[i] = float64(self.momentum * self.buf[i] + update)
                param.data = param.data - self.lr * self.buf[i]
            else:
                param.data = param.data - self.lr * update
    
    def __repr__(self) -> str:
        return f"RMSprop(lr={self.lr}, alpha={self.alpha}, eps={self.eps}, momentum={self.momentum})"
