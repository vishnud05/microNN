"""
Loss functions for MicroNN neural networks
Includes common losses for regression and classification tasks
"""

from core.Value import Value
from micronn.nn.module import Module
from typing import Union
from math import log as math_log


class Loss(Module):
    """Base class for loss functions"""
    def __init__(self):
        super().__init__()
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        raise NotImplementedError("Subclasses must implement forward()")
    
    def __call__(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        return self.forward(predictions, targets)


class MSELoss(Loss):
    """
    Mean Squared Error Loss (L2 Loss)
    
    Commonly used for regression tasks.
    Formula: (1/n) * Σ(y_pred - y_true)²
    
    Args:
        predictions: Predicted values (single Value or list)
        targets: Target values (single Value or list)
    
    Returns:
        Loss value
    
    Example:
        loss_fn = MSELoss()
        loss = loss_fn(predictions, targets)
        loss.backward()
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        # Ensure inputs are lists
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]
        
        assert len(predictions) == len(targets), "Predictions and targets must have same length"
        
        # Compute squared errors
        n = len(predictions)
        squared_errors = [(pred - target) ** 2 for pred, target in zip(predictions, targets)]
        
        # Mean of squared errors
        total_loss = sum(squared_errors, Value(0.0))
        mse = total_loss / n
        
        return mse
    
    def __repr__(self) -> str:
        return "MSELoss()"


class MAELoss(Loss):
    """
    Mean Absolute Error Loss (L1 Loss)
    
    Commonly used for regression tasks when you want robustness to outliers.
    Formula: (1/n) * Σ|y_pred - y_true|
    
    Args:
        predictions: Predicted values (single Value or list)
        targets: Target values (single Value or list)
    
    Returns:
        Loss value
    
    Example:
        loss_fn = MAELoss()
        loss = loss_fn(predictions, targets)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        # Ensure inputs are lists
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]
        
        assert len(predictions) == len(targets), "Predictions and targets must have same length"
        
        # Compute absolute errors
        n = len(predictions)
        abs_errors = [(pred - target).abs() for pred, target in zip(predictions, targets)]
        
        # Mean of absolute errors
        total_loss = sum(abs_errors, Value(0.0))
        mae = total_loss / n
        
        return mae
    
    def __repr__(self) -> str:
        return "MAELoss()"


class HuberLoss(Loss):
    """
    Huber Loss (Smooth L1 Loss)
    
    Combines MSE and MAE - quadratic for small errors, linear for large errors.
    More robust to outliers than MSE.
    
    Formula:
        0.5 * (y_pred - y_true)² if |y_pred - y_true| <= delta
        delta * (|y_pred - y_true| - 0.5 * delta) otherwise
    
    Args:
        delta: Threshold where loss transitions from quadratic to linear
    
    Example:
        loss_fn = HuberLoss(delta=1.0)
        loss = loss_fn(predictions, targets)
    """
    
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        # Ensure inputs are lists
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]
        
        assert len(predictions) == len(targets), "Predictions and targets must have same length"
        
        n = len(predictions)
        losses = []
        
        for pred, target in zip(predictions, targets):
            diff = pred - target
            abs_diff = diff.abs()
            
            # Check if abs_diff <= delta (using data for comparison)
            if abs_diff.data <= self.delta:
                # Quadratic region: 0.5 * diff²
                loss = Value(0.5) * (diff ** 2)
            else:
                # Linear region: delta * (|diff| - 0.5 * delta)
                loss = Value(self.delta) * (abs_diff - Value(0.5 * self.delta))
            
            losses.append(loss)
        
        # Mean loss
        total_loss = sum(losses, Value(0.0))
        return total_loss / n
    
    def __repr__(self) -> str:
        return f"HuberLoss(delta={self.delta})"


class BCELoss(Loss):
    """
    Binary Cross Entropy Loss
    
    Used for binary classification tasks.
    Formula: -(1/n) * Σ[y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred)]
    
    Note: Predictions should be in range (0, 1) - apply sigmoid before this loss!
    
    Args:
        predictions: Predicted probabilities (single Value or list) in range (0, 1)
        targets: Target labels (single Value or list), typically 0 or 1
    
    Returns:
        Loss value
    
    Example:
        loss_fn = BCELoss()
        predictions = sigmoid(model(x))  # Apply sigmoid first!
        loss = loss_fn(predictions, targets)
    """
    
    def __init__(self):
        super().__init__()
        self.eps = 1e-7  # Small epsilon to avoid log(0)
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        # Ensure inputs are lists
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]
        
        assert len(predictions) == len(targets), "Predictions and targets must have same length"
        
        n = len(predictions)
        losses = []
        
        for pred, target in zip(predictions, targets):
            # Clamp predictions to avoid log(0)
            pred_clamped_data = max(self.eps, min(1.0 - self.eps, float(pred.data)))
            pred_clamped = Value(pred_clamped_data)
            
            # BCE formula: -[y*log(p) + (1-y)*log(1-p)]
            # Using natural log approximation: log(x) ≈ ln(x) = log_e(x)
            log_pred = Value(math_log(pred_clamped.data))
            log_one_minus_pred = Value(math_log(1.0 - pred_clamped.data))
            
            loss = Value(-1.0) * (target * log_pred + (Value(1.0) - target) * log_one_minus_pred)
            losses.append(loss)
        
        # Mean loss
        total_loss = sum(losses, Value(0.0))
        return total_loss / n
    
    def __repr__(self) -> str:
        return "BCELoss()"


class CrossEntropyLoss(Loss):
    """
    Cross Entropy Loss for Multi-Class Classification
    
    Combines log softmax and negative log likelihood.
    Formula: -Σ(y_true * log(softmax(y_pred)))
    
    Note: This applies softmax internally, so pass raw logits (unnormalized scores).
    
    Args:
        predictions: Raw logits (list of Values) - one per class
        targets: Target class index or one-hot encoded (list of Values)
    
    Returns:
        Loss value
    
    Example:
        loss_fn = CrossEntropyLoss()
        logits = model(x)  # Raw scores, no softmax!
        loss = loss_fn(logits, target_class_idx)
    """
    
    def __init__(self):
        super().__init__()
        self.eps = 1e-7
    
    def _softmax(self, logits: list[Value]) -> list[Value]:
        """Apply softmax to convert logits to probabilities"""
        # Subtract max for numerical stability
        max_logit = max(logit.data for logit in logits)
        exp_logits = [(logit - Value(max_logit)).exp() for logit in logits]
        sum_exp = sum(exp_logits, Value(0.0))
        
        return [exp_logit / sum_exp for exp_logit in exp_logits]
    
    def forward(self, predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
        """
        Args:
            predictions: List of logits (one per class) or single Value
            targets: Either one-hot vector (list of Values) or will be treated as such
        """
        # Ensure predictions is a list
        if not isinstance(predictions, list):
            predictions = [predictions]
        
        # Apply softmax to get probabilities
        probs = self._softmax(predictions)
        
        # Handle targets - if single value, create one-hot encoding
        if not isinstance(targets, list):
            # Assume it's a class index stored as Value.data
            class_idx = int(targets.data) if isinstance(targets, Value) else int(targets)
            one_hot = [Value(1.0 if i == class_idx else 0.0) for i in range(len(predictions))]
        else:
            # Check if it's a list of Values or a single-element list that should be treated as index
            if len(targets) == 1 and not isinstance(targets[0], Value):
                # Single integer in list - treat as class index
                class_idx = int(targets[0])
                one_hot = [Value(1.0 if i == class_idx else 0.0) for i in range(len(predictions))]
            else:
                one_hot = targets
        
        assert len(probs) == len(one_hot), "Predictions and targets must have same length"
        
        # Cross entropy: -Σ(y_true * log(y_pred))
        losses = []
        for prob, target in zip(probs, one_hot):
            # Clamp probability to avoid log(0)
            prob_clamped_data = max(self.eps, float(prob.data))
            log_prob = Value(math_log(prob_clamped_data))
            losses.append(target * log_prob)
        
        total_loss = sum(losses, Value(0.0))
        return Value(-1.0) * total_loss
    
    def __repr__(self) -> str:
        return "CrossEntropyLoss()"


# Functional API
def mse_loss(predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
    """Functional interface for MSE loss"""
    return MSELoss()(predictions, targets)

def mae_loss(predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
    """Functional interface for MAE loss"""
    return MAELoss()(predictions, targets)

def huber_loss(predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]], delta: float = 1.0) -> Value:
    """Functional interface for Huber loss"""
    return HuberLoss(delta=delta)(predictions, targets)

def bce_loss(predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
    """Functional interface for BCE loss"""
    return BCELoss()(predictions, targets)

def cross_entropy_loss(predictions: Union[Value, list[Value]], targets: Union[Value, list[Value]]) -> Value:
    """Functional interface for Cross Entropy loss"""
    return CrossEntropyLoss()(predictions, targets)
