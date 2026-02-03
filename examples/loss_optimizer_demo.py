"""
Comprehensive example demonstrating loss functions and optimizers in MicroNN
Shows usage patterns for regression and classification tasks
"""

from core.Value import Value
from micronn.nn import (
    Linear, Sequential, ReLU, Sigmoid, Tanh,
    MSELoss, MAELoss, HuberLoss, BCELoss, CrossEntropyLoss,
    SGD, Adam, RMSprop
)


def example_regression_with_mse():
    """Example: Regression task with MSE loss and SGD optimizer"""
    print("=" * 70)
    print("Example 1: Regression with MSE Loss and SGD")
    print("=" * 70)
    
    # Create a simple regression model
    model = Sequential(
        Linear(2, 10),
        ReLU(),
        Linear(10, 1)
    )
    
    # Training data (simple linear relationship: y = 2*x1 + 3*x2)
    X_train = [
        [Value(1.0), Value(2.0)],
        [Value(2.0), Value(1.0)],
        [Value(3.0), Value(3.0)],
        [Value(0.5), Value(1.5)],
    ]
    y_train = [
        [Value(8.0)],   # 2*1 + 3*2 = 8
        [Value(7.0)],   # 2*2 + 3*1 = 7
        [Value(15.0)],  # 2*3 + 3*3 = 15
        [Value(5.5)],   # 2*0.5 + 3*1.5 = 5.5
    ]
    
    # Create loss function and optimizer
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    print(f"Model: {model}")
    print(f"Loss: {loss_fn}")
    print(f"Optimizer: {optimizer}")
    print(f"Number of parameters: {len(model.parameters())}\n")
    
    # Training loop
    print("Training for 5 epochs:")
    for epoch in range(5):
        epoch_loss = 0.0
        
        for x, y in zip(X_train, y_train):
            # Forward pass
            pred = model(x)
            loss = loss_fn(pred, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Update parameters
            optimizer.step()
            
            epoch_loss += loss.data
        
        print(f"Epoch {epoch + 1}: Loss = {epoch_loss / len(X_train):.4f}")
    
    # Test prediction
    test_x = [Value(2.0), Value(2.0)]
    pred = model(test_x)
    expected = 2*2.0 + 3*2.0  # = 10.0
    print(f"\nTest: Input={[v.data for v in test_x]}, "
          f"Prediction={pred[0].data:.4f}, Expected={expected}")
    print()


def example_regression_with_mae():
    """Example: Robust regression with MAE loss and Adam optimizer"""
    print("=" * 70)
    print("Example 2: Regression with MAE Loss and Adam")
    print("=" * 70)
    
    model = Sequential(
        Linear(1, 5),
        Tanh(),
        Linear(5, 1)
    )
    
    # Training data with an outlier
    X_train = [
        [Value(1.0)], [Value(2.0)], [Value(3.0)], 
        [Value(4.0)], [Value(10.0)]  # Outlier
    ]
    y_train = [
        [Value(2.0)], [Value(4.0)], [Value(6.0)], 
        [Value(8.0)], [Value(20.0)]  # Outlier
    ]
    
    loss_fn = MAELoss()  # More robust to outliers than MSE
    optimizer = Adam(model.parameters(), lr=0.01)
    
    print(f"Loss: {loss_fn}")
    print(f"Optimizer: {optimizer}\n")
    
    # Training
    print("Training for 10 epochs:")
    for epoch in range(10):
        total_loss = 0.0
        for x, y in zip(X_train, y_train):
            pred = model(x)
            loss = loss_fn(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
        
        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss / len(X_train):.4f}")
    print()


def example_regression_with_huber():
    """Example: Robust regression with Huber loss"""
    print("=" * 70)
    print("Example 3: Regression with Huber Loss and RMSprop")
    print("=" * 70)
    
    model = Sequential(
        Linear(1, 8),
        ReLU(),
        Linear(8, 1)
    )
    
    X_train = [[Value(x)] for x in [0.0, 1.0, 2.0, 3.0]]
    y_train = [[Value(y)] for y in [0.0, 2.0, 4.0, 6.0]]
    
    loss_fn = HuberLoss(delta=1.0)
    optimizer = RMSprop(model.parameters(), lr=0.01, alpha=0.99)
    
    print(f"Loss: {loss_fn}")
    print(f"Optimizer: {optimizer}\n")
    
    print("Training for 8 epochs:")
    for epoch in range(8):
        total_loss = 0.0
        for x, y in zip(X_train, y_train):
            pred = model(x)
            loss = loss_fn(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
        
        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss / len(X_train):.4f}")
    print()


def example_binary_classification():
    """Example: Binary classification with BCE loss"""
    print("=" * 70)
    print("Example 4: Binary Classification with BCE Loss")
    print("=" * 70)
    
    # Model for binary classification (XOR problem)
    model = Sequential(
        Linear(2, 4),
        Tanh(),
        Linear(4, 1),
        Sigmoid()  # Sigmoid for binary classification
    )
    
    # XOR dataset
    X_train = [
        [Value(0.0), Value(0.0)],
        [Value(1.0), Value(0.0)],
        [Value(0.0), Value(1.0)],
        [Value(1.0), Value(1.0)],
    ]
    y_train = [
        [Value(0.0)],  # 0 XOR 0 = 0
        [Value(1.0)],  # 1 XOR 0 = 1
        [Value(1.0)],  # 0 XOR 1 = 1
        [Value(0.0)],  # 1 XOR 1 = 0
    ]
    
    loss_fn = BCELoss()
    optimizer = Adam(model.parameters(), lr=0.1)
    
    print(f"Task: Learn XOR function")
    print(f"Loss: {loss_fn}")
    print(f"Optimizer: {optimizer}\n")
    
    print("Training for 50 epochs:")
    for epoch in range(50):
        total_loss = 0.0
        for x, y in zip(X_train, y_train):
            pred = model(x)  # Already includes sigmoid
            loss = loss_fn(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(X_train)
            print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")
    
    # Test predictions
    print("\nPredictions:")
    for x, y in zip(X_train, y_train):
        pred = model(x)[0]
        print(f"Input: {[v.data for v in x]} -> "
              f"Prediction: {pred.data:.4f}, Target: {y[0].data}")
    print()


def example_multiclass_classification():
    """Example: Multi-class classification with CrossEntropy loss"""
    print("=" * 70)
    print("Example 5: Multi-Class Classification with CrossEntropy Loss")
    print("=" * 70)
    
    # 3-class classification
    model = Sequential(
        Linear(2, 8),
        ReLU(),
        Linear(8, 3)  # 3 output classes (logits, no softmax)
    )
    
    # Simple 3-class problem
    X_train = [
        [Value(0.0), Value(0.0)],  # Class 0
        [Value(1.0), Value(0.0)],  # Class 1
        [Value(0.0), Value(1.0)],  # Class 1
        [Value(1.0), Value(1.0)],  # Class 2
    ]
    y_train = [0, 1, 1, 2]  # Class indices
    
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.05)
    
    print(f"Task: 3-class classification")
    print(f"Loss: {loss_fn}")
    print(f"Optimizer: {optimizer}\n")
    
    print("Training for 30 epochs:")
    for epoch in range(30):
        total_loss = 0.0
        for x, y in zip(X_train, y_train):
            logits = model(x)  # Raw scores (no softmax)
            loss = loss_fn(logits, Value(y))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss / len(X_train):.4f}")
    
    # Test predictions
    print("\nPredictions (class with highest logit):")
    for x, y in zip(X_train, y_train):
        logits = model(x)
        predicted_class = max(range(len(logits)), key=lambda i: logits[i].data)
        print(f"Input: {[v.data for v in x]} -> "
              f"Predicted: {predicted_class}, True: {y}")
    print()


def example_comparing_optimizers():
    """Compare different optimizers on the same task"""
    print("=" * 70)
    print("Example 6: Comparing Optimizers (SGD vs Adam vs RMSprop)")
    print("=" * 70)
    
    # Simple regression task
    X_train = [[Value(x)] for x in [0.0, 1.0, 2.0, 3.0, 4.0]]
    y_train = [[Value(y)] for y in [0.0, 2.0, 4.0, 6.0, 8.0]]
    
    loss_fn = MSELoss()
    
    optimizers = {
        'SGD': lambda params: SGD(params, lr=0.01, momentum=0.9),
        'Adam': lambda params: Adam(params, lr=0.01),
        'RMSprop': lambda params: RMSprop(params, lr=0.01),
    }
    
    epochs = 20
    
    for opt_name, opt_factory in optimizers.items():
        print(f"\n{opt_name}:")
        
        # Create fresh model for each optimizer
        model = Sequential(Linear(1, 5), ReLU(), Linear(5, 1))
        optimizer = opt_factory(model.parameters())
        
        for epoch in range(epochs):
            total_loss = 0.0
            for x, y in zip(X_train, y_train):
                pred = model(x)
                loss = loss_fn(pred, y)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.data
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch + 1}: Loss = {total_loss / len(X_train):.4f}")
    print()


if __name__ == "__main__":
    example_regression_with_mse()
    example_regression_with_mae()
    example_regression_with_huber()
    example_binary_classification()
    example_multiclass_classification()
    example_comparing_optimizers()
    
    print("=" * 70)
    print("Summary:")
    print("=" * 70)
    print("\nLoss Functions Implemented:")
    print("  • MSELoss - Mean Squared Error (regression)")
    print("  • MAELoss - Mean Absolute Error (robust regression)")
    print("  • HuberLoss - Smooth L1 (robust regression)")
    print("  • BCELoss - Binary Cross Entropy (binary classification)")
    print("  • CrossEntropyLoss - Multi-class classification")
    print("\nOptimizers Implemented:")
    print("  • SGD - Stochastic Gradient Descent (+ momentum)")
    print("  • Adam - Adaptive Moment Estimation")
    print("  • RMSprop - Root Mean Square Propagation")
    print("\nAll integrate seamlessly with the Module system!")
    print("=" * 70)
