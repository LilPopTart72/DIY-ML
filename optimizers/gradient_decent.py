import numpy as np

def gradient_descent(
    m: float, b: float, lr: float,
    x: np.ndarray, y: np.ndarray
    ) -> tuple[float, float]:
    """
    Computes the gradients of the slope (m) and intercept (b) for a 
    simple linear regression model with respect to mean squared error (MSE).
    These gradients are used to update m and b in gradient descent.

    Parameters:
        m (float): Current slope of the line.
        b (float): Current y-intercept of the line.
        x (np.ndarray): Input feature values.
        y (np.ndarray): Target values.

    Returns:
        grad_m (float): Gradient of the slope (∂MSE/∂m).
        grad_b (float): Gradient of the intercept (∂MSE/∂b).
    """
    n = len(x)
    
    if n == 0:
        raise ValueError("x must not be empty")
    
    y_pred = m * x + b
    dm = (-2 / n) * np.sum(x * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)
    
    m -= lr * dm
    b -= lr * db
    
    return m, b