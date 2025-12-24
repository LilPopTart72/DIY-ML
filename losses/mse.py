import numpy as np

def mse(
    y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
    """
    Computes the Mean Squared Error (MSE) for a simple linear regression model.

    Parameters:
        m (float): Slope of the line.
        b (float): Intercept of the line.
        x (np.ndarray): Input feature values.
        y (np.ndarray): Target values.

    Returns:
        float: Mean squared error between predicted and actual values.
    """
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty")
    
    return np.mean((y_true - y_pred)**2)