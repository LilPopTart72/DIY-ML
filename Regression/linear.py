import numpy as np
from losses.mse import mse
from optimizers.gradient_decent import gradient_descent


class LinearRegression:
    def __init__(
        self, m: float = 0.0, b: float = 0.0, 
        lr: float = 0.01, epochs: int = 1000):
        
        if lr < 0:
            raise ValueError("lr must be > 0")
        if epochs <= 0:
            raise ValueError("epochs must be > 0")
        
        self.lr = lr
        self.epochs = epochs
        self.m = m
        self.b = b
        self.loss_history = []
        self.m_history = []
        self.b_history = []
        
    def fit(self, x: np.ndarray, y:np.ndarray) -> None:
        for _ in range(self.epochs):
            self.m, self.b = gradient_descent(self.m, self.b, self.lr, x, y)
            self.m_history.append(self.m)
            self.b_history.append(self.b)
            
            y_pred = self.predict(x)
            self.loss_history.append(mse(y, y_pred))
        
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.m * x + self.b