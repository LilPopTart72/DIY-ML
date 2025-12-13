import numpy as np
import pandas as pd

def loss(m, b, data):
    x = data["X"]
    y = data["Y"]
    return np.mean((y - (m*x + b))**2)

def gradientDecent(m, b, data):
    x = data["X"]
    y = data["Y"]
    preds = m * x + b
    error = y - preds
    grad_m = -2*np.mean(x * error)
    grad_b = -2*np.mean(error)
    
    return grad_m, grad_b

def trainLinearRegression(epochs, m, b, l , data):
    for i in range(epochs):
        grad_m, grad_b = gradientDecent(m, b, data)
        m = m - l * grad_m
        b = b - l * grad_b
        print(f"m: {m:.3f}, b: {b:.3f}, epoch: {i}, loss: {loss(m, b, data):.10f}, Grad M: {grad_m}, Grad b: {grad_b}")
    return m,b