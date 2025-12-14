import numpy as np
import matplotlib.pyplot as plt

def meanSquaredError(m, b, data):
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
    prevLoss = 100000000
    for i in range(epochs):
        grad_m, grad_b = gradientDecent(m, b, data)
        m = m - l * grad_m
        b = b - l * grad_b
        loss = meanSquaredError(m, b, data)
        print(f"m: {m:.10f}, b: {b:.10f}, epoch: {i}, loss: {loss:.10f}, Grad M: {grad_m:.3e}, Grad b: {grad_b:.3e}")
        
        if(prevLoss - loss < 1e-10): return m, b
        prevLoss = loss
    return m,b

def TestLinearRegression(m, b, data):
    x = data["X"]
    y = data["Y"]
    for i in range(len(x)):
        y_true = y.iloc[i]
        y_pred = m * x.iloc[i] + b
        error = y_true - y_pred
        print(f"Y: {y_true:.3f}, Y Prediction: {y_pred:.3f}, Error: {error:.3f}")
    print(f"Average Error: {meanSquaredError(m, b, data)}")
    
def showPlot(m, b, data):
    # Fit the Regression Line To the Data
    x_vals = np.linspace(data['X'].min(), data['X'].max(), 100)
    y_vals = m * x_vals + b

    # Display The Data
    plt.scatter(data['X'], data['Y'], s=20, label='data', color="black")
    plt.plot(x_vals, y_vals, label=f'fit: y={m:.3f}x+{b:.3f}', linewidth=2, color="red")
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.show()
    