# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import LinearRegression as reg

#Vars
data = pd.read_csv('Data\dataset1_strong_linear.csv')
m = 2
b = 2
l = 0.001
epochs = 100

m, b = reg.trainLinearRegression(epochs, m, b, l, data)

# Display the first few rows of the dataset
x_vals = np.linspace(data['X'].min(), data['X'].max(), 100)
y_vals = m * x_vals + b

plt.scatter(data['X'], data['Y'], s=20, label='data', color="black")
plt.plot(x_vals, y_vals, label=f'fit: y={m:.3f}x+{b:.3f}', linewidth=2, color="red")
plt.legend()
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
    