# Imports
import pandas as pd
import LinearRegression as reg

#Data 
data = pd.read_csv('Data\dataset1_strong_linear.csv')
train_data = data.iloc[:int(0.8 * len(data))]
test_data = data.iloc[int(0.8 * len(data)):]

# Variable
m = 2
b = 2
l = 0.001
epochs = 100000

#Train and Test Linear Regression
m, b = reg.trainLinearRegression(epochs, m, b, l, train_data)
reg.TestLinearRegression(m, b, test_data )

#Display interactive MattplotLib Scatter Plot and Regression Line
reg.showPlot(m, b, data)