# Imports
import pandas as pd
import matplotlib.pyplot as plt
import LinearRegression as reg

#Load Data with Pandas
data = pd.read_csv('Data\dataset1_strong_linear.csv')

#Split Data
train_data = data.iloc[:int(0.8 * len(data))]
test_data = data.iloc[int(0.8 * len(data)):]

#Variables
m = 0
b = 0
l = 0.005
epochs = 1000000
log_interval = 10
normalize = True
early_stop = True

#Train and Test Linear Regression
results = reg.train_linear_regression(epochs, m, b, l, train_data, log_interval, normalize, early_stop)
test = reg.test_linear_regression(results['m'], results['b'], test_data)

reg.print_results(results, test)

#Display interactive MattplotLib Scatter Plot and Regression Line
reg.plot_training_results(results, test, data)