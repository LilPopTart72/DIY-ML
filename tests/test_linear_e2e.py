from Regression.linear import LinearRegression
import pandas as pd
import matplotlib.pyplot as plt


#Load Data with Pandas
data = pd.read_csv('Data/dataset1_strong_linear.csv')

#Split Data
train_data = data.iloc[:int(0.8 * len(data))]
test_data = data.iloc[int(0.8 * len(data)):]

Modal = LinearRegression(0, 0, 0.01, 10000
                         )

Modal.fit(train_data['X'], train_data['Y'])

for i in range(len(Modal.loss_history)):
    print(f"Epoch: {i}, M: {Modal.m_history[i]}, B: {Modal.b_history[i]}, Loss: {Modal.loss_history[i]},")
print(f"\nFinal Traing Results\n\nTotal Epochs: {len(Modal.loss_history)}\nEquation: y = {Modal.m} * x + {Modal.b}\nFinal Loss: {Modal.loss_history[-1]}")

preds = Modal.predict(test_data['X'])

    