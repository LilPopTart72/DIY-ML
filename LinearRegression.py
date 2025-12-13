import numpy as np
import pandas as pd

def loss(m, b, data):
    x = data["X"]
    y = data["Y"]
    return np.mean((y - (m*x + b))**2)

