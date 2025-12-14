#Imports
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Private Functions
def r2_score(
    y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
    """
    Computes the coefficient of determination (R-squared) for a set of predictions.

    The R-squared value indicates how well the predicted values approximate the true values.
    A value of 1.0 indicates perfect prediction, while 0.0 indicates that the model
    does not explain any of the variance in the data.

    Parameters:
        y_true (np.ndarray or pd.Series): True target values.
        y_pred (np.ndarray or pd.Series): Predicted values from the model.

    Returns:
        float: R-squared value.
    """
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - ss_res/ss_tot

def mean_squared_error(
    m: float, b: float, x: np.ndarray, y: np.ndarray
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
    return np.mean((y - (m*x + b))**2)

def gradient_descent(
    m: float, b: float, x: np.ndarray, y: np.ndarray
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
    error = y - (m * x + b)
    grad_m = -2*np.mean(x * error)
    grad_b = -2*np.mean(error)
    
    return grad_m, grad_b

# Public Functions
def train_linear_regression(
    epochs: int, m: float, b: float, l: float, data: pd.DataFrame, log_interval: int=1,
    normalize: bool = True, early_stop: bool = True
    ) -> dict:
    """
    Train a simple linear regression model using gradient descent.

    This function performs iterative updates on the slope (m) and intercept (b)
    to minimize the mean squared error (MSE) between predicted and actual values.
    Optionally, it can normalize the data, log intermediate results, and use early stopping.

    Parameters
    ----------
    epochs : int
        Maximum number of iterations for training.
    m : float
        Initial slope of the line.
    b : float
        Initial intercept of the line.
    l : float
        Learning rate for gradient descent updates.
    data : pd.DataFrame
        Training dataset containing columns 'X' (features) and 'Y' (target values).
    log_interval : int, optional (default=1)
        Interval (in epochs) at which to record training metrics such as loss and gradients.
    normalize : bool, optional (default=True)
        Whether to normalize the input features and target values before training.
    early_stop : bool, optional (default=True)
        If True, stop training early when the change in loss is negligible for 30 consecutive checks.

    Returns
    -------
    dict
        Dictionary containing:
        - 'm': Final slope of the trained model.
        - 'b': Final intercept of the trained model.
        - 'm_history': List of slope values at each logged epoch.
        - 'b_history': List of intercept values at each logged epoch.
        - 'loss_history': List of mean squared errors at each logged epoch.
        - 'grad_m_history': List of gradient values for the slope at each logged epoch.
        - 'grad_b_history': List of gradient values for the intercept at each logged epoch.
        - 'epoch_history': List of epoch numbers corresponding to logged metrics.
        - 'normalize_stats': Dictionary containing mean and standard deviation of X and Y (if normalization was applied).
        - 'epochs': The total number of epochs executed (may be less than `epochs` if early stopping occurred).
    """
    #Variables
    prev_loss = 100000000
    wait = 0
    train_results = {
        "m": 0.0,
        "b": 0.0,
        "m_history": [],
        "b_history": [],
        "loss_history": [],
        "grad_m_history": [],
        "grad_b_history": [],
        "epoch_history": []
    }
    
    #Normalize and turn to numpy arrays
    if normalize:
        mean_x, std_x = data['X'].mean(), data['X'].std()
        mean_y, std_y = data['Y'].mean(), data['Y'].std()

        x = ((data['X'] - mean_x) / std_x).to_numpy()
        y = ((data['Y'] - mean_y) / std_y).to_numpy()
    else:
        x = data['X'].to_numpy()
        y = data['Y'].to_numpy()
    
    #Training Time
    for i in range(epochs):
        
        #Grab Gradient Decent Values and recalculate the New M and B values
        grad_m, grad_b = gradient_descent(m, b, x, y)
        m = m - l * grad_m
        b = b - l * grad_b
        
        #Compute the loss
        loss = mean_squared_error(m, b, x, y)
        
        #Break if change of loss is negligible
        if early_stop:
            if(abs(prev_loss - loss) < 1e-7 * loss): 
                wait += 1
            if wait > 30:
                train_results["epochs"] = i
                break
        
        #Update History in Result
        if i % log_interval == 0:
            train_results["m_history"].append(m)
            train_results["b_history"].append(b)
            train_results["loss_history"].append(loss)
            train_results["grad_m_history"].append(grad_m)
            train_results["grad_b_history"].append(grad_b)
            train_results["epoch_history"].append(i)
        
        #Update Vars
        prev_loss = loss
        l = l * 0.999
    
    # Unnormalize the Trained Data
    if normalize:
        m = (std_y / std_x) * m
        b = std_y * b + mean_y - m * mean_x
    
    #Add final Values to Results  
    train_results["m"] = m
    train_results["b"] = b
    train_results["normalize_stats"] = {"mean_x": mean_x, "std_x": std_x, "mean_y": mean_y, "std_y": std_y}
    
    return train_results

def test_linear_regression(
    m: float, b: float, data: pd.DataFrame
    ) -> dict:
    """
    Evaluate a linear regression model on a dataset.

    This function calculates predicted values, residuals, mean squared error (MSE), 
    and R-squared (R²) for a given slope and intercept. It returns a dictionary containing 
    all relevant metrics for further analysis or plotting.

    Parameters
    ----------
    m : float
        Slope of the linear regression model.
    b : float
        Intercept of the linear regression model.
    data : pd.DataFrame
        DataFrame containing the dataset with columns 'X' (input features) and 'Y' (target values).

    Returns
    -------
    dict
        A dictionary containing:
        - 'x': Input feature values (numpy array).
        - 'y': True target values (numpy array).
        - 'y_pred': Predicted values based on the model (numpy array).
        - 'error': Residuals, calculated as y - y_pred (numpy array).
        - 'mse': Mean squared error of the predictions (float).
        - 'r2': R-squared value of the predictions (float).
    """
    
    x = data["X"].to_numpy()
    y = data["Y"].to_numpy()
    y_pred = m * x + b
    
    test_results = {
        "x": x,
        "y": y,
        "y_pred": y_pred,
        "error": y - y_pred,
        "mse": mean_squared_error(m, b, x, y),
        "r2": r2_score(y, y_pred)
    }
    
    return test_results
        
def plot_training_results(
    training: dict, test: dict, data: pd.DataFrame
    ) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    """
    Plot training and testing results for a linear regression model.

    This function creates a 4x2 grid of plots showing:
    1. Training loss over epochs.
    2. Slope (m) evolution over epochs.
    3. Intercept (b) evolution over epochs.
    4. Gradients of m and b over epochs.
    5. Test data: Actual vs Predicted values.
    6. Test data: Residuals vs X values.
    7. Regression line plotted against the original dataset.

    Parameters
    ----------
    training : dict
        Dictionary containing training results with keys:
        - 'epochs': List of logged epoch numbers.
        - 'loss_history': List of loss values per logged epoch.
        - 'm_history': List of slope values per logged epoch.
        - 'b_history': List of intercept values per logged epoch.
        - 'grad_m_history': List of slope gradients per logged epoch.
        - 'grad_b_history': List of intercept gradients per logged epoch.
        - 'm': Final slope after training.
        - 'b': Final intercept after training.

    test : dict
        Dictionary containing testing results with keys:
        - 'x': Input feature values of the test set.
        - 'y': True target values of the test set.
        - 'y_pred': Predicted target values.
        - 'error': Residuals (y - y_pred).

    data : pd.DataFrame
        Original dataset containing columns 'X' and 'Y', used to display the regression line.

    Returns
    -------
    None
        Displays the plots using matplotlib but does not return any values.
    """
    # ------------------------
    # TRAINING PLOTS
    # ------------------------
    if training:
        # Loss
        axes[0, 0].plot(training["epoch_history"], training["loss_history"])
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("MSE")

        # Slope (m)
        axes[0, 1].plot(training["epoch_history"], training["m_history"])
        axes[0, 1].set_title("Slope (m)")
        axes[0, 1].set_xlabel("Epoch")

        # Intercept (b)
        axes[1, 0].plot(training["epoch_history"], training["b_history"])
        axes[1, 0].set_title("Intercept (b)")
        axes[1, 0].set_xlabel("Epoch")

        # Gradients
        axes[1, 1].plot(training["epoch_history"], training["grad_m_history"], label="∂L/∂m")
        axes[1, 1].plot(training["epoch_history"], training["grad_b_history"], label="∂L/∂b")
        axes[1, 1].set_title("Gradients")
        axes[1, 1].legend()

    # ------------------------
    # TEST DATA PLOTS
    # ------------------------

    if test:
        y_true = test["y"]
        y_pred = test["y_pred"]
        residuals = test["error"]

        # Actual vs Predicted
        axes[2, 0].scatter(y_true, y_pred, s=20)
        axes[2, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], linestyle="--")
        axes[2, 0].set_title("Actual vs Predicted (Test)")
        axes[2, 0].set_xlabel("Actual Y")
        axes[2, 0].set_ylabel("Predicted Y")

        # Residuals vs X
        axes[2, 1].scatter(test['x'], residuals, s=20)
        axes[2, 1].axhline(0, linestyle="--")
        axes[2, 1].set_title("Residuals vs X (Test)")
        axes[2, 1].set_xlabel("X")
        axes[2, 1].set_ylabel("Error")
    
    # ------------------------
    # REGRESSION LINE
    # ------------------------
    
    if data is not None:
        # Fit the Regression Line To the Data
        x_vals = np.linspace(data['X'].min(), data['X'].max(), 100)
        y_vals = training['m'] * x_vals + training['b']

        # Display The Data
        axes[3, 0].scatter(data['X'], data['Y'], s=20, label='data', color="black")
        axes[3, 0].plot(x_vals, y_vals, label=f"fit: y = {training['m']:.3f} * x + {training['b']:.3f}", linewidth=2, color="red")
        axes[3, 0].legend()
        axes[3, 0].set_title("Training and Test Results")
        axes[3, 0].set_xlabel('X')
        axes[3, 0].set_ylabel('Y')
        axes[3, 1].axis('off')

    plt.tight_layout()
    plt.show()
    
def print_results(
    training: dict, test: dict
    ) -> None:
    """
    Print detailed training and testing results for a linear regression model.

    This function displays:
    - Training history including epoch, slope (m), intercept (b), 
      loss (MSE), and gradients.
    - Final trained model parameters.
    - Test set predictions, errors, and overall performance metrics (MSE and R²).

    Parameters
    ----------
    training : dict
        Dictionary containing training results with the following keys:
        - 'm_history': List of slope values per logged epoch.
        - 'b_history': List of intercept values per logged epoch.
        - 'loss_history': List of MSE values per logged epoch.
        - 'grad_m_history': List of slope gradients per logged epoch.
        - 'grad_b_history': List of intercept gradients per logged epoch.
        - 'epoch_history': List of epoch numbers corresponding to the logged values.
        - 'm': Final slope after training.
        - 'b': Final intercept after training.
        - 'epochs': Total number of epochs executed.
    
    test : dict
        Dictionary containing testing results with the following keys:
        - 'y': True target values from the test set.
        - 'y_pred': Predicted values from the model.
        - 'error': Difference between true and predicted values.
        - 'mse': Mean squared error over the test set.
        - 'r2': R-squared value for the test set predictions.

    Returns
    -------
    None
        The function prints results to the console but does not return any values.
    """
    #Print Linear Regression Training
    if training:
        print(f"\n----------Training Data----------\n")
        for i in range(len(training['m_history'])):
            print(f"Epoch: {training['epoch_history'][i]}, M: {training['m_history'][i]:3f}, B: {training['b_history'][i]:3f}, Loss: {training['loss_history'][i]:10f}, Grad M: {training['grad_m_history'][i]:5e}, Grad B: {training['grad_b_history'][i]:5e}")
        print(f"\nTotal Epochs: {training['epochs']}, Ending Equation: y={training['m']:3f}x+{training['b']:3f}\n")

    #Print Linear Regression Test
    if test:
        print(f"\n----------Testing Data----------\n")
        for i in range(len(test['y'])):
            print(f"Actual: {test['y'][i]:6f}, Predicted: {test['y_pred'][i]:6f}, Error: {test['error'][i]:6f}")
        print(f"\nMSE: {test['mse']:6f}, R2: {test['r2']:6f}")