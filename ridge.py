#Ridge Regression (L2 Regularization) Implementation
#Group members:               ID numbers:
# 1.BETHEL ASNAKE…………………………  UGR/9526/15
#2.	BETHLEHEM TESFAYE ………….………UGR/4390/15
#3.	DEBORAH TIZAZU………………….……. UGR/7761/15
#4.	FEBEN SOLOMON………………………  UGR/7274/15

import numpy as np

def ridge_regression_fit(X, y, alpha=1.0):
    """
    Fit Ridge Regression model.
    Minimize: ||y - Xβ||² + α||β||²
    Solution: β = (X^T X + αI)^(-1) X^T y
    """
    X = np.array(X)
    y = np.array(y)

    # Handle 1D input
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Add intercept (bias) term
    X = np.column_stack([np.ones(X.shape[0]), X])

    # Identity matrix for regularization
    I = np.eye(X.shape[1])

    # Closed-form solution
    weights = np.linalg.inv(X.T @ X + alpha * I) @ X.T @ y
    return weights

def ridge_regression_predict(X, weights):
    """
    Make predictions using fitted weights.
    """
    X = np.array(X)

    # Handle 1D input
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Add intercept term
    X = np.column_stack([np.ones(X.shape[0]), X])

    # Linear prediction
    return X @ weights

# Example usage
if __name__ == '__main__':
    # Training data
    X_train = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y_train = [3, 5, 7, 9]

    # Fit model
    weights = ridge_regression_fit(X_train, y_train, alpha=0.1)

    # Test data
    X_test = [[5, 6], [6, 7]]
    y_test = [11, 13]  # Assuming linear relationship

    # Make predictions
    predictions = ridge_regression_predict(X_test, weights)
    print("Predictions:", predictions)

    # Calculate Mean Squared Error (MSE) on test data
    mse = np.mean((np.array(y_test) - predictions) ** 2)
    print(f"Mean Squared Error on test data: {mse:.4f}")

    # Also predict on training data for comparison
    train_predictions = ridge_regression_predict(X_train, weights)
    train_mse = np.mean((np.array(y_train) - train_predictions) ** 2)
    print(f"Mean Squared Error on training data: {train_mse:.4f}")