import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    # Write code here
    w, b = np.zeros(X.shape[-1]), 0.0
    for i in range(steps):
        y_pred = _sigmoid(X@w + b)
        w_grad = X.T @ (y_pred - y) / X.shape[0]
        b_grad = np.mean(y_pred - y)
        w = w - lr * w_grad
        b = b - lr * b_grad
    return w, b