"""
Small helpers reused across the Lab 4 notebook — log-likelihood
calculation and a decision-boundary drawer for 2D scatter plots.
"""

import numpy as np


def sigmoid(z):
    """Standard logistic (sigmoid) function."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def log_likelihood(X, y, coef, intercept):
    """Log-likelihood of a fitted logistic model.

    X is (n, p) without the intercept column.
    """
    p = sigmoid(X @ coef + intercept)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def add_decision_boundary(ax, coef, intercept, label, ls="-", color="black"):
    """Draw the line  intercept + coef[0]*x1 + coef[1]*x2 = 0."""
    x_lo, x_hi = ax.get_xlim()
    x1 = np.linspace(x_lo, x_hi, 300)
    x2 = -(intercept + coef[0] * x1) / coef[1]
    ax.plot(x1, x2, ls=ls, color=color, label=label, linewidth=1.5)
