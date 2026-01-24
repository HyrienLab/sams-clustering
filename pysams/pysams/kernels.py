"""
Internal kernel functions for SAMS algorithm.
"""

import numpy as np
from typing import Tuple


def gaussian_kernel(u: np.ndarray) -> float:
    """
    Compute the multivariate Gaussian kernel.

    Parameters
    ----------
    u : np.ndarray
        Input vector.

    Returns
    -------
    float
        Scalar kernel value.
    """
    p = len(u)
    return (2 * np.pi) ** (-p / 2) * np.exp(-np.sum(u ** 2) / 2)


def gaussian_kernel_prime(u_squared: float, p: int) -> float:
    """
    Compute the derivative of the Gaussian kernel.

    Parameters
    ----------
    u_squared : float
        Squared norm of the input vector.
    p : int
        Dimensionality.

    Returns
    -------
    float
        Scalar kernel derivative value.
    """
    return -0.5 * (2 * np.pi) ** (-p / 2) * np.exp(-u_squared / 2)


def compute_Ak(x: np.ndarray, Y_subsample: np.ndarray, h: np.ndarray,
               pi_inclusion: np.ndarray) -> np.ndarray:
    """
    Compute A_k(x) - the gradient estimate for mean-shift update.

    Parameters
    ----------
    x : np.ndarray
        Current position vector (p,).
    Y_subsample : np.ndarray
        Matrix of subsample points (n x p).
    h : np.ndarray
        Vector of bandwidths for each point (n,).
    pi_inclusion : np.ndarray
        Vector of inclusion probabilities (n,).

    Returns
    -------
    np.ndarray
        Vector representing A_k(x) (p,).
    """
    n = Y_subsample.shape[0]
    p = len(x)

    # Compute all differences at once: Y_subsample - x
    diff_matrix = Y_subsample - x  # n x p matrix

    # Compute squared norms for each row: ||Y[i] - x||^2 / h[i]^2
    h_matrix = h[:, np.newaxis]  # n x 1 for broadcasting
    normalized_diff = diff_matrix / h_matrix
    norm_sq = np.sum(normalized_diff ** 2, axis=1)  # n vector

    # Gaussian kernel derivative: K'(u) = -0.5 * K(u)
    kernel_vals = -0.5 * np.exp(-norm_sq / 2) / ((2 * np.pi) ** (p / 2))

    # Weight by 1/pi_i and h_i^(-(p+2))
    weights = (1 / pi_inclusion) * (h ** (-(p + 2))) * kernel_vals

    # A_k = sum of weights[i] * (Y[i] - x)
    A_k = np.sum(diff_matrix * weights[:, np.newaxis], axis=0) / n

    return A_k


def compute_Bk(x: np.ndarray, Y_subsample: np.ndarray, h: np.ndarray,
               pi_inclusion: np.ndarray) -> float:
    """
    Compute B_k(x) - the normalizing constant estimate for mean-shift update.

    Parameters
    ----------
    x : np.ndarray
        Current position vector (p,).
    Y_subsample : np.ndarray
        Matrix of subsample points (n x p).
    h : np.ndarray
        Vector of bandwidths for each point (n,).
    pi_inclusion : np.ndarray
        Vector of inclusion probabilities (n,).

    Returns
    -------
    float
        Scalar representing B_k(x).
    """
    n = Y_subsample.shape[0]
    p = len(x)

    # Vectorized computation
    diff_matrix = Y_subsample - x
    h_matrix = h[:, np.newaxis]
    normalized_diff = diff_matrix / h_matrix
    norm_sq = np.sum(normalized_diff ** 2, axis=1)

    # Gaussian kernel derivative
    kernel_vals = -0.5 * np.exp(-norm_sq / 2) / ((2 * np.pi) ** (p / 2))

    # Weight by 1/pi_i and h_i^(-(p+2))
    weights = (1 / pi_inclusion) * (h ** (-(p + 2))) * kernel_vals

    # B_k = sum of weights
    B_k = np.sum(weights) / n

    return B_k


def kesten_gain(k: int, A_curr: np.ndarray, A_prev: np.ndarray, s_prev: int,
                gamma_0: float = 1.0, alpha_gamma: float = 0.51) -> Tuple[float, int]:
    """
    Kesten's Adaptive Gain Coefficient Procedure.

    Computes the step size using Kesten's acceleration procedure.

    Parameters
    ----------
    k : int
        Current iteration number.
    A_curr : np.ndarray
        Current A_k value.
    A_prev : np.ndarray
        Previous A_k value.
    s_prev : int
        Previous sign change counter.
    gamma_0 : float
        Initial gain coefficient.
    alpha_gamma : float
        Decay rate for gain coefficient.

    Returns
    -------
    Tuple[float, int]
        (gamma, s) - gain coefficient and sign change counter.
    """
    if k == 1:
        return gamma_0, 1

    # Check if A_k+1(x_k)^T * A_k(x_{k-1}) < 0
    if np.dot(A_curr, A_prev) < 0:
        s_new = s_prev + 1
    else:
        s_new = s_prev

    gamma_new = gamma_0 / (s_new ** alpha_gamma)

    return gamma_new, s_new
