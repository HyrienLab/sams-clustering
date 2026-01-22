# Internal kernel functions for SAMS algorithm

#' Gaussian Kernel Function
#'
#' Computes the multivariate Gaussian kernel.
#'
#' @param u Numeric vector.
#' @return Scalar kernel value.
#' @keywords internal
gaussian_kernel <- function(u) {
  (2 * pi)^(-length(u) / 2) * exp(-sum(u^2) / 2)
}

#' Derivative of Gaussian Kernel
#'
#' Computes the derivative of the Gaussian kernel.
#'
#' @param u_squared Squared norm of the input vector.
#' @return Scalar kernel derivative value.
#' @keywords internal
gaussian_kernel_prime <- function(u_squared) {
  -0.5 * gaussian_kernel(sqrt(u_squared))
}

#' Compute A_k(x) - Vectorized Version
#'
#' Computes the gradient estimate for mean-shift update.
#'
#' @param x Current position vector.
#' @param Y_subsample Matrix of subsample points.
#' @param h Vector of bandwidths for each point.
#' @param pi_inclusion Vector of inclusion probabilities.
#' @return Vector representing A_k(x).
#' @keywords internal
compute_Ak <- function(x, Y_subsample, h, pi_inclusion) {
  n <- nrow(Y_subsample)
  p <- length(x)

  # Vectorized computation
  # Compute all differences at once: Y_subsample - x
  diff_matrix <- sweep(Y_subsample, 2, x, "-")  # n x p matrix

  # Compute squared norms for each row: ||Y[i] - x||^2 / h[i]^2
  h_matrix <- matrix(rep(h, p), ncol = p)  # n x p matrix of bandwidths
  normalized_diff <- diff_matrix / h_matrix
  norm_sq <- rowSums(normalized_diff^2)  # n x 1 vector

  # Gaussian kernel derivative: K'(u) = -0.5 * K(u)
  kernel_vals <- -0.5 * exp(-norm_sq / 2) / ((2 * pi)^(p / 2))

  # Weight by 1/pi_i and h_i^(-(p+2))
  weights <- (1 / pi_inclusion) * h^(-(p + 2)) * kernel_vals

  # A_k = sum of weights[i] * (Y[i] - x)
  # This is a weighted sum of the difference vectors
  A_k <- colSums(sweep(diff_matrix, 1, weights, "*")) / n

  A_k
}

#' Compute B_k(x) - Vectorized Version
#'
#' Computes the normalizing constant estimate for mean-shift update.
#'
#' @param x Current position vector.
#' @param Y_subsample Matrix of subsample points.
#' @param h Vector of bandwidths for each point.
#' @param pi_inclusion Vector of inclusion probabilities.
#' @return Scalar representing B_k(x).
#' @keywords internal
compute_Bk <- function(x, Y_subsample, h, pi_inclusion) {
  n <- nrow(Y_subsample)
  p <- length(x)

  # Vectorized computation
  diff_matrix <- sweep(Y_subsample, 2, x, "-")
  h_matrix <- matrix(rep(h, p), ncol = p)
  normalized_diff <- diff_matrix / h_matrix
  norm_sq <- rowSums(normalized_diff^2)

  # Gaussian kernel derivative
  kernel_vals <- -0.5 * exp(-norm_sq / 2) / ((2 * pi)^(p / 2))

  # Weight by 1/pi_i and h_i^(-(p+2))
  weights <- (1 / pi_inclusion) * h^(-(p + 2)) * kernel_vals

  # B_k = sum of weights
  B_k <- sum(weights) / n

  B_k
}

#' Kesten's Adaptive Gain Coefficient Procedure
#'
#' Computes the step size using Kesten's acceleration procedure.
#'
#' @param k Current iteration number.
#' @param A_curr Current A_k value.
#' @param A_prev Previous A_k value.
#' @param gamma_0 Initial gain coefficient.
#' @param alpha_gamma Decay rate for gain coefficient.
#' @return List with gamma (gain) and s (sign change counter).
#' @keywords internal
kesten_gain <- function(k, A_curr, A_prev, gamma_0 = 1, alpha_gamma = 0.51) {
  if (k == 1) {
    return(list(gamma = gamma_0, s = 1))
  }

  # Check if A_k+1(x_k)^T * A_k(x_{k-1}) < 0
  if (sum(A_curr * A_prev) < 0) {
    s_new <- attr(A_prev, "s") + 1
  } else {
    s_new <- attr(A_prev, "s")
  }

  gamma_new <- gamma_0 / (s_new^alpha_gamma)

  list(gamma = gamma_new, s = s_new)
}
