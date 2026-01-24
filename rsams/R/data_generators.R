# Data generation functions for SAMS clustering examples

#' Generate Non-Gaussian 2D Mixture Data
#'
#' Generates a 2D dataset with two non-Gaussian clusters: a banana-shaped
#' (half-moon) cluster and a skewed distribution cluster. Useful for
#' demonstrating SAMS clustering on data that violates Gaussian assumptions.
#'
#' @param n Integer. Total number of points to generate.
#' @param prop_banana Numeric. Proportion of points in the banana cluster
#'   (default 0.25). The remaining proportion goes to the skewed cluster.
#' @param banana_radius Numeric. Radius of the banana/half-moon shape (default 1.2).
#' @param banana_width Numeric. Width/thickness of the banana (default 0.6).
#' @param banana_center Numeric vector of length 2. Center of the banana arc
#'   (default c(0, 1.2)).
#' @param banana_angle_range Numeric vector of length 2. Start and end angles
#'   in radians for the banana arc (default c(-0.5, pi+0.5) for extended arc).
#' @param banana_angle_sd Numeric. Standard deviation for the Gaussian
#'   distribution of angles, creating a density mode at the arc center
#'   (default pi/2.5).
#' @param skewed_center Numeric vector of length 2. Location of the skewed
#'   cluster (default c(0, -1.2)).
#' @param skewed_scale Numeric vector of length 2. Scale parameters for the
#'   skewed distribution in each dimension (default c(0.8, 0.5)).
#' @param skewed_shape Numeric. Shape parameter controlling skewness. Higher
#'   values create more skew (default 3).
#' @param seed Integer or NULL. Random seed for reproducibility.
#'
#' @return A list containing:
#' \describe{
#'   \item{Y}{Numeric matrix (n x 2) of generated data points.}
#'   \item{true_clusters}{Integer vector of true cluster assignments (1 = banana, 2 = skewed).}
#'   \item{n_banana}{Number of points in the banana cluster.}
#'   \item{n_skewed}{Number of points in the skewed cluster.}
#' }
#'
#' @details
#' The banana-shaped cluster is generated using polar coordinates with a
#' Gaussian distribution for angles (centered at the arc midpoint) and Gaussian
#' radial noise. This ensures the bivariate density has a unique mode at the
#' center of the banana shape. The skewed cluster uses a gamma distribution
#' to create asymmetry, with one dimension having a tail extending in the
#' positive direction.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate data with default parameters
#' data <- generate_nongaussian_2d(n = 10000, prop_banana = 0.25)
#'
#' # Plot the data colored by true cluster
#' plot(data$Y, col = data$true_clusters + 1, pch = 19, cex = 0.3,
#'      main = "Non-Gaussian 2D Mixture", xlab = "X1", ylab = "X2")
#' legend("topright", legend = c("Banana", "Skewed"),
#'        col = 2:3, pch = 19)
#' }
generate_nongaussian_2d <- function(n = 10000,
                                     prop_banana = 0.25,
                                     banana_radius = 1.2,
                                     banana_width = 0.35,
                                     banana_center = c(0, 1.2),
                                     banana_angle_range = c(-0.5, pi + 0.5),
                                     banana_angle_sd = pi / 2.5,
                                     skewed_center = c(0, -1.2),
                                     skewed_scale = c(0.8, 0.5),
                                     skewed_shape = 3,
                                     seed = NULL) {

  if (!is.null(seed)) {
    set.seed(seed)
  }

  # Calculate cluster sizes
  n_banana <- round(n * prop_banana)
  n_skewed <- n - n_banana

  # Generate banana-shaped (half-moon) cluster
  # Use Gaussian distribution for angles centered at arc midpoint
  # This creates a unique density mode at the center of the banana
  angle_center <- mean(banana_angle_range)

  # Generate angles from truncated normal distribution
  # Use rejection sampling to stay within angle range
  theta <- numeric(n_banana)
  n_generated <- 0
  while (n_generated < n_banana) {
    n_needed <- n_banana - n_generated
    candidates <- stats::rnorm(n_needed * 2, mean = angle_center, sd = banana_angle_sd)
    valid <- candidates >= banana_angle_range[1] & candidates <= banana_angle_range[2]
    n_valid <- min(sum(valid), n_needed)
    if (n_valid > 0) {
      theta[(n_generated + 1):(n_generated + n_valid)] <- candidates[valid][1:n_valid]
      n_generated <- n_generated + n_valid
    }
  }

  # Add radial noise (distance from arc center) - Gaussian for unimodal density
  radial_noise <- stats::rnorm(n_banana, mean = 0, sd = banana_width)

  # Convert to Cartesian coordinates
  r <- banana_radius + radial_noise
  x_banana <- banana_center[1] + r * cos(theta)
  y_banana <- banana_center[2] + r * sin(theta)

  banana_data <- cbind(x_banana, y_banana)

  # Generate skewed cluster
  # Use gamma distribution for skewness in the primary direction
  # and normal for the secondary direction

  # Primary direction: gamma-distributed (creates right skew)
  x_skewed_raw <- stats::rgamma(n_skewed, shape = skewed_shape, rate = 1)
  # Center and scale
  x_skewed <- skewed_center[1] + (x_skewed_raw - skewed_shape) * skewed_scale[1]

  # Secondary direction: normal with slight correlation to create banana-like curve
  # Add correlation with the gamma to create interesting shape
  y_skewed <- skewed_center[2] +
    stats::rnorm(n_skewed, mean = 0, sd = skewed_scale[2]) +
    0.15 * (x_skewed_raw - skewed_shape) * skewed_scale[2]

  skewed_data <- cbind(x_skewed, y_skewed)

  # Combine data
  Y <- rbind(banana_data, skewed_data)
  true_clusters <- c(rep(1, n_banana), rep(2, n_skewed))

  # Shuffle to avoid order effects
  shuffle_idx <- sample(nrow(Y))
  Y <- Y[shuffle_idx, ]
  true_clusters <- true_clusters[shuffle_idx]

  list(
    Y = Y,
    true_clusters = true_clusters,
    n_banana = n_banana,
    n_skewed = n_skewed
  )
}
