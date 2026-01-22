# Plotting helper functions for SAMS clustering results

#' Plot SAMS Clustering Results
#'
#' Visualizes clustering results from \code{sams_cluster} with automatic
#' handling of different dimensionalities. For 1D data, shows points on a line.
#' For 2D data, creates a scatter plot. For 3D data, uses scatterplot3d if
#' available. For higher dimensions, shows pairwise projections and PCA.
#'
#' @param Y Numeric matrix. The data that was clustered (n x p).
#' @param clusters Integer vector. Cluster assignments from sams_cluster.
#' @param centers Numeric matrix or NULL. Cluster centers to overlay.
#' @param title Character. Plot title (default "Clustering Results").
#' @param D Integer or NULL. Dimension of data. If NULL, inferred from ncol(Y).
#'
#' @return Invisibly returns NULL. Called for its side effect of producing plots.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate and cluster data
#' set.seed(123)
#' Y <- rbind(
#'   matrix(rnorm(200, mean = 0), ncol = 2),
#'   matrix(rnorm(200, mean = 3), ncol = 2)
#' )
#' result <- sams_cluster(Y, merge_threshold = 0.5)
#'
#' # Plot results
#' plot_clusters(Y, result$clusters, result$cluster_centers)
#' }
plot_clusters <- function(Y, clusters, centers = NULL, title = "Clustering Results", D = NULL) {
  if (is.null(D)) {
    D <- ncol(Y)
  }

  n_clusters <- max(clusters)
  colors <- clusters + 1

  if (D == 1) {
    # 1D: Plot as points on a line with jitter
    graphics::plot(Y[, 1], jitter(rep(0, nrow(Y)), amount = 0.1),
         col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "", yaxt = "n")
    if (!is.null(centers)) {
      graphics::points(centers[, 1], rep(0, nrow(centers)),
             col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
    }

  } else if (D == 2) {
    # 2D: Standard scatter plot
    graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "X2")
    if (!is.null(centers)) {
      graphics::points(centers[, 1], centers[, 2],
             col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
    }

  } else if (D == 3) {
    # 3D: Use scatterplot3d if available, otherwise 2D projection
    if (requireNamespace("scatterplot3d", quietly = TRUE)) {
      scatterplot3d::scatterplot3d(Y[, 1], Y[, 2], Y[, 3],
                                   color = colors, pch = 19, cex.symbols = 0.5,
                                   main = title, xlab = "X1", ylab = "X2", zlab = "X3")
      # Note: Adding centers to 3D plot is complex, skipping for now
    } else {
      # Fallback: plot first 2 dimensions
      graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
           main = paste(title, "(X1 vs X2 projection)"),
           xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 2],
               col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
      }
    }

  } else {
    # High-D: Show pairwise plots for first few dimensions
    n_show <- min(3, D)

    if (n_show == 3) {
      oldpar <- graphics::par(mfrow = c(2, 2))
      on.exit(graphics::par(oldpar))

      # X1 vs X2
      graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.3,
           main = paste(title, "\n(X1 vs X2)"), xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 2],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # X1 vs X3
      graphics::plot(Y[, 1], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X1 vs X3)", xlab = "X1", ylab = "X3")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 3],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # X2 vs X3
      graphics::plot(Y[, 2], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X2 vs X3)", xlab = "X2", ylab = "X3")
      if (!is.null(centers)) {
        graphics::points(centers[, 2], centers[, 3],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # PCA projection (if more than 3 dimensions)
      if (D > 3) {
        pca <- stats::prcomp(Y, scale. = TRUE)
        Y_pca <- pca$x[, 1:2]
        graphics::plot(Y_pca[, 1], Y_pca[, 2], col = colors, pch = 19, cex = 0.3,
             main = paste("(PCA: PC1 vs PC2)\nD =", D),
             xlab = "PC1", ylab = "PC2")
        if (!is.null(centers)) {
          centers_pca <- stats::predict(pca, centers)[, 1:2]
          graphics::points(centers_pca[, 1], centers_pca[, 2],
                 col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
        }
      }
    }
  }

  invisible(NULL)
}

#' Plot SAMS Trajectories
#'
#' Visualizes the trajectories of points as they converge to cluster modes
#' during the SAMS algorithm. This demonstrates the convergence behavior
#' of the stochastic approximation process.
#'
#' @param result List. The result object from \code{sams_cluster}, which must
#'   contain \code{trajectories}, \code{clusters}, and \code{X} components.
#' @param n_trajectories Integer or NULL. Number of trajectories to plot.
#'   If NULL, plots all trajectories (can be slow for large datasets).
#'   Default is 100.
#' @param sample_method Character. How to select trajectories when
#'   \code{n_trajectories} is less than total. One of "random" (random sample)
#'   or "stratified" (equal samples per cluster). Default is "stratified".
#' @param show_points Logical. Whether to show the original data points
#'   in the background. Default is TRUE.
#' @param show_centers Logical. Whether to show cluster centers. Default is TRUE.
#' @param line_alpha Numeric. Transparency for trajectory lines (0-1).
#'   Default is 0.5.
#' @param title Character. Plot title. Default is "SAMS Trajectory Convergence".
#'
#' @return Invisibly returns NULL. Called for its side effect of producing plots.
#'
#' @details
#' Each trajectory shows the path a point takes through the feature space
#' as the SAMS algorithm iteratively updates its position toward a local
#' density mode. Points that converge to the same mode are assigned to
#' the same cluster and colored accordingly.
#'
#' For large datasets, use \code{n_trajectories} to limit the number of
#' trajectories shown for clarity. The "stratified" sampling method ensures
#' trajectories from all clusters are represented.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate and cluster data
#' set.seed(123)
#' Y <- rbind(
#'   matrix(rnorm(200, mean = 0, sd = 0.5), ncol = 2),
#'   matrix(rnorm(200, mean = 3, sd = 0.5), ncol = 2)
#' )
#' result <- sams_cluster(Y, merge_threshold = 0.5)
#'
#' # Plot trajectories
#' plot_trajectories(result, n_trajectories = 50)
#' }
plot_trajectories <- function(result,
                               n_trajectories = 100,
                               sample_method = "stratified",
                               show_points = TRUE,
                               show_centers = TRUE,
                               line_alpha = 0.5,
                               title = "SAMS Trajectory Convergence") {

  # Validate input

  if (is.null(result$trajectories)) {
    stop("Result must contain 'trajectories'. Ensure sams_cluster was called.")
  }
  if (is.null(result$clusters)) {
    stop("Result must contain 'clusters'.")
  }
  if (is.null(result$X)) {
    stop("Result must contain 'X' (the clustered points).")
  }

  X <- result$X
  n <- nrow(X)
  p <- ncol(X)
  trajectories <- result$trajectories
  clusters <- result$clusters

  # Only handle 2D for now

  if (p != 2) {
    stop("plot_trajectories currently only supports 2D data.")
  }

  # Handle smart initialization case where trajectories may be fewer than points
  n_traj_available <- length(trajectories)

  # Select which trajectories to plot
  if (is.null(n_trajectories) || n_trajectories >= n_traj_available) {
    traj_indices <- 1:n_traj_available
  } else {
    if (sample_method == "stratified") {
      # Get clusters for points with trajectories
      clusters_with_traj <- clusters[1:n_traj_available]
      unique_clusters <- unique(clusters_with_traj)
      n_per_cluster <- max(1, floor(n_trajectories / length(unique_clusters)))

      traj_indices <- c()
      for (cl in unique_clusters) {
        cl_indices <- which(clusters_with_traj == cl)
        n_sample <- min(n_per_cluster, length(cl_indices))
        traj_indices <- c(traj_indices, sample(cl_indices, n_sample))
      }

      # If we need more, add randomly
      if (length(traj_indices) < n_trajectories) {
        remaining <- setdiff(1:n_traj_available, traj_indices)
        n_more <- min(n_trajectories - length(traj_indices), length(remaining))
        if (n_more > 0) {
          traj_indices <- c(traj_indices, sample(remaining, n_more))
        }
      }
    } else {
      # Random sampling
      traj_indices <- sample(1:n_traj_available, n_trajectories)
    }
  }

  # Define colors for clusters
  n_clusters <- max(clusters)
  cluster_colors <- 2:(n_clusters + 1)  # Start from 2 to avoid black

  # Create semi-transparent colors for lines
  make_transparent <- function(col, alpha) {
    rgb_vals <- grDevices::col2rgb(col) / 255
    grDevices::rgb(rgb_vals[1], rgb_vals[2], rgb_vals[3], alpha = alpha)
  }

  line_colors <- sapply(cluster_colors, make_transparent, alpha = line_alpha)

  # Set up plot limits based on all data and trajectories
  x_range <- range(X[, 1])
  y_range <- range(X[, 2])

  # Expand ranges slightly for trajectories that might go outside
  for (i in traj_indices) {
    traj <- trajectories[[i]]$trajectory
    if (!is.null(traj) && nrow(traj) > 0) {
      # Remove NA rows
      traj <- traj[stats::complete.cases(traj), , drop = FALSE]
      if (nrow(traj) > 0) {
        x_range <- range(c(x_range, traj[, 1]))
        y_range <- range(c(y_range, traj[, 2]))
      }
    }
  }

  # Add padding
  x_pad <- diff(x_range) * 0.05
  y_pad <- diff(y_range) * 0.05
  x_range <- x_range + c(-x_pad, x_pad)
  y_range <- y_range + c(-y_pad, y_pad)

  # Initialize plot
  graphics::plot(NULL, xlim = x_range, ylim = y_range,
                 main = title, xlab = "X1", ylab = "X2")

  # Draw background points if requested
  if (show_points) {
    graphics::points(X[, 1], X[, 2],
                     col = grDevices::adjustcolor(cluster_colors[clusters], alpha.f = 0.3),
                     pch = 19, cex = 0.4)
  }

  # Draw trajectories
  for (i in traj_indices) {
    traj <- trajectories[[i]]$trajectory
    cluster_id <- clusters[i]

    if (!is.null(traj) && nrow(traj) > 1) {
      # Remove NA rows
      traj <- traj[stats::complete.cases(traj), , drop = FALSE]

      if (nrow(traj) > 1) {
        # Draw trajectory line
        graphics::lines(traj[, 1], traj[, 2],
                        col = line_colors[cluster_id],
                        lwd = 1.5)

        # Mark start point (small circle)
        graphics::points(traj[1, 1], traj[1, 2],
                         col = cluster_colors[cluster_id],
                         pch = 1, cex = 0.8)

        # Mark end point (filled circle)
        graphics::points(traj[nrow(traj), 1], traj[nrow(traj), 2],
                         col = cluster_colors[cluster_id],
                         pch = 19, cex = 0.8)
      }
    }
  }

  # Draw cluster centers
  if (show_centers && !is.null(result$cluster_centers)) {
    graphics::points(result$cluster_centers[, 1], result$cluster_centers[, 2],
                     col = "black", bg = cluster_colors,
                     pch = 23, cex = 2.5, lwd = 2)
  }

  # Add legend
  graphics::legend("topright",
                   legend = c(paste("Cluster", 1:n_clusters), "Center"),
                   col = c(cluster_colors, "black"),
                   pch = c(rep(19, n_clusters), 23),
                   pt.bg = c(rep(NA, n_clusters), "white"),
                   pt.cex = c(rep(1, n_clusters), 1.5),
                   bg = "white",
                   cex = 0.8)

  invisible(NULL)
}
