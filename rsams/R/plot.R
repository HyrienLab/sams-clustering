# Plotting helper functions for SAMS clustering results

#' Compute Kernel Density Estimate
#'
#' Computes the kernel density estimate at each data point using the same
#' Gaussian kernel that the SAMS algorithm uses for clustering. This allows
#' visualization of the density landscape that SAMS is optimizing.
#'
#' @param Y Numeric matrix. The data points (n x p).
#' @param h Numeric vector or scalar. Bandwidth(s) for the Gaussian kernel.
#'   If a vector, should have length n (adaptive bandwidths). If scalar,
#'   used for all points. If NULL, automatically computed using the same
#'   method as sams_cluster.
#' @param eval_points Numeric matrix or NULL. Points at which to evaluate
#'   the density. If NULL (default), evaluates at each point in Y.
#' @param use_parallel Logical. Whether to use parallel computation.
#'   Default is TRUE.
#' @param n_cores Integer or NULL. Number of cores for parallel computation.
#'
#' @return Numeric vector of density estimates at each evaluation point.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate data
#' set.seed(123)
#' Y <- rbind(
#'   matrix(rnorm(500, mean = 0, sd = 0.5), ncol = 2),
#'   matrix(rnorm(500, mean = 3, sd = 0.5), ncol = 2)
#' )
#'
#' # Compute density
#' density <- compute_kde(Y)
#'
#' # Plot with density shading
#' plot_density(Y, density)
#' }
compute_kde <- function(Y, h = NULL, eval_points = NULL,
                        use_parallel = TRUE, n_cores = NULL) {

  Y <- as.matrix(Y)
  n <- nrow(Y)
  p <- ncol(Y)

  if (is.null(eval_points)) {
    eval_points <- Y
  }
  eval_points <- as.matrix(eval_points)
  n_eval <- nrow(eval_points)

  # Compute bandwidths if not provided
  if (is.null(h)) {
    # Use same method as sams_cluster
    alpha_1 <- stats::sd(Y) * n^(-1 / (p + 4))
    alpha_2 <- 0.5

    # Pilot density estimate using k-NN
    k_pilot <- min(50, n - 1)
    f_pilot <- numeric(n)

    for (i in 1:n) {
      dists_sq <- rowSums(sweep(Y, 2, Y[i, ])^2)
      dists_sq[i] <- Inf
      nn_indices <- order(dists_sq)[1:k_pilot]
      nn_sq_dist <- dists_sq[nn_indices] / alpha_1^2
      kernel_vals <- exp(-nn_sq_dist / 2) / ((2 * pi)^(p / 2))
      f_pilot[i] <- mean(kernel_vals)
    }

    # Adaptive bandwidth
    beta_hat <- exp(mean(log(f_pilot + 1e-10)))
    lambda_i <- (beta_hat / (f_pilot + 1e-10))^alpha_2
    h <- lambda_i * alpha_1
  }

  # Ensure h is a vector
  if (length(h) == 1) {
    h <- rep(h, n)
  }

  # Compute KDE at evaluation points
  density <- numeric(n_eval)

  if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
    if (is.null(n_cores)) {
      n_cores <- parallel::detectCores() - 1
    }

    cl <- parallel::makeCluster(n_cores)
    parallel::clusterExport(cl, c("Y", "h", "p", "n"), envir = environment())

    density <- parallel::parSapply(cl, 1:n_eval, function(i) {
      x <- eval_points[i, ]
      dists_sq <- rowSums(sweep(Y, 2, x)^2)
      kernel_vals <- exp(-dists_sq / (2 * h^2)) / ((2 * pi * h^2)^(p / 2))
      mean(kernel_vals)
    })

    parallel::stopCluster(cl)

  } else {
    for (i in 1:n_eval) {
      x <- eval_points[i, ]
      dists_sq <- rowSums(sweep(Y, 2, x)^2)
      kernel_vals <- exp(-dists_sq / (2 * h^2)) / ((2 * pi * h^2)^(p / 2))
      density[i] <- mean(kernel_vals)
    }
  }

  density
}

#' Plot Data with Density Shading
#'
#' Creates a scatter plot where points are colored/shaded according to
#' their estimated density. This visualizes the density landscape that
#' the SAMS algorithm uses for clustering.
#'
#' @param Y Numeric matrix. The data points (n x 2 for 2D data).
#' @param density Numeric vector or NULL. Density values for each point.
#'   If NULL, computed automatically using \code{compute_kde}.
#' @param col_low Character. Color for low density regions. Default is light gray.
#' @param col_high Character. Color for high density regions. Default is dark blue.
#' @param pch Integer. Point character. Default is 19 (filled circle).
#' @param cex Numeric. Point size. Default is 0.6.
#' @param main Character. Plot title. Default is "Density Estimate".
#' @param xlab Character. X-axis label. Default is "X1".
#' @param ylab Character. Y-axis label. Default is "X2".
#' @param ... Additional arguments passed to \code{plot}.
#'
#' @return Invisibly returns the density vector.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate data
#' set.seed(123)
#' Y <- rbind(
#'   matrix(rnorm(500, mean = 0, sd = 0.5), ncol = 2),
#'   matrix(rnorm(500, mean = 3, sd = 0.5), ncol = 2)
#' )
#'
#' # Plot with automatic density computation
#' plot_density(Y)
#'
#' # Or compute density first for more control
#' density <- compute_kde(Y)
#' plot_density(Y, density, col_high = "red")
#' }
plot_density <- function(Y, density = NULL,
                         col_low = "#E0E0E0", col_high = "#1a237e",
                         pch = 19, cex = 0.6,
                         main = "Density Estimate",
                         xlab = "X1", ylab = "X2", ...) {

  Y <- as.matrix(Y)

  if (ncol(Y) != 2) {
    stop("plot_density currently only supports 2D data.")
  }

  # Compute density if not provided
  if (is.null(density)) {
    cat("Computing kernel density estimate...\n")
    density <- compute_kde(Y)
  }

  # Normalize density to [0, 1] for color mapping
  density_norm <- (density - min(density)) / (max(density) - min(density) + 1e-10)

  # Create color gradient
  col_ramp <- grDevices::colorRampPalette(c(col_low, col_high))
  n_colors <- 100
  colors <- col_ramp(n_colors)

  # Map density to colors
  color_indices <- pmin(n_colors, pmax(1, ceiling(density_norm * n_colors)))
  point_colors <- colors[color_indices]

  # Plot
  graphics::plot(Y[, 1], Y[, 2], col = point_colors, pch = pch, cex = cex,
                 main = main, xlab = xlab, ylab = ylab, ...)

  invisible(density)
}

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

#' Plot Clusters with ID Labels
#'
#' Visualizes clustering results with cluster IDs labeled at cluster centers.
#' This helps identify which clusters may need re-clustering.
#'
#' @param result List. The result object from \code{sams_cluster}.
#' @param Y Numeric matrix or NULL. The data that was clustered. If NULL,
#'   uses result$X.
#' @param pch Integer. Point character. Default is 19.
#' @param cex Numeric. Point size. Default is 0.5.
#' @param label_cex Numeric. Size of cluster ID labels. Default is 1.5.
#' @param main Character. Plot title. Default is "Cluster IDs".
#' @param show_sizes Logical. Whether to show cluster sizes in labels.
#'   Default is TRUE.
#' @param ... Additional arguments passed to \code{plot}.
#'
#' @return Invisibly returns a data frame with cluster IDs, sizes, and centers.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' result <- sams_cluster(Y, merge_threshold = 0.5)
#' plot_cluster_ids(result)
#' }
plot_cluster_ids <- function(result, Y = NULL, pch = 19, cex = 0.5,
                              label_cex = 1.5, main = "Cluster IDs",
                              show_sizes = TRUE, ...) {

  if (is.null(Y)) {
    Y <- result$X
  }

  if (is.null(Y)) {
    stop("Data Y must be provided or result must contain X.")
  }

  Y <- as.matrix(Y)
  if (ncol(Y) != 2) {
    stop("plot_cluster_ids currently only supports 2D data.")
  }

  clusters <- result$clusters
  n_clusters <- result$n_clusters
  centers <- result$cluster_centers

  # Cluster sizes
  cluster_sizes <- table(clusters)

  # Colors
  colors <- clusters + 1

  # Plot points
  graphics::plot(Y[, 1], Y[, 2], col = colors, pch = pch, cex = cex,
                 main = main, xlab = "X1", ylab = "X2", ...)

  # Add cluster ID labels at centers
  for (k in 1:n_clusters) {
    if (show_sizes) {
      label <- sprintf("%d (n=%d)", k, cluster_sizes[as.character(k)])
    } else {
      label <- as.character(k)
    }

    # Draw white background for label
    graphics::text(centers[k, 1], centers[k, 2], label,
                   cex = label_cex, col = "white", font = 2)
    graphics::text(centers[k, 1], centers[k, 2], label,
                   cex = label_cex, col = "black", font = 2)
  }

  # Return cluster info
  cluster_info <- data.frame(
    cluster_id = 1:n_clusters,
    size = as.numeric(cluster_sizes[as.character(1:n_clusters)]),
    center_x = centers[, 1],
    center_y = centers[, 2]
  )

  invisible(cluster_info)
}

#' Re-cluster Specific Clusters
#'
#' Re-runs SAMS clustering on points assigned to specific clusters, then
#' updates the original clustering result with the new sub-clusters.
#' Useful for refining clusters that appear to contain multiple groups.
#'
#' @param result List. The result object from \code{sams_cluster}.
#' @param Y Numeric matrix. The original data that was clustered.
#' @param cluster_ids Integer vector. IDs of clusters to re-cluster.
#' @param rho_k Numeric. Learning rate parameter for re-clustering.
#'   Default is 0.02.
#' @param max_iter Integer. Maximum iterations for re-clustering.
#'   Default is 100.
#' @param max_jump Numeric. Maximum step size for re-clustering.
#'   Default is 0.02.
#' @param merge_threshold Numeric. Merge threshold for re-clustering.
#'   Default is 0.2.
#' @param use_parallel Logical. Whether to use parallel computation.
#'   Default is TRUE.
#' @param verbose Logical. Whether to print progress. Default is TRUE.
#' @param ... Additional arguments passed to \code{sams_cluster}.
#'
#' @return A list with the same structure as \code{sams_cluster} output,
#'   with updated cluster assignments. Also includes:
#'   \describe{
#'     \item{original_n_clusters}{Number of clusters before re-clustering.}
#'     \item{reclustered_ids}{The cluster IDs that were re-clustered.}
#'     \item{recluster_mapping}{Data frame showing how original clusters
#'       were split into new clusters.}
#'   }
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Initial clustering
#' result <- sams_cluster(Y, merge_threshold = 0.5)
#'
#' # View cluster IDs to identify which need re-clustering
#' plot_cluster_ids(result)
#'
#' # Re-cluster clusters 2 and 5
#' result_updated <- recluster(result, Y, cluster_ids = c(2, 5))
#'
#' # View updated results
#' plot_cluster_ids(result_updated)
#' }
recluster <- function(result, Y, cluster_ids,
                      rho_k = 0.02, max_iter = 100, max_jump = 0.02,
                      merge_threshold = 0.2, use_parallel = TRUE,
                      verbose = TRUE, ...) {

  Y <- as.matrix(Y)
  n <- nrow(Y)
  clusters <- result$clusters
  original_n_clusters <- result$n_clusters

  # Validate cluster_ids
  invalid_ids <- cluster_ids[!cluster_ids %in% 1:original_n_clusters]
  if (length(invalid_ids) > 0) {
    stop(sprintf("Invalid cluster IDs: %s. Valid IDs are 1 to %d.",
                 paste(invalid_ids, collapse = ", "), original_n_clusters))
  }

  if (verbose) {
    cat(sprintf("Re-clustering %d cluster(s): %s\n",
                length(cluster_ids), paste(cluster_ids, collapse = ", ")))
  }

  # Initialize new clusters as copy of original
  new_clusters <- clusters

  # Track mapping from original to new cluster IDs
  next_cluster_id <- original_n_clusters + 1
  recluster_mapping <- data.frame(
    original_cluster = integer(),
    new_cluster = integer(),
    n_points = integer()
  )

  # Re-cluster each specified cluster
  for (cid in cluster_ids) {
    # Get points in this cluster
    idx <- which(clusters == cid)
    n_in_cluster <- length(idx)

    if (n_in_cluster < 2) {
      if (verbose) {
        cat(sprintf("  Cluster %d has only %d point(s), skipping.\n",
                    cid, n_in_cluster))
      }
      recluster_mapping <- rbind(recluster_mapping, data.frame(
        original_cluster = cid,
        new_cluster = cid,
        n_points = n_in_cluster
      ))
      next
    }

    if (verbose) {
      cat(sprintf("\n  Re-clustering cluster %d (%d points)...\n", cid, n_in_cluster))
    }

    # Extract subset of data
    Y_subset <- Y[idx, , drop = FALSE]

    # Run SAMS on subset
    sub_result <- sams_cluster(
      Y = Y_subset,
      rho_k = rho_k,
      max_iter = max_iter,
      max_jump = max_jump,
      merge_threshold = merge_threshold,
      use_parallel = use_parallel,
      verbose = verbose,
      ...
    )

    n_sub_clusters <- sub_result$n_clusters

    if (verbose) {
      cat(sprintf("  Found %d sub-cluster(s) in cluster %d\n",
                  n_sub_clusters, cid))
    }

    if (n_sub_clusters == 1) {
      # No split, keep original cluster ID
      recluster_mapping <- rbind(recluster_mapping, data.frame(
        original_cluster = cid,
        new_cluster = cid,
        n_points = n_in_cluster
      ))
    } else {
      # Assign new cluster IDs to sub-clusters
      # First sub-cluster keeps original ID, others get new IDs
      for (sub_cid in 1:n_sub_clusters) {
        sub_idx <- idx[sub_result$clusters == sub_cid]
        n_sub <- length(sub_idx)

        if (sub_cid == 1) {
          # Keep original cluster ID for first sub-cluster
          new_cid <- cid
        } else {
          # Assign new cluster ID
          new_cid <- next_cluster_id
          next_cluster_id <- next_cluster_id + 1
        }

        new_clusters[sub_idx] <- new_cid

        recluster_mapping <- rbind(recluster_mapping, data.frame(
          original_cluster = cid,
          new_cluster = new_cid,
          n_points = n_sub
        ))
      }
    }
  }

  # Renumber clusters to be consecutive 1, 2, 3, ...
  unique_clusters <- sort(unique(new_clusters))
  cluster_renumber <- setNames(seq_along(unique_clusters), unique_clusters)
  new_clusters <- as.integer(cluster_renumber[as.character(new_clusters)])

  # Update mapping with renumbered IDs
  recluster_mapping$new_cluster_renumbered <- as.integer(
    cluster_renumber[as.character(recluster_mapping$new_cluster)]
  )

  # Compute new cluster centers
  new_n_clusters <- length(unique_clusters)
  new_centers <- matrix(NA, nrow = new_n_clusters, ncol = ncol(Y))

  for (k in 1:new_n_clusters) {
    k_idx <- which(new_clusters == k)
    new_centers[k, ] <- colMeans(Y[k_idx, , drop = FALSE])
  }

  # Build updated result
  updated_result <- list(
    clusters = new_clusters,
    n_clusters = new_n_clusters,
    cluster_centers = new_centers,
    X = Y,
    final_positions = result$final_positions,
    trajectories = result$trajectories,
    original_n_clusters = original_n_clusters,
    reclustered_ids = cluster_ids,
    recluster_mapping = recluster_mapping
  )

  if (verbose) {
    cat(sprintf("\nRe-clustering complete: %d -> %d clusters\n",
                original_n_clusters, new_n_clusters))
  }

  updated_result
}
