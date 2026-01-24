# Main SAMS algorithm functions

#' SAMS Algorithm for a Single Trajectory
#'
#' Runs the Stochastic Approximation Mean-Shift algorithm starting from a
#' single initial point, following the density gradient to find a local mode.
#'
#' @param x0 Numeric vector. Initial starting position.
#' @param Y Numeric matrix. The reference data (n x p).
#' @param h Numeric vector. Bandwidths for each point in Y.
#' @param rho_k Numeric. Subsampling fraction (default 0.01).
#' @param max_iter Integer. Maximum number of iterations (default 100).
#' @param eta_0 Numeric. Lower bound for b_k (default 0.001).
#' @param eta_1 Numeric. Upper bound for b_k (default 1e50).
#' @param gamma_0 Numeric. Initial gain coefficient (default 1).
#' @param alpha_gamma Numeric. Decay rate for gain (default 0.51).
#' @param beta_k_func Function. Returns beta_k for iteration k (default 1/k^0.51).
#' @param stopping_rule Character. Either "gradient" or "none" (default "gradient").
#' @param epsilon Numeric or NULL. Stopping threshold for gradient rule.
#' @param max_jump Numeric or NULL. Maximum allowed step size per iteration.
#' @param verbose Logical. Print progress information (default FALSE).
#'
#' @return A list containing:
#' \describe{
#'   \item{final_position}{Final converged position.}
#'   \item{trajectory}{Matrix of positions at each iteration.}
#'   \item{iterations}{Number of iterations performed.}
#' }
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate simple 2D data
#' set.seed(123)
#' Y <- matrix(rnorm(200), ncol = 2)
#' h <- rep(0.5, 100)
#'
#' # Run single trajectory
#' result <- sams_trajectory(x0 = c(0, 0), Y = Y, h = h, max_iter = 50)
#' print(result$final_position)
#' }
sams_trajectory <- function(x0, Y, h, rho_k = 0.01, max_iter = 100,
                            eta_0 = 0.001, eta_1 = 1e50,
                            gamma_0 = 1, alpha_gamma = 0.51,
                            beta_k_func = function(k) 1 / k^0.51,
                            stopping_rule = "gradient",
                            epsilon = NULL,
                            max_jump = NULL,
                            verbose = FALSE) {

  n <- nrow(Y)
  p <- ncol(Y)

  # Initialize
  x_k <- x0
  b_k <- mean(c(eta_0, eta_1))  # b_0 initialization
  trajectory <- matrix(NA, nrow = max_iter + 1, ncol = p)
  trajectory[1, ] <- x0

  # For Kesten's procedure
  A_prev <- NULL
  s_k <- 1

  # For stopping rule
  if (stopping_rule == "gradient") {
    if (is.null(epsilon)) {
      # Compute initial gradient for all points to set epsilon
      A_initial <- compute_Ak(x0, Y, h, rep(1, n))
      epsilon <- stats::quantile(abs(A_initial), 0.05)
    }
    a_k <- numeric(p)
  }

  for (k in 1:max_iter) {
    # Generate two independent subsamples
    n_k <- max(1, floor(rho_k * n))

    # Subsample for A_k (Y_{2k})
    idx_A <- sample(1:n, n_k, replace = FALSE)
    Y_subsample_A <- Y[idx_A, , drop = FALSE]
    h_A <- h[idx_A]
    pi_A <- rep(n_k / n, n_k)  # Equal probability sampling

    # Subsample for B_k (Y_{2k-1})
    idx_B <- sample(1:n, n_k, replace = FALSE)
    Y_subsample_B <- Y[idx_B, , drop = FALSE]
    h_B <- h[idx_B]
    pi_B <- rep(n_k / n, n_k)

    # Compute A_{k+1}(x_k) and B_{k+1}(x_k)
    A_k <- compute_Ak(x_k, Y_subsample_A, h_A, pi_A)
    B_k <- compute_Bk(x_k, Y_subsample_B, h_B, pi_B)

    # Update b_k (Equations 4-5)
    beta_k <- beta_k_func(k)
    b_k <- b_k + beta_k * (B_k - b_k)
    b_k_eta <- min(max(b_k, eta_0), eta_1)  # Equation 4

    # Compute gain coefficient
    if (is.null(A_prev)) {
      gamma_k <- gamma_0
    } else {
      gain_result <- kesten_gain(k, A_k, A_prev, gamma_0, alpha_gamma)
      gamma_k <- gain_result$gamma
      s_k <- gain_result$s
    }

    # Store s_k in A_k for next iteration
    attr(A_k, "s") <- s_k
    A_prev <- A_k

    # Update x_k (Equation 3)
    x_k_old <- x_k
    x_k <- x_k - gamma_k * (A_k / b_k_eta)

    # Bound the size of the jump if max_jump is specified
    if (!is.null(max_jump)) {
      jump_size <- sqrt(sum((x_k - x_k_old)^2))
      if (jump_size > max_jump) {
        delta <- max_jump / jump_size
        x_k <- x_k_old + delta * (x_k - x_k_old)
        if (verbose) {
          cat("Jump bounded at iteration", k,
              ": original =", round(jump_size, 4),
              ", bounded =", round(delta * jump_size, 4), "\n")
        }
      }
    }

    trajectory[k + 1, ] <- x_k

    # Check stopping rule
    if (stopping_rule == "gradient") {
      phi_k <- 1 / k^0.75
      a_k <- a_k + phi_k * (A_k - a_k)

      if (max(abs(a_k)) < epsilon) {
        if (verbose) cat("Converged at iteration", k, "\n")
        trajectory <- trajectory[1:(k + 1), ]
        break
      }
    }
  }

  list(
    final_position = x_k,
    trajectory = trajectory,
    iterations = k
  )
}

#' SAMS Clustering Algorithm
#'
#' Performs density-based clustering using the Stochastic Approximation
#' Mean-Shift algorithm. Each point follows the density gradient to find
#' its local mode, and points converging to the same mode are grouped together.
#'
#' @param Y Numeric matrix. The data to cluster (n x p).
#' @param X Numeric matrix or NULL. Points to cluster. If NULL, uses Y.
#' @param h Numeric vector or NULL. Bandwidths. If NULL, computed adaptively.
#' @param rho_k Numeric. Subsampling fraction (default 0.01).
#' @param max_iter Integer. Maximum iterations per trajectory (default 100).
#' @param merge_threshold Numeric. Distance threshold for merging modes (default 0.1).
#' @param alpha_1 Numeric or NULL. Pilot bandwidth parameter.
#' @param alpha_2 Numeric. Adaptive bandwidth exponent (default 0.5).
#' @param max_jump Numeric or NULL. Maximum step size per iteration.
#' @param use_parallel Logical. Use parallel processing (default FALSE).
#' @param n_cores Integer or NULL. Number of cores for parallel processing.
#' @param knn_refine Integer or NULL. Number of neighbors for k-NN refinement.
#' @param knn_bandwidth Integer or NULL. Use k-NN for bandwidth estimation.
#' @param bandwidth_subsample Numeric or NULL. Subsample fraction for bandwidth calculation.
#' @param smart_init Numeric or NULL. Fraction or number of initialization points.
#' @param smart_init_method Character. One of "kmeans++", "random", or "grid".
#' @param verbose Logical. Print progress information (default FALSE).
#'
#' @return A list containing:
#' \describe{
#'   \item{clusters}{Integer vector of cluster assignments.}
#'   \item{final_positions}{Matrix of final positions for each point.}
#'   \item{n_clusters}{Number of clusters found.}
#'   \item{cluster_centers}{Matrix of cluster center positions.}
#'   \item{trajectories}{List of trajectory results for initialization points.}
#'   \item{X}{The clustered points.}
#' }
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate two clusters
#' set.seed(123)
#' data1 <- matrix(rnorm(200, mean = 0, sd = 0.5), ncol = 2)
#' data2 <- matrix(rnorm(200, mean = 3, sd = 0.5), ncol = 2)
#' Y <- rbind(data1, data2)
#'
#' # Run SAMS clustering
#' result <- sams_cluster(Y, rho_k = 0.05, max_iter = 100,
#'                        merge_threshold = 0.5, verbose = TRUE)
#'
#' # Plot results
#' plot(Y, col = result$clusters + 1, pch = 19)
#' points(result$cluster_centers, pch = 8, cex = 2, lwd = 2)
#' }
sams_cluster <- function(Y, X = NULL, h = NULL, rho_k = 0.01, max_iter = 100,
                         merge_threshold = 0.1,
                         alpha_1 = NULL, alpha_2 = 1/2,
                         max_jump = NULL,
                         use_parallel = FALSE,
                         n_cores = NULL,
                         knn_refine = NULL,
                         knn_bandwidth = NULL,
                         bandwidth_subsample = NULL,
                         smart_init = NULL,
                         smart_init_method = "kmeans++",
                         verbose = FALSE) {

  # If X is not provided, cluster all points in Y
  if (is.null(X)) {
    X <- Y
  }

  n_Y <- nrow(Y)
  n_X <- nrow(X)
  p <- ncol(Y)

  # Smart initialization: select representative points to cluster
  X_init <- X
  remaining_X <- NULL

  if (!is.null(smart_init)) {
    if (verbose) cat("\n=== Smart Initialization ===\n")

    # Determine number of initialization points
    if (smart_init < 1) {
      # Fraction of points
      n_init <- max(10, floor(smart_init * n_X))
    } else {
      # Absolute number
      n_init <- min(smart_init, n_X)
    }

    if (verbose) cat("Selecting", n_init, "initialization points from", n_X, "total points\n")

    # Select initialization points using specified method
    if (smart_init_method == "kmeans++") {
      # k-means++ style initialization: spread out points
      if (verbose) cat("Using k-means++ style initialization...\n")

      init_indices <- rep(FALSE, n_X)

      # First point: random
      first_idx <- sample(1:n_X, 1)
      init_indices[first_idx] <- TRUE

      # Remaining points: weighted by distance to nearest selected point
      X_matrix <- as.matrix(X)
      min_dists <- rep(Inf, n_X)

      for (i in 2:n_init) {
        # Update minimum distances to selected points
        last_selected <- which(init_indices)[i-1]
        dists_to_last <- sqrt(rowSums(sweep(X_matrix, 2, X_matrix[last_selected, ])^2))
        min_dists <- pmin(min_dists, dists_to_last)
        min_dists[init_indices] <- 0

        # Select next point with probability proportional to squared distance
        probs <- min_dists^2
        probs <- probs / sum(probs)
        next_idx <- sample(1:n_X, 1, prob = probs)
        init_indices[next_idx] <- TRUE

        if (verbose && i %% max(1, floor(n_init / 10)) == 0) {
          cat(sprintf("  Selected %d/%d initialization points\n", i, n_init))
        }
      }

      X_init <- X[init_indices, , drop = FALSE]
      remaining_X <- X[!init_indices, , drop = FALSE]

    } else if (smart_init_method == "random") {
      # Random sampling
      if (verbose) cat("Using random sampling initialization...\n")
      init_indices <- sample(1:n_X, n_init)
      X_init <- X[init_indices, , drop = FALSE]
      remaining_X <- X[-init_indices, , drop = FALSE]

    } else if (smart_init_method == "grid") {
      # Grid-based sampling (works best for low dimensions)
      if (verbose) cat("Using grid-based initialization...\n")

      if (p <= 3) {
        # Create grid
        n_per_dim <- ceiling(n_init^(1/p))

        grid_points <- list()
        for (dim in 1:p) {
          dim_range <- range(X[, dim])
          grid_points[[dim]] <- seq(dim_range[1], dim_range[2], length.out = n_per_dim)
        }

        # Create all combinations
        grid <- as.matrix(expand.grid(grid_points))

        # Find nearest data points to grid points
        X_matrix <- as.matrix(X)
        init_indices <- integer(min(nrow(grid), n_init))

        for (i in 1:min(nrow(grid), n_init)) {
          dists <- sqrt(rowSums(sweep(X_matrix, 2, grid[i, ])^2))
          init_indices[i] <- which.min(dists)
        }

        init_indices <- unique(init_indices)
        X_init <- X[init_indices, , drop = FALSE]
        remaining_X <- X[-init_indices, , drop = FALSE]

      } else {
        # Fall back to random for high dimensions
        if (verbose) cat("  Dimension too high for grid, using random sampling\n")
        init_indices <- sample(1:n_X, n_init)
        X_init <- X[init_indices, , drop = FALSE]
        remaining_X <- X[-init_indices, , drop = FALSE]
      }
    }

    if (verbose) {
      cat("Selected", nrow(X_init), "initialization points\n")
      cat("Remaining", nrow(remaining_X), "points will be assigned via k-NN\n\n")
    }
  }

  # Compute adaptive bandwidths based on Y if not provided
  if (is.null(h)) {
    if (is.null(alpha_1)) {
      alpha_1 <- stats::sd(Y) * n_Y^(-1 / (p + 4))
    }

    cat("Computing adaptive bandwidths...\n")

    # Determine if we should use subsampling for bandwidth calculation
    Y_bandwidth <- Y
    n_bandwidth <- n_Y
    subsample_indices <- NULL

    if (!is.null(bandwidth_subsample)) {
      # Use subsample for bandwidth calculation
      if (bandwidth_subsample < 1) {
        # Fraction of points
        n_bandwidth <- max(100, floor(bandwidth_subsample * n_Y))
      } else {
        # Absolute number
        n_bandwidth <- min(bandwidth_subsample, n_Y)
      }

      if (n_bandwidth < n_Y) {
        if (verbose) {
          cat(sprintf("Using subsample of %d points (%.1f%%) for bandwidth calculation\n",
                      n_bandwidth, 100 * n_bandwidth / n_Y))
        }

        subsample_indices <- sample(1:n_Y, n_bandwidth)
        Y_bandwidth <- Y[subsample_indices, , drop = FALSE]
      }
    }

    # Pilot density estimate
    h_pilot <- alpha_1
    f_pilot_subsample <- numeric(n_bandwidth)

    if (!is.null(knn_bandwidth)) {
      # FAST APPROXIMATION: Use k-nearest neighbors only
      cat(sprintf("Using k-NN approximation with k = %d neighbors (fast method)\n", knn_bandwidth))

      Y_bandwidth_matrix <- as.matrix(Y_bandwidth)
      k_actual <- min(knn_bandwidth, n_bandwidth - 1)

      if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
        if (is.null(n_cores)) {
          n_cores <- parallel::detectCores() - 1
        }

        cat(sprintf("Using parallel computation with %d cores\n", n_cores))
        cl <- parallel::makeCluster(n_cores)
        parallel::clusterExport(cl, c("Y_bandwidth_matrix", "h_pilot", "p", "k_actual"),
                                envir = environment())

        # Process in batches to show progress
        batch_size <- max(1, ceiling(n_bandwidth / 10))
        n_batches <- ceiling(n_bandwidth / batch_size)
        f_pilot_subsample <- numeric(n_bandwidth)

        # Initialize progress bar
        pb <- utils::txtProgressBar(min = 0, max = n_batches, style = 3)

        for (batch in 1:n_batches) {
          start_idx <- (batch - 1) * batch_size + 1
          end_idx <- min(batch * batch_size, n_bandwidth)
          batch_indices <- start_idx:end_idx

          batch_results <- parallel::parLapply(cl, batch_indices, function(i) {
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2)
            sq_distances[i] <- Inf
            nn_indices <- order(sq_distances)[1:k_actual]
            nn_sq_dist <- sq_distances[nn_indices] / h_pilot^2
            kernel_vals <- exp(-nn_sq_dist / 2) / ((2 * pi)^(p / 2))
            sum(kernel_vals)
          })

          f_pilot_subsample[batch_indices] <- unlist(batch_results)
          utils::setTxtProgressBar(pb, batch)
        }

        close(pb)
        parallel::stopCluster(cl)

      } else {
        # Serial k-NN approximation with progress bar
        pb <- utils::txtProgressBar(min = 0, max = n_bandwidth, style = 3)

        for (i in 1:n_bandwidth) {
          diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
          sq_distances <- rowSums(diff_matrix^2)
          sq_distances[i] <- Inf
          nn_indices <- order(sq_distances)[1:k_actual]
          nn_sq_dist <- sq_distances[nn_indices] / h_pilot^2
          kernel_vals <- exp(-nn_sq_dist / 2) / ((2 * pi)^(p / 2))
          f_pilot_subsample[i] <- sum(kernel_vals)

          utils::setTxtProgressBar(pb, i)
        }

        close(pb)
      }

      f_pilot_subsample <- f_pilot_subsample / k_actual

    } else {
      # EXACT METHOD: Use all points in subsample (still O(n_subsample^2))
      Y_bandwidth_matrix <- as.matrix(Y_bandwidth)
      chunk_size <- min(1000, n_bandwidth)
      n_chunks <- ceiling(n_bandwidth / chunk_size)

      if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
        if (is.null(n_cores)) {
          n_cores <- parallel::detectCores() - 1
        }

        cat(sprintf("Using parallel computation with %d cores\n", n_cores))
        cl <- parallel::makeCluster(n_cores)
        parallel::clusterExport(cl, c("Y_bandwidth_matrix", "h_pilot", "p"),
                                envir = environment())

        # Process in batches to show progress
        f_pilot_subsample <- numeric(n_bandwidth)
        pb <- utils::txtProgressBar(min = 0, max = n_chunks, style = 3)

        for (chunk in 1:n_chunks) {
          start_idx <- (chunk - 1) * chunk_size + 1
          end_idx <- min(chunk * chunk_size, n_bandwidth)
          chunk_indices <- start_idx:end_idx

          chunk_results <- parallel::parLapply(cl, chunk_indices, function(i) {
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2) / h_pilot^2
            kernel_vals <- exp(-sq_distances / 2) / ((2 * pi)^(p / 2))
            kernel_vals[i] <- 0
            sum(kernel_vals)
          })

          f_pilot_subsample[chunk_indices] <- unlist(chunk_results)
          utils::setTxtProgressBar(pb, chunk)
        }

        close(pb)
        parallel::stopCluster(cl)

      } else {
        # Serial version with progress bar
        pb <- utils::txtProgressBar(min = 0, max = n_chunks, style = 3)

        for (chunk in 1:n_chunks) {
          start_idx <- (chunk - 1) * chunk_size + 1
          end_idx <- min(chunk * chunk_size, n_bandwidth)
          chunk_indices <- start_idx:end_idx

          for (i in chunk_indices) {
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2) / h_pilot^2
            kernel_vals <- exp(-sq_distances / 2) / ((2 * pi)^(p / 2))
            kernel_vals[i] <- 0
            f_pilot_subsample[i] <- sum(kernel_vals)
          }

          utils::setTxtProgressBar(pb, chunk)
        }

        close(pb)
      }

      f_pilot_subsample <- f_pilot_subsample / (n_bandwidth - 1)
    }

    # Now extrapolate bandwidths to all points in Y
    if (!is.null(subsample_indices)) {
      if (verbose) cat("Extrapolating bandwidths to all", n_Y, "points...\n")

      # Compute adaptive bandwidth parameters from subsample
      beta_hat <- exp(mean(log(f_pilot_subsample + 1e-10)))

      # For each point in Y, estimate density using k-NN to subsample
      f_pilot <- numeric(n_Y)
      Y_matrix <- as.matrix(Y)
      Y_subsample_matrix <- as.matrix(Y_bandwidth)

      # Use small k for fast estimation
      k_extrap <- min(20, n_bandwidth)

      for (i in 1:n_Y) {
        # Find k nearest points in subsample
        dists_sq <- rowSums(sweep(Y_subsample_matrix, 2, Y_matrix[i, ])^2)
        nn_indices <- order(dists_sq)[1:k_extrap]

        # Use average density of nearest subsample points
        f_pilot[i] <- mean(f_pilot_subsample[nn_indices])
      }

      if (verbose) cat("Extrapolation complete.\n")

    } else {
      f_pilot <- f_pilot_subsample
    }

    # Adaptive bandwidth
    beta_hat <- exp(mean(log(f_pilot + 1e-10)))
    lambda_i <- (beta_hat / (f_pilot + 1e-10))^alpha_2
    h <- lambda_i * alpha_1

    cat("Bandwidth computation complete.\n")
  }

  # Run SAMS for each data point in X_init (initialization points only)
  if (verbose) {
    if (nrow(X_init) == n_Y) {
      cat("Clustering all", nrow(X_init), "points...\n")
    } else {
      cat("Clustering", nrow(X_init), "initialization points using", n_Y, "reference points...\n")
    }
  }

  results <- list()
  n_X_init <- nrow(X_init)

  if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
    # PARALLEL PROCESSING OF DATA POINTS
    if (is.null(n_cores)) {
      n_cores <- parallel::detectCores() - 1
    }

    cat(sprintf("Processing points in parallel with %d cores...\n", n_cores))

    # Create cluster
    cl <- parallel::makeCluster(n_cores)

    # Export necessary objects and functions
    parallel::clusterExport(cl,
                            c("sams_trajectory", "compute_Ak", "compute_Bk",
                              "kesten_gain", "gaussian_kernel", "gaussian_kernel_prime",
                              "Y", "h", "rho_k", "max_iter", "max_jump"),
                            envir = environment())

    # Process points in parallel with progress tracking
    if (verbose) {
      # Process in batches to show progress
      batch_size <- max(1, floor(n_X_init / 10))  # 10 progress updates
      n_batches <- ceiling(n_X_init / batch_size)

      for (batch in 1:n_batches) {
        start_idx <- (batch - 1) * batch_size + 1
        end_idx <- min(batch * batch_size, n_X_init)
        batch_indices <- start_idx:end_idx

        batch_results <- parallel::parLapply(cl, batch_indices, function(i) {
          sams_trajectory(
            x0 = X_init[i, ],
            Y = Y,
            h = h,
            rho_k = rho_k,
            max_iter = max_iter,
            max_jump = max_jump,
            verbose = FALSE
          )
        })

        # Store results
        for (idx in seq_along(batch_indices)) {
          results[[batch_indices[idx]]] <- batch_results[[idx]]
        }

        cat(sprintf("Processed points %d-%d of %d (%.1f%% complete)\n",
                    start_idx, end_idx, n_X_init, 100 * end_idx / n_X_init))
      }

      cat(sprintf("All %d initialization points processed successfully.\n", n_X_init))

    } else {
      # Process all at once without progress
      results <- parallel::parLapply(cl, 1:n_X_init, function(i) {
        sams_trajectory(
          x0 = X_init[i, ],
          Y = Y,
          h = h,
          rho_k = rho_k,
          max_iter = max_iter,
          max_jump = max_jump,
          verbose = FALSE
        )
      })
    }

    parallel::stopCluster(cl)

  } else {
    # SERIAL PROCESSING OF DATA POINTS
    for (i in 1:n_X_init) {
      if (verbose && i %% 100 == 0) {
        cat(sprintf("Processing point %d of %d (%.1f%% complete)\n",
                    i, n_X_init, 100 * i / n_X_init))
      }

      results[[i]] <- sams_trajectory(
        x0 = X_init[i, ],
        Y = Y,
        h = h,
        rho_k = rho_k,
        max_iter = max_iter,
        max_jump = max_jump,
        verbose = FALSE
      )
    }

    if (verbose) cat(sprintf("All %d initialization points processed successfully.\n", n_X_init))
  }

  # Extract final positions from initialization points
  final_positions_init <- t(sapply(results, function(r) r$final_position))

  # Merge nearby points into clusters (for initialization points)
  clusters_init <- rep(0, n_X_init)
  cluster_id <- 1

  for (i in 1:n_X_init) {
    if (clusters_init[i] == 0) {
      # Start new cluster
      clusters_init[i] <- cluster_id

      # Find all points within merge_threshold
      for (j in (i + 1):n_X_init) {
        if (j > n_X_init) break
        dist <- sqrt(sum((final_positions_init[i, ] - final_positions_init[j, ])^2))
        if (dist < merge_threshold) {
          clusters_init[j] <- cluster_id
        }
      }

      cluster_id <- cluster_id + 1
    }
  }

  # If smart initialization was used, assign remaining points
  if (!is.null(smart_init) && !is.null(remaining_X) && nrow(remaining_X) > 0) {
    if (verbose) cat("\nAssigning remaining", nrow(remaining_X), "points via k-NN...\n")

    # Assign remaining points to nearest initialization point's cluster
    remaining_matrix <- as.matrix(remaining_X)
    init_matrix <- as.matrix(X_init)

    clusters_remaining <- integer(nrow(remaining_X))

    # VECTORIZED: Compute all distances at once for efficiency
    n_remaining <- nrow(remaining_X)
    n_init <- nrow(init_matrix)

    # Process in chunks to avoid memory issues
    chunk_size <- min(1000, n_remaining)
    n_chunks <- ceiling(n_remaining / chunk_size)

    for (chunk in 1:n_chunks) {
      start_idx <- (chunk - 1) * chunk_size + 1
      end_idx <- min(chunk * chunk_size, n_remaining)

      # Compute distance matrix for this chunk: chunk_size x n_init
      chunk_points <- remaining_matrix[start_idx:end_idx, , drop = FALSE]

      # Vectorized distance computation
      dist_matrix <- matrix(NA, nrow = nrow(chunk_points), ncol = n_init)
      for (i in 1:n_init) {
        diff <- sweep(chunk_points, 2, init_matrix[i, ])
        dist_matrix[, i] <- sqrt(rowSums(diff^2))
      }

      # Find nearest init point for each remaining point
      nearest_init <- apply(dist_matrix, 1, which.min)

      # Assign clusters
      clusters_remaining[start_idx:end_idx] <- clusters_init[nearest_init]

      if (verbose && chunk %% max(1, floor(n_chunks / 10)) == 0) {
        cat(sprintf("  Assigned %d/%d remaining points (%.1f%% complete)\n",
                    end_idx, n_remaining, 100 * end_idx / n_remaining))
      }
    }

    if (verbose) cat("k-NN assignment complete.\n")

    # Combine clusters
    clusters <- c(clusters_init, clusters_remaining)

    # Combine final positions (use nearest init final position for remaining points)
    # This gives better cluster centers than just using raw positions
    final_positions_remaining <- matrix(NA, nrow = nrow(remaining_X), ncol = p)
    for (i in 1:nrow(remaining_X)) {
      cluster_id <- clusters_remaining[i]
      # Use the median final position of all init points in this cluster
      cluster_final_pos <- final_positions_init[clusters_init == cluster_id, , drop = FALSE]
      if (nrow(cluster_final_pos) == 1) {
        final_positions_remaining[i, ] <- cluster_final_pos[1, ]
      } else {
        final_positions_remaining[i, ] <- apply(cluster_final_pos, 2, stats::median)
      }
    }

    final_positions <- rbind(final_positions_init, final_positions_remaining)

    # Update X to be complete
    X <- rbind(X_init, remaining_X)
    n_X <- nrow(X)

  } else {
    # No smart init or no remaining points
    clusters <- clusters_init
    final_positions <- final_positions_init
  }

  # Compute cluster centers (median of final positions)
  n_clusters <- max(clusters)
  cluster_centers <- matrix(NA, nrow = n_clusters, ncol = p)

  for (c in 1:n_clusters) {
    cluster_points <- final_positions[clusters == c, , drop = FALSE]
    if (nrow(cluster_points) == 1) {
      cluster_centers[c, ] <- cluster_points[1, ]
    } else {
      # Use median for each dimension
      cluster_centers[c, ] <- apply(cluster_points, 2, stats::median)
    }
  }

  # K-nearest neighbor refinement (optional)
  if (!is.null(knn_refine)) {
    if (verbose) cat("\nPerforming k-NN refinement with k =", knn_refine, "...\n")

    # Refine clusters based on k-nearest neighbors
    clusters_refined <- clusters
    X_matrix <- as.matrix(X)

    for (i in 1:n_X) {
      # Compute distances to all other points
      dists <- sqrt(rowSums(sweep(X_matrix, 2, X_matrix[i, ])^2))
      dists[i] <- Inf  # Exclude self

      # Find k nearest neighbors
      k_actual <- min(knn_refine, n_X - 1)
      nn_indices <- order(dists)[1:k_actual]

      # Get cluster assignments of neighbors
      neighbor_clusters <- clusters[nn_indices]

      # Assign to most common cluster among neighbors
      cluster_counts <- table(neighbor_clusters)
      clusters_refined[i] <- as.numeric(names(cluster_counts)[which.max(cluster_counts)])
    }

    # Update clusters
    clusters <- clusters_refined

    # Recompute cluster centers after refinement
    n_clusters <- max(clusters)
    cluster_centers <- matrix(NA, nrow = n_clusters, ncol = p)

    for (c in 1:n_clusters) {
      cluster_points <- final_positions[clusters == c, , drop = FALSE]
      if (nrow(cluster_points) == 1) {
        cluster_centers[c, ] <- cluster_points[1, ]
      } else {
        cluster_centers[c, ] <- apply(cluster_points, 2, stats::median)
      }
    }

    if (verbose) cat("k-NN refinement complete. Final number of clusters:", n_clusters, "\n")
  }

  list(
    clusters = clusters,
    final_positions = final_positions,
    n_clusters = n_clusters,
    cluster_centers = cluster_centers,
    trajectories = results,
    X = X  # Store the clustered points for reference
  )
}
